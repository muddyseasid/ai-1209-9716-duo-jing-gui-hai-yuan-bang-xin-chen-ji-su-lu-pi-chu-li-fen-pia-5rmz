# 接口与数据契约规范 (`poly_cvd_deposit`)

## 1. 核心数据结构契约

### 1.1 还原炉传感读数 (`RodSensorReading`)
- `reading_id: str` — 读数唯一标识（用于规范键决胜排序）
- `furnace_id: str` — 还原炉钟罩编号（如 `BJ-01`）
- `rod_slot: str` — 硅芯棒位编号（如 `ROD-04`）
- `timestamp_ms: int` — 采样毫秒时间戳
- `tcs_h2_ratio: float` — 三氯氢硅与氢气进料摩尔比
- `rod_temp_c: float` — 硅芯表面温度（°C）
- `current_density: float` — 电流密度（A/cm²）
- `chamber_kpa: float` — 钟罩炉膛压力（kPa）
- `deposit_rate_um_hr: float` — 实测沉积速率（μm/h，回归目标）
- `sample_weight: float` — 样本权重（填充槽位为 `0.0`）
- `is_padding: bool` — 是否为定长微批补齐空槽位

### 1.2 时间窗门控 (`WindowSpec`)
- `window_start_ms: int` — 窗起始时间戳
- `window_end_ms: int` — 窗结束时间戳
- `late_grace_ms: int` — 迟到容忍宽限毫秒数
- 有效样本必须满足 `window_start_ms - late_grace_ms <= timestamp_ms <= window_end_ms`。

### 1.3 策略版本快照 (`PolicySnapshot`)
- `policy_version: str` — 策略逻辑版本号
- `revision: int` — 单调递增事务修订号
- `status: str` — `ACTIVE` / `FROZEN` / `ROLLED_BACK`
- `weights: tuple[float, ...]` — 当前 4 维生长曲线回归权重
- `bias: float` — 生长曲线截距偏置
- `step_count: int` — 已提交有效学习步数

## 2. 批不变性契约

对于同一组有效窗口内读数，在相同 `PolicySnapshot` 下，以下 5 种调度拓扑输出的归约统计量与更新后曲线参数在浮点容差 `1e-11` 内完全一致：
1. `single`：逐条样本步进累积（最后统一按累计有效权重归一化更新）
2. `micro_batch`：按定长微批（含末尾补齐填充槽位）分片累积
3. `full_batch`：整批单次累积更新
4. `shuffled`：对输入读数与分片顺序随机打乱后执行微批累积
5. `sharded`：按 `furnace_id` 拆分多钟罩分片独立聚合后合并更新

## 3. HTTP JSON API 契约

- `GET /healthz` -> `200 {"status": "ok", "service": "poly_cvd_deposit"}`
- `GET /routes` -> `200 {"routes": [...]}`
- `GET /api/v1/cvd/state` -> `200` 返回当前激活版本、修订号、权重、偏置、已提交步数及最近检查点摘要
- `POST /api/v1/cvd/batches` -> 请求体包含 `lot_id`, `idempotency_key`, `expected_revision`, `window`, `readings`；成功返回 `200`，版本或修订号冲突返回 `409`，参数校验失败返回 `400`
- `POST /api/v1/cvd/segments` -> 请求体包含 `lot_id`, `segment_id`, `segment_index`, `total_segments`, `idempotency_key`, `expected_revision`, `window`, `readings`；成功返回 `200`（含曲线状态与预警），幂等/状态/版本冲突返回 `409`，参数校验失败返回 `400`
- `GET /api/v1/cvd/segments/state?lot_id=<id>` -> `200` 返回该分段流曲线状态与预警台账；流不存在返回 `404`；缺省 `lot_id` 时返回全部流摘要
- `POST /api/v1/cvd/policies/rollback` -> 请求体包含 `target_revision`, `reason`；成功返回 `200` 并返回被冻结的批次列表与作废分段流列表，目标修订号不存在返回 `404`
- `GET /api/v1/cvd/audit` -> `200` 返回近期批次提交记录、隔离/降权计数及策略变更历史
- 未匹配路径 -> `404 {"error": "not_found", "path": "<path>"}`

## 4. 分段上报契约 (`rod_segment_relay`)

### 4.1 分段流与幂等
- 每炉批由 `total_segments` 个分段组成，分段按 `segment_index ∈ [0, total_segments)` 标识，可乱序到达。
- 同一 `(lot_id, idempotency_key)` 或同一 `(lot_id, segment_id)` 且内容摘要一致的重传只生效一次（返回 `DUPLICATE`，曲线不变）；键相同而内容不同、或段位被其他分段占用时拒绝（`SegmentConflictError`，HTTP 409）。
- 分段流在首个分段到达时绑定当前策略快照、时间窗与微批尺寸；后续分段必须一致，策略换版后旧修订分段被拒绝（HTTP 409）。

### 4.2 曲线一致性
- 每接受一个新分段即按到达次序无关的规范顺序重算临时生长曲线（与整炉 `POST /batches` 同一管线）；为约束千级棒位耗时，完整重算按检查点调度（每流至多约 `segment_max_curve_recomputes` 次），到齐必重算。
- 全部 `total_segments` 个分段到齐后，曲线与整炉报送结果逐位一致，并以整炉同一幂等键规则提交 WAL；之后流关闭，重传返回 `DUPLICATE`。

### 4.3 拐点预警签发
- 生长剖面为各分段加权平均沉积速率（按段位排序）；拐点为连续三段上的峰值曲率，显著性以稳健 MAD 离散度归一（`signal_z`）。
- 签发时机由系统按完整度与信号强度决定：完整度 `< segment_min_completeness_floor` 一律不发；`[floor, high_water)` 区间要求 `z ≥ segment_early_z`（EARLY）；`≥ high_water` 要求 `z ≥ segment_normal_z`（CONFIRMED）；到齐终审要求 `z ≥ segment_normal_z`（FINAL），否则撤销。
- 曲线每次更新都复评预警：拐点位移或级别变化生成新一代（`UPDATED`），信号跌破 `segment_retract_z` 或终审不通过则撤销（`RETRACTED`）。

### 4.4 回滚作废
- 策略回滚后，所有未关闭（OPEN）分段流作废（`VOIDED`），其活动预警同步撤销；已提交（CLOSED）炉批仍由 WAL 冻结机制处理。

