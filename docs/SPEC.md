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
- `POST /api/v1/cvd/policies/rollback` -> 请求体包含 `target_revision`, `reason`；成功返回 `200` 并返回被冻结的批次列表，目标修订号不存在返回 `404`
- `GET /api/v1/cvd/audit` -> `200` 返回近期批次提交记录、隔离/降权计数及策略变更历史
- 未匹配路径 -> `404 {"error": "not_found", "path": "<path>"}`
