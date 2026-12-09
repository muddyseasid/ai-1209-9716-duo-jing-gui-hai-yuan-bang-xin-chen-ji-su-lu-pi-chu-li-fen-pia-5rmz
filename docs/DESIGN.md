# 系统设计说明 (`poly_cvd_deposit`)

## 1. 业务目标与核心挑战

在多晶硅改良西门子法氢还原沉积过程中，多台钟罩还原炉同时运行不同批次的硅芯棒生长周期。现场采集传感器上报每根硅芯棒的进料配比（TCS/H2 摩尔比）、硅芯表面温度、电流密度、炉膛压力以及实测沉积速率。工业生产场景要求无论采集流是逐条到达、按固定长度微批切片、整批合流、乱序重排还是跨钟罩分片上报，最终拟合出的生长曲线回归权重与偏差指标保持数值一致。

系统同时解决四类现场数值与一致性问题：
1. **高基线大偏移数值损失**：温度与累计进料流量往往叠加在数千乃至上亿量级的基线之上，直接计算平方和或浮点累加会产生显著有效位丢失；系统在均值方差统计时采用首样本锚点平移双趟归约，在分片累加时采用带残差补偿的逐项求和。
2. **传感异常与微批填充污染**：冷态停炉哨兵值（如 `-9999.0`）、非有限读数（`NaN`/`Inf`）、稳态零方差通道以及微批对齐产生的补齐填充槽位，必须在特征缩放、分片求和与梯度累加三处严格剔除零贡献。
3. **爆米花晶瘤与高生长长尾区分**：局部过热引起的“爆米花”树枝状晶瘤会导致个别分片速率剧烈跳变，需要硬隔离；而中心区域硅棒的高效稳定生长属于合法长尾样本，应通过有界平滑降权保留其信息量。
4. **策略换版、并发冲突与回滚冻结**：任何策略参数调整或历史修订回滚，必须在 SQLite WAL 事务内推进修订号，并将被取代版本区间内产生的批次与检查点状态标记为冻结，阻断陈旧累积梯度继续提交。

## 2. 模块边界与依赖方向

子包之间严格遵循无环依赖（DAG），跨模块仅通过 `__init__.py`、`contracts.py` 与 `service.py` 暴露的数据契约与服务入口通信：

```text
cvd_version_wal   belljar_lot_in
       \           /
        v         v
      trichloro_norm
            |
            v
     rod_canonical_agg
            |
            v
     deposition_accum
            |
            v
    popcorn_defect_gate
            |
            v
     rod_bench_replay
```

- `coordinator.py` 负责串联一次完整的批处理生命周期：从 `cvd_version_wal` 读取激活版本快照，依次驱动 `belljar_lot_in`、`trichloro_norm`、`rod_canonical_agg`、`deposition_accum` 与 `popcorn_defect_gate`，最终以幂等键与乐观锁修订号将结果提交回账本。
- `cli.py` 与 `http_api.py` 仅作为薄接入层调用 `coordinator.py` 与 `rod_bench_replay`。

## 3. 版本传播与持久化隔离机制

1. 批次启动时，协调器从 `cvd_version_wal` 获取包含 `policy_version`、`revision`、正则与裁剪参数以及当前曲线权重的不可变快照 `PolicySnapshot`。
2. `trichloro_norm`、`rod_canonical_agg` 与 `deposition_accum` 在各自的输入输出结构中携带并核对 `policy_version` 与 `revision`。
3. `popcorn_defect_gate` 在裁决前再次校验候选更新所绑定的版本是否与当前激活版本一致；一旦发生策略回滚或迟到批次撤回，所有依赖旧修订号的批次状态均置为 `FROZEN` 或 `RETRACTED`，后续提交将被门控拒绝。
