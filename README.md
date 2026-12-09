> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# poly_cvd_deposit

多晶硅改良西门子还原炉硅芯棒生长沉积速率批处理分片聚合与跨炉批不变生长曲线参数系统（纯 Python 3.11 标准库实现）。

## 架构概览

项目采用分层有向无环子包结构，位于 `src/poly_cvd_deposit/`：

- `belljar_lot_in`：还原炉批次读数接入、时间窗门禁过滤与定长微批切片。
- `trichloro_norm`：TCS/H2 进料配比与炉温特征缩放、哨兵与非有限值隔离、零方差下界保护与填充槽位零贡献屏蔽。
- `rod_canonical_agg`：按规范主键确定性排序的残差补偿聚合与多钟罩分片权重归一。
- `deposition_accum`：硅棒沉积生长曲线岭回归未归一化梯度累积、L2 范数裁剪与步进学习率衰减调度。
- `popcorn_defect_gate`：爆米花晶瘤异常分片隔离、合法高生长长尾保真降权与跨版本提交门控。
- `cvd_version_wal`：基于 SQLite WAL 的策略版本台账、检查点快照、幂等提交、乐观锁校验与回滚冻结。
- `rod_segment_relay`：钟罩炉分段上报装配、重传幂等去重、断线续传曲线对齐、拐点预警分级签发与回滚作废。
- `rod_bench_replay`：单条 / 微批 / 整批 / 乱序 / 多钟罩分片五态等价验证器与线性 `tracemalloc` 性能基准。

## 快速开始

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路演示与诊断摘要
PYTHONPATH=src python3 -m poly_cvd_deposit.cli demo

# 运行线性时延与内存基准
PYTHONPATH=src python3 -m poly_cvd_deposit.cli bench --items 1500 --batch-size 50

# 运行五态数值等价与异常回放对拍
PYTHONPATH=src python3 -m poly_cvd_deposit.cli fault-replay

# 运行分段上报回放（乱序 + 重传幂等 + 拐点预警 + 回滚作废）
PYTHONPATH=src python3 -m poly_cvd_deposit.cli segment-replay

# 运行分段装配耗时与峰值内存基准（千级棒位）
PYTHONPATH=src python3 -m poly_cvd_deposit.cli segment-bench --items 2000 --segments 40

# 启动 HTTP 服务（默认 0.0.0.0:8000，Compose 映射 18405:8000）
PYTHONPATH=src python3 -m poly_cvd_deposit.cli serve --host 0.0.0.0 --port 8000
```

## HTTP 接口

- `GET /healthz`：服务健康检查
- `GET /routes`：列出全部可用路由
- `GET /api/v1/cvd/state`：查询当前激活策略版本、修订号、生长曲线参数与检查点水位
- `POST /api/v1/cvd/batches`：提交还原炉硅芯棒生长批读数并触发聚合、门控与持久化
- `POST /api/v1/cvd/segments`：分段上报各棒位进料比与沉积速率；重传幂等，到齐后按整炉一致曲线提交
- `GET /api/v1/cvd/segments/state?lot_id=`：查询分段流曲线状态与拐点预警台账（缺省 `lot_id` 时列出全部流）
- `POST /api/v1/cvd/policies/rollback`：回滚至历史修订号并冻结被取代批次、作废未结分段流
- `GET /api/v1/cvd/audit`：获取提交审计记录、隔离计数与批次状态

## 容器部署

```bash
docker compose up -d --build
```
