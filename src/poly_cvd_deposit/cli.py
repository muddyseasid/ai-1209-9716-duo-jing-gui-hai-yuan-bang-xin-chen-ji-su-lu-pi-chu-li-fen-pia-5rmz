from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from poly_cvd_deposit.coordinator import PolyCvdCoordinator
from poly_cvd_deposit.http_api import serve_forever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="poly-cvd-deposit",
        description="Polysilicon Siemens CVD rod growth batch aggregation & parity CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end CVD lot pipeline, gate, rollback, and parity demo")

    bench_p = sub.add_parser("bench", help="Run linear latency and tracemalloc memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Number of rod readings to process")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch slice size")

    fault_p = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Run 5-way batch parity and adversarial fault replay checks",
    )
    fault_p.add_argument("--seed", type=int, default=42, help="Deterministic seed for replay")

    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("CVD_DB_PATH", ":memory:"),
        help="SQLite WAL database path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        coord = PolyCvdCoordinator(db_path=":memory:")
        try:
            print(json.dumps(coord.run_demo(), ensure_ascii=False, indent=2))
        finally:
            coord.close()
        return 0

    if args.command == "bench":
        coord = PolyCvdCoordinator(db_path=":memory:")
        try:
            metrics = coord.bench_suite.run_bench(items=args.items, batch_size=args.batch_size)
            print(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2))
        finally:
            coord.close()
        return 0

    if args.command in {"fault-replay", "fuzz"}:
        coord = PolyCvdCoordinator(db_path=":memory:")
        try:
            summary = coord.bench_suite.run_fault_replay(seed=args.seed)
            print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
        finally:
            coord.close()
        return 0

    if args.command == "serve":
        coord = PolyCvdCoordinator(db_path=args.db_path)
        try:
            serve_forever(coord, host=args.host, port=args.port)
        finally:
            coord.close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
