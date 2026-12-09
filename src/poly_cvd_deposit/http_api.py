from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from poly_cvd_deposit.belljar_lot_in import InvalidReadingError
from poly_cvd_deposit.coordinator import PolyCvdCoordinator
from poly_cvd_deposit.cvd_version_wal import (
    IdempotencyConflictError,
    OptimisticLockError,
    PolicyNotFoundError,
    PolicyVersionMismatchError,
)
from poly_cvd_deposit.rod_segment_relay import SegmentConflictError, SegmentStateError


REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness probe"},
    {"method": "GET", "path": "/routes", "description": "List registered HTTP routes"},
    {"method": "GET", "path": "/api/v1/cvd/state", "description": "Active policy snapshot and weights"},
    {"method": "POST", "path": "/api/v1/cvd/batches", "description": "Submit furnace rod deposition batch"},
    {"method": "POST", "path": "/api/v1/cvd/segments", "description": "Submit one segmented rod-position report"},
    {"method": "GET", "path": "/api/v1/cvd/segments/state", "description": "Segment stream curve state and warnings"},
    {"method": "POST", "path": "/api/v1/cvd/policies/rollback", "description": "Rollback to target policy revision"},
    {"method": "GET", "path": "/api/v1/cvd/audit", "description": "Recent commits and policy audit trail"},
)


def dispatch_request(
    coordinator: PolyCvdCoordinator,
    method: str,
    raw_path: str,
    body_bytes: bytes = b"",
) -> tuple[int, dict[str, object]]:
    parsed = urlparse(raw_path)
    path = parsed.path

    if method == "GET" and path == "/healthz":
        return 200, {"status": "ok", "service": "poly_cvd_deposit"}

    if method == "GET" and path == "/routes":
        return 200, {"routes": list(REGISTERED_ROUTES)}

    if method == "GET" and path == "/api/v1/cvd/state":
        return 200, coordinator.get_state()

    if method == "GET" and path == "/api/v1/cvd/audit":
        return 200, coordinator.get_audit(limit=50)

    if method == "GET" and path == "/api/v1/cvd/segments/state":
        lot_id = parse_qs(parsed.query).get("lot_id", [None])[0]
        if lot_id is None:
            return 200, {"streams": coordinator.list_segment_states()}
        state = coordinator.get_segment_state(lot_id)
        if state is None:
            return 404, {"error": "not_found", "detail": f"segment stream {lot_id} not found"}
        return 200, state

    if method == "POST" and path == "/api/v1/cvd/segments":
        try:
            payload = json.loads(body_bytes.decode("utf-8") or "{}")
            if not isinstance(payload, dict):
                return 400, {"error": "invalid_payload", "detail": "JSON body must be an object"}
            result = coordinator.process_segment(
                str(payload["lot_id"]),
                str(payload["segment_id"]),
                int(payload["segment_index"]),
                int(payload["total_segments"]),
                payload["readings"],
                payload["window"],
                idempotency_key=payload.get("idempotency_key"),
                expected_revision=payload.get("expected_revision"),
                batch_size=payload.get("batch_size"),
                lot_idempotency_key=payload.get("lot_idempotency_key"),
            )
            return 200, result
        except (
            SegmentConflictError,
            SegmentStateError,
            OptimisticLockError,
            IdempotencyConflictError,
            PolicyVersionMismatchError,
        ) as exc:
            return 409, {"error": "conflict", "detail": str(exc)}
        except (KeyError, TypeError, ValueError, json.JSONDecodeError, InvalidReadingError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}

    if method == "POST" and path == "/api/v1/cvd/batches":
        try:
            payload = json.loads(body_bytes.decode("utf-8") or "{}")
            if not isinstance(payload, dict):
                return 400, {"error": "invalid_payload", "detail": "JSON body must be an object"}
            lot_id = str(payload["lot_id"])
            window = payload["window"]
            readings = payload["readings"]
            result = coordinator.process_lot(
                lot_id,
                readings,
                window,
                idempotency_key=payload.get("idempotency_key"),
                expected_revision=payload.get("expected_revision"),
                batch_size=payload.get("batch_size"),
            )
            return 200, result
        except (KeyError, TypeError, ValueError, json.JSONDecodeError, InvalidReadingError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}
        except (OptimisticLockError, IdempotencyConflictError, PolicyVersionMismatchError) as exc:
            return 409, {"error": "conflict", "detail": str(exc)}

    if method == "POST" and path == "/api/v1/cvd/policies/rollback":
        try:
            payload = json.loads(body_bytes.decode("utf-8") or "{}")
            if not isinstance(payload, dict) or "target_revision" not in payload:
                return 400, {"error": "bad_request", "detail": "target_revision is required"}
            result = coordinator.rollback_policy(
                target_revision=int(payload["target_revision"]),
                reason=str(payload.get("reason", "api_rollback")),
            )
            receipt = result["receipt"]
            return 200, {
                "previous_revision": receipt.previous_revision,
                "new_revision": receipt.new_revision,
                "restored_from_revision": receipt.restored_from_revision,
                "frozen_lots": list(receipt.frozen_lots),
                "voided_segment_lots": list(result["voided_segment_lots"]),
                "snapshot": receipt.snapshot.to_dict(),
            }
        except PolicyNotFoundError as exc:
            return 404, {"error": "not_found", "detail": str(exc)}
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}

    return 404, {"error": "not_found", "path": path}


def make_handler(coordinator: PolyCvdCoordinator) -> type[BaseHTTPRequestHandler]:
    class CvdHttpHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, object]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            code, payload = dispatch_request(coordinator, method, self.path, body)
            self._send_json(code, payload)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def log_message(self, format: str, *args: object) -> None:
            return

    return CvdHttpHandler


def create_server(
    coordinator: PolyCvdCoordinator,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(coordinator))


def serve_forever(coordinator: PolyCvdCoordinator, host: str = "0.0.0.0", port: int = 8000) -> None:
    server = create_server(coordinator, host=host, port=port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
