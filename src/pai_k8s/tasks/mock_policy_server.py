"""CPU stand-in for the GR00T policy inference server: a long-running service.

Same HTTP contract as the upstream server (containers/gr00t-inference/serve.py, the
SageMaker BYOC contract) so evaluators and the service executor treat both alike:
  GET  /ping          200 once the checkpoint is loaded
  POST /invocations   {"observation": {...}} -> {"action": [...], "confidence": float}
plus, for evidence:
  GET  /info          {"checkpoint_digest": ..., "policy_quality": ...}
Input channel "model": a fine-tune output (checkpoint/weights.json). Port: PAI_SERVICE_PORT.
"""
from __future__ import annotations

import json
import os
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pai_k8s.digest import tree_digest
from pai_k8s.tasks import env_dir, fail


def main() -> None:
    model = env_dir("SM_CHANNEL_MODEL", "/opt/ml/input/data/model")
    weights_path = model / "checkpoint" / "weights.json"
    if not weights_path.exists():
        fail(f"no checkpoint at {weights_path}")
    weights = json.loads(weights_path.read_text())
    quality = float(weights["policy_quality"])
    info = {"checkpoint_digest": tree_digest(model), "policy_quality": quality,
            "model": "mock-gr00t", "action_dim": 7}
    port = int(os.environ.get("PAI_SERVICE_PORT", "8080"))

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path == "/ping":
                self._send(200, {"status": "ok"})
            elif self.path == "/info":
                self._send(200, info)
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/invocations":
                return self._send(404, {"error": "not found"})
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            seed = int(body.get("observation", {}).get("episode_seed", 0))
            rng = random.Random(seed)
            self._send(200, {"action": [round(rng.uniform(-1, 1) * quality, 5) for _ in range(7)],
                             "confidence": quality})

        def log_message(self, fmt, *args):  # quiet access log
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"mock policy server on :{port}, checkpoint {info['checkpoint_digest'][:12]}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
