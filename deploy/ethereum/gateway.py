"""Small authenticated JSON-RPC gateway for a private Geth node.

Only eth_sendRawTransaction is allowed to submit a transaction. It accepts
already-signed bytes; this service never stores keys or signs transactions.
Bind the published port to loopback and reach it remotely through SSH/VPN.
"""
import json
import os
import secrets
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("UPSTREAM_RPC", "http://127.0.0.1:8545")
API_KEY = os.environ.get("RPC_API_KEY", "")
PORT = int(os.environ.get("PORT", "8765"))

READ_METHODS = {
    "web3_clientVersion", "web3_sha3", "net_version", "net_peerCount",
    "eth_chainId", "eth_blockNumber", "eth_syncing", "eth_getBlockByNumber",
    "eth_getBlockByHash", "eth_getTransactionByHash", "eth_getTransactionReceipt",
    "eth_getBalance", "eth_getCode", "eth_getStorageAt", "eth_call",
    "eth_estimateGas", "eth_gasPrice", "eth_maxPriorityFeePerGas",
    "eth_feeHistory", "eth_getLogs", "eth_getTransactionCount",
    "txpool_status", "txpool_content"
}
WRITE_METHODS = {"eth_sendRawTransaction"}
ALLOWED_METHODS = READ_METHODS | WRITE_METHODS


class Handler(BaseHTTPRequestHandler):
    server_version = "OmegaRPCGateway/1.0"

    def _reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not API_KEY:
            return self._reply(503, {"error": "RPC_API_KEY is not configured"})
        supplied = self.headers.get("Authorization", "")
        if not secrets.compare_digest(supplied, "Bearer " + API_KEY):
            return self._reply(401, {"error": "unauthorized"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size < 2 or size > 1_000_000:
                return self._reply(413, {"error": "invalid request size"})
            request = json.loads(self.rfile.read(size))
        except (ValueError, json.JSONDecodeError):
            return self._reply(400, {"error": "invalid JSON"})
        is_batch = isinstance(request, list)
        items = request if is_batch else [request]
        if not items or len(items) > 50:
            return self._reply(400, {"error": "batch must contain 1-50 requests"})
        for item in items:
            if not isinstance(item, dict) or item.get("jsonrpc") != "2.0":
                return self._reply(400, {"error": "invalid JSON-RPC envelope"})
            method = item.get("method")
            if method not in ALLOWED_METHODS:
                return self._reply(403, {"jsonrpc": "2.0", "id": item.get("id"),
                                         "error": {"code": -32601, "message": "method not allowed"}})
            if method in WRITE_METHODS:
                params = item.get("params", [])
                if not isinstance(params, list) or len(params) != 1 or not isinstance(params[0], str):
                    return self._reply(400, {"jsonrpc": "2.0", "id": item.get("id"),
                                             "error": {"code": -32602, "message": "expected one signed raw transaction"}})
        try:
            data = json.dumps(request).encode()
            req = urllib.request.Request(UPSTREAM, data=data,
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=30) as response:
                self._reply(response.status, json.loads(response.read()))
        except Exception as exc:
            self._reply(502, {"error": "upstream RPC unavailable", "detail": str(exc)[:200]})

    def do_GET(self):
        self._reply(405, {"error": "POST JSON-RPC requests only"})

    def log_message(self, fmt, *args):
        # Avoid logging authorization headers or request payloads.
        print("rpc-gateway:", fmt % args, flush=True)


if __name__ == "__main__":
    if len(API_KEY) < 32 or API_KEY.startswith("replace-"):
        raise SystemExit("Set RPC_API_KEY to a random secret of at least 32 characters.")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
