"""MCP 服务器骨架 —— Day1 占位实现。

Day9 起会被实际 src.train.pretrain_loop 接入；Day11 起会被远程 Claude
通过 ngrok / cloudflared 调用。

工具清单（MCP tool schema）：
  - dispatch_train(config_path, resume_from?) -> job_id
  - dispatch_eval(ckpt_path, eval_set)       -> job_id
  - fetch_logs(job_id, last_n_lines?)        -> str
  - gpu_status()                             -> dict

运行：
  python -m src.mcp.colab_server --port 8765
  # 然后用 ngrok http 8765 把端口暴露给远程 Claude
"""

import argparse
import json

import torch
from http.server import BaseHTTPRequestHandler, HTTPServer

# ---------- Tool schemas (MCP-compatible JSON Schema) ----------

TOOLS = [
    {
        "name": "dispatch_train",
        "description": "在 Colab 上启动一次预训练任务，返回 job_id 用于查日志。",
        "input_schema": {
            "type": "object",
            "properties": {
                "config_path": {"type": "string"},
                "resume_from": {"type": "string", "nullable": True},
            },
            "required": ["config_path"],
        },
    },
    {
        "name": "dispatch_eval",
        "description": "在 Colab 上启动一次评估任务，返回 job_id。",
        "input_schema": {
            "type": "object",
            "properties": {
                "ckpt_path": {"type": "string"},
                "eval_set": {"type": "string"},
            },
            "required": ["ckpt_path", "eval_set"],
        },
    },
    {
        "name": "fetch_logs",
        "description": "拉取指定 job 的最近 N 行日志。",
        "input_schema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "last_n_lines": {"type": "integer", "default": 100},
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "gpu_status",
        "description": "当前 GPU 显存快照（已分配 / 已预留 / 峰值）。",
        "input_schema": {"type": "object", "properties": {}},
    },
]


# ---------- Stub handlers (Day1 占位) ----------

def _stub(message: str, **fields) -> dict:
    return {"status": "stub", "message": message, **fields}


def dispatch_train(config_path: str, resume_from: str | None = None) -> dict:
    return _stub(
        "Day1 占位 —— 实际接入 src.train.pretrain_loop（Day9 起）",
        config_path=config_path,
        resume_from=resume_from,
    )


def dispatch_eval(ckpt_path: str, eval_set: str) -> dict:
    return _stub(
        "Day1 占位 —— 实际接入 src.eval.perplexity（Day15 起）",
        ckpt_path=ckpt_path,
        eval_set=eval_set,
    )


def fetch_logs(job_id: str, last_n_lines: int = 100) -> dict:
    return _stub("Day1 占位 —— JobRegistry 在 Day9 接入", job_id=job_id, logs="")


def gpu_status() -> dict:
    """真接入 —— 直接读 torch.cuda。"""
    if not torch.cuda.is_available():
        return {"available": False}
    return {
        "available": True,
        "device": torch.cuda.get_device_name(0),
        "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
    }


HANDLERS = {
    "dispatch_train": dispatch_train,
    "dispatch_eval": dispatch_eval,
    "fetch_logs": fetch_logs,
    "gpu_status": gpu_status,
}


# ---------- HTTP server (minimal, for Colab + ngrok) ----------

class MCPRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # 静默默认 HTTP 日志
        pass

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/tools":
            self._send_json({"tools": TOOLS})
        elif self.path == "/health":
            self._send_json({"status": "ok"})
        else:
            self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        if self.path != "/call":
            self._send_json({"error": "not found"}, status=404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            req = json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, ValueError):
            self._send_json({"error": "invalid json"}, status=400)
            return
        tool = req.get("tool")
        args = req.get("args", {})
        if tool not in HANDLERS:
            self._send_json({"error": f"unknown tool: {tool}"}, status=400)
            return
        try:
            result = HANDLERS[tool](**args)
            self._send_json({"result": result})
        except TypeError as e:
            self._send_json({"error": f"bad args: {e}"}, status=400)


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP server skeleton for Colab")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()
    server = HTTPServer((args.host, args.port), MCPRequestHandler)
    print(f"[mcp] listening on {args.host}:{args.port}")
    print(f"[mcp] tools: {', '.join(t['name'] for t in TOOLS)}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[mcp] shutting down")
        server.server_close()


if __name__ == "__main__":
    main()
