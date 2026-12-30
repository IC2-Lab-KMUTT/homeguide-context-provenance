"""Stage 5: a small local web app (Python standard library only).

    python -m homeguide.server            # then open http://localhost:8000
    python -m homeguide.server --port 8080 --backend extractive
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import config
from .bot import HomeGuideBot

BOT = None


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (config.WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/info":
            self._send(200, {"backend": BOT.gen.name, "modes": list(config.MODES), "default_mode": config.DEFAULT_MODE,
                             "documents": [{"label": s["short_cite"], "title": s["title"], "url": s["url"],
                                            "license": s["license"]} for s in BOT.sources.values()],
                             "chunks": len(BOT.index.chunks)})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/chat":
            return self._send(404, {"error": "not found"})
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 20000)
            req = json.loads(self.rfile.read(length) or b"{}")
            message = str(req.get("message", ""))[:1000]
            if not message.strip():
                return self._send(400, {"error": "empty message"})
            history = req.get("history") if isinstance(req.get("history"), list) else []
            self._send(200, BOT.answer(message, mode=req.get("mode", config.DEFAULT_MODE), history=history))
        except (ValueError, TypeError) as e:
            self._send(400, {"error": f"bad request: {e}"})

    def log_message(self, fmt, *args):   # keep the console quiet; conversations are logged (redacted) in logs/
        pass


def main():
    global BOT
    ap = argparse.ArgumentParser(description="HomeGuide web server")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backend", default=config.BACKEND, choices=["auto", "extractive", "claude"])
    args = ap.parse_args()
    BOT = HomeGuideBot(backend=args.backend)
    print(f"HomeGuide: backend={BOT.gen.name}, {len(BOT.index.chunks)} chunks from "
          f"{len(BOT.sources)} documents. Open http://localhost:{args.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
