"""Detektor AI jako okno WebView2."""
import os
import sys
import threading
import traceback
from pathlib import Path


def find_root():
    if os.environ.get("DETEKTOR_ROOT"):
        return Path(os.environ["DETEKTOR_ROOT"])
    start = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    for d in [start, *start.parents]:
        if (d / "detektor" / "app" / "index.html").is_file():
            return d
        if (d / "app" / "index.html").is_file() and (d / "models").is_dir():
            return d.parent if d.name == "detektor" else d
    return start.parents[1] if start.name == "app" else start


ROOT = find_root()
os.environ["DETEKTOR_ROOT"] = str(ROOT)

if getattr(sys, "frozen", False):
    APP_DIR = Path(sys._MEIPASS) / "app"
else:
    APP_DIR = Path(__file__).resolve().parent
    sys.path.insert(0, str(APP_DIR))
    sys.path.insert(0, str(APP_DIR.parent.parent))

import webview  # noqa: E402

TITLE = "Detektor AI"
LOADING_HTML = """<!doctype html><html lang="pl"><head><meta charset="utf-8"><style>
html,body{height:100%;margin:0}
body{display:flex;align-items:center;justify-content:center;font-family:'Segoe UI',sans-serif;background:#f3efe6;color:#1c1915}
.t{font-size:22px;font-weight:600}.s{margin-top:8px;color:#6a6358}
</style></head><body><div><div class="t">Detektor AI</div><div class="s">Start...</div></div></body></html>"""

LOG_PATH = Path(os.environ.get("LOCALAPPDATA", ROOT)) / "DetektorAI" / "server.log"


def start_server(window, server):
    try:
        from http.server import ThreadingHTTPServer
        server.log("Ladowanie...")
        from helpers import load_models
        server.MODELS = load_models(progress=server.set_load_stage)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        httpd.daemon_threads = True
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        server.log(f"Listening on http://127.0.0.1:{port}")
        window.load_url(f"http://127.0.0.1:{port}/")
    except Exception:
        server.log("BLAD: " + traceback.format_exc())
        window.load_html("<pre>" + traceback.format_exc() + "</pre>")


def main():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    import server
    server.INDEX_PATH = APP_DIR / "index.html"
    server.LOG_PATH = LOG_PATH
    server.log(f"START ROOT={ROOT}")
    window = webview.create_window(TITLE, html=LOADING_HTML, width=1100, height=820, min_size=(760, 560))
    webview.start(start_server, (window, server), gui="edgechromium", private_mode=True)
    os._exit(0)


if __name__ == "__main__":
    main()
