"""Detektor AI jako aplikacja okienkowa (DetektorAI.exe)."""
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
        if (d / "app" / "index.html").is_file() or (d / "data" / "essays").is_dir():
            return d
    return start


ROOT = find_root()
os.environ["DETEKTOR_ROOT"] = str(ROOT)
if getattr(sys, "frozen", False):
    APP_DIR = Path(sys._MEIPASS) / "app"
else:
    APP_DIR = Path(__file__).resolve().parent
    sys.path.insert(0, str(APP_DIR))
    sys.path.insert(0, str(APP_DIR.parent))

import webview  # noqa: E402

TITLE = "Detektor AI — eseje"

LOADING_HTML = """<!doctype html><html lang="pl"><head><meta charset="utf-8"><style>
html,body{height:100%;margin:0}
body{display:flex;align-items:center;justify-content:center;font-family:'Segoe UI',system-ui,sans-serif;
background:#f6f4ef;color:#1f2328}
.box{text-align:center}.t{font-size:22px;font-weight:600;margin-bottom:6px}.s{font-size:14px;color:#6b6f76}
.bar{width:220px;height:4px;border-radius:2px;background:#e3e0d8;margin:22px auto 0;overflow:hidden}
.bar i{display:block;width:40%;height:100%;background:#3b5bdb;animation:m 1.2s ease-in-out infinite}
@keyframes m{0%{transform:translateX(-100%)}100%{transform:translateX(250%)}}
@media (prefers-color-scheme:dark){body{background:#1b1c1e;color:#e8e6e1}.s{color:#9a9ca1}.bar{background:#333}}
</style></head><body><div class="box"><div class="t">Detektor AI</div>
<div class="s" id="s">Start aplikacji…</div>
<div class="bar"><i></i></div></div></body></html>"""


def error_html(msg):
    import html
    return ("<!doctype html><html lang='pl'><head><meta charset='utf-8'></head>"
            "<body style=\"font-family:'Segoe UI',sans-serif;padding:32px;background:#f6f4ef;color:#1f2328\">"
            "<h2>Nie udało się uruchomić Detektora</h2><pre style='white-space:pre-wrap;font-size:12px'>"
            + html.escape(msg) + "</pre></body></html>")


LOG_PATH = Path(os.environ.get("LOCALAPPDATA", ROOT)) / "DetektorAI" / "server.log"


def start_server(window, server):
    try:
        from http.server import ThreadingHTTPServer
        server.log("Ladowanie...")
        server.MODELS = server.load_models()
        server.log("Gotowe")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.DetectorHandler)
        httpd.daemon_threads = True
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        server.log(f"Listening on http://127.0.0.1:{port}")
        window.load_url(f"http://127.0.0.1:{port}/")
    except Exception:
        server.log("BLAD STARTU: " + traceback.format_exc())
        window.load_html(error_html(traceback.format_exc()))


def main():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    import server
    server.INDEX_PATH = APP_DIR / "index.html"
    server.LOG_PATH = LOG_PATH
    server.log(f"START (okno), ROOT={ROOT}")
    window = webview.create_window(TITLE, html=LOADING_HTML, width=1180, height=860, min_size=(820, 600),
                                   background_color="#f6f4ef")
    webview.start(start_server, (window, server), gui="edgechromium", private_mode=True)
    os._exit(0)


if __name__ == "__main__":
    main()
