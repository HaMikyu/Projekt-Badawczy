import json
import os
import select
import socket
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

APP_DIR = Path(__file__).resolve().parent
INDEX_PATH = APP_DIR / "index.html"
LOG_PATH = APP_DIR / "server.log"
HOST = "127.0.0.1"
PORT = 8000
URL = f"http://{HOST}:{PORT}"

MODELS = None
LOAD_ERROR = None
LOAD_STAGES = [
    ("libs", "Start serwera", 1.0),
    ("kev", "Kev-0.8B (GPU)", 40.0),
]
LOAD_STAGE = 0
LOAD_STARTED = time.monotonic()
STAGE_STARTED = LOAD_STARTED

CLOSE_GRACE_S = 5
NO_WINDOW_LIMIT_S = 180
STATE_LOCK = threading.Lock()
OPEN_CLIENTS = 0
EVER_CONNECTED = False
LAST_DISCONNECT = time.monotonic()
STARTED_AT = time.monotonic()
SHUTDOWN = threading.Event()


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    try:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def port_free(host, port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) != 0
    finally:
        sock.close()


def set_load_stage(key):
    global LOAD_STAGE, STAGE_STARTED
    keys = [k for k, _, _ in LOAD_STAGES]
    if key in keys:
        LOAD_STAGE = keys.index(key)
        STAGE_STARTED = time.monotonic()
        log(f"Etap: {key}")


def loading_info():
    now = time.monotonic()
    return {
        "stage": LOAD_STAGE,
        "stages": [{"label": label, "expected_s": exp} for _, label, exp in LOAD_STAGES],
        "stage_elapsed_s": round(now - STAGE_STARTED, 2),
        "elapsed_s": round(now - LOAD_STARTED, 2),
    }


def request_shutdown(reason):
    if not SHUTDOWN.is_set():
        SHUTDOWN.set()
        log(f"STOP ({reason})")


def watchdog():
    while not SHUTDOWN.wait(1):
        with STATE_LOCK:
            clients, ever, last = OPEN_CLIENTS, EVER_CONNECTED, LAST_DISCONNECT
        now = time.monotonic()
        if ever and clients == 0 and now - last > CLOSE_GRACE_S:
            request_shutdown("okno zamkniete")
        elif not ever and now - STARTED_AT > NO_WINDOW_LIMIT_S:
            request_shutdown("brak okna")


def load_models_background():
    global MODELS, LOAD_ERROR
    try:
        set_load_stage("libs")
        from helpers import load_models
        MODELS = load_models(progress=set_load_stage)
        log("Gotowe")
    except Exception:
        LOAD_ERROR = traceback.format_exc()
        log("LOAD ERROR: " + LOAD_ERROR)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        log("%s - %s" % (self.address_string(), fmt % args))

    def send_bytes(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_bytes(code, body, "application/json; charset=utf-8")

    def do_OPTIONS(self):
        self.send_bytes(204, b"", "text/plain; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self.send_bytes(200, INDEX_PATH.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/health":
            self.send_json(200, {
                "ok": True,
                "ready": MODELS is not None,
                "kev_loaded": bool(MODELS and MODELS.get("ready")),
                "model": MODELS.get("name") if MODELS else None,
                "error": LOAD_ERROR.strip().splitlines()[-1] if LOAD_ERROR else None,
                "loading": None if (MODELS is not None or LOAD_ERROR) else loading_info(),
            })
        elif path == "/api/events":
            self.hold_window()
        else:
            self.send_bytes(404, b"Not found", "text/plain; charset=utf-8")

    def hold_window(self):
        global OPEN_CLIENTS, EVER_CONNECTED, LAST_DISCONNECT
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with STATE_LOCK:
            OPEN_CLIENTS += 1
            EVER_CONNECTED = True
        try:
            self.wfile.write(b"retry: 1000\n\n")
            self.wfile.flush()
            sock = self.connection
            while not SHUTDOWN.is_set():
                readable, _, _ = select.select([sock], [], [], 2)
                if readable and not sock.recv(1024):
                    break
                self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except OSError:
            pass
        finally:
            with STATE_LOCK:
                OPEN_CLIENTS -= 1
                LAST_DISCONNECT = time.monotonic()
            self.close_connection = True

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/shutdown":
            if self.client_address[0] not in ("127.0.0.1", "::1"):
                self.send_json(403, {"error": "Serwer mozna zamknac tylko z tego komputera."})
                return
            self.send_json(200, {"ok": True})
            request_shutdown("przycisk Zamknij")
            return
        if path != "/api/analyze":
            self.send_bytes(404, b"Not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            text = str(body.get("text", "")).strip()
            if not text:
                self.send_json(400, {"error": "Wklej tekst do analizy."})
                return
            if LOAD_ERROR:
                self.send_json(500, {"error": "Model nie wczytal sie. Zobacz detektor/app/server.log."})
                return
            if MODELS is None:
                self.send_json(503, {"error": "Serwer jeszcze startuje."})
                return
            from helpers import analyze_text
            self.send_json(200, analyze_text(text, MODELS))
        except Exception as exc:
            log("ANALYZE ERROR: " + traceback.format_exc())
            self.send_json(500, {"error": f"Blad analizy: {exc}"})


def lan_ips():
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:                                    # adres trasy domyslnej (nic nie jest wysylane)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def main():
    """python server.py         - okno na tym komputerze (zamyka sie razem z oknem)
    python server.py --lan   - serwer dla telefonu w tej samej sieci Wi-Fi (0.0.0.0:8000, dziala do Ctrl+C)"""
    import sys
    lan = "--lan" in sys.argv
    log("START" + (" (LAN)" if lan else ""))
    if not port_free(HOST, PORT):
        log(f"Port {PORT} zajety")
        print(f"Port {PORT} zajety - serwer juz dziala?")
        return
    server = ThreadingHTTPServer(("0.0.0.0" if lan else HOST, PORT), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"Listening on {URL}")
    threading.Thread(target=load_models_background, daemon=True).start()
    if lan:
        print("Detektor AI - serwer dla telefonu. W aplikacji na Androidzie wpisz jeden z adresow:", flush=True)
        for ip in lan_ips():
            print(f"   http://{ip}:{PORT}", flush=True)
        print("Telefon musi byc w tej samej sieci Wi-Fi. Zatrzymanie: Ctrl+C.", flush=True)
    else:
        threading.Thread(target=watchdog, daemon=True).start()
        try:
            import webbrowser
            webbrowser.open(URL)
        except Exception:
            pass
    try:
        while not SHUTDOWN.wait(1):
            pass
    except KeyboardInterrupt:
        request_shutdown("Ctrl+C")
    time.sleep(0.2)
    server.shutdown()
    server.server_close()
    log("Serwer zatrzymany")
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        os._exit(1)
