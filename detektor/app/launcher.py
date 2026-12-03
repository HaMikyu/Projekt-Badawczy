"""Uruchamia serwer aplikacji z katalogu projektu."""
import os
import shutil
import subprocess
import sys
from pathlib import Path


def project_root():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def find_python(root):
    override = os.environ.get("DETEKTOR_PYTHON")
    candidates = [
        override,
        root / ".venv" / "Scripts" / "pythonw.exe",
        shutil.which("pythonw"),
        shutil.which("python"),
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return str(path)
    return None


def main():
    root = project_root()
    server = root / "detektor" / "app" / "server.py"
    py = find_python(root)
    if not py or not server.is_file():
        print("Brak python albo detektor/app/server.py")
        return
    subprocess.Popen([py, str(server)], cwd=str(root))


if __name__ == "__main__":
    main()
