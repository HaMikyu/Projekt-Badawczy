from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files

APP = Path(SPECPATH)
ROOT = APP.parents[1]

hidden = ["server", "helpers", "webview.platforms.edgechromium", "webview.platforms.winforms"]

a = Analysis(
    [str(APP / "desktop.py")],
    pathex=[str(APP), str(ROOT)],
    datas=[(str(APP / "index.html"), "app")] + collect_data_files("webview"),
    hiddenimports=hidden,
    excludes=["lightning", "sklearn", "matplotlib", "IPython"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DetektorAI",
    console=False,
    icon=str(APP / "icon.ico") if (APP / "icon.ico").exists() else None,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="DetektorAI", upx=False)
