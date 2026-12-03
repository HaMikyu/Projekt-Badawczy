# Buduje dist\DetektorAI\DetektorAI.exe
#   powershell -ExecutionPolicy Bypass -File app\build_exe.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv-build\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Brak .venv-build" }

& $py -m PyInstaller --noconfirm --clean --distpath dist --workpath build app\DetektorAI.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller nie powiodl sie" }

$out = Join-Path $root "dist\DetektorAI"
$kev = Join-Path $root "models\kev-0.8b"
if (Test-Path $kev) {
    New-Item -ItemType Directory -Force (Join-Path $out "models\kev-0.8b") | Out-Null
    Copy-Item -Recurse -Force (Join-Path $kev "*") (Join-Path $out "models\kev-0.8b")
}

$size = (Get-ChildItem -Recurse $out | Measure-Object -Property Length -Sum).Sum / 1GB
Write-Host ("Gotowe: {0}\DetektorAI.exe  (folder {1:N2} GB)" -f $out, $size)
