# Buduje DetektorAI.exe w tym samym folderze co aplikacja (detektor/app).
#   powershell -ExecutionPolicy Bypass -File detektor\app\build_exe.ps1
$ErrorActionPreference = "Stop"
$appDir = $PSScriptRoot
$root = (Resolve-Path (Join-Path $appDir "..\..")).Path
Set-Location $root

$py = Join-Path $root ".venv-build\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

$work = Join-Path $appDir "_pyinstaller_work"
$spec = Join-Path $appDir "DetektorAI.spec"

& $py -m PyInstaller --noconfirm --clean --distpath $appDir --workpath $work $spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller nie powiodl sie" }

$kevSrc = Join-Path $root "detektor\models\kev-0.8b"
$kevDst = Join-Path $appDir "DetektorAI\detektor\models\kev-0.8b"
if ((Test-Path $kevSrc) -and (Test-Path (Join-Path $appDir "DetektorAI"))) {
    New-Item -ItemType Directory -Force $kevDst | Out-Null
    Copy-Item -Recurse -Force (Join-Path $kevSrc "*") $kevDst
}

Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
Write-Host "Gotowe: $appDir\DetektorAI\DetektorAI.exe"
