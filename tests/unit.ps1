# Ruff + unit tests. No Python needed on the host; runs inside the backend image:
#     powershell -ExecutionPolicy Bypass -File tests\unit.ps1
# No database, Ollama or GPU needed (--no-deps). The image must be built first:
#     docker compose build backend
# Note: this file is intentionally kept ASCII for PowerShell 5.1 compatibility.

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $root
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

docker compose run --rm --no-deps -T -v "${root}:/src" -w /src -e PYTHONDONTWRITEBYTECODE=1 backend sh -c "pip install -q --disable-pip-version-check --root-user-action=ignore -r requirements-dev.txt && ruff check --no-cache . && pytest -p no:cacheprovider tests/unit"
exit $LASTEXITCODE
