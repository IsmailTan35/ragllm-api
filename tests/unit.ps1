# Ruff + birim testleri. Host'ta Python gerekmez; backend imajinin icinde calisir:
#     powershell -ExecutionPolicy Bypass -File tests\unit.ps1
# Veritabani, Ollama ve GPU gerekmez (--no-deps). Once imaj derlenmis olmali:
#     docker compose build backend
# Not: bu dosya PowerShell 5.1 uyumlulugu icin bilerek ASCII tutuldu.

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $root
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

docker compose run --rm --no-deps -T -v "${root}:/src" -w /src -e PYTHONDONTWRITEBYTECODE=1 backend sh -c "pip install -q --disable-pip-version-check --root-user-action=ignore -r requirements-dev.txt && ruff check --no-cache . && pytest -p no:cacheprovider tests/unit"
exit $LASTEXITCODE
