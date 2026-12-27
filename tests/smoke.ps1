# Backend smoke test (end to end). Can be run from the project root or from anywhere:
#     powershell -ExecutionPolicy Bypass -File tests\smoke.ps1
# Requirements: the postgres, ollama and backend services must be running
#     docker compose up -d --build postgres ollama ollama-pull backend
# No Python needed on the host; the tests run inside the backend image, on the compose network.
# Note: this file is intentionally kept ASCII for PowerShell 5.1 compatibility.

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $root
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$failed = 0

function Invoke-InBackendImage([string[]]$PyArgs) {
    # A new temporary container: does not touch the running backend, mounts the tests folder.
    docker compose run --rm --no-deps -T -e PYTHONWARNINGS=ignore -v "${root}\tests:/tests" -v "ragllm_uploads:/data/uploads:ro" backend python @PyArgs | Out-Host
    return $LASTEXITCODE
}

function Wait-Health {
    for ($i = 0; $i -lt 60; $i++) {
        $json = curl.exe -s --max-time 5 http://localhost:8000/api/health
        if ($LASTEXITCODE -eq 0 -and $json -match '"embed_ready":true' -and $json -match '"llm_ready":true') { return $json }
        Start-Sleep -Seconds 2
    }
    throw "Backend did not become healthy within 120 seconds: $json"
}

Write-Host "== 1) Services"
docker compose ps -a --format "table {{.Service}}\t{{.State}}\t{{.Status}}"
$pull = docker compose ps -a --format "{{.Service}} {{.State}} {{.ExitCode}}" | Select-String "^ollama-pull "
Write-Host "ollama-pull: $pull"
if ("$pull" -notmatch "exited 0") { Write-Host "  [FAIL] ollama-pull did not exit with code 0"; $failed++ } else { Write-Host "  [PASS] ollama-pull exited with code 0" }
docker compose exec -T ollama ollama list
Write-Host (Wait-Health)

if (-not (Test-Path "$root\tests\fixtures\kargo-taranmis.pdf")) {
    Write-Host "== Generating test files"
    if ((Invoke-InBackendImage @("/tests/make_fixtures.py")) -ne 0) { throw "Fixture generation failed" }
}

Write-Host "`n== 3-6) API tests"
if ((Invoke-InBackendImage @("/tests/smoke.py", "main")) -ne 0) { $failed++ }

Write-Host "`n== 2) GPU / VRAM (with the models loaded)"
docker compose exec -T ollama ollama ps
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
$ps = docker compose exec -T ollama ollama ps | Out-String
if ($ps -match "100% GPU") { Write-Host "  [PASS] models are fully on the GPU" } else { Write-Host "  [FAIL] models are not fully on the GPU"; $failed++ }

Write-Host "`n== 7) Restarting the backend"
docker compose restart backend | Out-Null
Write-Host (Wait-Health)
if (Test-Path "$root\tests\.smoke-state.json") {
    if ((Invoke-InBackendImage @("/tests/smoke.py", "persist")) -ne 0) { $failed++ }
} else {
    Write-Host "  [FAIL] the previous phase left no state file"; $failed++
}

Write-Host ""
if ($failed) { Write-Host "SMOKE: FAILED ($failed phases)"; exit 1 }
Write-Host "SMOKE: PASSED"
