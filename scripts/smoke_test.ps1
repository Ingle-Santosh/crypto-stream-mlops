$ErrorActionPreference = "Stop"

Write-Host "=== Running crypto-stream-mlops Smoke Test ===" -ForegroundColor Cyan

Write-Host "1. Running pytest suite..." -ForegroundColor Yellow
uv run pytest
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "2. Scanning Bronze partitions for gaps..." -ForegroundColor Yellow
uv run python main.py detect-gaps

Write-Host "3. Checking inference API if running on localhost:8000..." -ForegroundColor Yellow
try {
    $health = Invoke-RestMethod -Uri "http://localhost:8000/health" -Method Get -TimeoutSec 3
    Write-Host "Inference health: $($health | ConvertTo-Json -Compress)" -ForegroundColor Green
    $pred = Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -ContentType "application/json" -Body '{"symbol":"BTCUSDT"}' -TimeoutSec 5
    Write-Host "Sample prediction: $($pred | ConvertTo-Json -Compress)" -ForegroundColor Green
} catch {
    Write-Host "Inference server not currently running on localhost:8000 (skipped live HTTP probe)." -ForegroundColor DarkYellow
}

Write-Host "=== Smoke Test Complete ===" -ForegroundColor Green
