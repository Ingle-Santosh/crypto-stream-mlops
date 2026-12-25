$ErrorActionPreference = "Stop"

Write-Host "=== Resetting local crypto-stream-mlops containers and transient artifacts ===" -ForegroundColor Yellow

docker compose --profile apps down -v

foreach ($dir in @("data_lake/silver", "data_lake/gold", "models", "reports", "mlruns", "mlartifacts")) {
    if (Test-Path $dir) {
        Remove-Item -Recurse -Force $dir
        Write-Host "Removed $dir"
    }
}

Write-Host "Reset complete (Bronze historical parquet files preserved)." -ForegroundColor Green
