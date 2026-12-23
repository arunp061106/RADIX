# Launch unified RADIX server (FastAPI API + merged React SPA) on http://127.0.0.1:8000
param(
    [switch]$RebuildFrontend,
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if ($RebuildFrontend -or -not (Test-Path "$Root\frontend\dist\index.html")) {
    Write-Host "Building RADIX React frontend..." -ForegroundColor Green
    Push-Location "$Root\frontend"
    npm run build
    Pop-Location
}

Write-Host "Starting unified RADIX platform at http://127.0.0.1:$Port ..." -ForegroundColor Green
Write-Host "API Docs: http://127.0.0.1:$Port/docs" -ForegroundColor Cyan
& "$Root\.venv\Scripts\python.exe" -m uvicorn backend.app.api.main:app --host 127.0.0.1 --port $Port
