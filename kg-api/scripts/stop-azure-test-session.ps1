# Stop the on-demand Azure test session. Does not delete Courtland's tunnel or Access app.

$ErrorActionPreference = "Stop"
$stateDir = Join-Path $env:LOCALAPPDATA "myorglab\kg-api-azure-test"

function Stop-PidFile([string]$name) {
  $path = Join-Path $stateDir $name
  if (-not (Test-Path $path)) { return }
  $pidValue = (Get-Content $path | Select-Object -First 1).Trim()
  if ($pidValue) {
    Get-Process -Id $pidValue -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
  }
  Remove-Item $path -Force -ErrorAction SilentlyContinue
}

Stop-PidFile "cloudflared.pid"
Stop-PidFile "kg-api.pid"
Write-Output "Stopped Azure test session processes started by start-azure-test-session.ps1"
