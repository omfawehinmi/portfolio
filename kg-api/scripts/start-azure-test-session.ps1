# Start an on-demand Azure test session for the PC kg-api.
# Does not create a Cloudflare tunnel or Access app. Courtland owns those.
# kg-api stays bound to 127.0.0.1.

param(
  [string]$TunnelName = $env:KG_AZURE_TUNNEL_NAME,
  [string]$KgApiUrl = "http://127.0.0.1:8787"
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$apiRoot = Split-Path -Parent $here
$stateDir = Join-Path $env:LOCALAPPDATA "myorglab\kg-api-azure-test"
New-Item -ItemType Directory -Force -Path $stateDir | Out-Null

function Test-KgApi {
  try {
    $health = Invoke-RestMethod -Uri "$KgApiUrl/health" -TimeoutSec 3
    return [bool]$health.ok
  } catch {
    return $false
  }
}

if (-not (Test-KgApi)) {
  $node = Get-Command node -ErrorAction Stop
  $proc = Start-Process -FilePath $node.Source -ArgumentList "src/server.js" -WorkingDirectory $apiRoot -PassThru -WindowStyle Hidden
  Set-Content -Path (Join-Path $stateDir "kg-api.pid") -Value $proc.Id
  $deadline = (Get-Date).AddSeconds(15)
  while ((Get-Date) -lt $deadline -and -not (Test-KgApi)) {
    Start-Sleep -Milliseconds 300
  }
  if (-not (Test-KgApi)) {
    throw "kg-api did not become ready on $KgApiUrl"
  }
}

if (-not $TunnelName) {
  Write-Output "kg-api is ready on $KgApiUrl. Set KG_AZURE_TUNNEL_NAME after Courtland creates the dedicated tunnel."
  exit 0
}

$cloudflared = Get-Command cloudflared -ErrorAction SilentlyContinue
if (-not $cloudflared) {
  throw "cloudflared is not installed. Courtland owns tunnel creation; this script only runs an existing tunnel."
}

$tunnel = Start-Process -FilePath $cloudflared.Source -ArgumentList @("tunnel", "run", $TunnelName) -PassThru -WindowStyle Hidden
Set-Content -Path (Join-Path $stateDir "cloudflared.pid") -Value $tunnel.Id
Write-Output "Started test session. kg-api $KgApiUrl tunnel $TunnelName"
