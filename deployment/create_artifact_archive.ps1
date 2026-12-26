$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$bundle = Join-Path $PSScriptRoot "artifacts"
$output = Join-Path $PSScriptRoot "civicecho-artifacts.zip"

if (Test-Path $output) { Remove-Item $output }
Compress-Archive -Path (Join-Path $bundle "models"), (Join-Path $bundle "reports") -DestinationPath $output
Write-Output $output
