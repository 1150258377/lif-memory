param(
  [string]$Vault = ".",
  [string]$Provider = "deepseek",
  [int]$Port = 7860
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "Starting LIF-Memory web tuner"
Write-Host "Project: $ProjectRoot"
Write-Host "Vault:   $Vault"
Write-Host "URL:     http://127.0.0.1:$Port"

python lif_web_tuner.py --vault $Vault --llm-provider $Provider --port $Port
