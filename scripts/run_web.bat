@echo off
setlocal

set "VAULT=%~1"
if "%VAULT%"=="" set "VAULT=."

set "PROVIDER=%~2"
if "%PROVIDER%"=="" set "PROVIDER=deepseek"

set "PORT=%~3"
if "%PORT%"=="" set "PORT=7860"

cd /d "%~dp0\.."
echo Starting LIF-Memory web tuner
echo Vault: %VAULT%
echo URL: http://127.0.0.1:%PORT%
python lif_web_tuner.py --vault "%VAULT%" --llm-provider "%PROVIDER%" --port "%PORT%"
