# Final retrain (test period) as a standalone process (survives editor/agent sessions).
#   powershell -File scripts/run_final.ps1 [-Seeds 2255,1,2]
param([string]$Seeds = "2255,1,2")
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
$env:PYTHONIOENCODING = "utf-8"
$log = Join-Path $repo "results/logs/final_retrain.log"
"=== started $(Get-Date -Format s) ===" | Out-File -Append -Encoding utf8 $log
& "$repo\.venv\Scripts\python.exe" -u scripts/final_retrain.py --programs "results/programs/final/*.py" --seeds $Seeds --output results/final_results.json 2>&1 | Out-File -Append -Encoding utf8 $log
"=== exited $(Get-Date -Format s) code=$LASTEXITCODE ===" | Out-File -Append -Encoding utf8 $log
