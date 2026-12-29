# Run the AlphaEvolve evaluation loop as a standalone process (survives editor/agent sessions).
#   powershell -File scripts/run_evolution.ps1 -Experiment exp-xxx
# Logs: results/logs/<experiment>_run.log ; dashboard: results/<experiment>-dashboard.md
param(
  [Parameter(Mandatory = $true)][string]$Experiment,
  [int]$Timeout = 3000
)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
$env:LOBITHNN_REPO = $repo
$env:LOBITHNN_MLFLOW_EXPERIMENT = "lobithnn/evolution"
$env:LOBITHNN_AE_EXPERIMENT = $Experiment
$env:LOBITHNN_TIMEOUT = [string]($Timeout - 300)
$env:PYTHONIOENCODING = "utf-8"
$log = Join-Path $repo "results/logs/${Experiment}_run.log"
"=== started $(Get-Date -Format s) ===" | Out-File -Append -Encoding utf8 $log
ae --json experiment run $Experiment --evaluator experiment/evaluator.py --backend local `
   --timeout $Timeout --dashboard "results/$Experiment-dashboard.md" *>> $log
"=== exited $(Get-Date -Format s) code=$LASTEXITCODE ===" | Out-File -Append -Encoding utf8 $log
