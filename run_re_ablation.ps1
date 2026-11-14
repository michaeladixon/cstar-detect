# One-shot launcher for the post-fix ablation re-run (visible terminal window).
$env:PYTHONIOENCODING = 'utf-8'
$root = 'C:\Source\cstar-detect'
$out  = Join-Path $root 're_run_after_fix'
New-Item -ItemType Directory -Force -Path $out | Out-Null
Set-Location $out

Write-Host 'ABLATION RE-RUN (post self-model fix): 6 conditions x 5 seeds = 30 runs' -ForegroundColor Cyan
& (Join-Path $root '.venv\Scripts\python.exe') (Join-Path $root 'ablation_battery.py') --seeds 5

Write-Host ''
Write-Host '=== DONE === results: re_run_after_fix\results\ablation_results.json' -ForegroundColor Green
