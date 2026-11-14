# Parallel ablation re-run for a beefy machine.
#
#   - Forces torch -> CPU (CUDA is SLOWER for these tiny matmuls AND nondeterministic;
#     the beefy machine's value here is cores + RAM for parallel seeds, not the GPU).
#   - Runs N seeds (default 10) across concurrent workers (default 8).
#   - Isolates everything in a fresh output folder.
#   - Merges per-seed JSON into ablation_results.json at the end.
#
# To test the torch backend for a cross-RNG robustness check, install torch first on
# this machine (CPU build is enough):  pip install torch --index-url https://download.pytorch.org/whl/cpu
# Without torch it falls back to numpy (same RNG as the committed results) and prints a warning.
#
# SMOKE TEST FIRST:
#   .\run_parallel.ps1 -Seeds 2 -Generations 5 -Population 40 -Workers 2 -OutDir results_parallel_smoke
# FULL RUN (10 seeds x 6 conditions, torch-CPU, 8 workers):
#   .\run_parallel.ps1
#
param(
    [int]$Seeds       = 10,
    [int]$Workers     = 8,
    [int]$Generations = 500,
    [int]$Population  = 100,
    [int]$GroupSize   = 5,
    [string]$OutDir   = "results_parallel"
)

$ErrorActionPreference = 'Stop'
$root   = 'C:\Source\cstar-detect'
$outDir = Join-Path $root $OutDir
$python = Join-Path $root '.venv\Scripts\python.exe'
$script = Join-Path $root 'run_seed.py'

# Force torch to CPU.
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONIOENCODING    = 'utf-8'

New-Item -ItemType Directory -Force -Path $outDir | Out-Null
Write-Host "Seeds=$Seeds  Workers=$Workers  Generations=$Generations  Out=$outDir"

$running = @()
for ($s = 0; $s -lt $Seeds; $s++) {
    $seed = 42 + $s

    # Cap concurrency: wait until a worker slot frees up.
    while (@($running | Where-Object { Get-Process -Id $_.Id -ErrorAction SilentlyContinue }).Count -ge $Workers) {
        Start-Sleep -Seconds 2
    }

    $p = Start-Process -FilePath $python `
        -ArgumentList $script,'--seed',"$seed",'--generations',"$Generations",'--population',"$Population",'--group-size',"$GroupSize" `
        -WorkingDirectory $outDir `
        -RedirectStandardOutput (Join-Path $outDir "seed_${seed}.log") `
        -RedirectStandardError  (Join-Path $outDir "seed_${seed}.err") `
        -PassThru
    $running += $p
    Write-Host ("  launched seed {0} (pid {1})" -f $seed, $p.Id)
}

# Wait for every worker to exit.
foreach ($p in $running) { try { $p.WaitForExit() } catch {} }
Write-Host "All workers finished."

# Merge per-seed JSON into the standard ablation_results.json shape.
Set-Location $outDir
$merge = @'
import json, glob
merged = {}
for f in sorted(glob.glob("seed_*.json")):
    for c, s in json.load(open(f)).items():
        merged.setdefault(c, []).append(s)
json.dump(merged, open("ablation_results.json", "w"), indent=2, default=float)
print("MERGED:", {k: len(v) for k, v in merged.items()})
'@
$merge | & $python -

Write-Host ("Done. Results: {0}\ablation_results.json" -f $outDir)
