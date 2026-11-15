# Transfer / perturbation test (dependency-fragility causal test) in parallel.
#
#   .\run_transfer.ps1 -Seeds 40 -Workers 16 -OutDir transfer_results
#
param(
    [int]$Seeds       = 40,
    [int]$Workers     = 16,
    [int]$Generations = 500,
    [int]$Population  = 100,
    [int]$GroupSize   = 5,
    [string]$OutDir   = "transfer_results"
)

$ErrorActionPreference = 'Stop'
$root   = 'C:\Source\cstar-detect'
$outDir = Join-Path $root $OutDir
$python = Join-Path $root '.venv\Scripts\python.exe'
$script = Join-Path $root 'run_transfer_seed.py'

$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONIOENCODING    = 'utf-8'

New-Item -ItemType Directory -Force -Path $outDir | Out-Null
Write-Host "Transfer test: Seeds=$Seeds  Workers=$Workers  Generations=$Generations  Out=$outDir"

$running = @()
for ($s = 0; $s -lt $Seeds; $s++) {
    $seed = 42 + $s

    while (@($running | Where-Object { Get-Process -Id $_.Id -ErrorAction SilentlyContinue }).Count -ge $Workers) {
        Start-Sleep -Seconds 2
    }

    $p = Start-Process -FilePath $python `
        -ArgumentList $script,'--seed',"$seed",'--generations',"$Generations",'--population',"$Population",'--group-size',"$GroupSize" `
        -WorkingDirectory $outDir `
        -RedirectStandardOutput (Join-Path $outDir "transfer_seed_${seed}.log") `
        -RedirectStandardError  (Join-Path $outDir "transfer_seed_${seed}.err") `
        -PassThru
    $running += $p
    Write-Host ("  launched seed {0} (pid {1})" -f $seed, $p.Id)
}

foreach ($p in $running) { try { $p.WaitForExit() } catch {} }
Write-Host "All workers finished."

Set-Location $outDir
$merge = @'
import json, glob
treatments = ["clean", "removed", "corrupted"]
merged = {"treatments": treatments, "seeds": {}}
for f in sorted(glob.glob("transfer_seed_*.json")):
    d = json.load(open(f))
    merged["seeds"][str(d["seed"])] = d
json.dump(merged, open("transfer_results.json", "w"), indent=2, default=float)
print("MERGED seeds:", sorted(int(s) for s in merged["seeds"]))
'@
$merge | & $python -

Write-Host ("Done. Results: {0}\transfer_results.json" -f $outDir)
