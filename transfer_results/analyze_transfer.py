import json, os
import numpy as np

BASE = r"C:\Source\cstar-detect"
path = os.path.join(BASE, "transfer_results", "transfer_results.json")
data = json.load(open(path))
seeds = data["seeds"]
seed_ids = sorted(int(s) for s in seeds)
print(f"seeds loaded: {len(seed_ids)}  ({seed_ids[0]}..{seed_ids[-1]})")

TREAT = ["clean", "removed", "corrupted"]
METRICS = ["mean_cooperation", "mean_group_reward", "mean_selfmodel",
           "mean_individual_reward", "collapse_rate"]

# per-treatment arrays across seeds
arr = {t: {m: [] for m in METRICS} for t in TREAT}
for s in seed_ids:
    d = seeds[str(s)]
    for t in TREAT:
        for m in METRICS:
            arr[t][m].append(d[t][m])

print("\n=== SUMMARY (mean +/- std across %d seeds) ===" % len(seed_ids))
hdr = f"{'metric':<22}" + "".join(f"{t:>18}" for t in TREAT)
print(hdr)
print("-" * len(hdr))
for m in METRICS:
    row = f"{m:<22}"
    for t in TREAT:
        v = np.array(arr[t][m])
        if m == "collapse_rate":
            row += f"{v.mean()*100:>11.0f}% +/-{v.std()*100:.0f}"
        else:
            row += f"{v.mean():>12.3f} +/-{v.std():.2f}"
    print(row)

# paired tests (scipy if available, else manual)
try:
    from scipy import stats
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

print("\n=== PAIRED COMPARISONS (per-seed deltas, %d seeds) ===" % len(seed_ids))
pairs = [
    ("corrupted - removed", "corrupted", "removed"),
    ("removed - clean",     "removed",   "clean"),
    ("corrupted - clean",   "corrupted", "clean"),
]

def report_pair(label, A, B, metric, higher_worse=False):
    a = np.array(arr[A][metric]); b = np.array(arr[B][metric])
    d = a - b
    mean_d = d.mean(); std_d = d.std(ddof=1)
    n = len(d)
    se = std_d / np.sqrt(n) if n > 1 else float('nan')
    if n > 1 and std_d > 0:
        t = mean_d / se
    else:
        t = float('nan')
    cohen_d = mean_d / (np.std(a - b, ddof=1)) if n > 1 and np.std(a-b, ddof=1) > 0 else float('nan')
    # paired t-test (two-sided) via scipy, else manual approx
    if HAS_SCIPY:
        tstat, p = stats.ttest_rel(a, b)
        w = stats.wilcoxon(a, b)
        p_str = f"t={tstat:+.2f} p={p:.4g} | wilcoxon p={w.pvalue:.4g}"
    else:
        p_str = f"t={t:+.2f} (no scipy)"
    npos = int((d > 0).sum()); nneg = int((d < 0).sum()); nzero = int((d == 0).sum())
    print(f"{label:<20} {metric:<22} mean_d={mean_d:+.4f} (95% CI [{mean_d-1.96*se:.4f}, {mean_d+1.96*se:.4f}])  d={cohen_d:+.2f}  [+{npos}/-{nneg}/0:{nzero}]  {p_str}")

for label, A, B in pairs:
    for metric in ["mean_group_reward", "collapse_rate", "mean_cooperation"]:
        report_pair(label, A, B, metric)

# headline: fraction of seeds where corrupted < removed (group reward)
a = np.array(arr["corrupted"]["mean_group_reward"]); b = np.array(arr["removed"]["mean_group_reward"])
print("\nseeds where corrupted group_reward < removed:", int((a < b).sum()), "/", len(seed_ids))
a = np.array(arr["corrupted"]["collapse_rate"]); b = np.array(arr["removed"]["collapse_rate"])
print("seeds where corrupted collapse  > removed:", int((a > b).sum()), "/", len(seed_ids))
