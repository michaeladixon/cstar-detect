import json, os
import numpy as np

BASE = r"C:\Source\cstar-detect"

def load(path):
    with open(path) as f:
        return json.load(f)

new = load(os.path.join(BASE, "results_parallel", "ablation_results.json"))
priors = {}
for label, p in [("committed results/", os.path.join(BASE, "results", "ablation_results.json")),
                 ("re_run_after_fix", os.path.join(BASE, "re_run_after_fix", "results", "ablation_results.json"))]:
    if os.path.exists(p):
        priors[label] = load(p)

COND_ORDER = ["baseline", "no_signal", "shuffled_signal", "no_selfmodel",
              "individual_selection", "full_observability"]

def summarize(data):
    out = {}
    for c in COND_ORDER:
        rows = data.get(c, [])
        rows = [r for r in rows if isinstance(r, dict)]
        m = {}
        for key in ["final_fitness","final_cooperation","final_selfmodel",
                    "final_group_reward","avg_cooperation","collapse_rate",
                    "listener_sensitivity","signal_world_mi"]:
            vals = [r.get(key) for r in rows if isinstance(r.get(key), (int, float))]
            vals = [v for v in vals if np.isfinite(v)]
            m[key] = (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (float('nan'), float('nan'), 0)
        out[c] = m
    return out

def show(rows, cols, s):
    # s: dict condition -> dict key -> (mean,std,n)
    header = f"{'condition':<20}"
    for short, key, kind in cols:
        header += f"{short:>14}"
    print(header)
    print("-" * (20 + 14 * len(cols)))
    for c in COND_ORDER:
        m = s[c]
        row = f"{c:<20}"
        for short, key, kind in cols:
            mean, std, n = m[key]
            if n == 0:
                row += f"{'n/a':>14}"
            elif kind == "pct":
                row += f"{mean*100:>8.0f}% +/-{std*100:.0f}"
            else:
                row += f"{mean:>8.3f} +/-{std:.2f}"
        print(row)

cols_main = [
    ("fit",      "final_fitness",      "num"),
    ("coop",     "final_cooperation",  "num"),
    ("self",     "final_selfmodel",    "num"),
    ("grp",      "final_group_reward", "num"),
    ("collapse", "collapse_rate",      "pct"),
    ("listen",   "listener_sensitivity","num"),
    ("worldMI",  "signal_world_mi",    "num"),
]

new_s = summarize(new)
print("=" * 118)
print("NEW 20-SEED RUN  (mean +/- std)")
print("=" * 118)
show(None, cols_main, new_s)

for label, prior in priors.items():
    p_s = summarize(prior)
    print()
    print("=" * 118)
    print(f"DELTA vs {label}  (new_mean - prior_mean)")
    n_seeds = p_s["baseline"]["final_cooperation"][2]
    print(f"prior seeds/condition = {n_seeds}")
    print("=" * 118)
    cols_delta = [
        ("coop",     "final_cooperation",  "num"),
        ("self",     "final_selfmodel",    "num"),
        ("grp",      "final_group_reward", "num"),
        ("collapse", "collapse_rate",      "pct"),
        ("listen",   "listener_sensitivity","num"),
        ("worldMI",  "signal_world_mi",    "num"),
    ]
    header = f"{'condition':<20}"
    for short, key, kind in cols_delta:
        header += f"{short:>14}"
    print(header)
    print("-" * (20 + 14 * len(cols_delta)))
    for c in COND_ORDER:
        nm = new_s[c]; pm = p_s[c]
        row = f"{c:<20}"
        for short, key, kind in cols_delta:
            dn, _, nn = nm[key]
            dp, _, np_ = pm[key]
            if nn == 0 or np_ == 0:
                row += f"{'n/a':>14}"
            elif kind == "pct":
                row += f"{(dn-dp)*100:>+10.0f}pt"
            else:
                row += f"{dn-dp:>+9.3f}"
        print(row)
