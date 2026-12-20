"""시드 여러 개로 돌린 실험을 묶어서 평균과 흩어짐을 비교해요.

사용법:  python scripts/seed_summary.py "stab_base_seed*" "stab_eps_seed*" "stab_best_seed*" "stab_both_seed*"
         (따옴표 필수: results/ 아래 폴더 이름 패턴, 묶음 하나가 인자 하나)
결과:    화면 표 + results/seed_summary.md + results/seed_summary.png
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = []
for pat in sys.argv[1:]:
    runs = sorted(d for d in glob.glob(os.path.join("results", pat)) if os.path.exists(os.path.join(d, "history.json")))
    if not runs:
        print(f"[!] {pat}: 맞는 결과가 없어요")
        continue
    means, meds, maxs, best_eps = [], [], [], []
    for r in runs:
        h = json.load(open(os.path.join(r, "history.json")))
        s = h["summary"]
        means.append(s["test_rel_l2_mean"]); meds.append(s["test_rel_l2_median"]); maxs.append(s["test_rel_l2_max"])
        if "best_epoch" in h:
            best_eps.append(h["best_epoch"])
    m = np.array(means)
    rows.append(dict(group=pat.replace("_seed*", "").replace("*", ""), n=len(runs), mean=m.mean(), std=m.std(ddof=1) if len(m) > 1 else 0.0,
                     lo=m.min(), hi=m.max(), spread=m.max() / m.min(), median=float(np.mean(meds)), worst=float(np.max(maxs)),
                     best_epoch=(f"{np.mean(best_eps):.0f}" if best_eps else "-"), values=" / ".join(f"{v * 100:.3f}" for v in m)))

hdr = "| 묶음 | 시드 수 | 시험 평균 (평균 ± 표준편차) | 최소 ~ 최대 | 최대/최소 | 중앙값 평균 | 가장 나쁜 표본 | 고른 epoch | 시드별 값 (%) |"
lines = [hdr, "|" + "---|" * 9]
for r in rows:
    lines.append(f"| {r['group']} | {r['n']} | {r['mean'] * 100:.3f} ± {r['std'] * 100:.3f} % | {r['lo'] * 100:.3f} ~ {r['hi'] * 100:.3f} % | "
                 f"{r['spread']:.1f} | {r['median'] * 100:.3f} % | {r['worst'] * 100:.2f} % | {r['best_epoch']} | {r['values']} |")
table = "\n".join(lines)
print(table)
os.makedirs("results", exist_ok=True)
open("results/seed_summary.md", "w").write(table + "\n")

if rows:
    plt.figure(figsize=(6.5, 4))
    for i, r in enumerate(rows):
        vals = [float(v) for v in r["values"].split(" / ")]
        plt.scatter([i] * len(vals), vals, color="gray", zorder=3)
        plt.errorbar(i, r["mean"] * 100, yerr=r["std"] * 100, fmt="o", color="C0", capsize=6, ms=8, zorder=4)
    plt.xticks(range(len(rows)), [r["group"] for r in rows], rotation=15)
    plt.ylabel("test relative L2 (%)"); plt.yscale("log"); plt.grid(alpha=0.3, which="both")
    plt.title("seed-to-seed spread (gray: each seed, blue: mean ± std)")
    plt.tight_layout(); plt.savefig("results/seed_summary.png", dpi=110); plt.close()
    print("\n저장: results/seed_summary.md, results/seed_summary.png")
