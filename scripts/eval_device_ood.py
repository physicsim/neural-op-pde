"""1/1: 학습한 소자 FNO 를 분포 밖 세트와 V_g 훑기로 평가.

사용법:  python scripts/eval_device_ood.py results/device_ens_s0 [results/device_ens_s1 ...]
         (여러 개를 주면 첫 번째 = 단일 모델, 전체 평균 = 앙상블 로 같이 보고해요)
결과:    results/device_ood.md, .json, device_ood_vg.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from device_tools import eval_sets, load_runs, predict, rel_l2, rms_mv  # noqa: E402

runs = [r.rstrip("/") for r in sys.argv[1:]]
models, cfgs = load_runs(runs)
ch = cfgs[0]["channels"]
sets = eval_sets(cfgs[0]["data"], "data/device_ood.npz", ch)
rows = []
print(f"{'세트':28s} {'단일 RMS (mV)':>14s} {'최악':>8s} {'상대 L2':>9s}" + (f" {'앙상블 RMS':>12s}" if len(models) > 1 else ""))
for name, X, Y, _ in sets:
    preds = [predict(m, X) for m in models]
    e1, l1 = rms_mv(preds[0], Y), rel_l2(preds[0], Y)
    row = dict(set=name, n=len(X), rms_mV=float(e1.mean()), rms_mV_max=float(e1.max()), rel_l2=float(l1.mean()))
    line = f"{name:28s} {e1.mean():14.2f} {e1.max():8.1f} {100 * l1.mean():8.2f}%"
    if len(models) > 1:
        ee = rms_mv(np.mean(preds, 0), Y)
        row["ens_rms_mV"] = float(ee.mean())
        line += f" {ee.mean():12.2f}"
    rows.append(row)
    print(line)

f = np.load("data/device_ood.npz")
vg, Xv, Yv = f["vg"], f["x_vg"][..., ch], f["y_vg"]
pv = [predict(m, Xv) for m in models]
plt.figure(figsize=(6.5, 4))
plt.axvspan(-0.5, 1.2, color="green", alpha=0.08, label="training range of V_g")
for i, p in enumerate(pv):
    plt.semilogy(vg, rms_mv(p, Yv), color="gray", lw=1, alpha=0.6, label="single models" if i == 0 else None)
if len(pv) > 1:
    plt.semilogy(vg, rms_mv(np.mean(pv, 0), Yv), "k-o", ms=3, label="ensemble mean")
plt.xlabel("V_g (V)"); plt.ylabel("RMS error (mV)"); plt.grid(alpha=0.3, which="both"); plt.legend(fontsize=8)
plt.title("one device, V_g swept inside and outside the training range")
plt.tight_layout(); plt.savefig("results/device_ood_vg.png", dpi=110); plt.close()

json.dump(dict(runs=runs, sets=rows, vg=vg.tolist(), vg_rms_single=rms_mv(pv[0], Yv).tolist()),
          open("results/device_ood.json", "w"), indent=1, ensure_ascii=False)
md = ["| 세트 | 표본 | 단일 RMS (mV) | 최악 표본 (mV) | 상대 L2 |" + (" 앙상블 RMS (mV) |" if len(models) > 1 else ""),
      "|---|---|---|---|---|" + ("---|" if len(models) > 1 else "")]
for r in rows:
    md.append(f"| {r['set']} | {r['n']} | {r['rms_mV']:.2f} | {r['rms_mV_max']:.1f} | {100 * r['rel_l2']:.2f} % |"
              + (f" {r['ens_rms_mV']:.2f} |" if "ens_rms_mV" in r else ""))
open("results/device_ood.md", "w").write("\n".join(md) + "\n")
print("저장: results/device_ood.md, .json, device_ood_vg.png")
