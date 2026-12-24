"""1/2 + 1/7: 물리 잔차 손실 결과 표 (표본 수 × λ, 시드 평균 ± 표준편차).

사용법:  python scripts/pino_summary.py
읽는 폴더: results/device_ens_s* (λ=0, 1000 개), results/device_pino* (1000 개), results/low_n{N}_l{λ}_s{seed}
결과: results/pino_summary.md, .json
"""
import glob
import json
import os
import re

import numpy as np

groups = {}


def add(key, run):
    p = os.path.join(run, "history.json")
    if os.path.exists(p):
        groups.setdefault(key, []).append(json.load(open(p))["summary"])


for r in glob.glob("results/device_ens_s*"):
    add((1000, "0"), r)
for r in glob.glob("results/device_pino*"):
    add((1000, os.path.basename(r).replace("device_pino", "")), r)
for r in glob.glob("results/low_n*_l*_s*"):
    m = re.match(r"low_n(\d+)_l([\d.]+)_s\d+", os.path.basename(r))
    if m:
        add((int(m.group(1)), m.group(2)), r)

if not groups:
    print("결과가 없어요")
    raise SystemExit
rows = []
lines = ["| 학습 표본 | λ | 시드 | 정답 대비 RMS (mV) | 상대 L2 | 야코비 잔차 (mV) | 경계 오차 (mV) |", "|---|---|---|---|---|---|---|"]
for (n, lam) in sorted(groups, key=lambda k: (k[0], float(k[1]))):
    ss = groups[(n, lam)]
    g = lambda k: np.array([s[k] for s in ss])
    row = dict(n_train=n, lam=float(lam), seeds=len(ss), rms=float(g("test_rms_mV_mean").mean()),
               rms_std=float(g("test_rms_mV_mean").std()), rel=float(g("test_rel_l2_mean").mean()),
               res=float(g("test_residual_mV_mean").mean()), bc=float(g("test_bc_mV_mean").mean()))
    rows.append(row)
    pm = f" ± {row['rms_std']:.2f}" if len(ss) > 1 else ""
    lines.append(f"| {n} | {lam} | {len(ss)} | {row['rms']:.2f}{pm} | {100 * row['rel']:.2f} % | {row['res']:.3f} | {row['bc']:.2f} |")
text = "\n".join(lines)
print(text)
open("results/pino_summary.md", "w").write(text + "\n")
json.dump(rows, open("results/pino_summary.json", "w"), indent=1)
print("저장: results/pino_summary.md, .json")
