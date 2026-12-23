"""1/1: 소자 분포 밖 시험 세트 + V_g 훑기.

각 세트는 매개변수 하나만 학습 범위 밖으로 옮기고 나머지는 학습 범위에서 뽑아요 (한 번에 하나만 바꾸기).
V_g 훑기: 소자 하나를 고정하고 V_g 를 −1.0 ~ 1.6 V 로 바꿔요 (학습 범위 −0.5 ~ 1.2 V 의 안과 밖).

사용법:  python scripts/make_device_ood.py [--n 60] [--workers 2]
결과:    data/device_ood.npz  (Codespace 약 5–8 분)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.data.device_data import OOD_SETS, PARAM_KEYS, RANGES, make_param_set, sample_params  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=60, help="세트마다 표본 수")
p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
p.add_argument("--out", default="data/device_ood.npz")
a = p.parse_args()

out, names = {}, []
t0 = time.perf_counter()
for i, (name, override) in enumerate(OOD_SETS.items()):
    params = sample_params(a.n, 2000 + i, dict(RANGES, **override))
    X, Y = make_param_set(params, workers=a.workers)
    out[f"x_{i}"], out[f"y_{i}"] = X, Y
    out[f"params_{i}"] = np.array([[q[k] for k in PARAM_KEYS] for q in params])
    names.append(name)
    print(f"  {name:28s} {a.n} 개  ({time.perf_counter() - t0:.0f} s)", flush=True)

vg = np.round(np.arange(-1.0, 1.61, 0.1), 2)
base = dict(N_A=4e17, N_SD=3e19, sigma_y=5.0, sigma_x=3.0, L_g=44.0)
params = [dict(base, V_g=float(v)) for v in vg]
X, Y = make_param_set(params, workers=a.workers)
out["x_vg"], out["y_vg"], out["vg"] = X, Y, vg
out["params_vg"] = np.array([[q[k] for k in PARAM_KEYS] for q in params])
print(f"  V_g 훑기 {len(vg)} 점  ({time.perf_counter() - t0:.0f} s)")

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
np.savez_compressed(a.out, names=json.dumps(names, ensure_ascii=False), **out)
print(f"저장: {a.out}  ({os.path.getsize(a.out) / 2**20:.1f} MB)")
