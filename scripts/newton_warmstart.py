"""1/5: FNO 예측을 뉴턴 솔버의 초기값으로 (대리 모델을 '대체'가 아니라 '가속'으로 쓰기).

비교하는 방법 (표본마다, CPU 1 코어)
  A. 뉴턴 h = 0.5 nm, 중성 초기값            ← 지금까지의 정답 계산
  B. 뉴턴 h = 0.5 nm, FNO 예측 초기값        ← 같은 정답을 더 적은 반복으로 (정확도 손해 없음)
  C. FNO 만                                  ← 가장 빠르지만 FNO 오차 그대로
  D. FNO + 1 nm 격자 뉴턴 한 걸음            ← 아주 싸게 FNO 오차를 1 nm 격자 해 수준까지
  E. 뉴턴 h = 1 nm, 중성 초기값 (참고)

사용법:  python scripts/newton_warmstart.py results/device_ens_s0 [--n 20]
결과:    results/newton_warmstart.md, .json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from device_tools import eval_sets, load_runs, rms_mv  # noqa: E402
from nop.data.device_data import PARAM_KEYS  # noqa: E402
from nop.physics import newton_correction_mv  # noqa: E402
from nop.solvers.device2d import Geometry, solve_device  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--n", type=int, default=20, help="세트마다 표본 수")
p.add_argument("--sets", nargs="+", default=["시험 (학습 분포)", "V_g 높음 (1.2~1.6 V)", "N_A 높음 (1e18~3e18)"])
a = p.parse_args()
torch.set_num_threads(1)

models, cfgs = load_runs([a.run])
model = models[0]
g1, g05 = Geometry(h=1.0), Geometry(h=0.5)


def upsample(phi):
    f = RegularGridInterpolator((g1.y, g1.x), phi)
    return f(np.stack([g05.Y.ravel(), g05.X.ravel()], -1)).reshape(g05.shape)


rows = []
for name, X, Y, P in eval_sets(cfgs[0]["data"], "data/device_ood.npz", cfgs[0]["channels"]):
    if name not in a.sets:
        continue
    for i in range(min(a.n, len(X))):
        prm = dict(zip(PARAM_KEYS, P[i]))
        t0 = time.perf_counter()
        with torch.no_grad():
            pred = model(torch.as_tensor(X[i:i + 1])).numpy()[0]
        t_fno = time.perf_counter() - t0
        t0 = time.perf_counter(); phiA, infA = solve_device(g=g05, return_info=True, **prm); tA = time.perf_counter() - t0
        t0 = time.perf_counter(); init = upsample(pred)
        phiB, infB = solve_device(g=g05, return_info=True, init_phi=init, **prm); tB = time.perf_counter() - t0 + t_fno
        t0 = time.perf_counter(); _, delta = newton_correction_mv(pred, P[i], g1); tD = time.perf_counter() - t0 + t_fno
        t0 = time.perf_counter(); phiE, infE = solve_device(g=g1, return_info=True, **prm); tE = time.perf_counter() - t0
        rows.append(dict(set=name, iters_A=len(infA["newton"]), iters_B=len(infB["newton"]), iters_E=len(infE["newton"]),
                         t_A=tA, t_B=tB, t_C=t_fno, t_D=tD, t_E=tE,
                         diff_AB_mV=float(1e3 * np.abs(phiA - phiB).max()),
                         err_C=float(rms_mv(pred[None], Y[i:i + 1])[0]), err_D=float(rms_mv((pred + delta)[None], Y[i:i + 1])[0]),
                         err_E=float(rms_mv(phiE[None], Y[i:i + 1])[0])))
    print(f"  {name}: {min(a.n, len(X))} 개", flush=True)

lines = ["| 세트 | 방법 | 뉴턴 반복 | 표본당 시간 (ms) | 정답 대비 RMS (mV) |", "|---|---|---|---|---|"]
summary = {}
for name in a.sets:
    rs = [r for r in rows if r["set"] == name]
    if not rs:
        continue
    m = lambda k: float(np.mean([r[k] for r in rs]))
    summary[name] = {k: m(k) for k in rs[0] if k != "set"}
    lines += [f"| {name} | A. 뉴턴 0.5 nm, 중성 초기값 | {m('iters_A'):.1f} | {1e3 * m('t_A'):.0f} | 0 (정답) |",
              f"| | B. 뉴턴 0.5 nm, FNO 초기값 | {m('iters_B'):.1f} | {1e3 * m('t_B'):.0f} | A 와 최대 {max(r['diff_AB_mV'] for r in rs):.1e} mV 차이 |",
              f"| | C. FNO 만 | - | {1e3 * m('t_C'):.1f} | {m('err_C'):.2f} |",
              f"| | D. FNO + 1 nm 뉴턴 한 걸음 | 1 | {1e3 * m('t_D'):.0f} | {m('err_D'):.2f} |",
              f"| | E. 뉴턴 1 nm, 중성 초기값 | {m('iters_E'):.1f} | {1e3 * m('t_E'):.0f} | {m('err_E'):.2f} |"]
text = "\n".join(lines)
print("\n" + text)
s0 = summary.get(a.sets[0])
if s0:
    print(f"\n학습 분포: 같은 정답을 {s0['t_A'] / s0['t_B']:.1f} 배 빠르게 (반복 {s0['iters_A']:.0f} → {s0['iters_B']:.0f})")
open("results/newton_warmstart.md", "w").write(text + "\n")
json.dump(dict(summary=summary, rows=rows), open("results/newton_warmstart.json", "w"), indent=1, ensure_ascii=False)
print("저장: results/newton_warmstart.md, .json")
