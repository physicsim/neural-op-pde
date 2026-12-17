"""12/18 솔버 검증 그림과 요약.

사용법:  python scripts/verify_solvers.py
결과:    results/day02/*.png, results/day02/summary.json
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.solvers.spectral1d import burgers, burgers_rk4_plain, cole_hopf, derivative, grid, heat  # noqa: E402

OUT = "results/day02"
os.makedirs(OUT, exist_ok=True)
summary = {}

# ---- 1. 미분 정확도: 스펙트럼 vs 유한차분, 매끈한 함수 vs 꺾인 함수 ----
ns = [8, 16, 32, 64, 128, 256]
e_spec, e_fd, e_kink = [], [], []
for n in ns:
    x = grid(n)
    f = np.exp(np.sin(2 * np.pi * x))
    df = 2 * np.pi * np.cos(2 * np.pi * x) * f
    e_spec.append(np.abs(derivative(f) - df).max())
    fd = (np.roll(f, -1) - np.roll(f, 1)) * n / 2                 # 2차 중심차분
    e_fd.append(np.abs(fd - df).max())
    g = np.sin(np.pi * x) ** 3                                     # 주기 확장하면 3차 도함수가 끊겨요
    dg = 3 * np.pi * np.sin(np.pi * x) ** 2 * np.cos(np.pi * x)
    e_kink.append(np.abs(derivative(g) - dg).max())
plt.figure(figsize=(5.5, 4))
plt.loglog(ns, np.maximum(e_spec, 1e-16), "o-", label="spectral, smooth exp(sin)")
plt.loglog(ns, e_fd, "s-", label="2nd-order FD, smooth exp(sin)")
plt.loglog(ns, e_kink, "^-", label="spectral, sin^3(pi x) (kink in u''')")
plt.xlabel("grid points N"); plt.ylabel("max error of u'"); plt.grid(alpha=0.3, which="both"); plt.legend(fontsize=8)
plt.title("derivative accuracy"); plt.tight_layout(); plt.savefig(f"{OUT}/1_derivative.png", dpi=120); plt.close()
summary["derivative"] = {"N": ns, "spectral_smooth": e_spec, "fd2_smooth": e_fd, "spectral_kink": e_kink}

# ---- 2. Burgers vs Cole-Hopf ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
summary["burgers_vs_cole_hopf"] = {}
for ax, (nu, n, times) in zip(axes, [(0.1, 256, [0.1, 0.3, 1.0]), (0.01, 1024, [0.1, 0.3, 0.5])]):
    x = grid(n)
    u0 = np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)
    t0 = time.perf_counter()
    U, steps = burgers(u0, nu, times, return_steps=True)
    wall = time.perf_counter() - t0
    ax.plot(x, u0, "k", lw=1, label="t=0")
    errs = []
    for i, t in enumerate(times):
        ref = cole_hopf(u0, nu, t)
        errs.append(float(np.abs(U[i] - ref).max()))
        line, = ax.plot(x, U[i], lw=2, label=f"t={t}  (max err {errs[-1]:.1e})")
        ax.plot(x[::max(1, n // 32)], ref[::max(1, n // 32)], "o", ms=3, color=line.get_color())
    ax.set_title(f"Burgers nu={nu}, N={n}: lines=IF-RK4, dots=Cole-Hopf")
    ax.set_xlabel("x"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    summary["burgers_vs_cole_hopf"][f"nu={nu}"] = {"N": n, "times": times, "max_err": errs,
                                                   "steps": steps, "wall_s": round(wall, 3)}
plt.tight_layout(); plt.savefig(f"{OUT}/2_burgers_vs_colehopf.png", dpi=120); plt.close()

# ---- 3. 시간 정확도와 안정성 ----
x = grid(256)
u0 = np.sin(2 * np.pi * x)
ref = cole_hopf(u0, 0.1, 0.5)
cfls = [4.0, 2.0, 1.0, 0.5, 0.25]
dts, errs = [], []
for c in cfls:
    U, steps = burgers(u0, 0.1, [0.5], cfl=c, return_steps=True)
    dts.append(0.5 / steps); errs.append(float(np.abs(U[0] - ref).max()))
plt.figure(figsize=(5.5, 4))
plt.loglog(dts, errs, "o-", label="IF-RK4")
plt.loglog(dts, errs[-1] * (np.array(dts) / dts[-1]) ** 4, "k--", label="slope 4")
plt.xlabel("dt"); plt.ylabel("max error at t=0.5"); plt.grid(alpha=0.3, which="both"); plt.legend()
plt.title("time convergence (nu=0.1, N=256)"); plt.tight_layout(); plt.savefig(f"{OUT}/3_time_order.png", dpi=120); plt.close()

k_max = 2 * np.pi * 128
dt_diff = 2.78 / (0.1 * k_max ** 2)          # RK4 의 실수축 안정 한계 약 2.78
plain = {f"{dt:.1e}": burgers_rk4_plain(u0, 0.1, 0.05, dt) is not None
         for dt in [1e-3, 1e-4, 5e-5, 4e-5, 2e-5]}
summary["time"] = {"dt": dts, "err": errs,
                   "plain_rk4_stable_at_dt": plain,
                   "plain_rk4_predicted_limit_dt": dt_diff,
                   "if_rk4_dt_used_at_cfl_0.5": 0.5 / 256}

with open(f"{OUT}/summary.json", "w") as f:
    json.dump(summary, f, indent=1)

print("== 미분 (최대 오차) ==")
for n, a, b, c in zip(ns, e_spec, e_fd, e_kink):
    print(f"  N={n:4d}  스펙트럼 {a:.1e}   유한차분 {b:.1e}   꺾인 함수 {c:.1e}")
print("== Burgers vs Cole-Hopf ==")
for k, v in summary["burgers_vs_cole_hopf"].items():
    print(f"  {k}: 최대 오차 {['%.1e' % e for e in v['max_err']]}, 스텝 {v['steps']}, {v['wall_s']} s")
print("== 시간 정확도 ==")
for d, e in zip(dts, errs):
    print(f"  dt={d:.2e}  오차 {e:.2e}")
print(f"  적분인자 없는 RK4 의 예상 안정 한계 dt ≈ {dt_diff:.1e},  실제: {plain}")
print(f"  IF-RK4 가 쓴 dt = {0.5 / 256:.1e}  (약 {0.5 / 256 / dt_diff:.0f}배 큼)")
print(f"그림과 요약: {OUT}/")
