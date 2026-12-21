"""12/29: 1D pn 접합 비선형 포아송 솔버 검증 (공핍 근사와 비교, 뉴턴 수렴, 격자 수렴).

사용법:  python scripts/verify_pn.py
결과:    results/day12/*.png, summary.json
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.solvers.poisson import NI, VT, debye_length_nm, depletion_approx, solve_pn_1d  # noqa: E402

OUT = "results/day12"
os.makedirs(OUT, exist_ok=True)
summary = {}

print(f"열전압 V_T = {VT * 1e3:.2f} mV,  디바이 길이: 1e16 → {debye_length_nm(1e16):.1f} nm, "
      f"1e17 → {debye_length_nm(1e17):.1f} nm, 1e18 → {debye_length_nm(1e18):.1f} nm")

# ---- 1. 대칭 접합: 공핍 근사와 비교
cases = [(1e16, 1e16, 1200), (1e17, 1e17, 400), (1e18, 1e18, 150)]
fig, ax = plt.subplots(2, 3, figsize=(14, 7))
print("\n== 대칭 접합 vs 공핍 근사 ==")
print(f"{'N (cm^-3)':>10s} {'V_bi 수치':>10s} {'V_bi 해석':>10s} {'E_max 수치':>12s} {'E_max (kT 보정)':>15s} {'E_max (보정 없음)':>16s} {'뉴턴 반복':>8s}")
summary["symmetric"] = []
for j, (NA, ND, L) in enumerate(cases):
    x, phi, hist = solve_pn_1d(NA, ND, L=L, n=4001)
    xj = L / 2
    E = -np.diff(phi) / np.diff(x * 1e-7)
    xm = (x[1:] + x[:-1]) / 2
    d1 = depletion_approx(NA, ND, x, xj, True)
    d0 = depletion_approx(NA, ND, x, xj, False)
    row = dict(N=NA, V_bi_num=float(phi[-1] - phi[0]), V_bi=float(d1["V_bi"]), E_max_num=float(np.abs(E).max()),
               E_max_kT=float(d1["E_max"]), E_max_plain=float(d0["E_max"]), W_kT_nm=float(d1["W"]), newton_iters=len(hist))
    summary["symmetric"].append(row)
    print(f"{NA:10.0e} {row['V_bi_num']:10.4f} {row['V_bi']:10.4f} {row['E_max_num']:12.4e} {row['E_max_kT']:15.4e} {row['E_max_plain']:16.4e} {len(hist):8d}")
    n = NI * np.exp(phi / VT); p = NI * np.exp(-phi / VT)
    ax[0, j].plot(x - xj, phi, "k", lw=2, label="Newton (numerical)")
    ax[0, j].plot(x - xj, d1["phi"], "r--", label="depletion approx (V_bi-2V_T)")
    ax[0, j].set_title(f"N_A = N_D = {NA:.0e} cm^-3"); ax[0, j].set_ylabel("phi (V)"); ax[0, j].legend(fontsize=7)
    ax[1, j].semilogy(x - xj, n, label="n"); ax[1, j].semilogy(x - xj, p, label="p")
    ax[1, j].axhline(NA, color="gray", ls=":", lw=1)
    ax[1, j].axvspan(-d1["x_p"], d1["x_n"], color="orange", alpha=0.15, label="depletion region")
    ax[1, j].set_ylim(1e8, 3 * NA); ax[1, j].set_xlabel("x - x_j (nm)"); ax[1, j].set_ylabel("cm^-3"); ax[1, j].legend(fontsize=7)
for a in ax.ravel():
    a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/1_pn_symmetric.png", dpi=100); plt.close()

# ---- 2. 비대칭 접합: 공핍 근사가 놓치는 것
NA, ND, L = 1e18, 1e16, 1600
x, phi, _ = solve_pn_1d(NA, ND, L=L, n=8001)
xj = L / 2
E = -np.diff(phi) / np.diff(x * 1e-7); xm = (x[1:] + x[:-1]) / 2
d1 = depletion_approx(NA, ND, x, xj, True)
p = NI * np.exp(-phi / VT)
spill = np.trapezoid(np.where(x > xj, p, 0), x * 1e-7)       # n 쪽으로 넘어온 정공 면밀도 (cm^-2)
summary["asymmetric"] = dict(NA=NA, ND=ND, E_max_num=float(np.abs(E).max()), E_max_kT=float(d1["E_max"]),
                             hole_spill_cm2=float(spill), depletion_charge_cm2=float(ND * d1["x_n"] * 1e-7))
print(f"\n== 비대칭 접합 (N_A = 1e18, N_D = 1e16) ==")
print(f"  E_max 수치 {np.abs(E).max():.3e} V/cm  vs  공핍 근사 {d1['E_max']:.3e} V/cm  ({np.abs(E).max() / d1['E_max']:.2f} 배)")
print(f"  n 쪽으로 넘어온 정공 {spill:.2e} cm^-2  vs  n 쪽 공핍 전하 {ND * d1['x_n'] * 1e-7:.2e} cm^-2")
print("  → 접합면 바로 옆 몇 nm (p+ 쪽 디바이 길이) 에 정공이 넘어와 쌓여서, 그 자리의 전기장이 뾰족하게 커져요.")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(xm - xj, np.abs(E), "k", label="numerical |E|")
ax[0].plot(x - xj, np.where((x > xj - d1["x_p"]) & (x < xj + d1["x_n"]),
                            np.where(x <= xj, d1["E_max"] * (x - xj + d1["x_p"]) / d1["x_p"], d1["E_max"] * (xj + d1["x_n"] - x) / d1["x_n"]), 0),
           "r--", label="depletion approx")
ax[0].set_xlim(-50, 450); ax[0].set_xlabel("x - x_j (nm)"); ax[0].set_ylabel("|E| (V/cm)"); ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].semilogy(x - xj, p, label="p"); ax[1].axhline(ND, color="gray", ls=":", label="N_D")
ax[1].set_xlim(-20, 40); ax[1].set_ylim(1e12, 2e18); ax[1].set_xlabel("x - x_j (nm)"); ax[1].legend(); ax[1].grid(alpha=0.3)
ax[1].set_title("holes spill into the n side near the junction")
plt.tight_layout(); plt.savefig(f"{OUT}/2_pn_asymmetric.png", dpi=100); plt.close()

# ---- 3. 뉴턴 수렴과 격자 수렴
x, phi, hist = solve_pn_1d(1e17, 1e17, L=400, n=801, log=None)
summary["newton_history"] = hist
ref_x, ref_phi, _ = solve_pn_1d(1e17, 1e17, L=400, n=6401)
errs = []
for n in [101, 201, 401, 801, 1601]:
    xx, pp, _ = solve_pn_1d(1e17, 1e17, L=400, n=n)
    errs.append((n, float(np.abs(pp - np.interp(xx, ref_x, ref_phi)).max())))
summary["grid"] = errs
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].semilogy([h[0] for h in hist], [h[2] for h in hist], "o-")
ax[0].set_xlabel("Newton iteration"); ax[0].set_ylabel("max |delta psi| (V_T units)"); ax[0].grid(alpha=0.3)
ax[0].set_title("damped steps, then quadratic convergence")
ax[1].loglog([e[0] for e in errs], [e[1] for e in errs], "s-")
ax[1].set_xlabel("grid points"); ax[1].set_ylabel("max error vs n=6401 (V)"); ax[1].grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(f"{OUT}/3_convergence.png", dpi=100); plt.close()
print("\n== 뉴턴 반복 (N = 1e17 대칭) ==")
for it, F, d in hist:
    print(f"  {it:2d}  max|δψ| = {d:.1e}")
print("== 격자 수렴 ==")
for (n, e), prev in zip(errs, [None] + errs[:-1]):
    print(f"  n = {n:5d}  최대 오차 {e:.2e} V" + (f"  (비율 {prev[1] / e:.1f})" if prev else ""))

with open(f"{OUT}/summary.json", "w") as f:
    json.dump(summary, f, indent=1)
print(f"\n그림과 요약: {OUT}/")
