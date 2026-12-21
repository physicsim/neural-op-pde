"""12/30: 소자 단면 데이터셋 만들기 + 솔버 검증 그림.

사용법:  python scripts/make_device.py [--workers 2]                # 학습 1000, 시험 200 (Codespace 약 10–15분)
         python scripts/make_device.py --n-train 40 --n-test 10 --out data/device_small.npz
결과:    data/device.npz, results/day13/*.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.data.device_data import make_device, save  # noqa: E402
from nop.solvers.device2d import Geometry, solve_device  # noqa: E402
from nop.solvers.poisson import EPS_OX, EPS_SI, K_NM, NI, VT  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n-train", type=int, default=1000)
p.add_argument("--n-test", type=int, default=200)
p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="data/device.npz")
p.add_argument("--skip-checks", action="store_true")
a = p.parse_args()
OUT = "results/day13"
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

if not a.skip_checks:
    print("== 1. MOS 커패시터 (게이트가 위 전체, 소스·드레인 없음): 1D 정확한 제1적분과 비교 ==")
    print("   산화막 쪽 ε_ox·E_ox 와 실리콘 쪽 ε_si·E_si(정확식) 가 같아야 해요 (가우스 법칙)")
    for Vg in [-1.5, -0.5, 0.5, 1.2]:
        errs = []
        for h in [1.0, 0.5, 0.25]:
            g = Geometry(Lx=2 * h, Ly=200, t_ox=3, h=h, contact_gap=1e9)
            phi = solve_device(N_A=5e17, N_SD=0, L_g=g.Lx, V_g=Vg, g=g)[:, 1] / VT
            j0 = int(np.argmin(abs(g.y)))
            ps, pb, pg = phi[j0], phi[-1], phi[0]
            integ = -5e17 * (ps - pb) - NI * (np.exp(-ps) - np.exp(-pb)) - NI * (np.exp(ps) - np.exp(pb))
            es = np.sign(ps - pb) * np.sqrt(max(-2 * K_NM / 1e18 / EPS_SI * integ, 0)) * EPS_SI
            errs.append(abs(EPS_OX * (pg - ps) / 3 - es) / abs(es))
        print(f"   V_g = {Vg:5.2f} V   표면 전위 {ps * VT:+.3f} V   상대 차이 h=1: {errs[0]:.1e}, h=0.5: {errs[1]:.1e}, h=0.25: {errs[2]:.1e}")
    print("   → 공핍(−0.5 V)은 이미 정확, 축적·반전은 캐리어가 1 nm 보다 얇은 층에 몰려서 격자를 줄여야 맞아요.")

    print("\n== 2. 소자 단면 격자 수렴 (기준: h = 0.25 nm) ==")
    prm = dict(N_A=5e17, N_SD=1e20, sigma_y=5, sigma_x=3, L_g=40)
    for Vg in [-0.5, 1.2]:
        sol = {h: solve_device(V_g=Vg, g=Geometry(h=h), **prm) for h in [1.0, 0.5, 0.25]}
        ref = sol[0.25][::4, ::4]
        for h in [1.0, 0.5]:
            s = int(round(1 / h))
            e = np.abs(sol[h][::s, ::s] - ref)
            print(f"   V_g = {Vg:4.1f}  h = {h}:  RMS {1e3 * np.sqrt((e ** 2).mean()):.2f} mV,  최대 {1e3 * e.max():.1f} mV (게이트 끝 모서리)")
    print("   → 데이터는 h = 0.5 nm 로 풀고 1 nm 로 솎아요. 최대 오차는 게이트 가장자리 특이점에 몰려 있어요.")

print(f"\n== 3. 데이터셋: 학습 {a.n_train}, 시험 {a.n_test}, 작업자 {a.workers} ==")
data, meta = make_device(a.n_train, a.n_test, seed=a.seed, workers=a.workers)
save(a.out, data, meta)
print(f"저장: {a.out}  ({os.path.getsize(a.out) / 2**20:.1f} MB, {meta['wall_s']} s)")

g = Geometry()
ext = [0, g.Lx, g.Ly, -g.t_ox]
fig, ax = plt.subplots(3, 3, figsize=(14, 8))
for i in range(3):
    pr = dict(zip(meta["param_keys"], data["params_train"][i]))
    im0 = ax[i, 0].imshow(data["x_train"][i, ..., 0], extent=ext, cmap="RdBu_r", vmin=-5, vmax=5, aspect="auto")
    ax[i, 0].set_title(f"doping (signed log)  L_g={pr['L_g']:.0f} nm", fontsize=9)
    im1 = ax[i, 1].imshow(data["y_train"][i], extent=ext, cmap="viridis", aspect="auto")
    ax[i, 1].set_title(f"phi (V)  V_g={pr['V_g']:.2f} V, N_A={pr['N_A']:.1e}", fontsize=9)
    ax[i, 2].plot(g.y, data["y_train"][i][:, g.shape[1] // 2], "k")
    ax[i, 2].axvline(0, color="gray", ls=":"); ax[i, 2].set_xlabel("depth y (nm), oxide < 0"); ax[i, 2].set_ylabel("phi (V)")
    ax[i, 2].set_title("vertical cut at channel center", fontsize=9); ax[i, 2].grid(alpha=0.3)
    plt.colorbar(im0, ax=ax[i, 0], fraction=0.046); plt.colorbar(im1, ax=ax[i, 1], fraction=0.046)
plt.tight_layout(); plt.savefig(f"{OUT}/device_examples.png", dpi=100); plt.close()
print(f"그림: {OUT}/device_examples.png")
