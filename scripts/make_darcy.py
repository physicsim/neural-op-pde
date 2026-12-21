"""Darcy 데이터셋 만들기 + 솔버 검증.

사용법:  python scripts/make_darcy.py                    # 학습 1000, 시험 200, 161x161 (약 2–3분)
         python scripts/make_darcy.py --n-train 50 --n-test 10 --out data/darcy_small.npz
결과:    data/darcy.npz, results/day06/darcy_*.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.data.darcy_data import make_darcy, save  # noqa: E402
from nop.data.grf2d import grf_2d_neumann, threshold  # noqa: E402
from nop.solvers.darcy import manufactured, solve  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n-train", type=int, default=1000)
p.add_argument("--n-test", type=int, default=200)
p.add_argument("--n-solve", type=int, default=161)
p.add_argument("--tau", type=float, default=3.0)
p.add_argument("--alpha", type=float, default=2.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="data/darcy.npz")
a = p.parse_args()
os.makedirs("results/day06", exist_ok=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

print("== 1. 제조된 해(manufactured solution)로 수렴 차수 확인 ==")
prev = None
for n in [17, 33, 65, 129]:
    coef, f, u = manufactured(n)
    e = np.abs(solve(coef, f) - u).max()
    print(f"  n={n:4d}  최대 오차 {e:.2e}" + (f"   비율 {prev / e:.2f} (2차 정확도면 4)" if prev else ""))
    prev = e

print("\n== 2. 끊긴 계수장에서 격자 수렴 (같은 계수 함수, 모드 40 개로 고정) ==")
sols = {}
for n in [81, 161, 321]:
    sols[n] = solve(threshold(grf_2d_neumann(n, 1, a.alpha, a.tau, n_modes=40, rng=5)[0]))
ref = sols[321]
for n in [81, 161]:
    s = 320 // (n - 1)
    r = ref[::s, ::s]
    print(f"  n={n:4d}  321 격자 해와 상대 L2 차이 {np.linalg.norm(sols[n] - r) / np.linalg.norm(r):.1e}")
print("  → 계수가 뚝 끊기는 면 근처에서 정확도가 2차보다 떨어져요(1~2차 사이). 이 값이 데이터의 '정답 오차 바닥'이에요.")

print(f"\n== 3. 데이터셋: 학습 {a.n_train}, 시험 {a.n_test}, {a.n_solve}x{a.n_solve} ==")
data, meta = make_darcy(a.n_train, a.n_test, a.n_solve, a.alpha, a.tau, seed=a.seed)
save(a.out, data, meta)
print(f"저장: {a.out}  ({os.path.getsize(a.out) / 2**20:.1f} MB, {meta['wall_s']} s)")

k = min(4, len(data["x_train"]))
fig, ax = plt.subplots(2, k, figsize=(3.3 * k, 6), squeeze=False)
for i in range(k):
    ax[0, i].imshow(data["x_train"][i].T, origin="lower", extent=[0, 1, 0, 1], cmap="coolwarm")
    ax[0, i].set_title(f"a(x,y) #{i}")
    im = ax[1, i].imshow(data["y_train"][i].T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    ax[1, i].set_title(f"u(x,y) #{i}")
    plt.colorbar(im, ax=ax[1, i], fraction=0.046)
plt.tight_layout(); plt.savefig("results/day06/darcy_examples.png", dpi=100); plt.close()
print("그림: results/day06/darcy_examples.png")
