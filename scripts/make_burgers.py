"""Burgers 데이터셋 만들기 + 정답 품질 점검.

사용법 (기본값 = FNO 논문 설정):
    python scripts/make_burgers.py
    python scripts/make_burgers.py --n-train 50 --n-test 10 --out data/burgers_small.npz   # 빠른 시험

결과: data/burgers_nu0.1.npz (약 8 MB) 와 화면 출력의 점검 결과
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.data.burgers_data import make_dataset, save  # noqa: E402
from nop.data.grf import grf_1d  # noqa: E402
from nop.solvers.spectral1d import burgers, cole_hopf  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n-train", type=int, default=1000)
p.add_argument("--n-test", type=int, default=200)
p.add_argument("--nu", type=float, default=0.1)
p.add_argument("--t-end", type=float, default=1.0)
p.add_argument("--n-solve", type=int, default=1024)
p.add_argument("--alpha", type=float, default=2.0)
p.add_argument("--tau", type=float, default=5.0)
p.add_argument("--sigma", type=float, default=25.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--cfl", type=float, default=0.8)
p.add_argument("--out", default=None)
a = p.parse_args()
out = a.out or f"data/burgers_nu{a.nu}.npz"
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

# ---- 1. 정답 품질 점검 (표본 4개) ----
print("== 정답 품질 점검 (표본 4개) ==")
u0 = grf_1d(a.n_solve, 4, a.alpha, a.tau, a.sigma, rng=12345)
U = burgers(u0, a.nu, [a.t_end], cfl=a.cfl)[0]
U_fine_dt = burgers(u0, a.nu, [a.t_end], cfl=a.cfl / 4)[0]
print(f"  시간 오차   (dt 4배 줄인 풀이와 차이)      {np.abs(U - U_fine_dt).max():.1e}")
U2 = burgers(np.fft.irfft(np.fft.rfft(u0), 2 * a.n_solve) * 2, a.nu, [a.t_end], cfl=a.cfl)[0][:, ::2]
print(f"  공간 오차   (격자 2배, 같은 입력 함수와 차이) {np.abs(U - U2).max():.1e}")
try:
    ch = cole_hopf(u0, a.nu, a.t_end)
    print(f"  Cole-Hopf 정확해와 차이                     {np.abs(U - ch).max():.1e}")
except ValueError as e:
    print(f"  Cole-Hopf 생략: {e}")
print(f"  (비교) 출력 u 의 크기 max|u|                  {np.abs(U).max():.2f}")

# ---- 2. 데이터셋 ----
print(f"\n== 데이터셋 생성: 학습 {a.n_train}, 시험 {a.n_test}, 해상도 {a.n_solve} ==")
data, meta = make_dataset(a.n_train, a.n_test, a.nu, a.t_end, a.n_solve,
                          a.alpha, a.tau, a.sigma, a.seed, a.cfl)
save(out, data, meta)
print(f"\n저장: {out}  ({os.path.getsize(out) / 2**20:.1f} MB, {meta['wall_s']} s)")
