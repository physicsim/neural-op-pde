"""2D Darcy 데이터셋: 계수장 a(x, y) → 해 u(x, y)   (f = 1, 경계 u = 0).

FNO 논문 설정을 따르되 해상도만 줄였어요 (논문 421 → 여기 161; 솎아서 81, 41 로 써요).
"""
import json
import time

import numpy as np

from nop.data.grf2d import grf_2d_neumann, threshold
from nop.solvers.darcy import solve


def make_darcy(n_train=1000, n_test=200, n_solve=161, alpha=2.0, tau=3.0, high=12.0, low=3.0,
               seed=0, log=print):
    meta = dict(n_train=n_train, n_test=n_test, n_solve=n_solve, f=1.0, boundary="u=0 (Dirichlet)",
                grf=dict(alpha=alpha, tau=tau, bc="Neumann"), threshold=dict(high=high, low=low),
                seed_train=seed, seed_test=seed + 1,
                solver="5-point FD, harmonic-mean face coefficients, scipy spsolve (nop.solvers.darcy)")
    data = {}
    t0 = time.perf_counter()
    for split, n, s in [("train", n_train, seed), ("test", n_test, seed + 1)]:
        a = threshold(grf_2d_neumann(n_solve, n, alpha, tau, rng=s), high, low)
        u = np.empty_like(a)
        for i in range(n):
            u[i] = solve(a[i])
            if log and (i + 1) % 100 == 0:
                log(f"  [{split}] {i + 1}/{n}  ({time.perf_counter() - t0:.0f} s)")
        data[f"x_{split}"] = a.astype(np.float32)
        data[f"y_{split}"] = u.astype(np.float32)
    meta["wall_s"] = round(time.perf_counter() - t0, 1)
    return data, meta


def save(path, data, meta):
    np.savez_compressed(path, meta=json.dumps(meta, ensure_ascii=False), **data)


def load_darcy(path, sub=1):
    """sub: 솎는 간격. 161 에서 sub=2 → 81, sub=4 → 41 (경계 점 포함이라 (n-1)/sub + 1)."""
    f = np.load(path)
    out = {k: f[k][:, ::sub, ::sub] for k in ["x_train", "y_train", "x_test", "y_test"]}
    out["meta"] = json.loads(str(f["meta"]))
    return out
