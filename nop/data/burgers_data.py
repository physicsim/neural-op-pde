"""Burgers 데이터셋: 초기조건 u0(x) → 시간 T 뒤의 u(x, T).

설계
- 입력 함수: GRF (평균 0), 격자 n_solve 위에서 정의 → 모드 |m| < n_solve/2 로 대역 제한된 함수
- 정답: 같은 격자 n_solve 에서 스펙트럼 솔버로 풀기
- 저장: float32, 해상도 n_solve 그대로. 더 낮은 해상도는 불러올 때 솎아 내요 (load_burgers 의 sub)
- 학습·시험은 서로 다른 난수 시드 → 겹치지 않는 독립 표본
"""
import json
import time

import numpy as np

from nop.data.grf import grf_1d
from nop.solvers.spectral1d import burgers, grid


def solve_in_chunks(u0, nu, t_end, cfl, chunk=100, log=None):
    """배치를 나눠 풀어요. dt 는 묶음 안의 max|u| 로 정해지니 작게 나누면 묶음마다 dt 가 커져 조금 빨라요."""
    out = np.empty_like(u0)
    steps = 0
    t0 = time.perf_counter()
    for i in range(0, len(u0), chunk):
        U, s = burgers(u0[i:i + chunk], nu, [t_end], cfl=cfl, return_steps=True)
        out[i:i + chunk] = U[0]
        steps += s
        if log:
            log(f"  {min(i + chunk, len(u0))}/{len(u0)}  ({time.perf_counter() - t0:.0f} s)")
    return out, steps


def make_dataset(n_train=1000, n_test=200, nu=0.1, t_end=1.0, n_solve=1024,
                 alpha=2.0, tau=5.0, sigma=25.0, seed=0, cfl=0.8, log=print):
    meta = dict(n_train=n_train, n_test=n_test, nu=nu, t_end=t_end, n_solve=n_solve,
                grf=dict(alpha=alpha, tau=tau, sigma=sigma), seed_train=seed, seed_test=seed + 1, cfl=cfl,
                solver="IF-RK4 spectral, 2/3 dealiasing (nop.solvers.spectral1d.burgers)")
    data = {}
    t0 = time.perf_counter()
    for split, n, s in [("train", n_train, seed), ("test", n_test, seed + 1)]:
        if log:
            log(f"[{split}] GRF {n}개 생성, 풀이 시작")
        u0 = grf_1d(n_solve, n, alpha, tau, sigma, rng=s)
        u1, steps = solve_in_chunks(u0, nu, t_end, cfl, log=log)
        data[f"x_{split}"] = u0.astype(np.float32)
        data[f"y_{split}"] = u1.astype(np.float32)
        meta[f"steps_{split}"] = steps
    meta["wall_s"] = round(time.perf_counter() - t0, 1)
    return data, meta


def save(path, data, meta):
    np.savez_compressed(path, meta=json.dumps(meta, ensure_ascii=False), **data)


def load_burgers(path, sub=1):
    """sub: 솎아 내는 간격. n_solve=1024 에서 sub=4 면 256 점.
    반환: dict(x_train, y_train, x_test, y_test, grid, meta)"""
    f = np.load(path)
    out = {k: f[k][:, ::sub] for k in ["x_train", "y_train", "x_test", "y_test"]}
    out["meta"] = json.loads(str(f["meta"]))
    out["grid"] = grid(out["meta"]["n_solve"])[::sub]
    return out
