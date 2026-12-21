"""소자 단면 데이터셋: (도핑 지도, 게이트 전압, 게이트 위치) → 평형 전위 φ(x, y).

설계
- 매개변수를 무작위로 뽑아요 (아래 RANGES). 농도는 로그 균일, 나머지는 균일.
- 정답은 h_solve = 0.5 nm 격자에서 풀고, h = 1 nm 격자(52 × 97)로 솎아서 저장해요
  (12/19 Burgers 와 같은 원칙: 고해상도로 풀고 솎기. 1 nm 로 바로 풀면 반전층·n+ 영역에서 수십 mV 오차).
- 입력 채널 3 개 (h = 1 nm 격자):
    0: 도핑   sign(N) · log10(1 + |N| / 1e15)   (산화막은 0)
    1: 게이트 전압 V_g  (모든 점에 같은 값)
    2: 게이트 위치  (산화막 위 게이트 전극 노드 = 1, 나머지 0)
- 출력: φ (V), 진성 준위 기준 정전 전위
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nop.solvers.device2d import Geometry, boundary, doping_map, solve_device

RANGES = dict(N_A=(1e17, 1e18), N_SD=(1e19, 1e20), sigma_y=(3.0, 7.0), sigma_x=(2.0, 4.0),
              L_g=(30.0, 60.0), V_g=(-0.5, 1.2))
LOG_KEYS = ("N_A", "N_SD")
PARAM_KEYS = ("N_A", "N_SD", "sigma_y", "sigma_x", "L_g", "V_g")


def sample_params(n, rng, ranges=None):
    ranges = ranges or RANGES
    rng = np.random.default_rng(rng)
    out = {}
    for k in PARAM_KEYS:
        lo, hi = ranges[k]
        out[k] = 10 ** rng.uniform(np.log10(lo), np.log10(hi), n) if k in LOG_KEYS else rng.uniform(lo, hi, n)
    return [dict(zip(PARAM_KEYS, vals)) for vals in zip(*(out[k] for k in PARAM_KEYS))]


def encode_inputs(p, g):
    """매개변수 → 입력 채널 (ny, nx, 3), 저장 격자 g 위에서 해석적으로 계산."""
    N = doping_map(g, p["N_A"], p["N_SD"], p["sigma_y"], p["sigma_x"], p["L_g"])
    _, _, gate = boundary(g, N, p["V_g"], p["L_g"])
    dop = np.sign(N) * np.log10(1 + np.abs(N) / 1e15)
    return np.stack([dop, np.full(g.shape, p["V_g"]), gate.astype(float)], axis=-1)


def _solve_one(args):
    p, h_solve, h_save = args
    gf = Geometry(h=h_solve)
    phi = solve_device(g=gf, **p)
    s = int(round(h_save / h_solve))
    return phi[::s, ::s]


def make_device(n_train=1000, n_test=200, seed=0, h_solve=0.5, h_save=1.0, workers=2, ranges=None, log=print):
    g = Geometry(h=h_save)
    meta = dict(n_train=n_train, n_test=n_test, seed_train=seed, seed_test=seed + 1, h_solve=h_solve, h_save=h_save,
                grid=dict(Lx=g.Lx, Ly=g.Ly, t_ox=g.t_ox, shape=list(g.shape)), ranges=ranges or RANGES,
                channels=["doping sign*log10(1+|N|/1e15)", "V_g (V)", "gate mask"], output="phi (V)",
                solver="FV nonlinear Poisson, Boltzmann carriers, Newton (nop.solvers.device2d)")
    data = {}
    t0 = time.perf_counter()
    for split, n, s in [("train", n_train, seed), ("test", n_test, seed + 1)]:
        params = sample_params(n, s, ranges)
        X = np.stack([encode_inputs(p, g) for p in params]).astype(np.float32)
        Y = np.empty((n,) + g.shape, np.float32)
        jobs = [(p, h_solve, h_save) for p in params]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, phi in enumerate(ex.map(_solve_one, jobs, chunksize=4)):
                Y[i] = phi
                if log and (i + 1) % 100 == 0:
                    log(f"  [{split}] {i + 1}/{n}  ({time.perf_counter() - t0:.0f} s)")
        data[f"x_{split}"], data[f"y_{split}"] = X, Y
        data[f"params_{split}"] = np.array([[p[k] for k in PARAM_KEYS] for p in params])
    meta["wall_s"] = round(time.perf_counter() - t0, 1)
    meta["param_keys"] = list(PARAM_KEYS)
    return data, meta


def save(path, data, meta):
    np.savez_compressed(path, meta=json.dumps(meta, ensure_ascii=False), **data)


def load_device(path, channels=(0, 1, 2)):
    f = np.load(path)
    ch = list(channels)
    out = {k: f[k][..., ch] if k.startswith("x_") else f[k] for k in ["x_train", "y_train", "x_test", "y_test", "params_train", "params_test"]}
    out["meta"] = json.loads(str(f["meta"]))
    return out
