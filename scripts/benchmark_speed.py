"""12/28: 수치 솔버 vs FNO 속도·오차 비교 (공정하게 재기).

공정하게 재는 규칙
  1. 웜업: 처음 몇 번은 버림 (메모리 할당, cuDNN/FFT 계획 만들기, 캐시 때문에 느림)
  2. GPU 는 비동기: 시간을 재기 전후로 torch.cuda.synchronize() 를 해야 실제 계산 시간이 잡혀요
  3. 배치 1 (한 개 지연 시간) 과 큰 배치 (표본당 처리량) 를 따로 보고
  4. 같은 오차끼리 비교: 솔버를 성기게 돌려 FNO 와 비슷한 오차가 되게 한 경우("같은 정확도")도 재요
  5. 솔버는 CPU (numpy/scipy), FNO 는 CPU 와 GPU 둘 다 — 하드웨어를 표에 꼭 적어요

사용법
  python scripts/benchmark_speed.py --burgers-run results/nu0.01_s128 --device-run results/device_all
결과: results/benchmark.md, results/benchmark.json
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.data.burgers_data import load_burgers  # noqa: E402
from nop.data.device_data import PARAM_KEYS, load_device  # noqa: E402
from nop.models.fno import FNO1d  # noqa: E402
from nop.solvers.device2d import Geometry, solve_device  # noqa: E402
from nop.solvers.spectral1d import burgers  # noqa: E402


def timeit(fn, repeats=5, warmup=2, cuda=False):
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    if cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeats


def fno_timings(model, X, devices, batches=(1, 100), repeats=20):
    rows = []
    for dev in devices:
        m = model.to(dev).eval()
        for b in batches:
            xb = torch.as_tensor(X[:b], device=dev)
            with torch.no_grad():
                t = timeit(lambda: m(xb), repeats=repeats, warmup=3, cuda=(dev == "cuda"))
            rows.append(dict(method="FNO", hw=dev, batch=b, ms_per_sample=1e3 * t / b))
    return rows


def rel_l2(P, Y):
    return float(np.mean(np.linalg.norm((P - Y).reshape(len(Y), -1), axis=1) / np.linalg.norm(Y.reshape(len(Y), -1), axis=1)))


def fourier_resample(u, n):
    N = u.shape[-1]
    uh = np.fft.rfft(u, axis=-1)[..., : n // 2 + 1].copy()
    uh[..., -1] = 0
    return np.fft.irfft(uh, n, axis=-1) * n / N


def bench_burgers(run, devices, n_eval=100):
    c = json.load(open(os.path.join(run, "config.json")))
    model = FNO1d(modes=c["modes"], width=c["width"], n_layers=c["layers"], use_grid=not c.get("no_grid", False))
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location="cpu"))
    d = load_burgers(c["data"], sub=1)
    meta = d["meta"]
    X, Y = d["x_test"][:n_eval].astype(float), d["y_test"][:n_eval].astype(float)
    sub = c["sub"]
    rows = []
    # 솔버: 기준 해상도와 더 성긴 해상도들 (배치로 풀어 표본당 시간)
    for N in [meta["n_solve"], 256, 128, 64, 32]:
        s = meta["n_solve"] // N
        x0 = X if N == meta["n_solve"] else fourier_resample(X, N)
        t = timeit(lambda: burgers(x0, meta["nu"], [meta["t_end"]], cfl=meta["cfl"]), repeats=1, warmup=0)
        P = burgers(x0, meta["nu"], [meta["t_end"]], cfl=meta["cfl"])[0]
        t1 = timeit(lambda: burgers(x0[:1], meta["nu"], [meta["t_end"]], cfl=meta["cfl"]), repeats=3, warmup=1)
        err = rel_l2(P, Y[:, ::s])                     # 같은 점들에서 정답과 비교
        rows.append(dict(method=f"solver N={N}", hw="cpu", batch=n_eval, ms_per_sample=1e3 * t / n_eval, rel_l2=err))
        rows.append(dict(method=f"solver N={N}", hw="cpu", batch=1, ms_per_sample=1e3 * t1, rel_l2=err))
    Xs = d["x_test"][:n_eval, ::sub]
    model.eval()
    with torch.no_grad():
        P = model(torch.as_tensor(Xs)).numpy()
    err = rel_l2(P, d["y_test"][:n_eval, ::sub].astype(float))
    for r in fno_timings(model, Xs, devices, batches=(1, n_eval)):
        r["rel_l2"] = err
        r["method"] = f"FNO (N={Xs.shape[-1]})"
        rows.append(r)
    return rows


def bench_device(run, devices, n_eval=20):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train_device import build_model
    c = json.load(open(os.path.join(run, "config.json")))
    model = build_model(c)
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location="cpu"))
    d = load_device(c["data"], channels=c["channels"])
    X, Y = d["x_test"][:n_eval], d["y_test"][:n_eval]
    params = [dict(zip(PARAM_KEYS, p)) for p in d["params_test"][:n_eval]]
    rows = []
    for h in [0.5, 1.0]:
        g = Geometry(h=h)
        s = int(round(1 / h))
        t0 = time.perf_counter()
        P = np.stack([solve_device(g=g, **p)[::s, ::s] for p in params])
        t = (time.perf_counter() - t0) / n_eval
        rms = 1e3 * np.sqrt(((P - Y) ** 2).mean(axis=(1, 2))).mean()
        rows.append(dict(method=f"Newton solver h={h} nm" + (" (정답)" if h == 0.5 else ""), hw="cpu", batch=1,
                         ms_per_sample=1e3 * t, rms_mV=float(rms), rel_l2=rel_l2(P, Y)))
    model.eval()
    with torch.no_grad():
        P = model(torch.as_tensor(X)).numpy()
    rms = 1e3 * np.sqrt(((P - Y) ** 2).mean(axis=(1, 2))).mean()
    for r in fno_timings(model, X, devices, batches=(1, n_eval)):
        r.update(rms_mV=float(rms), rel_l2=rel_l2(P, Y), method="FNO 2D")
        rows.append(r)
    return rows


def table(rows, err_key, err_fmt):
    lines = ["| 방법 | 장치 | 배치 | 표본당 시간 (ms) | 오차 |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['hw']} | {r['batch']} | {r['ms_per_sample']:.3g} | {err_fmt(r[err_key])} |")
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--burgers-run")
    p.add_argument("--device-run")
    a = p.parse_args()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    hw = dict(cpu=platform.processor() or platform.machine(), cpu_threads=torch.get_num_threads(),
              gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    out = {"hardware": hw}
    md = [f"# 속도·오차 비교\n\n하드웨어: CPU 스레드 {hw['cpu_threads']}, GPU {hw['gpu'] or '없음'}\n"]
    if a.burgers_run:
        rows = bench_burgers(a.burgers_run, devices)
        out["burgers"] = rows
        md.append("## Burgers (시험 표본, 상대 L2 오차)\n\n" + table(rows, "rel_l2", lambda v: f"{100 * v:.3g} %"))
    if a.device_run:
        rows = bench_device(a.device_run, devices)
        out["device"] = rows
        md.append("## 소자 단면 (전위 RMS 오차)\n\n" + table(rows, "rms_mV", lambda v: f"{v:.2f} mV"))
    text = "\n\n".join(md) + "\n"
    print(text)
    os.makedirs("results", exist_ok=True)
    open("results/benchmark.md", "w").write(text)
    json.dump(out, open("results/benchmark.json", "w"), indent=1, ensure_ascii=False)
    print("저장: results/benchmark.md, results/benchmark.json")
