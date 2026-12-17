"""환경 점검: 버전, CPU/GPU, FFT 일치, 행렬곱 속도.

사용법:  python scripts/check_env.py
Codespaces(CPU)와 Kaggle(GPU) 둘 다에서 돌려 결과를 notes/env_log.md 에 붙여 두세요.
"""
import os
import platform
import time

import numpy as np
import scipy


def line(name, value):
    print(f"{name:<22s} {value}")


def bench_matmul(torch, device, n=2048, reps=5):
    """n x n float32 행렬곱 속도 (GFLOP/s). GPU 는 비동기라 synchronize 를 꼭 해야 정확해요."""
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    for _ in range(2):                      # 웜업: 첫 호출은 초기화 비용이 섞여요
        a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / reps
    return 2 * n ** 3 / dt / 1e9, dt


def main():
    print("== 기본 ==")
    line("python", platform.python_version())
    line("numpy", np.__version__)
    line("scipy", scipy.__version__)
    line("CPU 논리 코어", os.cpu_count())

    try:
        import torch
    except ImportError:
        print("\n[!] torch 가 없어요. Codespaces 라면 아래를 실행하세요:")
        print("    pip install torch --index-url https://download.pytorch.org/whl/cpu")
        return

    line("torch", torch.__version__)
    line("torch 스레드", torch.get_num_threads())
    cuda = torch.cuda.is_available()
    line("CUDA 사용 가능", cuda)
    if cuda:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            line(f"GPU {i}", f"{p.name}, 메모리 {p.total_memory / 2**30:.1f} GB")

    print("\n== FFT 일치 (numpy vs torch) ==")
    x = np.random.default_rng(0).standard_normal(1024)
    ref = np.fft.rfft(x)
    for dev in ["cpu"] + (["cuda"] if cuda else []):
        got = torch.fft.rfft(torch.tensor(x, device=dev)).cpu().numpy()
        line(f"rfft 최대 차이 ({dev})", f"{np.abs(got - ref).max():.2e}  (float64, 1e-12 이하면 정상)")

    print("\n== 행렬곱 속도 (float32, 2048x2048) ==")
    for dev in ["cpu"] + (["cuda"] if cuda else []):
        gflops, dt = bench_matmul(torch, dev)
        line(dev, f"{gflops:8.1f} GFLOP/s  ({dt * 1000:.1f} ms/회)")

    print("\n점검 끝. 위 출력을 notes/env_log.md 에 붙여 두세요.")


if __name__ == "__main__":
    main()
