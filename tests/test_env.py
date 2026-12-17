"""환경 테스트. 내일(12/18) 스펙트럼 미분 솔버의 맛보기도 겸해요."""
import numpy as np
import pytest


def test_spectral_derivative_numpy():
    """주기 함수 sin(x) 를 FFT 로 미분하면 cos(x) 가 기계 정밀도로 나와야 해요.
    방법: u(x) → û(k) → i k û(k) → 역변환."""
    n = 64
    x = 2 * np.pi * np.arange(n) / n
    u = np.sin(3 * x)
    k = np.fft.rfftfreq(n, d=1 / n)            # 정수 파수 0, 1, ..., n/2
    du = np.fft.irfft(1j * k * np.fft.rfft(u), n)
    assert np.allclose(du, 3 * np.cos(3 * x), atol=1e-12)


def test_torch_fft_roundtrip():
    torch = pytest.importorskip("torch")
    x = torch.randn(4, 3, 256, dtype=torch.float64)     # (배치, 채널, 격자) — FNO 의 텐서 모양
    y = torch.fft.irfft(torch.fft.rfft(x, dim=-1), n=256, dim=-1)
    assert torch.allclose(x, y, atol=1e-12)


def test_torch_matches_numpy_fft():
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(1).standard_normal(128)
    assert np.allclose(torch.fft.rfft(torch.tensor(x)).numpy(), np.fft.rfft(x), atol=1e-12)
