"""FNO 2D, 정규화 래퍼, DeepONet, 해상도 바꾸기 테스트."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from nop.models.deeponet import DeepONet1d  # noqa: E402
from nop.models.fno import FNO2d, Normalized, SpectralConv2d  # noqa: E402


def test_fno2d_shapes():
    m = FNO2d(modes=6, width=8, n_layers=2, padding=4)
    for n in [16, 33]:
        assert m(torch.randn(2, n, n)).shape == (2, n, n)


def test_spectral_conv2d_resolution_invariant():
    torch.manual_seed(0)
    K = SpectralConv2d(2, 3, 4, 4)
    def field(n):
        x = torch.arange(n) / n
        X, Y = torch.meshgrid(x, x, indexing="ij")
        f = torch.sin(2 * np.pi * X) * torch.cos(4 * np.pi * Y) + torch.cos(2 * np.pi * 3 * X - 2 * np.pi * Y)
        return torch.stack([f, f.T]).unsqueeze(0).float()
    with torch.no_grad():
        lo, hi = K(field(16)), K(field(64))
    assert torch.allclose(lo, hi[..., ::4, ::4], atol=1e-5)


def test_normalized_wrapper_saves_constants():
    m = Normalized(FNO2d(modes=4, width=8, n_layers=1), 7.5, 4.5, 0.01)
    sd = m.state_dict()
    assert float(sd["x_mean"]) == 7.5 and float(sd["y_std"]) == pytest.approx(0.01)


def test_deeponet_shapes_and_sensor_check():
    d = DeepONet1d(64, p=16, width=32, depth=2)
    assert d(torch.randn(5, 64)).shape == (5, 64)
    assert d(torch.randn(5, 64), torch.rand(200)).shape == (5, 200)    # 출력은 아무 점에서나
    with pytest.raises(ValueError):
        d(torch.randn(5, 128))                                           # 입력 해상도는 고정


def test_deeponet_periodic_output():
    d = DeepONet1d(32, p=8, width=16, depth=2, periodic_features=3)
    a = torch.randn(2, 32)
    with torch.no_grad():
        out = d(a, torch.tensor([0.0, 1.0]))
    assert torch.allclose(out[:, 0], out[:, 1], atol=1e-5)


def test_fourier_resample_band_limited():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from eval_resolution import fourier_resample
    x = np.arange(256) / 256
    u = (np.sin(2 * np.pi * 3 * x) + 0.5 * np.cos(2 * np.pi * 7 * x))[None].astype(np.float32)
    xs = np.arange(32) / 32
    expect = np.sin(2 * np.pi * 3 * xs) + 0.5 * np.cos(2 * np.pi * 7 * xs)
    assert np.allclose(fourier_resample(u, 32)[0], expect, atol=1e-5)
