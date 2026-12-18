"""FNO 1D 테스트: 모양, 해상도 불변성, 파라미터 수, 작은 과적합."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from nop.models.fno import FNO1d, SpectralConv1d, count_params  # noqa: E402
from nop.train import rel_l2  # noqa: E402


def band_limited(n, n_modes=5, channels=3, seed=0):
    """낮은 모드 n_modes 개로만 된 함수를 격자 n 에서 샘플링 (B=2, C=channels, N=n)."""
    rng = np.random.default_rng(seed)
    x = np.arange(n) / n
    m = np.arange(1, n_modes + 1)
    a, b = rng.standard_normal((2, 2, channels, n_modes))
    v = (a[..., None] * np.sin(2 * np.pi * m[:, None] * x) + b[..., None] * np.cos(2 * np.pi * m[:, None] * x)).sum(-2)
    return torch.tensor(v, dtype=torch.float32)


def test_spectral_conv_shape():
    K = SpectralConv1d(3, 5, modes=8)
    assert K(torch.randn(2, 3, 64)).shape == (2, 5, 64)


def test_spectral_conv_resolution_invariant():
    """대역 제한된 함수면, 64 점에서 계산한 결과와 256 점에서 계산해 솎은 결과가 같아야 해요.
    파라미터가 격자가 아니라 푸리에 모드에 붙어 있다는 것의 직접 확인."""
    torch.manual_seed(0)
    K = SpectralConv1d(3, 4, modes=8)
    with torch.no_grad():
        lo = K(band_limited(64))
        hi = K(band_limited(256))
    assert torch.allclose(lo, hi[..., ::4], atol=1e-5)


def test_spectral_conv_drops_high_modes():
    """modes 보다 높은 모드만 있는 입력은 0 이 돼요 (모드 절단)."""
    K = SpectralConv1d(1, 1, modes=4)
    x = torch.arange(64) / 64
    v = torch.sin(2 * np.pi * 10 * x).view(1, 1, 64)
    with torch.no_grad():
        assert K(v).abs().max() < 1e-6


def test_fno_shapes_any_resolution():
    model = FNO1d(modes=8, width=16, n_layers=2)
    for n in [32, 128, 512]:
        assert model(torch.randn(3, n)).shape == (3, n)
    assert FNO1d(modes=8, width=16, in_channels=2, out_channels=3)(torch.randn(3, 64, 2)).shape == (3, 64, 3)


def test_param_count_formula():
    """파라미터 수 = 리프팅 + 층마다(스펙트럼 W*W*modes*2 + 점별 W*W+W) + 프로젝션. 격자 N 과 무관."""
    W, M, L, Pw = 16, 8, 3, 32
    model = FNO1d(modes=M, width=W, n_layers=L, proj_width=Pw)
    expect = (2 * W + W) + L * (W * W * M * 2 + W * W + W) + (W * Pw + Pw) + (Pw + 1)
    assert count_params(model) == expect


def test_rel_l2():
    y = torch.randn(4, 50)
    assert torch.allclose(rel_l2(y, y), torch.zeros(4))
    assert torch.allclose(rel_l2(2 * y, y), torch.ones(4))
    z = torch.randn(4, 50)
    assert torch.allclose(rel_l2(10 * z, 10 * y), rel_l2(z, y), atol=1e-6)     # 크기를 바꿔도 같음


def test_tiny_overfit():
    """표본 8개를 외울 수 있어야 해요 (학습 루프와 역전파가 연결돼 있다는 확인)."""
    torch.manual_seed(0)
    x = band_limited(64, channels=8).view(16, 64)[:8]
    y = torch.roll(x, 5, dims=-1) * 0.5                      # 간단한 선형 연산자: 이동 + 축소
    model = FNO1d(modes=8, width=16, n_layers=2)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        loss = rel_l2(model(x), y).mean()
        first = first if first is not None else loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.2 * first
