"""학습 루프의 안정화 옵션 테스트."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from nop.models.fno import FNO1d  # noqa: E402
from nop.train import evaluate, rel_l2, train  # noqa: E402


def test_floor_tames_tiny_outputs():
    """출력이 거의 0 인 표본은 바닥값이 없으면 상대 오차가 폭발하고, 있으면 유한해요."""
    true = torch.tensor([[1.0, 1.0], [1e-6, 1e-6]])
    pred = true + 0.01
    plain = rel_l2(pred, true)
    floored = rel_l2(pred, true, floor=0.1)
    assert plain[1] > 1000 and floored[1] < 0.2
    assert torch.allclose(floored[0], plain[0] * np.sqrt(2) / (np.sqrt(2) + 0.1))


def _tiny_data(n=40, N=32, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(N) / N
    a = rng.standard_normal((n, 3))
    X = (a[:, :1] * np.sin(2 * np.pi * x) + a[:, 1:2] * np.cos(2 * np.pi * x) + a[:, 2:] * np.sin(4 * np.pi * x)).astype(np.float32)
    Y = np.roll(X, 3, axis=-1) * 0.5
    return X, Y


def test_val_split_and_keep_best():
    X, Y = _tiny_data()
    torch.manual_seed(0)
    model = FNO1d(modes=4, width=8, n_layers=1)
    hist = train(model, X, Y, X[:5], Y[:5], epochs=15, batch_size=8, lr=3e-3, step_size=100,
                 device="cpu", log_every=5, val_frac=0.25, keep_best=True, log=None)
    assert hist["n_train_used"] == 30 and hist["n_val"] == 10
    assert 1 <= hist["best_epoch"] <= 15
    # 되돌린 가중치의 검증 오차 = 기록된 최솟값
    val_now = float(np.mean(evaluate(model, X[30:], Y[30:], "cpu")))
    assert abs(val_now - hist["best_val_rel_l2"]) < 1e-6


def test_keep_best_requires_val():
    X, Y = _tiny_data(n=8)
    with pytest.raises(ValueError):
        train(FNO1d(modes=4, width=8, n_layers=1), X, Y, X, Y, epochs=1, device="cpu", keep_best=True, log=None)
