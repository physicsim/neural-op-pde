"""GRF 와 Burgers 데이터셋 테스트."""
import numpy as np

from nop.data.burgers_data import load_burgers, make_dataset, save
from nop.data.grf import covariance, grf_1d, mode_variance, pointwise_variance
from nop.solvers.spectral1d import cole_hopf


def test_grf_shape_mean_zero_reproducible():
    u = grf_1d(128, 5, rng=0)
    assert u.shape == (5, 128)
    assert np.abs(u.mean(axis=-1)).max() < 1e-12
    assert np.array_equal(u, grf_1d(128, 5, rng=0))
    assert not np.array_equal(u, grf_1d(128, 5, rng=1))


def test_grf_matches_theory():
    """표본 3000개의 점별 분산, 공분산, 모드 분산이 이론과 맞아야 해요 (통계 오차 범위 안)."""
    n = 256
    u = grf_1d(n, 3000, rng=2)
    assert abs(u.var() / pointwise_variance(n) - 1) < 0.05
    lag = n // 10
    emp = np.mean(u * np.roll(u, -lag, axis=-1))
    assert abs(emp - covariance(lag / n)) < 0.02
    c = np.fft.rfft(u, axis=-1) / n
    for m in [1, 3, 10]:
        assert abs(np.mean(np.abs(c[:, m]) ** 2) / mode_variance(m, 2.0, 5.0, 25.0) - 1) < 0.1


def test_burgers_dataset_roundtrip(tmp_path):
    data, meta = make_dataset(n_train=4, n_test=2, nu=0.05, n_solve=128, log=None)
    assert data["x_train"].shape == (4, 128) and data["y_test"].shape == (2, 128)
    assert data["x_train"].dtype == np.float32
    # 학습·시험은 다른 시드
    assert not np.allclose(data["x_train"][:2], data["x_test"])
    # 정답이 Cole-Hopf 와 맞는지 (float32 저장이라 1e-6 수준)
    ch = cole_hopf(data["x_train"].astype(float) - data["x_train"].astype(float).mean(-1, keepdims=True), 0.05, 1.0)
    assert np.abs(ch - data["y_train"]).max() < 1e-5
    path = tmp_path / "b.npz"
    save(path, data, meta)
    d = load_burgers(path, sub=4)
    assert d["x_train"].shape == (4, 32) and d["grid"].shape == (32,)
    assert d["meta"]["nu"] == 0.05
    assert np.array_equal(d["y_test"], data["y_test"][:, ::4])
