"""Darcy 솔버와 2D GRF 테스트."""
import numpy as np
import scipy.sparse.linalg as spla

from nop.data.darcy_data import load_darcy, make_darcy, save
from nop.data.grf2d import grf_2d_neumann, threshold
from nop.solvers.darcy import assemble, manufactured, solve


def test_manufactured_second_order():
    errs = []
    for n in [17, 33]:
        a, f, u = manufactured(n)
        errs.append(np.abs(solve(a, f) - u).max())
    assert 3.6 < errs[0] / errs[1] < 4.4


def test_matrix_symmetric_positive():
    a = threshold(grf_2d_neumann(12, 1, rng=0)[0])
    A = assemble(a, 1 / 11)
    assert abs(A - A.T).max() < 1e-12
    assert spla.eigsh(A, k=1, which="SA", return_eigenvectors=False)[0] > 0


def test_constant_coefficient_scaling():
    """a 를 c 배 하면 해는 1/c 배 (선형성 확인)."""
    a = threshold(grf_2d_neumann(21, 1, rng=1)[0])
    assert np.allclose(solve(3 * a), solve(a) / 3)


def test_grf2d_neumann_boundary():
    """cos 기저라 경계에서 법선 기울기가 0 에 가까워야 해요 (한쪽 차분이라 O(h) 오차)."""
    g = grf_2d_neumann(201, 4, n_modes=20, rng=2)
    dx = (g[:, 1, :] - g[:, 0, :]) / (1 / 200)
    assert np.abs(dx).max() < 0.05 * np.abs(np.diff(g, axis=1)).max() * 200


def test_darcy_dataset_roundtrip(tmp_path):
    data, meta = make_darcy(n_train=3, n_test=2, n_solve=21, log=None)
    assert data["x_train"].shape == (3, 21, 21)
    assert set(np.unique(data["x_train"])) <= {3.0, 12.0}
    assert np.all(data["y_train"][:, 0, :] == 0) and np.all(data["y_train"][:, :, -1] == 0)
    save(tmp_path / "d.npz", data, meta)
    d = load_darcy(tmp_path / "d.npz", sub=2)
    assert d["x_test"].shape == (2, 11, 11)
