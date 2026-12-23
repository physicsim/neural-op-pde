"""1/1–1/6: 물리 잔차, 뉴턴 오차 추정, 초기값 가속, 분포 밖 세트."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from nop.data.device_data import OOD_SETS, PARAM_KEYS, RANGES, physics_arrays, sample_params  # noqa: E402
from nop.physics import DeviceResidual, bc_mv, newton_correction_mv, residual_mv  # noqa: E402
from nop.solvers.device2d import Geometry, solve_device  # noqa: E402

P = dict(N_A=5e17, N_SD=3e19, sigma_y=5.0, sigma_x=3.0, L_g=40.0, V_g=0.7)


@pytest.fixture(scope="module")
def solved():
    g = Geometry()
    phi = solve_device(g=g, **P)
    pa = physics_arrays(np.array([[P[k] for k in PARAM_KEYS]]), g)
    return g, phi, pa


def T(a, dt=torch.float32):
    return torch.tensor(a, dtype=dt)


def test_residual_zero_on_own_solution(solved):
    """torch 잔차가 솔버와 같은 이산화인지: 같은 격자에서 푼 해의 잔차와 경계 오차는 0 이어야 해요."""
    g, phi, pa = solved
    r = residual_mv(DeviceResidual(g), T(phi[None]), T(pa["N"]), torch.tensor(pa["unk"]))
    b = bc_mv(T(phi[None]), T(pa["bc"]), torch.tensor(pa["unk"]))
    assert r.item() < 1e-3 and b.item() < 1e-3


def test_jacobi_residual_underestimates_smooth_error(solved):
    """야코비 잔차의 약점: 넓게 퍼진 20 mV 오차를 넣어도 잔차는 그보다 훨씬 작게 나와요 (노드 하나만 보니까).
    그래서 오차 추정에는 뉴턴 한 걸음(아래 테스트)을 써요."""
    g, phi, pa = solved
    bump = 0.02 * np.exp(-((g.X - 48) ** 2 + (g.Y - 10) ** 2) / 50) * g.semi
    r = residual_mv(DeviceResidual(g), T((phi + bump)[None]), T(pa["N"]), torch.tensor(pa["unk"])).item()
    assert 0 < r < 2.0


def test_newton_step_recovers_error(solved):
    """해에 매끈한 오차를 더하면, 뉴턴 한 걸음 보정량이 그 오차를 거의 그대로 되돌려야 해요."""
    g, phi, pa = solved
    bump = 0.005 * np.exp(-((g.X - 48) ** 2 + (g.Y - 15) ** 2) / 200) * g.semi
    est, delta = newton_correction_mv(phi + bump, [P[k] for k in PARAM_KEYS], g)
    unk = pa["unk"][0]
    assert np.abs(delta[unk] + bump[unk]).max() < 1e-4 * 1 + 0.05 * np.abs(bump).max()
    assert est > 0


def test_warm_start_from_solution_is_instant():
    g = Geometry()
    phi = solve_device(g=g, **P)
    _, info = solve_device(g=g, init_phi=phi, return_info=True, **P)
    assert len(info["newton"]) <= 2


def test_ood_sets_are_valid():
    for name, override in OOD_SETS.items():
        rng = dict(RANGES, **override)
        assert all(lo < hi for lo, hi in rng.values()), name
        prm = sample_params(2, 0, rng)
        assert all(prm[0]["L_g"] < 80 for _ in [0])


def test_extra_loss_hook_called():
    from nop.models.fno import FNO1d
    from nop.train import train
    x = np.random.default_rng(0).standard_normal((12, 32)).astype(np.float32)
    calls = []

    def extra(pred, idx):
        calls.append(len(idx))
        return 0.0 * pred.sum()
    train(FNO1d(modes=4, width=8, n_layers=1), x, x, x[:2], x[:2], epochs=1, batch_size=6, device="cpu", log=None,
          extra_loss=extra)
    assert sum(calls) == 12
