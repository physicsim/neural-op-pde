"""1D 스펙트럼 솔버 검증: 해석해와 비교."""
import numpy as np
import pytest

from nop.solvers.spectral1d import (burgers, burgers_rk4_plain, cole_hopf, derivative,
                                    grid, heat)


def test_derivative_sin_exact():
    x = grid(32)
    assert np.allclose(derivative(np.sin(2 * np.pi * 3 * x)), 6 * np.pi * np.cos(6 * np.pi * x), atol=1e-11)
    assert np.allclose(derivative(np.sin(2 * np.pi * x), 2), -(2 * np.pi) ** 2 * np.sin(2 * np.pi * x), atol=1e-9)


def test_derivative_spectral_convergence():
    """매끈한 주기 함수 exp(sin): 점을 두 배로 늘리면 오차가 '지수적으로' 떨어져요."""
    errs = []
    for n in [8, 16, 32]:
        x = grid(n)
        f = np.exp(np.sin(2 * np.pi * x))
        exact = 2 * np.pi * np.cos(2 * np.pi * x) * f
        errs.append(np.abs(derivative(f) - exact).max())
    assert errs[1] < errs[0] / 100 and errs[2] < 1e-10


def test_heat_single_mode():
    x = grid(64)
    nu, t = 0.05, 0.3
    u = heat(np.sin(2 * np.pi * 2 * x), nu, t)
    assert np.allclose(u, np.exp(-nu * (4 * np.pi) ** 2 * t) * np.sin(4 * np.pi * x), atol=1e-14)


@pytest.mark.parametrize("nu,n,tol", [(0.1, 256, 1e-9), (0.01, 1024, 1e-6)])
def test_burgers_vs_cole_hopf(nu, n, tol):
    x = grid(n)
    u0 = np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)
    times = [0.1, 0.3]
    U = burgers(u0, nu, times)
    for i, t in enumerate(times):
        assert np.abs(U[i] - cole_hopf(u0, nu, t)).max() < tol


def test_burgers_fourth_order_in_time():
    """dt 를 반으로 줄이면 오차가 약 16배(2^4) 줄어야 RK4 예요."""
    x = grid(256)
    u0 = np.sin(2 * np.pi * x)
    ref = cole_hopf(u0, 0.1, 0.5)
    e1 = np.abs(burgers(u0, 0.1, [0.5], cfl=2.0)[0] - ref).max()
    e2 = np.abs(burgers(u0, 0.1, [0.5], cfl=1.0)[0] - ref).max()
    assert 10 < e1 / e2 < 25


def test_burgers_conserves_mean():
    rng = np.random.default_rng(0)
    u0 = rng.standard_normal(128) * 0.3 + 0.2
    U = burgers(u0, 0.05, [1.0])
    assert abs(U[0].mean() - u0.mean()) < 1e-12


def test_burgers_batch_equals_single():
    rng = np.random.default_rng(1)
    x = grid(128)
    m = np.arange(1, 6)
    a, b = rng.standard_normal((2, 3, 5)) / m           # 매끈한 무작위 초기조건 (낮은 모드 5개)
    u0 = (a[..., None] * np.sin(2 * np.pi * m[:, None] * x) + b[..., None] * np.cos(2 * np.pi * m[:, None] * x)).sum(1)
    Ub = burgers(u0, 0.1, [0.5])[0]
    # 배치는 dt 를 전체 max|u| 로 정하니 개별 풀이와 dt 가 달라요 → 오차 범위 안에서 같으면 됨
    for b in range(3):
        assert np.abs(Ub[b] - burgers(u0[b], 0.1, [0.5])[0]).max() < 1e-8


def test_integrating_factor_beats_plain_rk4_stability():
    """적분인자 없이 확산까지 RK4 로 풀면, IF-RK4 가 쓰는 dt 에서 터져요."""
    x = grid(256)
    u0 = np.sin(2 * np.pi * x)
    dt_if = 0.5 / 256          # IF-RK4 가 cfl=0.5 에서 쓰는 dt
    assert burgers_rk4_plain(u0, 0.1, 0.05, dt_if) is None
    assert np.all(np.isfinite(burgers(u0, 0.1, [0.05])))
