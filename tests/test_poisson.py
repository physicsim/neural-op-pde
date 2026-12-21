"""비선형 포아송 (1D pn, 2D 소자) 솔버 테스트."""
import numpy as np
import pytest

from nop.data.device_data import encode_inputs, sample_params
from nop.solvers.device2d import Geometry, boundary, doping_map, solve_device
from nop.solvers.poisson import EPS_OX, EPS_SI, K_NM, NI, VT, debye_length_nm, depletion_approx, neutral_psi, solve_pn_1d


def test_constants():
    assert abs(VT - 0.025852) < 1e-5
    assert abs(debye_length_nm(1e18) - 4.09) < 0.02


def test_neutral_psi_is_charge_neutral():
    for N in [-1e18, -1e15, 0.0, 1e16, 1e20]:
        psi = neutral_psi(N)
        assert abs(NI * np.exp(-psi) - NI * np.exp(psi) + N) < 1e-9 * max(abs(N), NI)


def test_pn_builtin_voltage_and_field():
    """V_bi 는 정확히, 대칭 접합의 최대 전기장은 공핍 근사(kT 보정)와 0.5 % 안에서 맞아야 해요."""
    x, phi, hist = solve_pn_1d(1e17, 1e17, L=400, n=2001)
    d = depletion_approx(1e17, 1e17, x, 200)
    assert abs((phi[-1] - phi[0]) - d["V_bi"]) < 1e-9
    E = -np.diff(phi) / np.diff(x * 1e-7)
    assert abs(np.abs(E).max() / d["E_max"] - 1) < 5e-3
    assert hist[-1][2] < 1e-10                        # 뉴턴 수렴


def test_pn_second_order():
    ref_x, ref_phi, _ = solve_pn_1d(1e17, 1e17, L=400, n=3201)
    e = []
    for n in [201, 401]:
        x, phi, _ = solve_pn_1d(1e17, 1e17, L=400, n=n)
        e.append(np.abs(phi - np.interp(x, ref_x, ref_phi)).max())
    assert 3.5 < e[0] / e[1] < 4.5


def test_mos_gauss_law_depletion():
    """게이트가 위 전체, 소스·드레인 없는 MOS 커패시터: 산화막 쪽 ε E 와 실리콘 쪽 정확한 제1적분이 같아야 해요."""
    h = 0.5
    g = Geometry(Lx=2 * h, Ly=200, t_ox=3, h=h, contact_gap=1e9)
    phi = solve_device(N_A=5e17, N_SD=0, L_g=g.Lx, V_g=-0.5, g=g)[:, 1] / VT
    j0 = int(np.argmin(abs(g.y)))
    ps, pb, pg = phi[j0], phi[-1], phi[0]
    integ = -5e17 * (ps - pb) - NI * (np.exp(-ps) - np.exp(-pb)) - NI * (np.exp(ps) - np.exp(pb))
    e_si = np.sign(ps - pb) * np.sqrt(-2 * K_NM / 1e18 / EPS_SI * integ) * EPS_SI
    e_ox = EPS_OX * (pg - ps) / 3
    assert abs(e_ox / e_si - 1) < 1e-4


def test_device_geometry_and_boundary():
    g = Geometry()
    assert g.shape == (52, 97)
    assert np.isclose(g.semi_frac[3, 10], 0.5) and np.isclose(g.semi_frac[10, 10], 1.0) and g.semi_frac[1, 10] == 0
    N = doping_map(g, 5e17, 1e20, 5, 3, 40)
    assert N[3, 0] > 1e19 and N[3, 48] < 0 and N[-1, 48] == -5e17 and np.all(N[:3] == 0)
    dm, val, gate = boundary(g, N, 0.5, 40)
    assert gate.sum() == 41 and dm[-1].all()


def test_device_solution_sane():
    phi = solve_device(V_g=0.5, g=Geometry(h=1.0))
    assert np.all(np.isfinite(phi))
    assert abs(phi[-1, 48] - VT * neutral_psi(-5e17)) < 1e-9          # 기판 접촉 = 중성 전위
    assert phi[3, 5] > 0.5 and phi[-1, 48] < -0.4                      # n+ 소스는 양, p 기판은 음


def test_device_inputs_encoding():
    g = Geometry()
    p = sample_params(1, 0)[0]
    X = encode_inputs(p, g)
    assert X.shape == (52, 97, 3)
    assert np.allclose(X[..., 1], p["V_g"]) and X[..., 2].sum() > 0 and np.all(X[:3, :, 0] == 0)
