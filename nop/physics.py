"""소자 문제의 물리 잔차 (1/2): 예측한 전위가 비선형 포아송 방정식을 얼마나 어기는지.

솔버(nop.solvers.device2d)와 같은 유한 부피 이산화를 torch 로 다시 써요.
  F_i = Σ_변 c_e (ψ_j − ψ_i)  +  K · (실리콘 부피)_i · (N_i − 2 n_i sinh ψ_i)      (ψ = φ / V_T)
F 를 그대로 쓰면 n+ 영역(지수 항이 큼)이 전부를 지배해요. 그래서 노드마다 야코비안 대각 크기로 나눠요.
  r_i = F_i / D_i,  D_i = Σ_변 c_e + K · (실리콘 부피)_i · 2 n_i cosh ψ_i
r_i 는 "그 노드 하나만 고친다면 ψ 를 얼마나 바꿔야 하나" (야코비 한 걸음) 이고 단위가 V_T 예요. × V_T 하면 mV.
디리클레 노드(게이트·접촉)는 잔차 대신 경계 오차 ψ − ψ_BC 로 따로 봐요.
"""
import numpy as np
import torch

from nop.solvers.device2d import Geometry
from nop.solvers.poisson import K_NM, NI, VT


class DeviceResidual(torch.nn.Module):
    def __init__(self, g=None):
        super().__init__()
        g = g or Geometry()
        ce = g.cell_eps
        ny, nx = g.shape
        ch = np.zeros((ny, nx - 1)); ch[1:] += 0.5 * ce; ch[:-1] += 0.5 * ce        # 가로 변
        cv = np.zeros((ny - 1, nx)); cv[:, 1:] += 0.5 * ce; cv[:, :-1] += 0.5 * ce   # 세로 변
        h2 = g.h ** 2
        self.register_buffer("ch", torch.tensor(ch / h2, dtype=torch.float32))
        self.register_buffer("cv", torch.tensor(cv / h2, dtype=torch.float32))
        diag = np.zeros((ny, nx)); diag[:, :-1] += ch; diag[:, 1:] += ch; diag[:-1, :] += cv; diag[1:, :] += cv
        self.register_buffer("diag", torch.tensor(diag / h2, dtype=torch.float32))
        self.register_buffer("semi", torch.tensor(g.semi_frac * K_NM / 1e18, dtype=torch.float32))

    def forward(self, phi, N, unk):
        """phi (B,ny,nx) V, N (B,ny,nx) cm^-3, unk (B,ny,nx) bool → 정규화 잔차 r (B,ny,nx), 디리클레 노드는 0."""
        psi = phi / VT
        fh = self.ch * (psi[:, :, 1:] - psi[:, :, :-1])
        fv = self.cv * (psi[:, 1:, :] - psi[:, :-1, :])
        lap = torch.zeros_like(psi)
        lap[:, :, :-1] += fh; lap[:, :, 1:] -= fh
        lap[:, :-1, :] += fv; lap[:, 1:, :] -= fv
        psi_c = psi.clamp(-60, 60)                                   # 학습 초기의 엉뚱한 값에서 넘침 방지
        charge = self.semi * (N - 2 * NI * torch.sinh(psi_c))
        D = self.diag + self.semi * 2 * NI * torch.cosh(psi_c)
        return torch.where(unk, (lap + charge) / D, torch.zeros_like(psi))


def residual_mv(res_module, phi, N, unk):
    """표본별 잔차 RMS (mV): 미지수 노드에서의 r × V_T."""
    r = res_module(phi, N, unk)
    cnt = unk.flatten(1).sum(1).clamp(min=1)
    return 1e3 * VT * torch.sqrt((r ** 2).flatten(1).sum(1) / cnt)


def bc_mv(phi, bc, unk):
    """표본별 경계 오차 RMS (mV): 디리클레 노드에서 φ − φ_BC."""
    d = torch.where(~unk, phi - bc * VT, torch.zeros_like(phi))
    cnt = (~unk).flatten(1).sum(1).clamp(min=1)
    return 1e3 * torch.sqrt((d ** 2).flatten(1).sum(1) / cnt)


def newton_correction_mv(phi_pred, params, g=None):
    """뉴턴 한 걸음 오차 추정 (CPU, 표본 하나): J δ = −F 를 풀어 δ 의 RMS (mV) 와 δ 지도를 돌려줘요.
    뉴턴법은 해 근처에서 2 차 수렴하니, 예측이 정답에 가까우면 δ ≈ (1 nm 격자 해 − 예측).
    정답 없이 계산되는 오차 추정량이에요. (야코비 잔차 r 은 노드 하나만 보니 넓게 퍼진 오차를 과소평가해요)"""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    from nop.data.device_data import PARAM_KEYS
    from nop.solvers.device2d import assemble, boundary, doping_map

    g = g or Geometry()
    p = dict(zip(PARAM_KEYS, params))
    N = doping_map(g, p["N_A"], p["N_SD"], p["sigma_y"], p["sigma_x"], p["L_g"])
    dm, val, _ = boundary(g, N, p["V_g"], p["L_g"])
    A, rhs, _ = assemble(g, dm, val)
    unk = ~dm
    psi = (np.asarray(phi_pred, dtype=float) / VT)[unk]
    c = K_NM / 1e18 * g.semi_frac[unk]
    psi_c = np.clip(psi, -60, 60)
    F = A @ psi + c * (N[unk] - 2 * NI * np.sinh(psi_c)) + rhs
    J = A - sp.diags(c * 2 * NI * np.cosh(psi_c))
    delta = spla.spsolve(J.tocsc(), -F)
    full = np.zeros(g.shape)
    full[unk] = delta * VT
    return 1e3 * VT * np.sqrt(np.mean(delta ** 2)), full
