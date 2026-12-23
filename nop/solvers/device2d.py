"""2D 소자 단면 (MOSFET 모양, 드레인 전압 0 = 평형) 의 비선형 포아송 방정식.

    y = −t_ox ┌──── 산화막 위: 게이트 (디리클레, 가운데)  /  나머지 노이만 ────┐
              │ 산화막 (ε=3.9, 전하 없음)                                     │
    y = 0     ├─ 소스 접촉 ─┬──────────── 채널 ────────────┬─ 드레인 접촉 ─┤  (접촉: 디리클레 = 중성 전위)
              │  n+ 이온주입 │          p 기판             │  n+ 이온주입  │
              │             (가우시안 깊이 σ_y, 옆 퍼짐 σ_x)                │  좌우 옆면: 노이만
    y = L_y   └──────────────────── 기판 접촉 (디리클레) ─────────────────┘

    ∇·(ε_r ∇ψ) = −K (p − n + N)/1e18     (ψ = φ/V_T, 길이 nm, nop.solvers.poisson 과 같은 무차원화)
    면 계수는 조화평균 (Darcy 솔버와 같은 방식: 산화막/실리콘 경계에서 ε 가 끊겨요)
    게이트:  ψ = (V_g + φ_gate)/V_T,  φ_gate = +0.56 V (n+ 폴리실리콘 게이트, 페르미 준위가 전도대 근처)
"""
import numpy as np
import scipy.sparse as sp
from scipy.special import erfc

from nop.solvers.poisson import EPS_OX, EPS_SI, VT, neutral_psi, newton

PHI_GATE = 0.56        # V, n+ 폴리 게이트의 진성 준위 대비 전위 (밴드갭의 절반 근사)


class Geometry:
    def __init__(self, Lx=96.0, Ly=48.0, t_ox=3.0, h=1.0, contact_gap=6.0):
        self.Lx, self.Ly, self.t_ox, self.h, self.contact_gap = Lx, Ly, t_ox, h, contact_gap
        self.x = np.arange(0, Lx + h / 2, h)
        self.y = np.arange(-t_ox, Ly + h / 2, h)
        self.X, self.Y = np.meshgrid(self.x, self.y)          # 배열 모양 (ny, nx), 행 = 깊이
        self.semi = self.Y >= 0                               # 실리콘 노드 (y = 0 경계 포함)
        # 유한 부피 이산화: 재료는 격자 '칸'(노드 4 개 사이)에 정해요. 칸의 위쪽 변 y_j 가 0 이상이면 실리콘.
        yc = self.y[:-1]
        self.cell_eps = np.where(yc[:, None] >= 0, EPS_SI, EPS_OX) * np.ones((1, len(self.x) - 1))
        cell_si = (yc[:, None] >= 0) * np.ones((1, len(self.x) - 1))
        # 노드의 제어 부피(주변 칸 4 개의 1/4 씩) 중 실리콘 비율 = 전하를 넣을 비율.
        # 산화막 경계(y = 0) 노드는 0.5, 영역 가장자리 노드는 제어 부피 자체가 작아요.
        ny, nx = self.X.shape
        frac = np.zeros((ny, nx)); vol = np.zeros((ny, nx))
        for dj in (0, 1):
            for di in (0, 1):
                frac[dj:ny - 1 + dj, di:nx - 1 + di] += 0.25 * cell_si
                vol[dj:ny - 1 + dj, di:nx - 1 + di] += 0.25
        self.semi_frac = frac                 # h^2 단위의 실리콘 부피
        self.cv = vol                         # h^2 단위의 전체 제어 부피 (내부 1, 변 0.5, 모서리 0.25)

    @property
    def shape(self):
        return self.X.shape


def doping_map(g, N_A, N_SD, sigma_y, sigma_x, L_g):
    """순 도핑 N = N_D − N_A (cm^-3). 소스·드레인 창은 [0, x_s] 와 [Lx − x_s, Lx], x_s = (Lx − L_g)/2.
    깊이 방향 가우시안 (표면이 최대), 옆 방향은 창 가장자리에서 erfc 로 퍼짐 (이온주입 + 확산의 단순 모형)."""
    x_s = (g.Lx - L_g) / 2
    lat_s = 0.5 * erfc((g.X - x_s) / (np.sqrt(2) * sigma_x))
    lat_d = 0.5 * erfc(((g.Lx - x_s) - g.X) / (np.sqrt(2) * sigma_x))
    depth = np.exp(-np.maximum(g.Y, 0) ** 2 / (2 * sigma_y ** 2))
    N = -N_A + N_SD * depth * (lat_s + lat_d)
    return np.where(g.semi, N, 0.0)


def boundary(g, N, V_g, L_g):
    """디리클레 노드 표시와 값 (ψ). 게이트 / 소스·드레인 접촉 / 기판 접촉."""
    dir_mask = np.zeros(g.shape, bool)
    val = np.zeros(g.shape)
    x_s = (g.Lx - L_g) / 2
    gate = (g.Y == g.y[0]) & (g.X >= x_s) & (g.X <= g.Lx - x_s)
    dir_mask |= gate
    val[gate] = (V_g + PHI_GATE) / VT
    surf = np.isclose(g.Y, 0.0)
    contact = surf & ((g.X <= x_s - g.contact_gap) | (g.X >= g.Lx - x_s + g.contact_gap))
    bottom = g.Y == g.y[-1]
    for m in (contact, bottom):
        dir_mask |= m
        val[m] = neutral_psi(N[m])
    return dir_mask, val, gate


def assemble(g, dir_mask, val):
    """∇·(ε∇·) 의 유한 부피 이산화 (노드 중심 제어 부피, 미지수 = 디리클레가 아닌 노드).
    변(이웃 노드 사이) 의 계수 = 그 변에 붙은 칸들의 ε 평균 × (칸 하나면 절반). 영역 밖으로 나가는 흐름은 없음 = 노이만.
    재료 경계가 격자선과 나란하면 이 방식이 정확해요 (산화막/실리콘 경계의 수직 변은 산화막 ε 만 보게 됨)."""
    ny, nx = g.shape
    ce = g.cell_eps
    idx = -np.ones(g.shape, int)
    unk = ~dir_mask
    n = int(unk.sum())
    idx[unk] = np.arange(n)
    h2 = g.h ** 2
    # 가로 변 (j,i)-(j,i+1): 위 칸 (j-1,i), 아래 칸 (j,i)
    ch = np.zeros((ny, nx - 1))
    ch[1:, :] += 0.5 * ce
    ch[:-1, :] += 0.5 * ce
    # 세로 변 (j,i)-(j+1,i): 왼쪽 칸 (j,i-1), 오른쪽 칸 (j,i)
    cv = np.zeros((ny - 1, nx))
    cv[:, 1:] += 0.5 * ce
    cv[:, :-1] += 0.5 * ce
    edges = [(idx[:, :-1], idx[:, 1:], val[:, :-1], val[:, 1:], ch / h2),
             (idx[:-1, :], idx[1:, :], val[:-1, :], val[1:, :], cv / h2)]
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    rhs = np.zeros(n)
    for ia, ib, va, vb, c in edges:
        ia, ib, va, vb, c = ia.ravel(), ib.ravel(), va.ravel(), vb.ravel(), c.ravel()
        for me, nb, vnb in ((ia, ib, vb), (ib, ia, va)):
            sel = me >= 0
            np.add.at(diag, me[sel], -c[sel])
            inner = sel & (nb >= 0)
            rows.append(me[inner]); cols.append(nb[inner]); vals.append(c[inner])
            bnd = sel & (nb < 0)
            np.add.at(rhs, me[bnd], c[bnd] * vnb[bnd])
    A = sp.csr_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)]))),
                      shape=(n, n))
    return A, rhs, idx


def solve_device(N_A=5e17, N_SD=1e20, sigma_y=5.0, sigma_x=3.0, L_g=40.0, V_g=0.5, g=None, log=None, return_info=False,
                 init_phi=None, tol=1e-10):
    """반환: φ (V), 모양 (ny, nx). return_info=True 면 (φ, dict(N, gate, newton 기록)).
    init_phi: 뉴턴 초기값 (V, 이 격자 모양). 없으면 국소 전하 중성. 1/5 에서 FNO 예측을 넣어 반복 수를 줄여요."""
    g = g or Geometry()
    N = doping_map(g, N_A, N_SD, sigma_y, sigma_x, L_g)
    dir_mask, val, gate = boundary(g, N, V_g, L_g)
    A, rhs, idx = assemble(g, dir_mask, val)
    unk = ~dir_mask
    if init_phi is None:
        psi0 = np.where(g.semi, neutral_psi(N), (V_g + PHI_GATE) / VT)[unk]
    else:
        psi0 = (np.asarray(init_phi, dtype=float) / VT)[unk]
    psi_u, hist = newton(A, rhs, N[unk], g.semi_frac[unk], psi0, tol=tol, log=log)
    psi = val.copy()
    psi[unk] = psi_u
    phi = psi * VT
    if return_info:
        return phi, dict(N=N, gate=gate, dirichlet=dir_mask, newton=hist, geometry=g)
    return phi
