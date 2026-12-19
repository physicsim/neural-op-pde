"""2D 가우시안 랜덤 필드 (노이만 경계)와 Darcy 계수장.

분포: N(0, (-Δ + tau^2 I)^(-alpha)),  -Δ 는 (0,1)^2 에서 경계 법선 미분 0 (노이만) 조건.
고유함수: phi_k(x, y) = c_k1 cos(π k1 x) · c_k2 cos(π k2 y),  고유값 π^2 (k1^2 + k2^2)
  (정규화 c_0 = 1, c_k = √2 → [0,1] 에서 정규직교)
FNO 논문 Darcy 설정: alpha = 2, tau = 3, 그리고 a = 12 (GRF ≥ 0), 3 (GRF < 0) 로 이진화.
1D (nop/data/grf.py) 는 주기 경계라 e^(ikx) 를 썼고, 여기선 경계가 있으니 cos 을 써요.
"""
import numpy as np


def grf_2d_neumann(n, n_samples, alpha=2.0, tau=3.0, n_modes=None, rng=None):
    """(n_samples, n, n). 격자 x_i = i/(n-1) (경계 포함)."""
    rng = np.random.default_rng(rng)
    K = n_modes or n
    k = np.arange(K)
    x = np.linspace(0, 1, n)
    C = np.cos(np.pi * np.outer(x, k)) * np.where(k == 0, 1.0, np.sqrt(2.0))   # (n, K)
    lam = (np.pi ** 2 * (k[:, None] ** 2 + k[None, :] ** 2) + tau ** 2) ** (-alpha)  # (K, K)
    xi = rng.standard_normal((n_samples, K, K))
    coef = np.sqrt(lam) * xi
    return np.einsum("ik,skl,jl->sij", C, coef, C, optimize=True)


def threshold(g, high=12.0, low=3.0):
    """GRF 를 두 값으로: 두 가지 물질이 섞인 매질 (투수 계수가 높은 곳 / 낮은 곳)."""
    return np.where(g >= 0, high, low)
