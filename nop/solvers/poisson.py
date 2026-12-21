"""반도체 평형 정전기: 비선형 포아송 방정식 (볼츠만 캐리어) + 뉴턴법.

  ∇·(ε ∇φ) = −q (p − n + N),   n = n_i e^{φ/V_T},  p = n_i e^{−φ/V_T},   N = N_D − N_A
  φ: 진성 준위 기준 전위 (페르미 준위 = 0, 평형). n 형이면 φ > 0.

무차원화: ψ = φ/V_T,  길이는 nm,  농도는 cm^-3.
  ∇·(ε_r ∇ψ) = −K (p − n + N)/1e18,   K = q·1e18 cm^-3 / (ε0 V_T) 를 nm^-2 로 바꾼 값 (≈ 0.70)
  디바이 길이 L_D = sqrt(ε_r / (K·N/1e18)) nm  (N = 1e18 이면 약 4.1 nm)
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

Q = 1.602176634e-19        # C
EPS0 = 8.8541878128e-14    # F/cm
KB = 1.380649e-23          # J/K
T = 300.0                  # K
VT = KB * T / Q            # V (0.025852)
NI = 1.0e10                # cm^-3, Si 진성 농도 (300 K, 흔히 쓰는 값; 9.65e9 를 쓰는 문헌도 있어요)
EPS_SI, EPS_OX = 11.7, 3.9
K_NM = Q * 1e18 / (EPS0 * VT) * 1e-14       # nm^-2 per (1e18 cm^-3)


def debye_length_nm(N, eps_r=EPS_SI):
    return np.sqrt(eps_r / (K_NM * N / 1e18))


def neutral_psi(N):
    """국소 전하 중성 (p − n + N = 0) 을 만족하는 ψ = asinh(N / 2 n_i). 오믹 접촉의 경계값이자 뉴턴 초기값."""
    return np.arcsinh(np.asarray(N, dtype=float) / (2 * NI))


def newton(A_lap, rhs_fixed, N_nodes, is_semi, psi0, tol=1e-10, max_iter=60, max_step=2.0, log=None):
    """F(ψ) = A ψ + c·(N − 2 n_i sinh ψ) + rhs_fixed = 0 을 뉴턴법으로.
    A_lap      : ε 가 들어간 이산 라플라시안 (희소, 내부 미지수만)
    rhs_fixed  : 디리클레 경계에서 온 상수항
    N_nodes    : 미지수마다 순 도핑 (cm^-3), 반도체가 아니면 0
    is_semi    : 반도체 노드 표시 (산화막은 전하 없음)
    max_step   : 한 번에 ψ 를 바꾸는 최대 크기 (V_T 단위). 큰 첫 걸음에서 지수 항이 폭주하는 걸 막아요.
    반환: ψ, 반복 기록 [(iter, max|F|, max|δ|)]
    """
    c = K_NM / 1e18 * is_semi
    psi = psi0.copy()
    hist = []
    for it in range(1, max_iter + 1):
        sh, ch = np.sinh(psi), np.cosh(psi)
        F = A_lap @ psi + c * (N_nodes - 2 * NI * sh) + rhs_fixed
        J = A_lap - sp.diags(c * 2 * NI * ch)
        delta = spla.spsolve(J.tocsc(), -F)
        m = np.abs(delta).max()
        # 감쇠: 성분마다 ±max_step 으로 자름. 접합 근처처럼 크게 바뀌어야 하는 곳만 여러 번에 나눠 가고,
        # 나머지 영역은 바로 뉴턴 걸음을 써요. (전체를 같은 비율로 줄이면 수렴이 훨씬 느려져요)
        psi += np.clip(delta, -max_step, max_step)
        hist.append((it, float(np.abs(F).max()), float(m)))
        if log:
            log(f"  뉴턴 {it:2d}: max|F| = {hist[-1][1]:.2e}, max|δψ| = {m:.2e}")
        if m < tol:
            return psi, hist
    raise RuntimeError(f"뉴턴법이 {max_iter} 번 안에 수렴하지 않았어요 (마지막 max|δψ| = {m:.2e})")


# ---------------------------------------------------------------- 1D pn 접합

def solve_pn_1d(N_A=1e17, N_D=1e17, L=400.0, n=801, x_j=None, log=None):
    """계단형 pn 접합 (왼쪽 p, 오른쪽 n). 양 끝은 오믹 접촉 (ψ = 중성값). 반환: x(nm), φ(V), 기록."""
    x = np.linspace(0, L, n)
    h = x[1] - x[0]
    x_j = L / 2 if x_j is None else x_j
    # 제어 부피 평균: 노드 i 의 도핑 = [x_i − h/2, x_i + h/2] 구간 평균. 접합면이 걸친 노드는 두 값을 비율대로 섞어요.
    # (점에서 계단 함수를 그냥 읽으면 접합 위치가 격자에 따라 h/2 씩 흔들려 1차 정확도로 떨어져요)
    frac_n = np.clip((x + h / 2 - x_j) / h, 0, 1)
    N = -N_A * (1 - frac_n) + N_D * frac_n
    psi_b = neutral_psi(N[[0, -1]])
    m = n - 2
    main = -2.0 * np.ones(m) * EPS_SI / h ** 2
    off = np.ones(m - 1) * EPS_SI / h ** 2
    A = sp.diags([off, main, off], [-1, 0, 1], format="csr")
    rhs = np.zeros(m)
    rhs[0] += EPS_SI / h ** 2 * psi_b[0]
    rhs[-1] += EPS_SI / h ** 2 * psi_b[1]
    psi0 = neutral_psi(N[1:-1])
    psi_in, hist = newton(A, rhs, N[1:-1], np.ones(m), psi0, log=log)
    psi = np.concatenate([[psi_b[0]], psi_in, [psi_b[1]]])
    return x, psi * VT, hist


def depletion_approx(N_A, N_D, x, x_j, kT_correction=True):
    """공핍 근사 해석해 (계단 접합). 반환: φ(x) (V), V_bi, W, x_p, x_n, E_max (V/cm).
    공핍 영역 [x_j − x_p, x_j + x_n] 안은 이온 전하만 있다고 보고 (캐리어 0), 밖은 완전 중성.
    kT_correction: 공핍 폭 계산에 V_bi − 2V_T 를 써요. 공핍 가장자리의 다수 캐리어 꼬리(디바이 길이 규모)가
    전하를 조금 덜어 주는 효과를 1차로 넣는 보정이에요."""
    eps = EPS_SI * EPS0
    V_bi = VT * np.log(N_A * N_D / NI ** 2)
    V_eff = V_bi - 2 * VT if kT_correction else V_bi
    W = np.sqrt(2 * eps * V_eff * (N_A + N_D) / (Q * N_A * N_D)) * 1e7    # nm
    x_n, x_p = W * N_A / (N_A + N_D), W * N_D / (N_A + N_D)
    E_max = Q * N_D * x_n * 1e-7 / eps
    phi_p, phi_n = -VT * np.arcsinh(N_A / (2 * NI)), VT * np.arcsinh(N_D / (2 * NI))
    span = phi_n - phi_p                         # = V_bi (중성 영역 사이 전위차)
    drop_p = span * x_p / W                      # 포물선 두 조각이 전체 강하를 x_p : x_n 으로 나눠 가짐
    phi = np.where(x <= x_j - x_p, phi_p, phi_n).astype(float)
    lp = (x > x_j - x_p) & (x <= x_j)
    ln = (x > x_j) & (x < x_j + x_n)
    phi[lp] = phi_p + drop_p * ((x[lp] - (x_j - x_p)) / x_p) ** 2
    phi[ln] = phi_n - (span - drop_p) * ((x_j + x_n - x[ln]) / x_n) ** 2
    return dict(phi=phi, V_bi=V_bi, W=W, x_p=x_p, x_n=x_n, E_max=E_max)
