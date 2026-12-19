"""2D Darcy 흐름:  -∇·( a(x, y) ∇u ) = f   on (0,1)^2,   u = 0 on 경계.

이산화: 5점 유한차분, 격자 n×n (경계 포함, 간격 h = 1/(n-1)), 미지수는 내부 (n-2)^2 개.
  셀 사이 면의 계수는 조화평균 a_face = 2 a1 a2 / (a1 + a2)   (계수가 뚝 끊기는 경우에 물리적으로 맞음:
  직렬 저항처럼 '흐르기 어려운 쪽'이 지배해요)
  면 (i+1/2, j) 를 지나는 흐름 ≈ -a_face (u_{i+1,j} - u_{i,j}) / h
  점 (i, j) 에서 들어오고 나가는 흐름의 합 = f h^2  → 희소 선형계 A u = b
A 는 대칭 양의 정부호이고, 한 행에 0 아닌 값이 최대 5 개예요.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def grid2d(n):
    x = np.linspace(0, 1, n)
    return np.meshgrid(x, x, indexing="ij")        # X[i, j] = x_i, Y[i, j] = y_j


def harmonic(a1, a2):
    return 2 * a1 * a2 / (a1 + a2)


def assemble(a, h):
    """a: (n, n) 계수장 (경계 포함). 반환: 내부 (n-2)^2 미지수에 대한 희소 행렬 A (h^2 가 곱해진 형태)."""
    n = a.shape[0]
    m = n - 2
    idx = np.arange(m * m).reshape(m, m)                      # 내부 점 (i, j) → 미지수 번호
    ai = a[1:-1, 1:-1]
    aE = harmonic(ai, a[2:, 1:-1])                            # 면 (i+1/2, j)
    aW = harmonic(ai, a[:-2, 1:-1])                           # 면 (i-1/2, j)
    aN = harmonic(ai, a[1:-1, 2:])                            # 면 (i, j+1/2)
    aS = harmonic(ai, a[1:-1, :-2])                           # 면 (i, j-1/2)
    rows = [idx.ravel()]
    cols = [idx.ravel()]
    vals = [(aE + aW + aN + aS).ravel()]
    # 이웃이 내부 점일 때만 비대각 항 (경계 이웃은 u = 0 이라 우변에 기여 없음)
    for coef, sl_self, sl_nb in [
        (aE, (slice(0, m - 1), slice(None)), (slice(1, m), slice(None))),
        (aW, (slice(1, m), slice(None)), (slice(0, m - 1), slice(None))),
        (aN, (slice(None), slice(0, m - 1)), (slice(None), slice(1, m))),
        (aS, (slice(None), slice(1, m)), (slice(None), slice(0, m - 1))),
    ]:
        rows.append(idx[sl_self].ravel())
        cols.append(idx[sl_nb].ravel())
        vals.append(-coef[sl_self].ravel())
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m * m, m * m))
    return A


def solve(a, f=1.0):
    """a: (n, n), f: 상수 또는 (n, n). 반환: u (n, n), 경계는 0."""
    n = a.shape[0]
    h = 1.0 / (n - 1)
    A = assemble(a, h)
    fi = (np.broadcast_to(f, a.shape))[1:-1, 1:-1]
    u = np.zeros_like(a, dtype=float)
    u[1:-1, 1:-1] = spla.spsolve(A.tocsc(), (fi * h * h).ravel()).reshape(n - 2, n - 2)
    return u


def manufactured(n):
    """검증용 정확해: u = sin(πx) sin(πy), a = 1 + 0.5 sin(2πx) cos(πy) → f 를 해석적으로 계산."""
    X, Y = grid2d(n)
    pi = np.pi
    u = np.sin(pi * X) * np.sin(pi * Y)
    a = 1 + 0.5 * np.sin(2 * pi * X) * np.cos(pi * Y)
    ax = 0.5 * 2 * pi * np.cos(2 * pi * X) * np.cos(pi * Y)
    ay = -0.5 * pi * np.sin(2 * pi * X) * np.sin(pi * Y)
    ux = pi * np.cos(pi * X) * np.sin(pi * Y)
    uy = pi * np.sin(pi * X) * np.cos(pi * Y)
    lap_u = -2 * pi ** 2 * u
    f = -(ax * ux + ay * uy + a * lap_u)                    # -∇·(a∇u) = -(∇a·∇u + a Δu)
    return a, f, u
