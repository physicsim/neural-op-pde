"""1D 주기 영역 [0, 1) 의 스펙트럼(푸리에) 솔버.

- 미분:      u(x) → û(k) → i k û(k) → 역변환
- 열방정식:  u_t = nu u_xx                → 푸리에 공간에서 정확히 풀림
- Burgers:   u_t + u u_x = nu u_xx        → 적분인자 + RK4 (IF-RK4), 2/3 규칙으로 에일리어싱 제거
- Cole-Hopf: Burgers 의 정확해 (검증용)

배열 모양: 마지막 축이 격자(점 N 개). 앞 축은 배치라서 (B, N) 을 넣으면 B 개를 한꺼번에 풀어요.
"""
import numpy as np


def grid(n):
    """격자점 x_j = j/n (j = 0..n-1). 끝점 1 은 0 과 같은 점이라 넣지 않아요."""
    return np.arange(n) / n


def wavenumbers(n):
    """rfft 출력에 대응하는 각파수 k = 2 pi m (m = 0, 1, ..., n/2)."""
    return 2 * np.pi * np.fft.rfftfreq(n, d=1.0 / n)


def derivative(u, order=1):
    """스펙트럼 미분. 짝수 n 에서 나이퀴스트 모드(m = n/2)는 홀수 차 미분에서 0 으로 둬요
    (그 모드의 미분은 실수 함수로 표현할 수 없어서요)."""
    n = u.shape[-1]
    k = wavenumbers(n)
    mult = (1j * k) ** order
    if order % 2 == 1 and n % 2 == 0:
        mult[-1] = 0
    return np.fft.irfft(mult * np.fft.rfft(u, axis=-1), n, axis=-1)


def heat(u0, nu, t):
    """열방정식의 정확해: 모드마다 û(k, t) = û(k, 0) exp(-nu k^2 t)."""
    n = u0.shape[-1]
    k = wavenumbers(n)
    return np.fft.irfft(np.fft.rfft(u0, axis=-1) * np.exp(-nu * k ** 2 * t), n, axis=-1)


def dealias_mask(n):
    """2/3 규칙: |m| < n/3 인 모드만 남겨요. u^2 를 만들 때 높은 모드끼리 곱해져
    격자가 표현 못 하는 파수가 생기는데, 그게 낮은 모드로 둔갑(에일리어싱)하지 않게 해요."""
    m = np.fft.rfftfreq(n, d=1.0 / n)
    return (m < n / 3).astype(float)


def _burgers_nonlinear(uh, k, mask, n):
    """N(û) = -F[u u_x] = -(1/2) i k F[u^2]  (보존형으로 쓰면 에너지 보존이 좋아요)"""
    u = np.fft.irfft(uh * mask, n, axis=-1)
    return -0.5j * k * mask * np.fft.rfft(u * u, axis=-1)


def burgers(u0, nu, times, cfl=0.5, return_steps=False):
    """Burgers 방정식 u_t + u u_x = nu u_xx 를 IF-RK4 로 풀어요.

    u0     : (..., n) 초기조건
    nu     : 점성 계수
    times  : 결과를 원하는 시각들 (오름차순, 0 보다 큼)
    cfl    : dt = cfl * dx / max|u0|. Burgers 는 max|u| 가 늘지 않으니 처음 값으로 정해도 안전해요.

    반환: (len(times), ..., n)

    적분인자: v = exp(nu k^2 t) û 로 바꾸면 dv/dt = exp(nu k^2 t) N(û) 가 돼서
    빳빳한(stiff) 확산 항이 사라져요. 그래서 dt 는 확산이 아니라 이류(CFL)만으로 정해져요.
    """
    u0 = np.asarray(u0, dtype=float)
    n = u0.shape[-1]
    k = wavenumbers(n)
    L = -nu * k ** 2
    mask = dealias_mask(n)
    umax = max(np.abs(u0).max(), 1e-12)
    dt_max = cfl * (1.0 / n) / umax

    uh = np.fft.rfft(u0, axis=-1)
    out, t_now, total_steps = [], 0.0, 0
    for t_target in np.atleast_1d(times):
        span = t_target - t_now
        if span < 0:
            raise ValueError("times 는 오름차순이어야 해요")
        nsteps = max(1, int(np.ceil(span / dt_max)))
        dt = span / nsteps                    # 목표 시각에 정확히 도착하도록 dt 를 살짝 줄임
        E, E2 = np.exp(L * dt / 2), np.exp(L * dt)
        for _ in range(nsteps):
            k1 = dt * _burgers_nonlinear(uh, k, mask, n)
            k2 = dt * _burgers_nonlinear(E * (uh + k1 / 2), k, mask, n)
            k3 = dt * _burgers_nonlinear(E * uh + k2 / 2, k, mask, n)
            k4 = dt * _burgers_nonlinear(E2 * uh + E * k3, k, mask, n)
            uh = E2 * uh + (E2 * k1 + 2 * E * (k2 + k3) + k4) / 6
        total_steps += nsteps
        t_now = t_target
        out.append(np.fft.irfft(uh, n, axis=-1))
    out = np.array(out)
    return (out, total_steps) if return_steps else out


def burgers_rk4_plain(u0, nu, t_end, dt):
    """비교용: 적분인자 없이 확산까지 RK4 로 직접 적분. dt 가 크면 확산 항 때문에 터져요."""
    u0 = np.asarray(u0, dtype=float)
    n = u0.shape[-1]
    k = wavenumbers(n)
    mask = dealias_mask(n)
    f = lambda uh: _burgers_nonlinear(uh, k, mask, n) - nu * k ** 2 * uh
    uh = np.fft.rfft(u0, axis=-1)
    for _ in range(int(round(t_end / dt))):
        k1 = f(uh); k2 = f(uh + dt / 2 * k1); k3 = f(uh + dt / 2 * k2); k4 = f(uh + dt * k3)
        uh = uh + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(uh)) or np.abs(uh).max() > 1e8:
            return None
    return np.fft.irfft(uh, n, axis=-1)


def cole_hopf(u0, nu, t):
    """Burgers 의 정확해 (Cole-Hopf 변환). 평균이 0 인 주기 초기조건에서만 써요.

    u = -2 nu phi_x / phi  로 바꾸면 phi 는 열방정식 phi_t = nu phi_xx 를 따라요.
    phi(x, 0) = exp( -U0(x) / (2 nu) ),  U0 = u0 의 부정적분.
    phi 가 매끈하면 스펙트럼 방법으로 사실상 정확하게(기계 정밀도) 계산돼요.
    """
    u0 = np.asarray(u0, dtype=float)
    n = u0.shape[-1]
    if np.abs(u0.mean(axis=-1)).max() > 1e-12:
        raise ValueError("Cole-Hopf 검증은 평균 0 인 초기조건에서만 써요")
    k = wavenumbers(n)
    uh = np.fft.rfft(u0, axis=-1)
    Uh = np.zeros_like(uh)
    Uh[..., 1:] = uh[..., 1:] / (1j * k[1:])          # 부정적분: û / (i k)
    U0 = np.fft.irfft(Uh, n, axis=-1)
    expo = -U0 / (2 * nu)
    expo -= expo.max(axis=-1, keepdims=True)          # 상수 배는 phi_x/phi 에서 지워지니 넘침만 막음
    phi = heat(np.exp(expo), nu, t)
    if phi.min() <= 1e-200:
        raise ValueError("nu 가 너무 작아 phi 가 넘치거나 0 이 돼요 (이 검증은 nu >= 0.01 정도에서 써요)")
    return -2 * nu * derivative(phi) / phi
