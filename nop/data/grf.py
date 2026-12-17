"""1D 주기 가우시안 랜덤 필드 (GRF).

분포:  u ~ N(0, C),  C = sigma^2 (-Δ + tau^2 I)^(-alpha)   (FNO 논문의 Burgers 초기조건과 같은 형태)

주기 영역 [0, 1) 에서 라플라시안의 고유함수는 e^(i k x) (k = 2 pi m) 이고 고유값은 -k^2 예요.
그래서 공분산 C 도 푸리에 모드마다 대각이고, 모드 m 의 분산은
    lambda_m = sigma^2 (k_m^2 + tau^2)^(-alpha)
샘플은 모드마다 독립 가우시안 계수를 뽑아 역 FFT 하면 돼요 (Karhunen-Loeve 전개).
평균(m = 0) 모드는 0 으로 둬요: 평균이 0 이어야 Cole-Hopf 검증을 쓸 수 있어요.
"""
import numpy as np


def mode_variance(m, alpha, tau, sigma):
    """모드 m 의 계수 분산 lambda_m (복소 계수 c_m 의 E|c_m|^2)."""
    k = 2 * np.pi * np.asarray(m, dtype=float)
    return sigma ** 2 * (k ** 2 + tau ** 2) ** (-alpha)


def grf_1d(n, n_samples, alpha=2.0, tau=5.0, sigma=25.0, rng=None):
    """(n_samples, n) 실수 배열. 격자 x_j = j/n.

    u(x) = sum_{m != 0} c_m e^(2 pi i m x),  c_{-m} = conj(c_m),
    c_m = sqrt(lambda_m) (a + i b)/sqrt(2),  a, b ~ N(0, 1)  → E|c_m|^2 = lambda_m
    """
    rng = np.random.default_rng(rng)
    m = np.arange(n // 2 + 1)
    lam = mode_variance(m, alpha, tau, sigma)
    lam[0] = 0.0                                   # 평균 0
    if n % 2 == 0:
        lam[-1] = 0.0                              # 나이퀴스트 모드는 실수여야 해서 그냥 버림
    xi = (rng.standard_normal((n_samples, m.size)) + 1j * rng.standard_normal((n_samples, m.size))) / np.sqrt(2)
    coef = np.sqrt(lam) * xi
    return np.fft.irfft(coef * n, n, axis=-1)      # numpy irfft 는 1/n 을 곱하니 n 을 미리 곱함


def pointwise_variance(n, alpha=2.0, tau=5.0, sigma=25.0):
    """이론적 점별 분산 E[u(x)^2] = sum_{m != 0} lambda_m = 2 sum_{m >= 1} lambda_m."""
    m = np.arange(1, (n + 1) // 2)                 # 나이퀴스트 제외
    return 2 * mode_variance(m, alpha, tau, sigma).sum()


def covariance(r, alpha=2.0, tau=5.0, sigma=25.0, m_max=4096):
    """이론적 공분산 함수 E[u(x) u(x + r)] = 2 sum_{m >= 1} lambda_m cos(2 pi m r)."""
    m = np.arange(1, m_max)
    return 2 * (mode_variance(m, alpha, tau, sigma) * np.cos(2 * np.pi * np.outer(np.atleast_1d(r), m))).sum(-1)
