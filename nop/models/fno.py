"""Fourier Neural Operator (1D).  Li et al., ICLR 2021 의 구조를 그대로 따라요.

텐서 모양 약속
- 모델 입력  a : (B, N) 또는 (B, N, C_in)      B = 배치, N = 격자점 수
- 내부 은닉  v : (B, W, N)                      W = 폭(width, 채널 수)
- 모델 출력  u : (B, N) 또는 (B, N, C_out)

구조
  a(x) ─리프팅 P─▶ v0 ─[푸리에 층 ×L]─▶ vL ─프로젝션 Q─▶ u(x)
  푸리에 층:  v ← σ( K v + W v )
      K v = irfft( R(k) · rfft(v) )   낮은 모드 k < modes 에서만, 모드마다 W×W 복소 행렬 R(k)
      W v = 점별 선형 (1x1 합성곱)    높은 모드·비주기 정보를 넘겨주는 길
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """푸리에 공간의 합성곱 K.  파라미터: (in, out, modes) 복소 텐서 하나."""

    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels, self.out_channels, self.modes = in_channels, out_channels, modes
        scale = 1.0 / (in_channels * out_channels)
        self.weight = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat))

    def forward(self, v):
        B, C, N = v.shape
        v_hat = torch.fft.rfft(v, dim=-1)                     # (B, C, N//2+1), 정규화 없음
        m = min(self.modes, v_hat.shape[-1])                  # 격자가 너무 성기면 있는 모드까지만
        out_hat = torch.zeros(B, self.out_channels, v_hat.shape[-1], dtype=torch.cfloat, device=v.device)
        # 모드 k 마다:  out[b, o, k] = sum_i v_hat[b, i, k] * R[i, o, k]
        out_hat[:, :, :m] = torch.einsum("bik,iok->bok", v_hat[:, :, :m], self.weight[:, :, :m])
        return torch.fft.irfft(out_hat, n=N, dim=-1)          # irfft 가 1/N 을 곱해서 해상도와 무관한 스케일


class FNO1d(nn.Module):
    def __init__(self, modes=16, width=64, n_layers=4, in_channels=1, out_channels=1,
                 use_grid=True, proj_width=128):
        super().__init__()
        self.use_grid = use_grid
        self.lift = nn.Linear(in_channels + (1 if use_grid else 0), width)          # P
        self.spectral = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(n_layers)])
        self.pointwise = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_layers)])
        self.proj1 = nn.Linear(width, proj_width)                                   # Q (2층)
        self.proj2 = nn.Linear(proj_width, out_channels)

    @staticmethod
    def grid(n, device):
        """주기 격자 x_j = j/n.  데이터 격자(nop.solvers.spectral1d.grid)와 같은 점이에요."""
        return torch.arange(n, device=device, dtype=torch.float32) / n

    def forward(self, a):
        squeeze = a.dim() == 2
        if squeeze:
            a = a.unsqueeze(-1)                                   # (B, N) → (B, N, 1)
        B, N, _ = a.shape
        if self.use_grid:
            x = self.grid(N, a.device).view(1, N, 1).expand(B, N, 1)
            a = torch.cat([a, x], dim=-1)                         # 좌표도 입력 채널로
        v = self.lift(a).permute(0, 2, 1)                         # (B, W, N)
        for i, (K, Wp) in enumerate(zip(self.spectral, self.pointwise)):
            v = K(v) + Wp(v)
            if i < len(self.spectral) - 1:                        # 마지막 층 뒤에는 활성화 없음 (논문과 같음)
                v = F.gelu(v)
        u = self.proj2(F.gelu(self.proj1(v.permute(0, 2, 1))))   # (B, N, C_out)
        return u.squeeze(-1) if squeeze else u


def count_params(model):
    """실수 파라미터 개수. 복소 파라미터는 실수 2개로 셉니다 (torch 의 numel 은 복소수를 1개로 세요)."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
