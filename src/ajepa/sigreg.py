"""SIGReg: Sketched Isotropic Gaussian Regularization (LeJEPA, Balestriero & LeCun 2025).

Pushes a batch of embeddings Z (N x D) toward an isotropic standard Gaussian N(0, I)
by (1) projecting onto M random unit directions (Cramer-Wold: a distribution is
determined by all its 1-D projections) and (2) running the Epps-Pulley
characteristic-function goodness-of-fit test on each 1-D projection.

This is the anti-collapse term used by LeJEPA and LeWorldModel. It replaces EMA
teachers / stop-gradients / VICReg-style heuristics with a single hyperparameter.

Implementation follows the official library (galilai-group/lejepa,
univariate/epps_pulley.py + multivariate/slicing.py), single-process version.
"""
import torch
import torch.nn as nn


class SIGReg(nn.Module):
    def __init__(self, num_slices: int = 1024, t_max: float = 3.0, n_points: int = 17):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(0, t_max, n_points, dtype=torch.float32)
        dt = t_max / (n_points - 1)
        # trapezoid weights on [0, t_max], doubled because the integrand is symmetric in t
        w = torch.full((n_points,), 2 * dt, dtype=torch.float32)
        w[[0, -1]] = dt
        phi = torch.exp(-0.5 * t.square())  # CF of N(0,1); also used as the Gaussian window
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", w * phi)
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (N, D) embeddings. Returns scalar statistic (mean over slices)."""
        z = z.float()
        n, d = z.shape
        with torch.no_grad():
            g = torch.Generator(device=z.device)
            g.manual_seed(int(self.step.item()))
            a = torch.randn(d, self.num_slices, generator=g, device=z.device)
            a = a / a.norm(p=2, dim=0, keepdim=True)
            self.step.add_(1)
        proj = z @ a                                  # (N, M)
        x_t = proj.unsqueeze(-1) * self.t             # (N, M, T)
        cos_mean = torch.cos(x_t).mean(0)             # (M, T) real part of empirical CF
        sin_mean = torch.sin(x_t).mean(0)             # (M, T) imag part
        err = (cos_mean - self.phi).square() + sin_mean.square()
        stat = (err @ self.weights) * n               # (M,)
        return stat.mean()


if __name__ == "__main__":
    # sanity: gaussian -> small, collapsed -> large
    torch.manual_seed(0)
    s = SIGReg(256)
    print("gaussian  ", s(torch.randn(512, 128)).item())
    print("scaled x3 ", s(3 * torch.randn(512, 128)).item())
    print("collapsed ", s(torch.ones(512, 128) * 0.5 + 0.01 * torch.randn(512, 128)).item())
    print("low-rank  ", s(torch.randn(512, 2) @ torch.randn(2, 128)).item())
