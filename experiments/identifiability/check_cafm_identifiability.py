"""Numerical check: is the CAFM least-squares discriminator blind to marginal-preserving velocity errors?

Data x ~ N(0, s^2 I) in 2D, path z_t = (1-t) x + t eps.  Then p_t is isotropic Gaussian and the
marginal velocity is radial: v_t(z) = k(t) z with k = (t - (1-t) s^2) / ((1-t)^2 s^2 + t^2).

Three fixed generators G:
  exact    G = v                                  (the true velocity)
  rotation G = v + w * R z,  R = 90deg rotation   div(p_t * Rz) = 0 -> same marginal path p_t
  radial   G = v + w * z                          changes the marginal path

For each, train the CAFM discriminator (LS on the JVP of a scalar potential, real tangent = conditional
velocity eps - x, plus centering penalty) to convergence and report its loss.  The constant discriminator
gives loss 2, so loss well below 2 means the discriminator can see the error.
Also report the flow matching loss of each G, which sees all three differences.
"""
import torch
import torch.nn as nn
from torch.func import jvp

torch.manual_seed(0)
S, W, CP = 0.5, 1.0, 1e-3


def v_true(z, t):
    k = (t - (1 - t) * S**2) / ((1 - t) ** 2 * S**2 + t**2)
    return k[:, None] * z


def rot(z):
    return torch.stack([-z[:, 1], z[:, 0]], 1)


GENS = {"exact": lambda z, t: v_true(z, t),
        "rotation": lambda z, t: v_true(z, t) + W * rot(z),
        "radial": lambda z, t: v_true(z, t) + W * z}


class D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, z, t):
        return self.net(torch.cat([z, t[:, None]], 1)).squeeze(1)


def batch(n):
    x, e, t = torch.randn(n, 2) * S, torch.randn(n, 2), torch.rand(n) * 0.98 + 0.01
    return (1 - t[:, None]) * x + t[:, None] * e, e - x, t


def train_D(G, steps=3000, n=4096):
    d = D()
    opt = torch.optim.Adam(d.parameters(), lr=1e-3)
    for i in range(steps):
        z, vbar, t = batch(n)
        g = G(z, t).detach()
        one = torch.ones_like(t)
        d0, dv = jvp(lambda a, b: d(a, b), (z, t), (vbar, one))
        _, dg = jvp(lambda a, b: d(a, b), (z, t), (g, one))
        loss = ((dv - 1) ** 2).mean() + ((dg + 1) ** 2).mean() + CP * (d0 ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    # evaluate on fresh samples; also the generator's gradient signal |(c-1) grad D|
    z, vbar, t = batch(200000)
    g = G(z, t)
    one = torch.ones_like(t)
    z.requires_grad_(True)
    d0, dv = jvp(lambda a, b: d(a, b), (z, t), (vbar, one))
    _, dg = jvp(lambda a, b: d(a, b), (z, t), (g, one))
    lossD = float(((dv - 1) ** 2).mean() + ((dg + 1) ** 2).mean())
    gradD = torch.autograd.grad(d0.sum(), z)[0]
    gen_signal = float(((dg - 1).abs()[:, None] * gradD).norm(dim=1).mean())
    fm = float(((g - vbar) ** 2).sum(1).mean() - ((v_true(z, t) - vbar) ** 2).sum(1).mean())
    return lossD, gen_signal, fm


if __name__ == "__main__":
    print(f"{'G':10s} {'D loss (const D = 2)':>22s} {'|G gradient signal|':>20s} {'extra FM loss':>14s}")
    for name, G in GENS.items():
        lossD, sig, fm = train_D(G)
        print(f"{name:10s} {lossD:22.4f} {sig:20.4f} {fm:14.4f}")
