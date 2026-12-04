"""Same check for the CAMF interval criterion (and its no-anchor / no-1/Delta ablation).

For x ~ N(0, s^2 I) the exact flow map is a scaling: z_r = (sigma_r / sigma_t) z_t.
  exact     true flow map
  rotation  (sigma_r/sigma_t) R_theta z_t, theta = 1 rad: pushforward of p_t is still p_r, but not the ODE map
  radial    1.3 * (sigma_r/sigma_t) z_t: wrong pushforward
CAMF discriminator: a_real = (D(z_t,t) - D(z_r,r))/Delta with z_r on the same conditional path,
a_fake = (D(z_t,t) - D(zhat_r,r))/Delta, LS targets +1/-1, centering on all three states.
"""
import math, torch, torch.nn as nn
torch.manual_seed(0)
S, CP = 0.5, 1e-3
sig = lambda t: torch.sqrt((1 - t) ** 2 * S**2 + t**2)
def R(z, th): c, s = math.cos(th), math.sin(th); return torch.stack([c*z[:,0]-s*z[:,1], s*z[:,0]+c*z[:,1]], 1)
MAPS = {"exact": lambda z, r, t: (sig(r)/sig(t))[:,None]*z,
        "rotation": lambda z, r, t: (sig(r)/sig(t))[:,None]*R(z, 1.0),
        "radial": lambda z, r, t: 1.3*(sig(r)/sig(t))[:,None]*z}
class D(nn.Module):
    def __init__(s): super().__init__(); s.n = nn.Sequential(nn.Linear(3,128), nn.SiLU(), nn.Linear(128,128), nn.SiLU(), nn.Linear(128,1))
    def forward(s, z, t): return s.n(torch.cat([z, t[:,None]],1)).squeeze(1)
def batch(n):
    x, e = torch.randn(n,2)*S, torch.randn(n,2)
    a, b = torch.rand(n), torch.rand(n); t, r = torch.maximum(a,b).clamp(min=0.02), torch.minimum(a,b)
    r = torch.minimum(r, t-0.01).clamp(min=0)
    return (1-t[:,None])*x+t[:,None]*e, (1-r[:,None])*x+r[:,None]*e, r, t
def train(T, steps=3000, n=4096):
    d = D(); opt = torch.optim.Adam(d.parameters(), 1e-3)
    def loss_fn(zt, zr, r, t):
        zh = T(zt, r, t); dlt = t - r
        dt, dr, dh = d(zt,t), d(zr,r), d(zh,r)
        return (((dt-dr)/dlt-1)**2).mean() + (((dt-dh)/dlt+1)**2).mean(), dt, dr, dh
    for _ in range(steps):
        zt, zr, r, t = batch(n); l, dt, dr, dh = loss_fn(zt, zr, r, t)
        l = l + CP*(dt**2+dr**2+dh**2).mean(); opt.zero_grad(); l.backward(); opt.step()
    zt, zr, r, t = batch(200000)
    with torch.no_grad(): l, *_ = loss_fn(zt, zr, r, t)
    zh = T(zt, r, t).requires_grad_(True)
    a_f = (d(zt,t) - d(zh,r))/(t-r); g = torch.autograd.grad(((a_f-1)**2).sum(), zh)[0]
    return float(l), float((g*(t-r)[:,None]).norm(dim=1).mean())   # gradient w.r.t. u = -(t-r) * d/dzhat
print(f"{'map':10s} {'D loss (const D = 2)':>22s} {'|grad wrt u|':>14s}")
for k, T in MAPS.items():
    l, g = train(T); print(f"{k:10s} {l:22.4f} {g:14.4f}")
