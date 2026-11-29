"""Networks for the CIFAR-10 flow map x GAN experiment.

FlowMapUNet: u_theta(z, r, t), average velocity over [r, t] (MeanFlow style).
TimeDisc:   scalar D(x, t) on noisy images, used by every adversarial criterion.

Both are plain conv nets (no fused attention kernels) so torch.func.jvp works through them.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embed(t, dim, max_freq=100.0):
    """Sinusoidal embedding with moderate frequencies (1..max_freq).

    The usual c_noise(t) = 1000 t scaling makes d/dt of the network huge, which destabilises
    JVP-based targets (sCM, AYF and SANA-Sprint all reduce it), so frequencies are kept small.
    """
    half = dim // 2
    freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), half, device=t.device))
    a = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(a), torch.sin(a)], 1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb, dropout=0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(32, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(temb, cout)
        self.n2 = nn.GroupNorm(32, cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(emb)[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class Attn(nn.Module):
    """Plain softmax attention (explicit matmuls so forward-mode AD is supported)."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.n = nn.GroupNorm(32, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.o = nn.Conv2d(c, c, 1)
        self.h = heads

    def forward(self, x):
        b, c, hh, ww = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(b, 3, self.h, c // self.h, hh * ww).unbind(1)
        w = torch.softmax(torch.einsum("bhdn,bhdm->bhnm", q, k) / math.sqrt(c // self.h), -1)
        out = torch.einsum("bhnm,bhdm->bhdn", w, v).reshape(b, c, hh, ww)
        return x + self.o(out)


class FlowMapUNet(nn.Module):
    def __init__(self, ch=128, mult=(1, 2, 2), nres=2, attn_res=(8,), dropout=0.0, img=32):
        super().__init__()
        self.ch = ch
        temb = ch * 4
        self.temb = nn.Sequential(nn.Linear(2 * ch, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.inp = nn.Conv2d(3, ch, 3, padding=1)
        self.down = nn.ModuleList()
        chans, c, res = [ch], ch, img
        for i, m in enumerate(mult):
            for _ in range(nres):
                blk = nn.ModuleList([ResBlock(c, ch * m, temb, dropout)])
                c = ch * m
                if res in attn_res:
                    blk.append(Attn(c))
                self.down.append(blk)
                chans.append(c)
            if i != len(mult) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                chans.append(c)
                res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, temb), Attn(c), ResBlock(c, c, temb)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mult))):
            for _ in range(nres + 1):
                blk = nn.ModuleList([ResBlock(c + chans.pop(), ch * m, temb, dropout)])
                c = ch * m
                if res in attn_res:
                    blk.append(Attn(c))
                self.up.append(blk)
            if i != 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)]))
                res *= 2
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, z, r, t):
        emb = self.temb(torch.cat([time_embed(t, self.ch), time_embed(t - r, self.ch)], 1))
        h = self.inp(z)
        hs = [h]
        for blk in self.down:
            if isinstance(blk[0], ResBlock):
                h = blk[0](h, emb)
                for extra in blk[1:]:
                    h = extra(h)
            else:
                h = blk[0](h)
            hs.append(h)
        h = self.mid[0](h, emb); h = self.mid[1](h); h = self.mid[2](h, emb)
        for blk in self.up:
            if isinstance(blk[0], ResBlock):
                h = blk[0](torch.cat([h, hs.pop()], 1), emb)
                for extra in blk[1:]:
                    h = extra(h)
            else:
                h = blk[1](blk[0](h))
        return self.out(h)


class TimeDisc(nn.Module):
    """D(x, t) -> scalar. Small conv net with additive time conditioning, no normalization."""

    def __init__(self, ch=64, mult=(1, 2, 4, 4)):
        super().__init__()
        self.ch = ch
        self.inp = nn.Conv2d(3, ch, 3, padding=1)
        layers, tproj, c = [], [], ch
        for m in mult:
            layers.append(nn.ModuleList([nn.Conv2d(c, ch * m, 3, padding=1), nn.Conv2d(ch * m, ch * m, 4, stride=2, padding=1)]))
            tproj.append(nn.Linear(ch, ch * m))
            c = ch * m
        self.layers, self.tproj = nn.ModuleList(layers), nn.ModuleList(tproj)
        self.head = nn.Linear(c * 2 * 2, 1)

    def forward(self, x, t):
        e = time_embed(t, self.ch)
        h = self.inp(x)
        for (c1, c2), tp in zip(self.layers, self.tproj):
            h = F.leaky_relu(c1(h), 0.2) + tp(e)[:, :, None, None]
            h = F.leaky_relu(c2(h), 0.2)
        return self.head(h.flatten(1)).squeeze(1)


def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


# ----------------------------------------------------------------------------- pretrained torchcfm UNet

CFM_URL = "https://github.com/atong01/conditional-flow-matching/releases/download/1.0.4/cfm_cifar10_weights_step_400000.pt"


def load_cfm_unet(path, device="cpu"):
    """I-CFM CIFAR-10 UNet from torchcfm (Tong et al.), EMA weights after 400k steps.

    torchcfm convention: s = 0 noise, s = 1 data, x_s = s x1 + (1 - s) x0, velocity x1 - x0.
    """
    from torchcfm.models.unet.unet import UNetModelWrapper
    net = UNetModelWrapper(dim=(3, 32, 32), num_res_blocks=2, num_channels=128, channel_mult=[1, 2, 2, 2],
                           num_heads=4, num_head_channels=64, attention_resolutions="16", dropout=0.0)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(ck["ema_model"])
    return net.to(device)


class CFMVelocity(nn.Module):
    """Teacher velocity in our convention (t = 0 data, t = 1 noise): v(z, t) = -v_cfm(z, 1 - t)."""

    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, z, t):
        return -self.unet(1 - t, z)


class CFMFlowMap(nn.Module):
    """Flow map u(z, r, t) built on the pretrained UNet.

    An extra embedding of (t - r) is added to the UNet's time embedding; its last layer starts at zero,
    so at initialisation u(z, r, t) = v_teacher(z, t) for every r (i.e. one Euler step).
    """

    def __init__(self, unet):
        super().__init__()
        self.unet = unet
        ch = unet.model_channels
        temb = unet.time_embed[0].out_features
        self.ch = ch
        self.dt_embed = nn.Sequential(nn.Linear(ch, temb), nn.SiLU(), nn.Linear(temb, temb))
        nn.init.zeros_(self.dt_embed[-1].weight)
        nn.init.zeros_(self.dt_embed[-1].bias)

    def forward(self, z, r, t):
        from torchcfm.models.unet.nn import timestep_embedding
        u = self.unet
        emb = u.time_embed(timestep_embedding(1 - t, self.ch)) + self.dt_embed(time_embed(t - r, self.ch))
        hs, h = [], z.type(u.dtype)
        for m in u.input_blocks:
            h = m(h, emb)
            hs.append(h)
        h = u.middle_block(h, emb)
        for m in u.output_blocks:
            h = m(torch.cat([h, hs.pop()], 1), emb)
        return -u.out(h.type(z.dtype))
