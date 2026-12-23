from __future__ import annotations 
import dataclasses 
import math 
import torch 
import torch.nn as nn 
import torch.nn.functional as F 
import torch.utils.checkpoint 
import numpy as np 
from typing import Optional 

@dataclasses.dataclass
class I1Config: 
    image_resolution: int = 256 
    vae_downsample: int = 8
    in_channels: int = 32 
    patch_size: int = 2
    hidden_size: int = 512 
    depth: int = 13 
    num_heads: int = 8 
    mlp_ratio: float = 4.0 
    text_embed_dim: int = 2304 
    text_num_tokens: int = 256 
    drop_text_prob: float = 0.1 
    adapter_num_blocks: int = 2 
    rope_theta: float = 10000.0 
    use_grad_ckpt: bool = False

    @property
    def latent_size(self) -> int: 
        return self.image_resolution // self.vae_downsample

    @property
    def grid(self) -> int: 
        return self.latent_size // self.patch_size

PRESETS = {
    "mini" : dict(depth=13, hidden_size=512, num_heads=8), 
    "small": dict(depth=19, hidden_size=768, num_heads=12),
    "i1-3b": dict(depth=29, hidden_size=2016, num_heads=28), 
}

class RMSNorm(nn.Module): 
    def __init__(self, dim:int, eps: float = 1e-6) -> None: 
        super().__init__()
        self.eps = eps 
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dt = x.dtype 
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (x*self.scale.float().to(dt))

class SwiGLUFFN(nn.Module): 
    def __init__(self, dim: int, mlp_ratio: float) -> None: 
        super().__init__()
        hidden = int(2/3 * int(dim*mlp_ratio))
        self.w12 = nn.Linear(dim, 2*hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a)*b)

class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None: 
        super().__init__()
        self.h, self.hd = num_heads, dim // num_heads
        self.qkv = nn.Linear(dim, 3*dim)
        self.q_norm, self.k_norm = RMSNorm(self.hd), RMSNorm(self.hd)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, L, D = x.shape
        q, k, v = self.qkv(x).reshape(B, L, 3, self.h, self.hd).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(B, L, D))

class PatchEmbed(nn.Module):
    def __init__(self, patch: int, dim: int, in_ch: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)

    def forward(self, x):                       
        return self.proj(x).flatten(2).transpose(1, 2)

def sincos_1d(dim: int, pos: np.ndarray) -> np.ndarray:
    omega = 1.0 / (10000 ** (np.arange(dim // 2, dtype=np.float64) / (dim / 2.0)))
    out = np.outer(pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)

def sincos_2d(dim: int, grid: int, resolution: int, base_resolution: int = 256) -> np.ndarray:
    scale = base_resolution / resolution
    coords = np.arange(grid, dtype=np.float32) * scale
    gw, gh = np.meshgrid(coords, coords)       
    return np.concatenate([sincos_1d(dim // 2, gw), sincos_1d(dim // 2, gh)], axis=1)

def rope_axes_dims(head_dim: int) -> tuple[int, int, int]:
    t = head_dim // 2
    t -= t % 2
    rest = head_dim - t
    r = rest // 2
    c = rest - r
    if r % 2:
        r, c = r - 1, c + 1
    if c % 2:
        c, r = c - 1, r + 1
    return t, r, c

class MultiAxisRoPE(nn.Module):
    def __init__(self, axes_dims, axes_lens, axes_scales, theta=10000.0) -> None:
        super().__init__()
        cos_t, sin_t = [], []
        for dim, n, s in zip(axes_dims, axes_lens, axes_scales):
            freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            ang = (torch.arange(n, dtype=torch.float32) * s)[:, None] * freqs[None]
            cos_t.append(ang.cos())
            sin_t.append(ang.sin())
        self.cos_tables = nn.ParameterList([nn.Parameter(t, requires_grad=False) for t in cos_t])
        self.sin_tables = nn.ParameterList([nn.Parameter(t, requires_grad=False) for t in sin_t])

    def forward(self, pos_ids):
        cos, sin = [], []
        for i, (ct, st) in enumerate(zip(self.cos_tables, self.sin_tables)):
            p = pos_ids[:, :, i].clamp(0, ct.shape[0] - 1)
            cos.append(ct[p])
            sin.append(st[p])
        return torch.cat(cos, -1), torch.cat(sin, -1)

def apply_rope(x, freqs):
    cos, sin = freqs
    dt = x.dtype
    x0, x1 = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    cos, sin = cos[:, None].float(), sin[:, None].float()
    out = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), -1)
    return out.reshape_as(x).to(dt)

class TextEncoderAdapter(nn.Module):
    def __init__(self, cfg: I1Config) -> None:
        super().__init__()
        D, Cin = cfg.hidden_size, cfg.text_embed_dim
        self.drop_text_prob = cfg.drop_text_prob
        self.num_blocks = cfg.adapter_num_blocks
        self.learnable_null_caption = nn.Parameter(torch.randn(1, cfg.text_num_tokens, Cin) * Cin ** -0.5)
        self.connector_in = nn.Linear(Cin, D)
        for i in range(self.num_blocks):
            sfx = "" if i == 0 else str(i + 1)
            setattr(self, f"connector_norm{2 * i + 1}", RMSNorm(D))
            setattr(self, f"connector_norm{2 * i + 2}", RMSNorm(D))
            setattr(self, f"connector_attn{sfx}", Attention(D, cfg.num_heads))
            setattr(self, f"connector_mlp{sfx}", SwiGLUFFN(D, cfg.mlp_ratio))

    def forward(self, caption, train: bool):
        if train and self.drop_text_prob > 0:
            drop = torch.rand(caption.shape[0], device=caption.device) < self.drop_text_prob
            caption = torch.where(drop[:, None, None], self.learnable_null_caption.to(caption.dtype), caption)
        x = self.connector_in(caption)
        for i in range(self.num_blocks):
            sfx = "" if i == 0 else str(i + 1)
            x = x + getattr(self, f"connector_attn{sfx}")(getattr(self, f"connector_norm{2 * i + 1}")(x))
            x = x + getattr(self, f"connector_mlp{sfx}")(getattr(self, f"connector_norm{2 * i + 2}")(x))
        return x

class MMDiTAttention(nn.Module):

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.h, self.hd, self.dim = num_heads, dim // num_heads, dim
        self.qkv_image = nn.Linear(dim, 3 * dim)
        self.qkv_text = nn.Linear(dim, 3 * dim)
        self.q_norm, self.k_norm = RMSNorm(self.hd), RMSNorm(self.hd)
        self.proj_image = nn.Linear(dim, dim)
        self.proj_text = nn.Linear(dim, dim)

    def _qkv(self, lin, x):
        B, L, _ = x.shape
        q, k, v = lin(x).reshape(B, L, 3, self.h, self.hd).unbind(2)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def forward(self, img, txt, img_freqs, txt_freqs, txt_mask):
        B, Ni, _ = img.shape
        Nt = txt.shape[1]
        qi, ki, vi = self._qkv(self.qkv_image, img)
        qt, kt, vt = self._qkv(self.qkv_text, txt)
        qi, ki, qt, kt = self.q_norm(qi), self.k_norm(ki), self.q_norm(qt), self.k_norm(kt)
        qi, ki = apply_rope(qi, img_freqs), apply_rope(ki, img_freqs)
        qt, kt = apply_rope(qt, txt_freqs), apply_rope(kt, txt_freqs)
        q, k, v = torch.cat([qi, qt], 2), torch.cat([ki, kt], 2), torch.cat([vi, vt], 2)

        key_mask = attn_mask = None
        if txt_mask is not None:
            key_mask = torch.cat([torch.ones(B, Ni, dtype=torch.bool, device=img.device), txt_mask], 1)
            attn_mask = key_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, Ni + Nt, self.dim)
        if key_mask is not None:                
            out = out * key_mask[:, :, None].to(out.dtype)
        return self.proj_image(out[:, :Ni]), self.proj_text(out[:, Ni:])

class DualStreamBlock(nn.Module):

    def __init__(self, cfg: I1Config, use_skip: bool = False) -> None:
        super().__init__()
        D = cfg.hidden_size
        self.use_skip = use_skip
        if use_skip:
            self.skip_linear_image = nn.Linear(2 * D, D)
            self.skip_linear_text = nn.Linear(2 * D, D)
        self.norm1, self.norm2 = RMSNorm(D), RMSNorm(D)   
        self.norm3, self.norm4 = RMSNorm(D), RMSNorm(D)   
        self.attn = MMDiTAttention(D, cfg.num_heads)
        self.mlp_image = SwiGLUFFN(D, cfg.mlp_ratio)
        self.mlp_text = SwiGLUFFN(D, cfg.mlp_ratio)

    def forward(self, img, txt, img_freqs, txt_freqs, txt_mask, skip=None):
        if self.use_skip:
            img = self.skip_linear_image(torch.cat([img, skip[0]], -1))
            txt = self.skip_linear_text(torch.cat([txt, skip[1]], -1))
        a_img, a_txt = self.attn(self.norm1(img), self.norm1(txt), img_freqs, txt_freqs, txt_mask)
        img = img + self.norm3(a_img)
        txt = txt + self.norm3(a_txt)
        img = img + self.norm4(self.mlp_image(self.norm2(img)))
        txt = txt + self.norm4(self.mlp_text(self.norm2(txt)))
        if txt_mask is not None:              
            txt = txt * txt_mask[:, :, None].to(txt.dtype)
        return img, txt


class FinalLayer(nn.Module):
    """No AdaLN here either: just RMSNorm + Linear to p*p*C."""

    def __init__(self, D: int, patch: int, out_ch: int) -> None:
        super().__init__()
        self.norm_final = RMSNorm(D)
        self.linear = nn.Linear(D, patch * patch * out_ch)

    def forward(self, x):
        return self.linear(self.norm_final(x))

class I1DiT(nn.Module):
    def __init__(self, cfg: I1Config) -> None:
        super().__init__()
        self.cfg = cfg
        D, g = cfg.hidden_size, cfg.grid
        self.x_embedder = PatchEmbed(cfg.patch_size, D, cfg.in_channels)
        pos = sincos_2d(D, g, cfg.image_resolution).reshape(1, g * g, D).astype(np.float32)
        self.pos_embed = nn.Parameter(torch.from_numpy(pos), requires_grad=False)   
        self.text_encoder_adapter = TextEncoderAdapter(cfg)

        head_dim = D // cfg.num_heads
        dims = rope_axes_dims(head_dim)
        s = 256.0 / cfg.image_resolution
        self.rope_embedder = MultiAxisRoPE(dims, (cfg.text_num_tokens + 1, g, g), (1.0, s, s), cfg.rope_theta)
        self.register_buffer("image_row_ids", torch.arange(g).repeat_interleave(g), persistent=False)
        self.register_buffer("image_col_ids", torch.arange(g).repeat(g), persistent=False)

        n = cfg.depth // 2
        self.in_blocks = nn.ModuleList([DualStreamBlock(cfg) for _ in range(n)])
        self.mid_block = DualStreamBlock(cfg)
        self.out_blocks = nn.ModuleList([DualStreamBlock(cfg, use_skip=True) for _ in range(n)])
        self.final_layer = FinalLayer(D, cfg.patch_size, cfg.in_channels)
        self.init_weights()

    def init_weights(self):
        corr = 0.8796256610342398

        def lecun_(w, fan_in):
            std = math.sqrt(1.0 / fan_in) / corr
            nn.init.trunc_normal_(w, std=std, a=-2 * std, b=2 * std)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                lecun_(m.weight, m.in_features)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                lecun_(m.weight, m.in_channels * m.kernel_size[0] * m.kernel_size[1])
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.text_encoder_adapter.connector_in.weight)
        for b in self.out_blocks:
            nn.init.xavier_uniform_(b.skip_linear_image.weight)
            nn.init.xavier_uniform_(b.skip_linear_text.weight)

    def rope_freqs(self, txt_mask, n_txt, n_img):
        B = txt_mask.shape[0]
        lens = txt_mask.int().sum(1)
        tpos = torch.arange(n_txt, device=txt_mask.device)[None].expand(B, -1)
        tpos = torch.where(txt_mask, tpos, torch.zeros_like(tpos))
        z = torch.zeros_like(tpos)
        txt_ids = torch.stack([tpos, z, z], -1)
        img_ids = torch.stack([
            lens[:, None].expand(B, n_img),
            self.image_row_ids[None].expand(B, -1),
            self.image_col_ids[None].expand(B, -1),
        ], -1)
        cos, sin = self.rope_embedder(torch.cat([txt_ids, img_ids], 1))
        return (cos[:, n_txt:], sin[:, n_txt:]), (cos[:, :n_txt], sin[:, :n_txt])

    def forward(self, x, caption, mask=None, train=False):
        B = x.shape[0]
        img = self.x_embedder(x) + self.pos_embed.to(x.dtype)
        txt = self.text_encoder_adapter(caption, train=train)
        if mask is None:
            mask = torch.ones(B, txt.shape[1], dtype=torch.bool, device=x.device)
        mask = mask.bool()
        img_f, txt_f = self.rope_freqs(mask, txt.shape[1], img.shape[1])

        ckpt = self.cfg.use_grad_ckpt and train and torch.is_grad_enabled()

        def run(blk, i, t, skip=None):
            if not ckpt:
                return blk(i, t, img_f, txt_f, mask, skip)
            return torch.utils.checkpoint.checkpoint(blk, i, t, img_f, txt_f, mask, skip, use_reentrant=False)

        skips = []
        for blk in self.in_blocks:
            img, txt = run(blk, img, txt)
            skips.append((img, txt))
        img, txt = run(self.mid_block, img, txt)
        for blk in self.out_blocks:
            img, txt = run(blk, img, txt, skips.pop())

        out = self.final_layer(img)                           
        g, p, C = self.cfg.grid, self.cfg.patch_size, self.cfg.in_channels
        out = out.reshape(B, g, g, p, p, C).permute(0, 5, 1, 3, 2, 4)
        return out.reshape(B, C, g * p, g * p)


def build_model(preset: str, resolution: int, **overrides) -> I1DiT:
    cfg = I1Config(image_resolution=resolution, **{**PRESETS[preset], **overrides})
    return I1DiT(cfg)


def load_weights(model: I1DiT, state_dict: dict) -> None:
    sd = {k.removeprefix("module."): v for k, v in state_dict.items()
          if not any(s in k for s in ("pos_embed", "rope_embedder", "t_embedder"))}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not any(s in k for s in ("pos_embed", "rope_embedder"))]
    if missing or unexpected:
        print(f"[load] missing={missing[:8]} unexpected={unexpected[:8]}")


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
