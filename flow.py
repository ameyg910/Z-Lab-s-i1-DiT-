import torch


def sample_t(b, device, mu=0.0, sigma=1.0):
    return torch.sigmoid(mu + sigma * torch.randn(b, device=device))


def make_training_pair(x1):
    x0 = torch.randn_like(x1)
    t = sample_t(x1.shape[0], x1.device)
    tt = t.view(-1, 1, 1, 1)
    return (1 - tt) * x0 + tt * x1, x1 - x0


def time_grid(steps, shift, device):
    t = torch.linspace(0, 1, steps + 1, device=device)
    return shift * t / (1 + (shift - 1) * t) if shift != 0 else t


@torch.no_grad()
def sample(model, text, mask, steps=250, cfg_scale=12.0, cfg_rescale=1.0, shift=0.3, generator=None):
    B, C, s = text.shape[0], model.cfg.in_channels, model.cfg.latent_size
    x = torch.randn(B, C, s, s, device=text.device, generator=generator)
    null = model.text_encoder_adapter.learnable_null_caption.expand(B, -1, -1).to(text.dtype)
    txt2, mask2 = torch.cat([text, null]), torch.cat([mask, mask])
    ts = time_grid(steps, shift, text.device)
    for i in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(torch.cat([x, x]), txt2, mask2).float()
        c, u = v.chunk(2)
        v = c + (cfg_scale - 1) * (c - u)
        if cfg_rescale:
            dims = (1, 2, 3)
            f = c.std(dim=dims, keepdim=True) / (v.std(dim=dims, keepdim=True) + 1e-8)
            v = v * (1 - cfg_rescale + cfg_rescale * f)
        x = x + (ts[i + 1] - ts[i]) * v
    return x