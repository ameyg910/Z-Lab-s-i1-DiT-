import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from encoders import VAE, TextEncoder
from flow import make_training_pair
from model import build_model, count_params, load_weights


class CaptionedImages(Dataset):
    def __init__(self, root, res):
        self.root, self.res = root, res
        self.items = [json.loads(l) for l in open(os.path.join(root, "index.jsonl"))]

    def source_weights(self):
        counts = {}
        for it in self.items:
            counts[it["source"]] = counts.get(it["source"], 0) + 1
        return [1.0 / counts[it["source"]] for it in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(os.path.join(self.root, it["path"])).convert("RGB")
        if img.size[0] != self.res:
            img = img.resize((self.res, self.res), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float()
        return x / 127.5 - 1.0, random.choice(it["captions"])  


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--preset", default="mini", choices=["mini", "small", "i1-3B"])
    ap.add_argument("--res", type=int, default=256, choices=[256, 512])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.9999, help="official value; try 0.999 for short runs")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--resume", default="")
    ap.add_argument("--out", default="ckpt")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=2000)
    args = ap.parse_args()

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)

    model = build_model(args.preset, args.res, use_grad_ckpt=args.grad_ckpt).to(dev)
    print(f"DiT params: {count_params(model) / 1e6:.1f}M  | grid {model.cfg.grid}x{model.cfg.grid} tokens")

    step, opt_state = 0, None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        load_weights(model, ck["model"])
        if ck.get("res") == args.res:     
            step, opt_state = ck["step"], ck["opt"]
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if args.resume and "ema" in ck:
        load_weights(ema, ck["ema"])

    params = [p for p in model.parameters() if p.requires_grad] 
    opt = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    if opt_state:
        opt.load_state_dict(opt_state)

    vae, text_enc = VAE(dev), TextEncoder(dev)
    ds = CaptionedImages(args.data, args.res)
    sampler = WeightedRandomSampler(ds.source_weights(), num_samples=10**9, replacement=True)
    loader = iter(DataLoader(ds, batch_size=args.bs, sampler=sampler, num_workers=4, drop_last=True,
                             pin_memory=True, persistent_workers=True))

    model.train()
    t0 = time.time()
    while step < args.steps:
        imgs, caps = next(loader)
        with torch.no_grad():
            x1 = vae.encode(imgs.to(dev, non_blocking=True))
            text, mask = text_enc(list(caps))
        xt, ut = make_training_pair(x1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(xt, text, mask, train=True)
        loss = F.mse_loss(pred.float(), ut)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                if pm.requires_grad:
                    pe.lerp_(pm, 1 - args.ema)
        step += 1

        if step % args.log_every == 0:
            dt = (time.time() - t0) / args.log_every
            print(f"step {step:7d} | loss {loss.item():.4f} | gnorm {gnorm.item():.2f} | {dt:.2f}s/it")
            t0 = time.time()
        if step % args.save_every == 0 or step == args.steps:
            ck = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                  "step": step, "res": args.res, "preset": args.preset}
            torch.save(ck, os.path.join(args.out, "last.pt"))


if __name__ == "__main__":
    main()