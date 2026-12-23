import argparse
import os

import torch
from PIL import Image

from encoders import VAE, TextEncoder
from flow import sample
from model import I1Config, I1DiT, build_model, load_weights

REWRITER = "Qwen/Qwen3-4B-Instruct-2507"


def rewrite(prompts, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys_prompt = open(os.path.join(os.path.dirname(__file__), "metaprompt.txt")).read().strip()
    tok = AutoTokenizer.from_pretrained(REWRITER)
    lm = AutoModelForCausalLM.from_pretrained(REWRITER, dtype=torch.bfloat16).to(device).eval()
    out = []
    for p in prompts:
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"Input to Rewrite:\n{p}"}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(device)
        gen = lm.generate(ids, do_sample=True, temperature=0.6, top_p=0.95, top_k=20, max_new_tokens=1024)
        out.append(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip() or p)
    del lm
    torch.cuda.empty_cache()
    return out


def model_from_official(size, res):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(f"zlab-princeton/i1-{size}", "1024_resolution_checkpoint_torch.pt")
    sd = torch.load(path, map_location="cpu", weights_only=True)["model"]   # same key the official loader uses
    D = sd["x_embedder.proj.weight"].shape[0]
    head_dim = sd["in_blocks.0.attn.q_norm.scale"].shape[0]
    n_in = len({k.split(".")[1] for k in sd if k.startswith("in_blocks.")})
    cfg = I1Config(image_resolution=res, hidden_size=D, num_heads=D // head_dim, depth=2 * n_in + 1)
    m = I1DiT(cfg)
    load_weights(m, sd)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--official", choices=["1B", "3B"], default=None)
    ap.add_argument("--res", type=int, default=None)
    ap.add_argument("--prompt", action="append", required=True)
    ap.add_argument("--rewrite", action="store_true")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--cfg", type=float, default=12.0)
    ap.add_argument("--shift", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="samples")
    args = ap.parse_args()
    dev = "cuda"

    if args.official:
        model = model_from_official(args.official, args.res or 1024)
    else:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model = build_model(ck["preset"], args.res or ck["res"])
        load_weights(model, ck["ema"])
    model = model.to(dev).eval()

    prompts = rewrite(args.prompt, dev) if args.rewrite else args.prompt
    text_enc = TextEncoder(dev)
    text, mask = text_enc(prompts)
    del text_enc
    torch.cuda.empty_cache()

    g = torch.Generator(dev).manual_seed(args.seed)
    z = sample(model, text, mask, steps=args.steps, cfg_scale=args.cfg, shift=args.shift, generator=g)
    imgs = VAE(dev).decode(z)
    os.makedirs(args.outdir, exist_ok=True)
    for i, im in enumerate(imgs):
        arr = ((im.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype("uint8")
        Image.fromarray(arr).save(os.path.join(args.outdir, f"{args.seed}_{i}.png"))
        print(f"saved {args.outdir}/{args.seed}_{i}.png  <- {prompts[i][:120]}")


if __name__ == "__main__":
    main()