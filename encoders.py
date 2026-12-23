
import torch
from diffusers import AutoencoderKL
from transformers import AutoTokenizer, T5GemmaModel

from flux2_stats import FLUX2_LATENTS_MEAN, FLUX2_LATENTS_VAR

T5GEMMA = "google/t5gemma-2b-2b-ul2-it"
FLUX2 = "black-forest-labs/FLUX.2-dev"
TEXT_LEN = 256


class TextEncoder:
    def __init__(self, device, dtype=torch.bfloat16):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(T5GEMMA)
        self.enc = T5GemmaModel.from_pretrained(T5GEMMA, dtype=dtype).encoder.to(device).eval()
        self.enc.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, prompts):
        t = self.tok(prompts, max_length=TEXT_LEN, padding="max_length", truncation=True,
                     return_attention_mask=True, return_tensors="pt").to(self.device)
        h = self.enc(input_ids=t.input_ids, attention_mask=t.attention_mask).last_hidden_state.float()
        return h, t.attention_mask.bool()


class VAE:
    def __init__(self, device, dtype=torch.float32):
        self.vae = AutoencoderKL.from_pretrained(FLUX2, subfolder="vae").to(device=device, dtype=dtype).eval()
        self.vae.requires_grad_(False)
        self.mean = torch.tensor(FLUX2_LATENTS_MEAN, device=device).view(1, -1, 1, 1)
        self.std = torch.sqrt(torch.tensor(FLUX2_LATENTS_VAR, device=device) + 1e-4).view(1, -1, 1, 1)

    @staticmethod
    def _fold(z):
        b, c, h, w = z.shape
        return z.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)

    @staticmethod
    def _unfold(z):
        b, c, h, w = z.shape
        return z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)

    @torch.no_grad()
    def encode(self, images):               
        z = self.vae.encode(images.to(self.vae.dtype)).latent_dist.sample().float()
        return self._unfold((self._fold(z) - self.mean) / self.std)

    @torch.no_grad()
    def decode(self, z):                      
        z = self._unfold(self._fold(z.float()) * self.std + self.mean)
        return self.vae.decode(z.to(self.vae.dtype)).sample.float().clamp(-1, 1)