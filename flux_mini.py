

from __future__ import annotations
import re
import os, math, time, json, argparse, itertools
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Iterable

if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "0") == "1":
    try:
        import hf_transfer  
    except Exception:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import numpy as np
from PIL import Image

import torch

def randn_like_compat(x, generator=None):
    import torch as _torch
    if generator is None:
        return _torch.randn_like(x)
    try:
        return _torch.randn_like(x, generator=generator)
    except TypeError:
        return _torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, IterableDataset

from einops import rearrange
from accelerate import Accelerator

from transformers import T5EncoderModel, T5Tokenizer, CLIPTextModel, CLIPTokenizer
from datasets import load_dataset, IterableDatasetDict

from diffusers import AutoencoderKL


def pil_resize(img: Image.Image, size: int) -> Image.Image:
    try:
        resample = Image.Resampling.LANCZOS
    except AttributeError:
        resample = Image.LANCZOS
    return img.resize((size, size), resample)

def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    arr /= 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return t

def normalize_img_01_to_m11(t: torch.Tensor) -> torch.Tensor:
    return (t - 0.5) / 0.5

def denormalize_m11_to_01(t: torch.Tensor) -> torch.Tensor:
    return (t * 0.5 + 0.5).clamp(0, 1)

def make_grid(tensor: torch.Tensor, nrow: int = 8, padding: int = 2, pad_val: float = -1.0) -> torch.Tensor:

    if tensor.dim() != 4:
        raise ValueError("Expected 4D tensor [B,C,H,W]")
    b, c, h, w = tensor.shape
    nrow = max(1, min(nrow, b))
    ncol = (b + nrow - 1) // nrow
    H = ncol * h + padding * (ncol - 1)
    W = nrow * w + padding * (nrow - 1)
    grid = tensor.new_full((c, H, W), pad_val)
    idx = 0
    for r in range(ncol):
        for col in range(nrow):
            if idx >= b:
                break
            top = r * (h + padding)
            left = col * (w + padding)
            grid[:, top:top + h, left:left + w] = tensor[idx]
            idx += 1
    return grid

def chw_to_pil_uint8(chw: torch.Tensor) -> Image.Image:
    x = chw.detach().float().cpu()
   
    if x.min() < 0:
        x = denormalize_m11_to_01(x)
    x = (x * 255.0).clamp(0, 255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(x)


@dataclass
class Config:
    hidden_dim: int = 768
    heads: int = 12
    blocks_dual: int = 6
    blocks_single: int = 12
    patch_size: int = 2           
    dropout: float = 0.0

    seed: int = 42
    adaln_cond_dim: int = 768 + 512  

    image_size: int = 512
    batch_size: int = 2
    grad_accum: int = 4
    lr: float = 1e-4
    weight_decay: float = 0.01
    max_epochs: int = 1
    grad_clip: float = 1.0
    mixed_precision: str = "bf16"    
    use_snr_weighting: bool = False  

    data_root: str = "/path/to/coyo/images"
    metadata_parquet: str = "/path/to/coyo/metadata.parquet"
    max_samples: Optional[int] = None
    clip_sim_threshold: float = 0.3

    hf_stream: bool = False
    hf_dataset_id: str = "kakaobrain/coyo-700m"
    hf_split: str = "train"
    hf_caption_keys: str = "text,caption"  

    out_dir: str = "./fluxmini_runs"
    sample_every: int = 1000
    recon_every: int = 500
    save_every: int = 1000

    t5_model: str = "google/t5-v1_1-base"
    clip_model: str = "openai/clip-vit-large-patch14"
    vae_model: str = "madebyollin/sdxl-vae-fp16-fix"

    use_wandb: bool = False
    wandb_project: str = "flux-mini"
    wandb_run_name: str = "run"

    
    sample_prompts: str = "a cat wizard,a futuristic city at night,abstract colorful patterns"
    sample_steps: int = 30


class COYODataset(Dataset):
    def __init__(self, root: str, parquet_path: str, size: int = 512,
                 max_samples: Optional[int] = None, clip_thr: float = 0.3):
        import pandas as pd  
        self.root = Path(root)
        meta = pd.read_parquet(parquet_path)
        if max_samples:
            meta = meta.head(max_samples)
        if "clip_similarity_vitb32" in meta.columns:
            meta = meta[meta["clip_similarity_vitb32"] >= clip_thr]
        if {"width", "height"}.issubset(meta.columns):
            meta = meta[(meta["width"] >= size) & (meta["height"] >= size)]
        meta = meta.dropna(subset=["filepath", "text"], how="any").reset_index(drop=True)
        self.meta = meta
        self.size = size
        print(f"[COYO local] Loaded {len(self.meta)} items")

    def __len__(self): return len(self.meta)

    def __getitem__(self, i):
        r = self.meta.iloc[i]
        img = Image.open(self.root / r["filepath"]).convert("RGB")
        img = normalize_img_01_to_m11(pil_to_tensor(pil_resize(img, self.size)))
        cap = r["text"]
        return {"image": img, "caption": cap}



class HFCOYOStream(IterableDataset):
    def __init__(self, dataset_id: str, split: str, size: int, caption_keys: List[str]):
        super().__init__()
        self.dataset_id = dataset_id
        self.split = split
        self.size = size
        self.caption_keys = caption_keys
        self._ds: Optional[IterableDatasetDict] = None



        self.filter_re = None
        _filt = os.getenv("HF_FILTER", "")
        if _filt:
            if not any(ch in _filt for ch in r".*+?^$[](){}|\\"):
                words = re.split(r"[|,\s]+", _filt.strip())
                words = [w for w in words if w]
                if words:
                    _filt = r"\b(" + "|".join(map(re.escape, words)) + r")\b"
            self.filter_re = re.compile(_filt, re.IGNORECASE)
    def _ensure(self):
        if self._ds is None:
            repo = self.dataset_id
            name = None
            if ':' in repo:
                repo, name = repo.split(':', 1)
            kwargs = dict(split=self.split, streaming=True)
            if name:
                kwargs['name'] = name
            self._ds = load_dataset(repo, **kwargs, trust_remote_code=True)

    def _get_caption(self, row: Dict) -> Optional[str]:
        for k in self.caption_keys:
            if k in row and row[k]:
                txt = row[k]
                if isinstance(txt, list):
                    txt = txt[0] if len(txt) > 0 else None
                if isinstance(txt, str) and len(txt.strip()) > 0:
                    return txt.strip()
        return None

    def _get_image(self, row: Dict) -> Optional[Image.Image]:
        img = None
        if "image" in row:
            im = row["image"]
            if isinstance(im, Image.Image):
                img = im
            else:
                try:
                    img = Image.fromarray(np.array(im))
                except Exception:
                    img = None
        elif "jpg" in row:
            try:
                img = Image.open(row["jpg"]).convert("RGB")
            except Exception:
                img = None
        return img

    def __iter__(self):
        self._ensure()
        for row in self._ds:
            img = self._get_image(row)
            cap = self._get_caption(row)
            if img is None or cap is None:
                continue
            if self.filter_re is not None and not self.filter_re.search(cap):
                continue
            img = normalize_img_01_to_m11(pil_to_tensor(pil_resize(img.convert("RGB"), self.size)))
            yield {"image": img, "caption": cap}


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    imgs = torch.stack([b["image"] for b in batch], dim=0)
    caps = [b["caption"] for b in batch]
    return {"image": imgs, "caption": caps}


class VAEManager:
    def __init__(self, cfg: Config, device):
        dtype = torch.bfloat16 if cfg.mixed_precision == "bf16" else torch.float16 if cfg.mixed_precision == "fp16" else torch.float32
        self.vae = AutoencoderKL.from_pretrained(cfg.vae_model, torch_dtype=dtype).to(device)
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad_(False)
        self.scaling = getattr(self.vae.config, "scaling_factor", 0.13025)
        self.latent_ch = int(getattr(self.vae.config, "latent_channels", 4))

    @torch.no_grad()
    def encode(self, images):  
        dtype = next(self.vae.parameters()).dtype
        device = next(self.vae.parameters()).device
        images = images.to(device=device, dtype=dtype)
        lat = self.vae.encode(images).latent_dist.sample()
        return lat * self.scaling

    @torch.no_grad()
    def decode(self, lat):
        dtype = next(self.vae.parameters()).dtype
        device = next(self.vae.parameters()).device
        lat = lat.to(device=device, dtype=dtype)
        img = self.vae.decode(lat / self.scaling).sample
        return img


class TextEncoders:
    def __init__(self, cfg: Config, device):
        dtype = torch.bfloat16 if cfg.mixed_precision == "bf16" else torch.float16 if cfg.mixed_precision == "fp16" else torch.float32
        self.t5_tok = T5Tokenizer.from_pretrained(cfg.t5_model)
        self.t5 = T5EncoderModel.from_pretrained(cfg.t5_model, torch_dtype=dtype).to(device)
        self.clip_tok = CLIPTokenizer.from_pretrained(cfg.clip_model)
        self.clip = CLIPTextModel.from_pretrained(cfg.clip_model, torch_dtype=dtype).to(device)
        self.t5.eval()
        self.clip.eval()
        for m in (self.t5, self.clip):
            for p in m.parameters():
                p.requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def encode(self, prompts: List[str]):
        t5_in = self.t5_tok(prompts, padding="max_length", truncation=True, max_length=256, return_tensors="pt").to(self.device)
        t5_out = self.t5(input_ids=t5_in.input_ids, attention_mask=t5_in.attention_mask)
        txt_seq = t5_out.last_hidden_state  
        cl_in = self.clip_tok(prompts, padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(self.device)
        cl_out = self.clip(input_ids=cl_in.input_ids, attention_mask=cl_in.attention_mask)
        pooled = cl_out.pooler_output 
        return txt_seq, pooled


class MultiScaleRoPE:
    def __init__(self, head_dim: int, scales=(1.0, 2.0, 4.0)):
        self.hdim = head_dim
        self.half = head_dim // 2
        self.scales = scales
        self.use_multi = (self.half % len(scales) == 0)
        self.base_inv = None

    def _inv_freq(self, device, dtype):
        if self.base_inv is None or self.base_inv.device != device or self.base_inv.dtype != dtype:
            inv = torch.exp(-math.log(10000) * torch.arange(0, self.half, device=device, dtype=dtype) / self.half)
            self.base_inv = inv
        return self.base_inv

    def cos_sin(self, N, device, dtype):
        inv = self._inv_freq(device, dtype)
        if self.use_multi:
            per = self.half // len(self.scales)
            invs = []
            start = 0
            for s in self.scales:
                invs.append(inv[start:start+per] * s)
                start += per
            if start < self.half:
                invs.append(inv[start:] * self.scales[-1])
            inv = torch.cat(invs, dim=0)
        ang = torch.outer(torch.arange(N, device=device, dtype=dtype), inv)  
        return ang.cos()[None,None,:,:], ang.sin()[None,None,:,:]  

def apply_rope(q, k, cos, sin):
    q1, q2 = q[..., ::2], q[..., 1::2]
    k1, k2 = k[..., ::2], k[..., 1::2]
    q_rot = torch.stack([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1).flatten(-2)
    k_rot = torch.stack([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1).flatten(-2)
    return q_rot, k_rot



class AdaLNZeroPP(nn.Module):

    def __init__(self, hidden: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden * 6)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, cond):
        h = self.norm(x)
        params = self.mlp(cond).unsqueeze(1) 
        shift_msa, scale_msa, gate_msa, shift_ff, scale_ff, gate_ff = params.chunk(6, dim=-1)
        msa_in = h * (1 + scale_msa) + shift_msa
        ffn_in = h * (1 + scale_ff) + shift_ff
        gate_msa = gate_msa.sigmoid()
        gate_ff  = gate_ff.sigmoid()
        return msa_in, ffn_in, gate_msa, gate_ff



class AttnCore(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.0, rope: Optional[MultiScaleRoPE]=None):
        super().__init__()
        self.dim = dim; self.heads = heads; self.hdim = dim // heads
        self.qkv = nn.Linear(dim, dim*3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.rope = rope

    def _split(self, x):
        q,k,v = x.chunk(3, dim=-1)
        B,N,_ = q.shape; H=self.heads; Dh=self.hdim
        q = q.view(B,N,H,Dh).transpose(1,2)
        k = k.view(B,N,H,Dh).transpose(1,2)
        v = v.view(B,N,H,Dh).transpose(1,2)
        return q,k,v

    def forward(self, x_q, x_kv):
        qkv_q = self.qkv(x_q)
        qkv_kv = self.qkv(x_kv)
        q,_,_ = self._split(qkv_q)
        _,k,v = self._split(qkv_kv)
        if self.rope is not None:
            N = q.shape[2]
            cos, sin = self.rope.cos_sin(N, q.device, q.dtype)
            q,k = apply_rope(q,k,cos,sin)
        scale = self.hdim ** -0.5
        attn = (q * scale) @ k.transpose(-2,-1)
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = out.transpose(1,2).contiguous().view(x_q.shape[0], x_q.shape[1], self.dim)
        out = self.proj(out)
        return self.drop(out)

class MMDiTBlockDual(nn.Module):

    def __init__(self, hidden, heads, cond_dim, dropout=0.0, rope_img=True, rope_txt=False, alpha: float=0.0):
        super().__init__()
        self.alpha = alpha
        self.adaln_img = AdaLNZeroPP(hidden, cond_dim)
        self.adaln_txt = AdaLNZeroPP(hidden, cond_dim)
        self.sa_img = AttnCore(hidden, heads, dropout, rope=MultiScaleRoPE(hidden//heads) if rope_img else None)
        self.sa_txt = AttnCore(hidden, heads, dropout, rope=MultiScaleRoPE(hidden//heads) if rope_txt else None)
        self.ca_img_from_txt = AttnCore(hidden, heads, dropout, rope=None)
        self.ca_txt_from_img = AttnCore(hidden, heads, dropout, rope=None)
        self.ff_img = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, 4*hidden), nn.GELU(), nn.Linear(4*hidden, hidden)
        )
        self.ff_txt = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, 4*hidden), nn.GELU(), nn.Linear(4*hidden, hidden)
        )

    def forward(self, x_img, x_txt, cond):
        msa_in_img, ffn_in_img, gate_msa_img, gate_ff_img = self.adaln_img(x_img, cond)
        msa_in_txt, ffn_in_txt, gate_msa_txt, gate_ff_txt = self.adaln_txt(x_txt, cond)
        x_img = x_img + gate_msa_img * self.sa_img(msa_in_img, msa_in_img)
        x_txt = x_txt + gate_msa_txt * self.sa_txt(msa_in_txt, msa_in_txt)
        if self.alpha > 0:
            x_img = (1-self.alpha) * x_img + self.alpha * self.ca_img_from_txt(msa_in_img, msa_in_txt)
            x_txt = (1-self.alpha) * x_txt + self.alpha * self.ca_txt_from_img(msa_in_txt, msa_in_img)
        x_img = x_img + gate_ff_img * self.ff_img(ffn_in_img)
        x_txt = x_txt + gate_ff_txt * self.ff_txt(ffn_in_txt)
        return x_img, x_txt

class MMDiTBlockSingle(nn.Module):
    def __init__(self, hidden, heads, cond_dim, dropout=0.0, rope=True):
        super().__init__()
        self.adaln = AdaLNZeroPP(hidden, cond_dim)
        self.sa = AttnCore(hidden, heads, dropout, rope=MultiScaleRoPE(hidden//heads) if rope else None)
        self.ff = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, 4*hidden), nn.GELU(), nn.Linear(4*hidden, hidden)
        )

    def forward(self, x_img, cond):
        msa_in, ffn_in, g_msa, g_ff = self.adaln(x_img, cond)
        x_img = x_img + g_msa * self.sa(msa_in, msa_in)
        x_img = x_img + g_ff  * self.ff(ffn_in)
        return x_img


class FluxMini(nn.Module):
    def __init__(self, in_ch, cfg: Config):
        super().__init__()
        H = cfg.hidden_dim; P = cfg.patch_size
        self.in_ch = in_ch; self.P = P; self.hidden = H

        self.cond_dim = H + 512

        self.patch_embed = nn.Conv2d(in_ch, H, kernel_size=P, stride=P)
        self.unpatch = nn.Conv2d(H, in_ch * (P*P), kernel_size=1)

        self.pos2d = self._build_pos2d(H)

        self.txt_proj = nn.Linear(768, H)     
        self.pool_proj = nn.Linear(768, H)     
        self.time_mlp = nn.Sequential(
            nn.Linear(H, 4*H), nn.SiLU(), nn.Linear(4*H, 512)
        )

        dual_blocks = []
        for i in range(cfg.blocks_dual):
            alpha = 0.0 if cfg.blocks_dual <= 1 else i / (cfg.blocks_dual - 1)
            dual_blocks.append(MMDiTBlockDual(H, cfg.heads, self.cond_dim, cfg.dropout, rope_img=True, rope_txt=False, alpha=alpha))
        self.dual = nn.ModuleList(dual_blocks)

        self.single = nn.ModuleList([
            MMDiTBlockSingle(H, cfg.heads, self.cond_dim, cfg.dropout, rope=True)
            for _ in range(cfg.blocks_single)
        ])

        self.norm_out = nn.LayerNorm(H)

    def _build_pos2d(self, dim):
        class Pos2D(nn.Module):
            def __init__(self, d):
                super().__init__(); self.d = d; self.half = d//2
                inv = torch.exp(-math.log(10000) * torch.arange(0, self.half, dtype=torch.float32) / self.half)
                self.register_buffer("inv", inv, persistent=False)
            def forward(self, h, w, device, dtype):
                y = torch.arange(h, device=device, dtype=dtype)
                x = torch.arange(w, device=device, dtype=dtype)
                yy, xx = torch.meshgrid(y,x,indexing="ij")
                def enc(coord):
                    ang = torch.einsum("hw,d->hwd", coord, self.inv.to(device=device, dtype=dtype))
                    return torch.cat([ang.sin(), ang.cos()], dim=-1)
                pe = torch.cat([enc(xx), enc(yy)], dim=-1)   
                pe = pe.view(1, -1, self.d)
                pe = pe[:, :(h*w), :]
                return pe
        return Pos2D(dim)

    def time_embed(self, t: torch.Tensor, device, H):
        half = H // 2
        inv = torch.exp(-math.log(10000) * torch.arange(0, half, device=device) / half)
        sin_inp = torch.einsum("b,d->bd", t, inv)
        te = torch.cat([sin_inp.sin(), sin_inp.cos()], dim=-1) 
        if te.shape[1] != H:
            pad = H - te.shape[1]
            te = F.pad(te, (0, pad))
        return self.time_mlp(te)

    def forward(self, x_noisy, t_cont, txt_tokens, pooled):
        B,C,H0,W0 = x_noisy.shape
        x = self.patch_embed(x_noisy)                   
        h, w = x.shape[2], x.shape[3]
        x = rearrange(x, "b c h w -> b (h w) c")        
        x = x + self.pos2d(h,w,x.device,x.dtype)

        ctx = self.txt_proj(txt_tokens)                  
        pooled_h = self.pool_proj(pooled)               

        t_h = self.time_embed(t_cont, x.device, self.hidden)   
        cond = torch.cat([pooled_h, t_h], dim=-1)             

        ctx_short = ctx[:, :128]
        for blk in self.dual:
            x, ctx_short = blk(x, ctx_short, cond)

        for blk in self.single:
            x = blk(x, cond)

        x = self.norm_out(x)
        x = rearrange(x, "b (h w) c -> b c h w", h=h, w=w)
        out = nn.functional.conv2d(x, self.unpatch.weight, self.unpatch.bias)  
        out = rearrange(out, "b (c p1 p2) h w -> b c (h p1) (w p2)", p1=self.P, p2=self.P)
        return out  



@torch.no_grad()
def add_rectified_noise(x0, eps, t):
    while t.dim() < x0.dim():
        t = t.unsqueeze(-1)
    return (1 - t) * x0 + t * eps

@torch.no_grad()
def snr_weight(t, eps=1e-4):
    return 1.0 / (t + eps)


@torch.no_grad()
def rf_euler_sample(model: FluxMini, vae: VAEManager, txt: TextEncoders, prompt: str,
                    steps: int = 30, h: int = 512, w: int = 512, device="cuda"):
    model.eval()
    seq, pooled = txt.encode([prompt])
    H, W = h//8, w//8 
    lat = torch.randn(1, vae.latent_ch, H, W, device=device)
    for s in range(steps):
        t = 1.0 - s/steps
        t_t = torch.tensor([t], device=device)
        v = model(lat, t_t, seq, pooled)
        lat = lat - v * (1.0/steps)
    imgs = vae.decode(lat)
    return imgs[0]  



def set_seeds(seed):
    if seed is None:
        return
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(cfg: Config):
    accelerator = Accelerator(gradient_accumulation_steps=cfg.grad_accum)
    device = accelerator.device

    import random, numpy as np, os

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    os.environ.setdefault("PYTHONHASHSEED", str(cfg.seed))
    g = torch.Generator(device=device)
    g.manual_seed(int(cfg.seed) + int(getattr(accelerator, "process_index", 0)))
    import time as _time
    def _log_main(*a, **k):
        if accelerator.is_local_main_process:
            print(*a, **k, flush=True)
    _log_main("Accelerator device:", device)


    run_dir = Path(cfg.out_dir) / time.strftime("run_%Y%m%d_%H%M%S")
    (run_dir/"ckpts").mkdir(parents=True, exist_ok=True)
    (run_dir/"samples").mkdir(exist_ok=True)
    json.dump(asdict(cfg), open(run_dir/"config.json","w"), indent=2)

    if cfg.hf_stream:
        caption_keys = [k.strip() for k in cfg.hf_caption_keys.split(",") if k.strip()]
        ds = HFCOYOStream(cfg.hf_dataset_id, cfg.hf_split, cfg.image_size, caption_keys)
        loader = DataLoader(ds, batch_size=cfg.batch_size, num_workers=0, collate_fn=collate_fn)
        print(f"[HF stream] {cfg.hf_dataset_id} split={cfg.hf_split} streaming...")
    else:
        ds = COYODataset(cfg.data_root, cfg.metadata_parquet, cfg.image_size, cfg.max_samples, cfg.clip_sim_threshold)
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)

    vae = VAEManager(cfg, device)
    txt = TextEncoders(cfg, device)
    _vparam = next(vae.vae.parameters())
    _log_main(f"VAE dtype={_vparam.dtype} device={_vparam.device} latent_ch={getattr(vae,'latent_ch','?')}")
    _t5p = next(txt.t5.parameters()); _clipp = next(txt.clip.parameters())
    _log_main(f"T5  dtype={_t5p.dtype} device={_t5p.device}")
    _log_main(f"CLIP dtype={_clipp.dtype} device={_clipp.device}")


    model = FluxMini(vae.latent_ch, cfg)
    start_step = 0
    if getattr(cfg, "resume_from", ""):
        ck = torch.load(cfg.resume_from, map_location="cpu")
        sd = ck.get("model", ck)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        try:
            start_step = int(ck.get("step", 0))
        except Exception:
            start_step = 0
        if accelerator.is_local_main_process:
            print(f"[resume] loaded {cfg.resume_from} (start_step={start_step}, missing={len(missing)}, unexpected={len(unexpected)})")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9,0.999), weight_decay=cfg.weight_decay)

    model, opt = accelerator.prepare(model, opt)  

    use_wandb = cfg.use_wandb and accelerator.is_local_main_process
    if use_wandb:
        import wandb
        wandb.init(project=cfg.wandb_project, name=cfg.wandb_run_name, config=asdict(cfg))
    global_step = start_step
    model.train()
    _print_every = int(os.getenv("LOG_EVERY", "1"))
    _show_shapes = os.getenv("LOG_SHAPES", "1").lower() in ("1","true","y","yes")
    _log_main("Starting training loop… (LOG_EVERY=", _print_every, ", LOG_SHAPES=", _show_shapes, ")")


    for epoch in range(cfg.max_epochs):
        if accelerator.is_local_main_process:
            print(f"Epoch {epoch+1}/{cfg.max_epochs}")
        for batch in loader:
            with accelerator.accumulate(model):
                images = batch["image"].to(device)  
                captions = batch["caption"]

                with torch.no_grad():
                    images = images.to(next(vae.vae.parameters()).dtype)
                    latents = vae.encode(images)
                    seq, pooled = txt.encode(captions)

                B = latents.size(0)
                t = torch.rand(B, device=device, generator=g)
                eps = randn_like_compat(latents, generator=g)
                noisy = add_rectified_noise(latents, eps, t)
                target = eps - latents 

                with accelerator.autocast():
                    pred = model(noisy, t, seq, pooled)
                    if cfg.use_snr_weighting:
                        w = snr_weight(t).view(-1,1,1,1)
                        loss = (w * (pred - target) ** 2).mean()
                    else:
                        loss = F.mse_loss(pred, target)
                _iter_start = locals().get("_iter_start", None)
                if _iter_start is None:
                    _iter_start = _time.time()
                _iter_time = _time.time() - _iter_start
                _iter_start = _time.time()

                if accelerator.is_local_main_process and (global_step % _print_every == 0):
                    msg = [f"[epoch {epoch+1} step {global_step}] loss={float(loss.detach().cpu()):.6f} ",
                           f"t_mean={float(t.mean().cpu()):.3f} ",
                           f"iter_s={_iter_time:.3f}"]
                    if _show_shapes:
                        msg += [f" imgs={tuple(images.shape)}{str(images.dtype).replace('torch.','')}",
                                f" lat={tuple(latents.shape)}{str(latents.dtype).replace('torch.','')}"]
                    _log_main(*msg)


                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step(); opt.zero_grad()

            global_step += 1

            if accelerator.is_local_main_process and use_wandb:
                import wandb
                wandb.log({"train/loss": float(loss.detach().cpu())}, step=global_step)

            _log_main(f"[step {global_step}] recon-every hit");
            if accelerator.is_local_main_process and (global_step % cfg.recon_every == 0):
                with torch.no_grad():
                    n = min(16, images.shape[0])
                    real = denormalize_m11_to_01(images[:n].detach().cpu())
                    rec = vae.decode(vae.encode(images[:n])).detach().cpu()
                    grid_real = make_grid(real, nrow=min(8,n), padding=2)
                    grid_rec = make_grid(rec, nrow=min(8,n), padding=2)
                    chw_real = grid_real
                    chw_rec  = grid_rec
                    img_real = chw_to_pil_uint8(chw_real)
                    img_rec  = chw_to_pil_uint8(chw_rec)
                    img_real.save(run_dir/"samples"/f"recon_real_step{global_step}.png")
                    img_rec.save(run_dir/"samples"/f"recon_vae_step{global_step}.png")
                    if use_wandb:
                        wandb.log({
                            "recon/real":  wandb.Image(img_real, caption="real"),
                            "recon/vae":   wandb.Image(img_rec,  caption="vae recon"),
                        }, step=global_step)

            _log_main(f"[step {global_step}] sample-every hit");
            if accelerator.is_local_main_process and (global_step % cfg.sample_every == 0):
                prompts = [p.strip() for p in cfg.sample_prompts.split(",") if p.strip()]
                with torch.no_grad():
                    images_out = []
                    for p in prompts:
                        out = rf_euler_sample(accelerator.unwrap_model(model), vae, txt, p,
                                              steps=cfg.sample_steps, h=cfg.image_size, w=cfg.image_size, device=device)
                        images_out.append(out.cpu())
                    grid = make_grid(torch.stack(images_out, dim=0), nrow=min(4, len(images_out)), padding=2)
                    img_pil = chw_to_pil_uint8(grid)
                    img_pil.save(run_dir/"samples"/f"samples_step{global_step}.png")
                    if use_wandb:
                        wandb.log({"samples/grid": wandb.Image(img_pil)}, step=global_step)

            _log_main(f"[step {global_step}] save-every hit");
            if accelerator.is_local_main_process and (global_step % cfg.save_every == 0):
                ck = run_dir/"ckpts"/f"fluxmini_step_{global_step}.pt"
                torch.save({"step": global_step,
                            "model": accelerator.unwrap_model(model).state_dict(),
                            "cfg": asdict(cfg)}, ck)
                if use_wandb:
                    import wandb
                    wandb.log({"ckpt/step": global_step}, step=global_step)

    if accelerator.is_local_main_process:
        ck = run_dir/"ckpts"/f"fluxmini_final.pt"
        torch.save({"step": global_step,
                    "model": accelerator.unwrap_model(model).state_dict(),
                    "cfg": asdict(cfg)}, ck)
        print(f"Saved final checkpoint: {ck}")


def parse_args() -> Config:
    p = argparse.ArgumentParser()
    p.add_argument("--hf_stream", type=str, default="false")
    p.add_argument("--hf_dataset_id", type=str, default="kakaobrain/coyo-700m")
    p.add_argument("--hf_split", type=str, default="train")
    p.add_argument("--hf_caption_keys", type=str, default="text,caption")
    p.add_argument("--data_root", type=str, default="/path/to/coyo/images")
    p.add_argument("--metadata_parquet", type=str, default="/path/to/coyo/metadata.parquet")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--clip_sim_threshold", type=float, default=0.3)

    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_epochs", type=int, default=1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--mixed_precision", type=str, default="bf16")
    p.add_argument("--use_snr_weighting", action="store_true")

    p.add_argument("--hidden_dim", type=int, default=768)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--blocks_dual", type=int, default=6)
    p.add_argument("--blocks_single", type=int, default=12)
    p.add_argument("--patch_size", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.0)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="./fluxmini_runs")
    p.add_argument("--sample_every", type=int, default=1000)
    p.add_argument("--recon_every", type=int, default=500)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--use_wandb", type=str, default="false")
    p.add_argument("--wandb_project", type=str, default="flux-mini")
    p.add_argument("--wandb_run_name", type=str, default="run")

    p.add_argument("--t5_model", type=str, default="google/t5-v1_1-base")
    p.add_argument("--clip_model", type=str, default="openai/clip-vit-large-patch14")
    p.add_argument("--vae_model", type=str, default="madebyollin/sdxl-vae-fp16-fix")

    p.add_argument("--sample_prompts", type=str, default="a cat wizard,a futuristic city at night,abstract colorful patterns")
    p.add_argument("--sample_steps", type=int, default=30)
    p.add_argument("--resume_from", type=str, default="")


    a = p.parse_args()

    def to_bool(s: str) -> bool:
        return str(s).lower() in ("1","true","yes","y")

    cfg = Config(
        hidden_dim=a.hidden_dim,
        heads=a.heads,
        blocks_dual=a.blocks_dual,
        blocks_single=a.blocks_single,
        patch_size=a.patch_size,
        dropout=a.dropout,
        seed=a.seed,
        image_size=a.image_size,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        lr=a.lr,
        weight_decay=a.weight_decay,
        max_epochs=a.max_epochs,
        grad_clip=a.grad_clip,
        mixed_precision=a.mixed_precision,
        use_snr_weighting=a.use_snr_weighting,
        data_root=a.data_root,
        metadata_parquet=a.metadata_parquet,
        max_samples=a.max_samples,
        clip_sim_threshold=a.clip_sim_threshold,
        hf_stream=to_bool(a.hf_stream),
        hf_dataset_id=a.hf_dataset_id,
        hf_split=a.hf_split,
        hf_caption_keys=a.hf_caption_keys,
        out_dir=a.out_dir,
        sample_every=a.sample_every,
        recon_every=a.recon_every,
        save_every=a.save_every,
        use_wandb=to_bool(a.use_wandb),
        wandb_project=a.wandb_project,
        wandb_run_name=a.wandb_run_name,
        t5_model=a.t5_model,
        clip_model=a.clip_model,
        vae_model=a.vae_model,
        sample_prompts=a.sample_prompts,
        sample_steps=a.sample_steps,
    )
    cfg.adaln_cond_dim = cfg.hidden_dim + 512
    setattr(cfg, "resume_from", a.resume_from)
    return cfg



def main():
    cfg = parse_args()
    set_seeds(getattr(cfg, "seed", None))
    if torch.cuda.is_available():
        print(f"🚀 CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("Running without CUDA (TPU/CPU).")
    train(cfg)

if __name__ == "__main__":
    main()