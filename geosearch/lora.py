"""LoRA-adapterid DINOv2 tähelepanukihtidele (peenhäälestus).

Adapterifail (.pt): dict(config=dict(base, blocks, targets, rank, alpha), state={nimi: tensor}).
Päringu ja indeksi jaoks liidetakse adapter kaaludesse (merge), nii et kiirus on sama mis alusmudelil.
"""
import hashlib
from pathlib import Path

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """y = W x + (alpha / rank) · B A x; A ja B on treenitavad, W külmutatud."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / rank ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))  # algul adapter = 0

    def forward(self, x):
        return self.base(x) + (x @ self.A.T.to(x.dtype) @ self.B.T.to(x.dtype)) * self.scale

    def merged(self) -> nn.Linear:
        lin = self.base
        lin.weight.data += (self.B @ self.A).to(lin.weight.dtype) * self.scale
        return lin


def _attn(model, i):
    return model.encoder.layer[i].attention.attention


def apply_lora(model, blocks, targets=("query", "value"), rank=16, alpha=32):
    """Lisab LoRA valitud plokkide (indeksid) tähelepanu lineaarkihtidele; kõik muu külmutatakse."""
    for p in model.parameters():
        p.requires_grad = False
    for i in blocks:
        att = _attn(model, i)
        for t in targets:
            setattr(att, t, LoRALinear(getattr(att, t), rank, alpha))
    return dict(blocks=list(blocks), targets=list(targets), rank=rank, alpha=alpha)


def lora_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if n.endswith((".A", ".B"))}


def save_adapter(model, config, path, base="facebook/dinov2-base"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=dict(config, base=base), state=lora_state(model)), path)


def load_adapter(model, path, merge=True):
    """Rakendab adapterifaili mudelile; merge=True liidab selle kaaludesse."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    c = d["config"]
    apply_lora(model, c["blocks"], c["targets"], c["rank"], c["alpha"])
    missing = set(lora_state(model)) - set(d["state"])
    if missing:
        raise ValueError(f"adapteris puuduvad kaalud: {sorted(missing)[:3]} ...")
    model.load_state_dict(d["state"], strict=False)
    if merge:
        for i in c["blocks"]:
            att = _attn(model, i)
            for t in c["targets"]:
                setattr(att, t, getattr(att, t).merged())
    return c


def adapter_id(path):
    """Adapterifaili lühike kontrollsumma (indeksi ja päringu sidumiseks)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16] if path else None
