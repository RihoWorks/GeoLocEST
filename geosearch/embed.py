"""Pildi globaalne kirjeldusvektor (DINOv2)."""
import numpy as np
import torch
import torch.nn.functional as F

from .device import DEVICE, MODEL_DTYPE

MODEL_NAME = "facebook/dinov2-base"
INPUT_PX = 224
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
GRID = INPUT_PX // 14  # 16 × 16 tükki (DINOv2 tüki külg 14 px)


def _load_pca(path, device):
    d = np.load(path)
    return tuple(torch.from_numpy(d[k]).float().to(device) for k in ("mu", "E", "ev"))


def _project(v, pca):
    """PCA + whitening + normeerimine."""
    mu, E, ev = pca
    return F.normalize(((v - mu) @ E) / ev.clamp_min(1e-12).sqrt(), dim=-1)


def _resize(x):
    return F.interpolate(x, (INPUT_PX, INPUT_PX), mode="bilinear", antialias=True, align_corners=False)


def _quarters(p):
    """B × 16 × 16 × C tükid -> 4 veerandit (vasak-ülemine, parem-ülemine, vasak-alumine, parem-alumine)."""
    h = GRID // 2
    return [p[:, :h, :h], p[:, :h, h:], p[:, h:, :h], p[:, h:, h:]]


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME, device: str = DEVICE,
                 pca=None, quad_pca=None, adapter=None):
        """pca: None -> vektor [CLS, keskmine] (1536);
        PCA fail (mu, E, ev) -> ruumiline püramiid [CLS, 1×1, 2×2] võrdsete osadega, PCA + whitening (512).
        quad_pca: veerandite PCA fail -> features() annab ka veerandite vektorid (poole väiksemad aknad).
        adapter: peenhäälestuse LoRA-adapteri fail (geosearch/lora.py); liidetakse kaaludesse."""
        from transformers import AutoModel
        self.device = device
        self.adapter = adapter

        model = AutoModel.from_pretrained(model_name, dtype=torch.float32)
        if adapter is not None:
            from .lora import load_adapter
            load_adapter(model, adapter, merge=True)
        self.model = model.to(MODEL_DTYPE).to(device).eval()

        self.pca = _load_pca(pca, device) if pca is not None else None
        self.quad_pca = _load_pca(quad_pca, device) if quad_pca is not None else None
        self.dim = self.model.config.hidden_size * 2 if self.pca is None else self.pca[1].shape[1]
        self.quad_dim = self.quad_pca[1].shape[1] if self.quad_pca is not None else 0

    @torch.inference_mode()
    def _forward(self, imgs):
        """imgs: list H×W×3 uint8 massiividest (suurus võib erineda) või tensor B×3×H×W uint8 -> viimane kiht."""
        if isinstance(imgs, torch.Tensor):
            x = imgs.to(self.device).float()
            if x.shape[-1] != INPUT_PX or x.shape[-2] != INPUT_PX:
                x = _resize(x)
        else:
            def tensor(im):
                return torch.from_numpy(np.ascontiguousarray(im)).to(self.device).permute(2, 0, 1)[None].float()
            x = torch.cat([_resize(tensor(im)) for im in imgs])
        x = (x / 255.0 - _MEAN.to(x.device)) / _STD.to(x.device)
        return self.model(pixel_values=x.to(self.model.dtype)).last_hidden_state.float()

    @torch.inference_mode()
    def __call__(self, imgs) -> np.ndarray:
        """Tagastab L2-normeeritud float16 vektorid (B, dim)."""
        h = self._forward(imgs)
        if self.pca is not None:
            return self.pyramid(h).half().cpu().numpy()
        cls = F.normalize(h[:, 0], dim=-1)
        avg = F.normalize(h[:, 1:].mean(1), dim=-1)
        v = F.normalize(torch.cat([cls, avg], -1), dim=-1)
        return v.half().cpu().numpy()

    @torch.inference_mode()
    def features(self, imgs):
        """Üks läbimine -> dict(vec (B, dim), quads (B, 4, quad_dim), whole (B, quad_dim)).

        quads = akna 4 veerandi vektorid (vasak-ülemine, parem-ülemine, vasak-alumine, parem-alumine);
        whole = kogu pildi tükkide keskmine samas ruumis: päringupilti võrreldakse veeranditega
        (docs/TEHNIKA.md 4. osa, „püramiidi veerandid kui sügavam zoom“)."""
        h = self._forward(imgs)
        out = dict(vec=self.pyramid(h).half().cpu().numpy())
        if self.quad_pca is None:
            return out

        p = h[:, 1:].reshape(len(h), GRID, GRID, -1)
        q = torch.stack(_quarters(p), 1).mean((2, 3))
        whole = h[:, 1:].mean(1)
        out["quads"] = _project(F.normalize(q, dim=-1), self.quad_pca).half().cpu().numpy()
        out["whole"] = _project(F.normalize(whole, dim=-1), self.quad_pca).half().cpu().numpy()
        return out

    @staticmethod
    def parts(h):
        """Viimase kihi väljund -> 6 normeeritud osa (B, 6, 768): CLS, 1×1 keskmine, 4 veerandi keskmised
        (vasak-ülemine, parem-ülemine, vasak-alumine, parem-alumine)."""
        p = h[:, 1:].reshape(len(h), GRID, GRID, -1)
        parts = [h[:, 0], p.mean((1, 2))] + [q.mean((1, 2)) for q in _quarters(p)]
        return F.normalize(torch.stack(parts, 1), dim=-1)

    @staticmethod
    def pyramid_raw(parts):
        """6 osa -> püramiidi vektor enne PCA-d (4608), iga osa kaaluga 1/6."""
        return F.normalize(parts.flatten(1), dim=-1)

    def pyramid(self, h):
        """Viimase kihi väljund -> püramiidi vektor pärast PCA + whitening'ut (vt docs/TEHNIKA.md 4. osa)."""
        return _project(self.pyramid_raw(self.parts(h)), self.pca)
