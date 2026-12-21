"""Arvutusseade: NVIDIA (cuda) -> Apple Silicon (mps) -> protsessor (cpu)."""
import torch


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


DEVICE = pick_device()
# float16 kiirendab GPU-l; protsessoril pole kõik mudeli operatsioonid float16-s toetatud
MODEL_DTYPE = torch.float32 if DEVICE == "cpu" else torch.float16
