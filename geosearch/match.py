"""Täpne kontroll: DISK + LightGlue tunnuspunktid ja sarnasusteisendus (RANSAC)."""
import math

import cv2
import numpy as np
import torch
import kornia.feature as KF

from .device import DEVICE

MAX_KP = 2048


class Matcher:
    def __init__(self, device=DEVICE):
        self.device = device
        self.disk = KF.DISK.from_pretrained("depth").to(device).eval()
        self.lg = KF.LightGlueMatcher("disk").to(device).eval()

    @torch.inference_mode()
    def features(self, img: np.ndarray):
        """DISK tunnuspunktid: (punktid, kirjeldajad, LAF-id LightGlue jaoks, pildi (h, w))."""
        x = torch.from_numpy(img).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        f = self.disk(x, MAX_KP, pad_if_not_divisible=True)[0]
        kp = f.keypoints
        lafs = KF.laf_from_center_scale_ori(kp[None], torch.ones(1, len(kp), 1, 1, device=self.device))
        return kp, f.descriptors, lafs, img.shape[:2]

    @torch.inference_mode()
    def match(self, fa, fb, thresh_px: float = 6.0):
        """Tagastab dict(inliers, A 2x3 teisendus a->b, pts_a, pts_b) või None."""
        kpa, da, la, hwa = fa
        kpb, db, lb, hwb = fb
        if len(kpa) < 8 or len(kpb) < 8:
            return None

        # LightGlue: punktipaarid
        _, idx = self.lg(da, db, la, lb, hw1=hwa, hw2=hwb)
        if len(idx) < 6:
            return None
        pa = kpa[idx[:, 0]].cpu().numpy()
        pb = kpb[idx[:, 1]].cpu().numpy()

        # RANSAC: üks nihe + pööre + mõõtkava, millega sobib võimalikult palju paare
        A, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=thresh_px,
                                             maxIters=5000, confidence=0.999)
        if A is None:
            return None
        inl = inl.ravel().astype(bool)
        return dict(inliers=int(inl.sum()), A=A, pts_a=pa[inl], pts_b=pb[inl], n_matches=len(idx))


def similarity_params(A):
    """2x3 sarnasusteisendusest -> (mõõtkava, pöörde nurk kraadides)."""
    s = math.hypot(A[0, 0], A[1, 0])
    ang = math.degrees(math.atan2(A[1, 0], A[0, 0]))
    return s, ang
