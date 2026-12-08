"""Task-4 v2 dataset — cache loader + augment_v2 + optional pseudo-label mix."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _SRC / "common", _HERE, _SRC / "v1"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from v1 import CAT_TO_HF                                   # noqa: E402
from v1.cache_v1 import load_cached                          # noqa: E402
from v1.dataset_v1 import collate_v1                         # noqa: E402
from v2.augment_v2 import augment_v2                         # noqa: E402

IMAGE_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], np.float32)

collate_v2 = collate_v1


class Task4V2Dataset(Dataset):
    """Domain-matched Task-4 dataset supporting M=448 labels & pseudo mix."""

    def __init__(self, cache_dir, image_ids, data_dir=None,
                 train=True, img_size=896, mask_lab_size=448,
                 mosaic_p=0.22, cutmix_p=0.18, warmup_epochs=3,
                 seed=0, gt_map=None, pool_ids=None,
                 extra_cache_dir=None, extra_ids=None):
        self.cache_dir = Path(cache_dir)
        self.entries = [(self.cache_dir, iid) for iid in image_ids]
        if train and extra_cache_dir and extra_ids:
            ex_dir = Path(extra_cache_dir)
            for eid in extra_ids:
                if (ex_dir / f"{eid}.npz").exists():
                    self.entries.append((ex_dir, eid))
        self.ids = [iid for _, iid in self.entries]
        self.train = train
        self.T = int(img_size)
        self.M = int(mask_lab_size)
        self.mosaic_p = float(mosaic_p)
        self.cutmix_p = float(cutmix_p)
        self.warmup_epochs = int(warmup_epochs)
        self.seed = int(seed)
        self._epoch = 0
        self.pool_entries = [(self.cache_dir, iid)
                             for iid in (pool_ids or [])]
        if train and extra_cache_dir and extra_ids:
            ex_dir = Path(extra_cache_dir)
            for eid in extra_ids:
                if (ex_dir / f"{eid}.npz").exists():
                    self.pool_entries.append((ex_dir, eid))
        self._pool_cache = {}
        self.gt_map = gt_map or {}
        self.data_dir = data_dir

    def set_epoch(self, epoch):
        self._epoch = int(epoch)

    def _sample_rng(self, idx):
        return np.random.RandomState(
            (self.seed * 1000003 + self._epoch * 9176 + idx) % (2**31))

    def _load(self, cdir, iid):
        d = load_cached(iid, cdir)
        return (d["img"], d["pan"], d["seg_cats"],
                tuple(int(x) for x in d["orig_hw"]))

    def _sample_mates(self, exclude_iid, rng, k=3):
        picks = []
        used = {exclude_iid}
        tries = 0
        while len(picks) < k and tries < 40 and self.pool_entries:
            tries += 1
            cdir, iid = self.pool_entries[
                int(rng.randint(0, len(self.pool_entries)))]
            if iid in used:
                continue
            used.add(iid)
            key = (str(cdir), iid)
            if key in self._pool_cache:
                item = self._pool_cache[key]
            else:
                try:
                    item = self._load(cdir, iid)[:3]
                except Exception:
                    continue
                if len(self._pool_cache) < 64:
                    self._pool_cache[key] = item
            picks.append(item)
        return picks

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        cdir, iid = self.entries[idx]
        img, pan, cats, orig_hw = self._load(cdir, iid)
        rng = self._sample_rng(idx)

        mosaic_items = None
        if self.train and self.pool_entries:
            mates = self._sample_mates(iid, rng, k=3)
            if mates:
                mosaic_items = [(img, pan, cats)] + mates

        im, pm, ct = augment_v2(
            img, pan, cats, rng,
            train=self.train, target=self.T,
            mosaic_items=mosaic_items,
            mosaic_p=self.mosaic_p if self.train else 0.0,
            cutmix_p=self.cutmix_p if self.train else 0.0,
            epoch=self._epoch, warmup_epochs=self.warmup_epochs)

        x = im.astype(np.float32) / 255.0
        x = (x - IMAGE_MEAN[None, None, :]) / IMAGE_STD[None, None, :]
        pixel_values = torch.from_numpy(x.transpose(2, 0, 1).copy())
        pixel_mask = torch.ones(self.T, self.T)

        pm_m = cv2.resize(pm.astype(np.int32), (self.M, self.M),
                          interpolation=cv2.INTER_NEAREST)
        ids_present = np.unique(pm_m[pm_m > 0])
        if ids_present.size:
            masks = (pm_m[None, :, :] == ids_present[:, None, None])
            mask_labels = torch.from_numpy(masks.astype(bool))
            cls = np.array([CAT_TO_HF[int(ct[int(v) - 1])]
                            for v in ids_present], dtype=np.int64)
            class_labels = torch.from_numpy(cls)
        else:
            mask_labels = torch.zeros(0, self.M, self.M, dtype=torch.bool)
            class_labels = torch.zeros(0, dtype=torch.int64)

        gt_segments = self.gt_map.get(iid, []) if not self.train else []
        return {
            "pixel_values": pixel_values,
            "pixel_mask": pixel_mask,
            "mask_labels": mask_labels,
            "class_labels": class_labels,
            "image_id": iid,
            "orig_hw": orig_hw,
            "gt_segments": gt_segments,
            "n_instances": int(ids_present.size),
        }
