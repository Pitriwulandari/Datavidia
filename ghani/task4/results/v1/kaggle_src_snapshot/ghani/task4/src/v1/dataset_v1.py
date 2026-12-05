"""Task-4 v1 dataset — cached npz items + augment -> Mask2Former targets.

Each sample returns a dict:
  pixel_values   float32 (3, T, T)  ImageNet-normalized
  pixel_mask     float32 (1, T, T)  ones (no padding — letterboxed)
  mask_labels    list[Tensor(N_i, M, M)] bool  (M = mask_lab_size)
  class_labels   list[Tensor(N_i,)]  int64 HF ids {0,1,2,3}
  image_id       str
  orig_hw        (H0, W0) int
  gt_segments    raw annotation segment dicts (native res, for PQ eval)

Mask labels are built at mask_lab_size (default T//4 = 224) via NEAREST
pan resize — Mask2Former samples masks at normalized coordinates so any
consistent resolution works, and tiny instances that vanish are simply
absent from the target list (matcher handles variable N).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _SRC / "common", _HERE]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cache_v1 import load_cached                          # noqa: E402
from augment_v1 import augment                             # noqa: E402
from common.splits import _annotation_path                # noqa: E402
from v1 import CAT_TO_HF                                   # noqa: E402

IMAGE_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _parse_segments(cell):
    if not isinstance(cell, str) or not cell.strip():
        return []
    try:
        return json.loads(cell)
    except Exception:
        return []


class Task4V1Dataset(Dataset):
    def __init__(self, cache_dir, image_ids, data_dir=None,
                 train=True, img_size=896, mask_lab_size=224,
                 mosaic_p=0.20, seed=0, gt_map=None, pool_ids=None):
        self.cache_dir = Path(cache_dir)
        self.ids = list(image_ids)
        self.train = train
        self.T = int(img_size)
        self.M = int(mask_lab_size)
        self.mosaic_p = mosaic_p
        self.seed = int(seed)
        self._epoch = 0
        # mosaic pool = OTHER train ids of the same fold (never val)
        self.pool_ids = list(pool_ids) if pool_ids else []
        self._pool_cache = {}
        # native GT segments for eval (image_id -> list of seg dicts)
        self.gt_map = gt_map or {}
        self.data_dir = data_dir
        # per-sample rng derived from (seed, idx, epoch) for reproducibility
        self._base_rng = np.random.RandomState(seed)

    def set_epoch(self, epoch):
        self._epoch = int(epoch)
        self._base_rng = np.random.RandomState(self.seed + epoch)

    def _sample_rng(self, idx):
        return np.random.RandomState(
            (self.seed * 1000003 + self._epoch * 9176 + idx) % (2**31))

    def _load(self, iid):
        d = load_cached(iid, self.cache_dir)
        return (d["img"], d["pan"], d["seg_cats"],
                tuple(int(x) for x in d["orig_hw"]))

    def _mosaic_pool(self, exclude_iid, rng, k=3):
        picks = []
        used = {exclude_iid}
        tries = 0
        while len(picks) < k and tries < 40 and self.pool_ids:
            tries += 1
            iid = self.pool_ids[int(rng.randint(0, len(self.pool_ids)))]
            if iid in used:
                continue
            used.add(iid)
            if iid in self._pool_cache:
                item = self._pool_cache[iid]
            else:
                try:
                    item = self._load(iid)[:3]
                except Exception:
                    continue
                if len(self._pool_cache) < 48:
                    self._pool_cache[iid] = item
            picks.append(item)
        return picks if len(picks) >= k else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        iid = self.ids[idx]
        img, pan, cats, orig_hw = self._load(iid)
        rng = self._sample_rng(idx)

        mosaic_items = None
        use_mosaic = (self.train and self.mosaic_p > 0.0
                      and len(self.pool_ids) >= 3
                      and float(rng.rand()) < self.mosaic_p)
        if use_mosaic:
            others = self._mosaic_pool(iid, rng, k=3)
            if others is not None:
                mosaic_items = [(img, pan, cats)] + others

        im, pm, ct = augment(img, pan, cats, rng,
                             train=self.train, target=self.T,
                             mosaic_items=mosaic_items,
                             mosaic_p=1.0 if mosaic_items is not None else 0.0)

        # pixel values normalized CHW
        x = im.astype(np.float32) / 255.0
        x = (x - IMAGE_MEAN[None, None, :]) / IMAGE_STD[None, None, :]
        pixel_values = torch.from_numpy(
            x.transpose(2, 0, 1).copy())
        pixel_mask = torch.ones(self.T, self.T)

        # mask labels at MxM via NEAREST pan resize
        pm_m = cv2.resize(pm.astype(np.int32), (self.M, self.M),
                          interpolation=cv2.INTER_NEAREST)
        ids_present = np.unique(pm_m[pm_m > 0])
        if ids_present.size:
            masks = (pm_m[None, :, :] == ids_present[:, None, None])
            mask_labels = torch.from_numpy(masks.astype(bool))
            # pan id v -> cats index v-1 -> HF id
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


def collate_v1(batch):
    """Stack pixel tensors; keep mask/class labels as per-image lists."""
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "pixel_mask": torch.stack([b["pixel_mask"] for b in batch]),
        "mask_labels": [b["mask_labels"] for b in batch],
        "class_labels": [b["class_labels"] for b in batch],
        "image_ids": [b["image_id"] for b in batch],
        "orig_hw": [b["orig_hw"] for b in batch],
        "gt_segments": [b["gt_segments"] for b in batch],
        "n_instances": [b["n_instances"] for b in batch],
    }


def load_gt_map(data_dir, image_ids):
    """image_id -> raw annotation segment dicts (native RLE)."""
    import pandas as pd
    ann = pd.read_csv(_annotation_path(Path(data_dir)))
    amap = dict(zip(ann["image_id"], ann["segments"]))
    out = {}
    for iid in image_ids:
        out[iid] = _parse_segments(amap.get(iid))
    return out


def default_cache_dir():
    here = Path(__file__).resolve()
    # src/v1/dataset_v1.py -> parents[2] = ghani/task4
    return here.parents[2] / "cache" / "v1_1280"


def default_data_dir():
    from common.splits import find_data_dir
    return find_data_dir()
