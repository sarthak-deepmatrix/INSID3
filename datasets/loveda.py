"""LoveDA in-context segmentation benchmark: a FIXED reference/target split.

Unlike the other dataset modules in this package (isaid.py, coco.py, ...), which resample
a random few-shot episode on every __getitem__ call, LoveDA uses a reference pool that was
selected ONCE by utils/loveda_dataset_prep.py (ai-dino repo, run outside this submodule) and
frozen on disk under <data_root>/LoveDA/{references,targets}/. Every access to a given
(target, class) pair always uses the same reference images for that class — there is no
per-call randomness — matching a "reference pool passed into the model once" deployment
protocol rather than an academic random-episode few-shot benchmark.

Expected layout (produced by utils/loveda_dataset_prep.py):
    <data_root>/LoveDA/manifest.json
    <data_root>/LoveDA/references/{images,masks}/<name>.png
    <data_root>/LoveDA/targets/{images,masks}/<name>.png

Mask pixel value 0 is LoveDA's no-data/ignore region (not a semantic class); it is excluded
from every class's binary mask via an ignore mask, mirroring datasets/isaid.py's boundary
handling.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
import PIL.Image as Image
from torch.utils.data import Dataset


class DatasetLoveDA(Dataset):
    def __init__(self, datapath: str, shots: int = 0):
        self.benchmark = 'loveda'
        self.datapath = datapath
        self.ref_img_path = os.path.join(datapath, 'references', 'images')
        self.ref_ann_path = os.path.join(datapath, 'references', 'masks')
        self.tgt_img_path = os.path.join(datapath, 'targets', 'images')
        self.tgt_ann_path = os.path.join(datapath, 'targets', 'masks')
        self.val_img_path = os.path.join(datapath, 'validation', 'images')
        self.val_ann_path = os.path.join(datapath, 'validation', 'masks')

        with open(os.path.join(datapath, 'manifest.json'), 'r') as f:
            self.manifest = json.load(f)

        self.class_ids = list(self.manifest['class_ids'])
        # shots<=0 (default) means "use every reference image containing the class" — the
        # fixed-pool protocol this dataset implements. A positive value deterministically
        # caps the per-class reference count, for parity with the --shots flag elsewhere.
        self.shot_cap = shots if shots and shots > 0 else None

        self.img_metadata_classwise = self._build_ref_classwise()
        self.img_metadata = self._build_split_metadata(self.manifest['target_names'], self.tgt_ann_path)
        # Optional held-out split carved out of targets by utils/loveda_add_validation.py
        # (ai-dino repo) — empty list if that script hasn't been run on this dataset yet.
        self.validation_names = list(self.manifest.get('validation_names', []))
        self.img_metadata_validation = (
            self._build_split_metadata(self.validation_names, self.val_ann_path)
            if self.validation_names else []
        )

    def _read_raw_mask(self, path: str) -> np.ndarray:
        return np.array(Image.open(path))

    def _build_ref_classwise(self) -> dict[int, list[str]]:
        classwise: dict[int, list[str]] = {c: [] for c in self.class_ids}
        for name in self.manifest['reference_names']:
            raw = self._read_raw_mask(os.path.join(self.ref_ann_path, f'{name}.png'))
            for c in np.unique(raw):
                c = int(c)
                if c in classwise:
                    classwise[c].append(name)
        return classwise

    def _build_split_metadata(self, names: list[str], ann_dir: str) -> list[tuple[str, int]]:
        metadata = []
        for name in names:
            raw = self._read_raw_mask(os.path.join(ann_dir, f'{name}.png'))
            for c in np.unique(raw):
                c = int(c)
                if self.img_metadata_classwise.get(c):
                    metadata.append((name, c))
        return metadata

    def __len__(self) -> int:
        return len(self.img_metadata)

    def _img_dir(self, split: str) -> str:
        return {'reference': self.ref_img_path, 'target': self.tgt_img_path,
                'validation': self.val_img_path}[split]

    def _ann_dir(self, split: str) -> str:
        return {'reference': self.ref_ann_path, 'target': self.tgt_ann_path,
                'validation': self.val_ann_path}[split]

    def read_img(self, name: str, is_ref: bool = False, split: str | None = None) -> Image.Image:
        if split is None:
            split = 'reference' if is_ref else 'target'
        return Image.open(os.path.join(self._img_dir(split), f'{name}.png')).convert('RGB')

    def read_mask(self, name: str, is_ref: bool = False, class_id: int = None,
                   split: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Binary mask for one class, plus a no-data ignore mask (raw pixel value 0)."""
        if split is None:
            split = 'reference' if is_ref else 'target'
        raw = self._read_raw_mask(os.path.join(self._ann_dir(split), f'{name}.png'))
        mask = torch.tensor((raw == class_id).astype(np.float32))
        ignore = torch.tensor((raw == 0).astype(np.float32))
        return mask, ignore

    def sample_episode(self, idx: int) -> tuple[str, int, list[str]]:
        tgt_name, class_id = self.img_metadata[idx]
        ref_names = list(self.img_metadata_classwise[class_id])
        if self.shot_cap is not None:
            ref_names = ref_names[:self.shot_cap]
        return tgt_name, class_id, ref_names

    def __getitem__(self, idx: int) -> dict:
        tgt_name, class_id, ref_names = self.sample_episode(idx)

        tgt_img = self.read_img(tgt_name, is_ref=False)
        tgt_mask, tgt_ignore_idx = self.read_mask(tgt_name, is_ref=False, class_id=class_id)

        ref_imgs = [self.read_img(name, is_ref=True) for name in ref_names]
        ref_masks = [self.read_mask(name, is_ref=True, class_id=class_id)[0] for name in ref_names]

        return {
            'tgt_img': tgt_img,
            'tgt_mask': tgt_mask,
            'tgt_ignore_idx': tgt_ignore_idx,
            'ref_imgs': ref_imgs,
            'ref_masks': ref_masks,
            'class_id': torch.tensor(class_id),
        }


def build(args) -> DatasetLoveDA:
    return DatasetLoveDA(
        datapath=os.path.join(args.data_root, 'LoveDA'),
        shots=getattr(args, 'shots', 0),
    )
