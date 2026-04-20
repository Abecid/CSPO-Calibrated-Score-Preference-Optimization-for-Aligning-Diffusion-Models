from __future__ import annotations
from typing import Dict, List
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from .data import jsonl_read

class PreferencePairDataset(Dataset):
    def __init__(self, pairs_jsonl: str, resolution: int = 512, random_crop: bool = False, hflip: bool = False):
        self.rows = jsonl_read(pairs_jsonl)
        if not self.rows: raise ValueError(f"No rows in {pairs_jsonl}")
        crop = transforms.RandomCrop(resolution) if random_crop else transforms.CenterCrop(resolution)
        aug = transforms.RandomHorizontalFlip() if hflip else transforms.Lambda(lambda x: x)
        self.transform = transforms.Compose([transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR), crop, aug, transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    def __len__(self): return len(self.rows)
    def _load(self, path: str): return self.transform(Image.open(path).convert("RGB"))
    def __getitem__(self, idx: int) -> Dict:
        r = self.rows[idx]
        return {"pixel_values_w": self._load(r["image_w_path"]), "pixel_values_l": self._load(r["image_l_path"]), "prompt": r["prompt"], "weight": torch.tensor(float(r.get("weight", 1.0))), "preference_prob": torch.tensor(float(r.get("preference_prob", 1.0))), "pair_id": r.get("pair_id", str(idx))}

def collate_pair_batch(examples: List[Dict]) -> Dict:
    return {"pixel_values_w": torch.stack([e["pixel_values_w"] for e in examples]), "pixel_values_l": torch.stack([e["pixel_values_l"] for e in examples]), "prompt": [e["prompt"] for e in examples], "weight": torch.stack([e["weight"] for e in examples]).float(), "preference_prob": torch.stack([e["preference_prob"] for e in examples]).float(), "pair_id": [e["pair_id"] for e in examples]}
