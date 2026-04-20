from __future__ import annotations
import hashlib
from typing import Dict, List, Sequence
import torch
from PIL import Image

class RewardBackend:
    name: str
    def score(self, prompts: Sequence[str], images: Sequence[Image.Image]) -> List[float]: raise NotImplementedError

class DummyReward(RewardBackend):
    name = "dummy"
    def score(self, prompts, images):
        vals = []
        for p, im in zip(prompts, images):
            h = hashlib.sha256((p + str(im.size)).encode()).hexdigest()
            vals.append((int(h[:8], 16) % 10000) / 10000.0)
        return vals

class CLIPScoreReward(RewardBackend):
    name = "clipscore"
    def __init__(self, device="cuda", model_name="openai/clip-vit-large-patch14"):
        from transformers import CLIPModel, CLIPProcessor
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
    @torch.no_grad()
    def score(self, prompts, images):
        inputs = self.processor(text=list(prompts), images=list(images), return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        im = self.model.get_image_features(pixel_values=inputs["pixel_values"])
        txt = self.model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"))
        im = im / im.norm(dim=-1, keepdim=True); txt = txt / txt.norm(dim=-1, keepdim=True)
        return (im * txt).sum(dim=-1).float().cpu().tolist()

class PickScoreReward(RewardBackend):
    name = "pickscore"
    def __init__(self, device="cuda", model_name="yuvalkirstain/PickScore_v1"):
        from transformers import AutoModel, AutoProcessor
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
    @torch.no_grad()
    def score(self, prompts, images):
        image_inputs = self.processor(images=list(images), padding=True, return_tensors="pt").to(self.device)
        text_inputs = self.processor(text=list(prompts), padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        im = self.model.get_image_features(**image_inputs); im = im / im.norm(dim=-1, keepdim=True)
        txt = self.model.get_text_features(**text_inputs); txt = txt / txt.norm(dim=-1, keepdim=True)
        return (txt * im).sum(dim=-1).float().cpu().tolist()

class ImageRewardBackend(RewardBackend):
    name = "imagereward"
    def __init__(self, device="cuda", model_name="ImageReward-v1.0"):
        try:
            import ImageReward as RM
        except Exception as e:
            raise RuntimeError("ImageReward requested but package is missing. Install `pip install image-reward` or remove imagereward.") from e
        self.model = RM.load(model_name, device=device)
    @torch.no_grad()
    def score(self, prompts, images):
        return [float(self.model.score(p, [im])[0]) for p, im in zip(prompts, images)]

class RewardSuite:
    def __init__(self, specs: str | Sequence[str], device="cuda"):
        names = [s.strip().lower() for s in (specs.split(",") if isinstance(specs, str) else specs) if str(s).strip()]
        self.backends = []
        for name in names:
            if name == "dummy": self.backends.append(DummyReward())
            elif name == "clipscore": self.backends.append(CLIPScoreReward(device=device))
            elif name == "pickscore": self.backends.append(PickScoreReward(device=device))
            elif name == "imagereward": self.backends.append(ImageRewardBackend(device=device))
            else: raise ValueError(f"Unknown reward spec: {name}. Supported: dummy, clipscore, pickscore, imagereward")
        self.names = [b.name for b in self.backends]
    @torch.no_grad()
    def score(self, prompts: Sequence[str], images: Sequence[Image.Image]) -> Dict[str, List[float]]:
        return {b.name: b.score(prompts, images) for b in self.backends}
