from __future__ import annotations
import io, json, os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from PIL import Image

@dataclass
class RawPairRecord:
    pair_id: str
    prompt: str
    image0_path: str
    image1_path: str
    label_0: int
    split: str = "train"
    meta: Optional[Dict[str, Any]] = None

@dataclass
class PairRecord:
    pair_id: str
    prompt: str
    image_w_path: str
    image_l_path: str
    weight: float = 1.0
    preference_prob: float = 1.0
    source: str = "baseline"
    meta: Optional[Dict[str, Any]] = None

def jsonl_write(path: str | Path, rows: Iterable[Dict[str, Any] | Any]) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            if hasattr(row, "__dataclass_fields__"):
                row = asdict(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def jsonl_read(path: str | Path) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def ensure_rgb_image(obj: Any) -> Image.Image:
    if isinstance(obj, Image.Image): return obj.convert("RGB")
    if isinstance(obj, bytes): return Image.open(io.BytesIO(obj)).convert("RGB")
    if isinstance(obj, dict):
        if obj.get("bytes") is not None: return Image.open(io.BytesIO(obj["bytes"])).convert("RGB")
        if obj.get("path") is not None: return Image.open(obj["path"]).convert("RGB")
    if isinstance(obj, str) and os.path.exists(obj): return Image.open(obj).convert("RGB")
    raise TypeError(f"Unsupported image object type: {type(obj)!r}")

def save_image(obj: Any, path: str | Path, quality: int = 95) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    ensure_rgb_image(obj).save(path, quality=quality)

def get_first_existing(row: Dict[str, Any], names: List[str]) -> Any:
    for name in names:
        if name in row: return row[name]
    raise KeyError(f"None of these columns exist in row: {names}")
