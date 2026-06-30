import base64
import csv
import io
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

import config


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row for row in reader]


def write_csv(path: str, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_user_history(path: str) -> Dict[str, Dict[str, str]]:
    rows = read_csv(path)
    return {row["user_id"]: row for row in rows}


def load_evidence_requirements(path: str) -> List[Dict[str, str]]:
    return read_csv(path)


def resolve_image_paths(raw_paths: str) -> List[str]:
    paths = []
    for p in raw_paths.split(";"):
        p = p.strip()
        if not p:
            continue
        if Path(p).is_absolute():
            paths.append(p)
        else:
            paths.append(str(config.DATASET_DIR / p))
    return paths


def extract_image_id(file_path: str) -> str:
    return Path(file_path).stem


def encode_image(image_path: str, max_size: int = config.MAX_IMAGE_SIZE) -> Optional[str]:
    path = Path(image_path)
    if not path.exists():
        return None
    try:
        img = Image.open(path)
        if max(img.size) > max_size:
            ratio = max_size / max(img.size)
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        return None


ALLOWED_PARTS: Dict[str, str] = {
    "car": "front_bumper, rear_bumper, door, hood, windshield, side_mirror, headlight, taillight, fender, quarter_panel, body, unknown",
    "laptop": "screen, keyboard, trackpad, hinge, lid, corner, port, base, body, unknown",
    "package": "box, package_corner, package_side, seal, label, contents, item, unknown",
}
