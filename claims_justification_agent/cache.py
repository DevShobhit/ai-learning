import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from models import ImageAnalysis


class ImageAnalysisCache:
    """Persistent file cache for batched image analysis results.

    Keys are SHA-256 hashes of the combined image paths + claim context.
    Stored as a single JSON file for simplicity. Thread-safe for
    single-process access.

    Usage:
        cache = ImageAnalysisCache()
        result = cache.get(image_paths, claim_object, issues, parts)
        if result is None:
            result = run_vlm(...)
            cache.put(image_paths, claim_object, issues, parts, result)
    """

    def __init__(self, cache_dir: Optional[str] = None) -> None:
        self.cache_dir = Path(cache_dir or config.CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "image_analysis_cache.json"
        self._data: Dict[str, Dict[str, Any]] = self._load()

    # ------------------------------------------------------------------
    # Public API (batch — multiple images, deprecated for per-image)
    # ------------------------------------------------------------------

    def get(
        self,
        image_paths: List[str],
        claim_object: str,
        claimed_issues: str,
        claimed_parts: str,
    ) -> Optional[List[ImageAnalysis]]:
        """Return cached analysis list or None if not found."""
        key = self._key(image_paths, claim_object, claimed_issues, claimed_parts)
        entry = self._data.get(key)
        if entry is None:
            return None
        return [ImageAnalysis(**a) for a in entry.get("analyses", [])]

    def put(
        self,
        image_paths: List[str],
        claim_object: str,
        claimed_issues: str,
        claimed_parts: str,
        analyses: List[ImageAnalysis],
    ) -> None:
        """Store a batched analysis result in the cache."""
        key = self._key(image_paths, claim_object, claimed_issues, claimed_parts)
        self._data[key] = {
            "created_at": time.time(),
            "key_data": {
                "image_paths": image_paths,
                "claim_object": claim_object,
                "claimed_issues": claimed_issues,
                "claimed_parts": claimed_parts,
            },
            "analyses": [a.model_dump() for a in analyses],
        }
        self._save()

    # ------------------------------------------------------------------
    # Public API (per-image — used by per-image VLM calls)
    # ------------------------------------------------------------------

    def get_single(
        self,
        image_path: str,
        claim_object: str,
        claimed_issues: str,
        claimed_parts: str,
    ) -> Optional[ImageAnalysis]:
        key = self._key([image_path], claim_object, claimed_issues, claimed_parts)
        entry = self._data.get(key)
        if entry is None:
            return None
        analyses = entry.get("analyses", [])
        if analyses:
            return ImageAnalysis(**analyses[0])
        return None

    def get_single_raw(
        self,
        image_path: str,
        claim_object: str,
        claimed_issues: str,
        claimed_parts: str,
    ) -> Optional[str]:
        key = self._key([image_path], claim_object, claimed_issues, claimed_parts)
        entry = self._data.get(key)
        if entry is None:
            return None
        return entry.get("raw_response")

    def put_single(
        self,
        image_path: str,
        claim_object: str,
        claimed_issues: str,
        claimed_parts: str,
        analysis: ImageAnalysis,
        raw_response: Optional[str] = None,
    ) -> None:
        key = self._key([image_path], claim_object, claimed_issues, claimed_parts)
        entry = {
            "created_at": time.time(),
            "key_data": {
                "image_paths": [image_path],
                "claim_object": claim_object,
                "claimed_issues": claimed_issues,
                "claimed_parts": claimed_parts,
            },
            "analyses": [analysis.model_dump()],
        }
        if raw_response is not None:
            entry["raw_response"] = raw_response
        self._data[key] = entry
        self._save()

    def clear(self) -> None:
        """Remove all cached entries."""
        self._data.clear()
        self._save()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _key(image_paths: List[str], claim_object: str, claimed_issues: str, claimed_parts: str) -> str:
        raw = f"{'|'.join(sorted(image_paths))}||{claim_object}||{claimed_issues}||{claimed_parts}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _load(self) -> Dict[str, Dict[str, Any]]:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save(self) -> None:
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, default=str)
