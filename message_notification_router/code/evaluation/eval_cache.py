"""
evaluation/eval_cache.py

Cache evaluation results keyed by sha256(output_csv_content).
Indefinite retention - no TTL needed within a single hackathon run.
"""
import hashlib
import json
import logging
from pathlib import Path

from config.settings import settings

logger = logging.getLogger(__name__)


class EvalCache:
    def __init__(self, cache_dir: str | None = None):
        base = Path(cache_dir or settings.cache_dir)
        self.cache_dir = base / "eval"
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.warning(f"[eval_cache] Could not create cache dir: {exc}")

    def _key(self, csv_content: str) -> str:
        return hashlib.sha256(csv_content.encode("utf-8")).hexdigest()

    def get(self, csv_content: str) -> dict | None:
        """Return cached eval result dict, or None on miss."""
        key = self._key(csv_content)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                logger.debug(f"[eval_cache] Cache HIT key={key[:8]}")
                return data
            except Exception as exc:
                logger.warning(f"[eval_cache] Failed to read cache {path}: {exc}")
        return None

    def set(self, csv_content: str, result: dict) -> None:
        """Atomically write eval result to cache."""
        key = self._key(csv_content)
        path = self.cache_dir / f"{key}.json"
        tmp = self.cache_dir / f"{key}.tmp"
        try:
            tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            tmp.replace(path)
            logger.debug(f"[eval_cache] Cached eval result key={key[:8]}")
        except Exception as exc:
            logger.warning(f"[eval_cache] Failed to write cache: {exc}")
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass
