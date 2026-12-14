import json
import logging
import hashlib
from pathlib import Path
from exceptions import CacheError

logger = logging.getLogger(__name__)

class MediaCache:
    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir) / "media"
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.warning(f"[media_cache] Could not create cache directory: {e}")

    def _cache_key(self, file_path: str) -> str:
        p = Path(file_path)
        if not p.exists():
            return hashlib.sha256(file_path.encode()).hexdigest()
        try:
            data = p.read_bytes()
            return hashlib.sha256(data).hexdigest()
        except Exception:
            return hashlib.sha256(file_path.encode()).hexdigest()

    def get(self, file_path: str) -> dict | None:
        key = self._cache_key(file_path)
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                logger.debug(f"[media_cache] Cache HIT for {file_path}")
                return data
            except Exception as e:
                logger.warning(f"[media_cache] Failed to read cache file {cache_file}: {e}")
        return None

    def set(self, file_path: str, result: dict) -> None:
        key = self._cache_key(file_path)
        cache_file = self.cache_dir / f"{key}.json"
        temp_file = self.cache_dir / f"{key}.tmp"
        try:
            temp_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
            temp_file.replace(cache_file)
            logger.debug(f"[media_cache] Cached result for {file_path}")
        except Exception as e:
            logger.warning(f"[media_cache] Failed to write cache: {e}")
            if temp_file.exists():
                try:
                    temp_file.unlink()
                except Exception:
                    pass
