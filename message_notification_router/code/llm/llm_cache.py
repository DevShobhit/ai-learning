import json
import logging
import hashlib
from pathlib import Path
from graph.state import LLMDecision

logger = logging.getLogger(__name__)

class LLMCache:
    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir) / "llm"
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.warning(f"[llm_cache] Failed to create cache directory: {e}")

    def _cache_key(self, prompt_text: str, model_name: str) -> str:
        raw = f"{model_name}:{prompt_text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, prompt_text: str, model_name: str) -> LLMDecision | None:
        key = self._cache_key(prompt_text, model_name)
        file_path = self.cache_dir / f"{key}.json"
        if file_path.exists():
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                logger.debug(f"[llm_cache] Cache HIT for key {key[:8]}")
                return LLMDecision(**data)
            except Exception as e:
                logger.warning(f"[llm_cache] Failed to read cache {file_path}: {e}")
        return None

    def set(self, prompt_text: str, model_name: str, decision: LLMDecision) -> None:
        key = self._cache_key(prompt_text, model_name)
        file_path = self.cache_dir / f"{key}.json"
        temp_path = self.cache_dir / f"{key}.tmp"
        try:
            temp_path.write_text(json.dumps(decision.model_dump(), indent=2), encoding="utf-8")
            temp_path.replace(file_path)
            logger.debug(f"[llm_cache] Cached LLM decision for key {key[:8]}")
        except Exception as e:
            logger.warning(f"[llm_cache] Failed to write cache {file_path}: {e}")
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass
