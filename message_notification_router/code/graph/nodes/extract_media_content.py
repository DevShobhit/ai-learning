import logging
from pathlib import Path
from graph.state import RouterState
from media.media_cache import MediaCache
from media.ocr_extractor import extract_image_text
from media.asr_extractor import extract_audio
from config.settings import settings

logger = logging.getLogger(__name__)
media_cache = MediaCache(settings.cache_dir)

def _resolve_media_path(media_id: str, media_type: str, datasets: dict) -> str | None:
    """Look up the file_path for a media_id from images.csv or voice_notes.csv."""
    if media_type == "image":
        records = datasets.get("images", [])
        for r in records:
            if str(r.get("image_id")) == media_id:
                return str(r.get("file_path", ""))
    elif media_type == "voice":
        records = datasets.get("voice_notes", [])
        for r in records:
            if str(r.get("voice_note_id")) == media_id:
                return str(r.get("file_path", ""))
    return None

def _resolve_full_path(file_path: str) -> str:
    """Resolve a dataset-relative file path to a filesystem path."""
    if not file_path:
        return file_path
    p = Path(file_path)
    if p.is_absolute():
        return str(p)
    return str(Path(settings.dataset_dir) / file_path)

async def extract_media_content(state: RouterState) -> dict:
    msg = state["message"]
    extracted = None
    flags = []

    if msg.media_type == "image":
        rel_path = _resolve_media_path(msg.media_id, "image", state["datasets"])
        if rel_path:
            full_path = _resolve_full_path(rel_path)
            res = await extract_image_text(full_path, media_cache, settings)
            extracted = res.get("extracted_text")
            flags = res.get("manipulation_flags", [])
        else:
            logger.warning(f"[extract_media_content] No media record found for image_id={msg.media_id}")
            extracted = ""
            flags = ["media_record_not_found"]
    elif msg.media_type == "voice":
        rel_path = _resolve_media_path(msg.media_id, "voice", state["datasets"])
        if rel_path:
            full_path = _resolve_full_path(rel_path)
            res = await extract_audio(full_path, media_cache, settings)
            extracted = res.get("extracted_text")
            flags = res.get("manipulation_flags", [])
        else:
            logger.warning(f"[extract_media_content] No media record found for voice_note_id={msg.media_id}")
            extracted = ""
            flags = ["media_record_not_found"]

    trace = state.get("node_trace", []) + ["extract_media_content"]
    return {
        "media_extracted": extracted,
        "manipulation_flags": flags,
        "node_trace": trace
    }
