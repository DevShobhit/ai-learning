import mimetypes
from pathlib import Path
from exceptions import MediaExtractionError

MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10MB
MAX_AUDIO_SIZE = 25 * 1024 * 1024  # 25MB

def check_integrity(file_path: str, declared_media_type: str) -> tuple[bool, str]:
    p = Path(file_path)
    if not p.exists():
        raise MediaExtractionError(f"Media file not found: {file_path}")

    size = p.stat().st_size
    if size == 0:
        return False, "file_empty"

    if declared_media_type == "image" and size > MAX_IMAGE_SIZE:
        return False, "image_size_exceeded"
    elif declared_media_type == "voice" and size > MAX_AUDIO_SIZE:
        return False, "audio_size_exceeded"

    mime, _ = mimetypes.guess_type(p)
    if mime:
        if declared_media_type == "image" and not mime.startswith("image/"):
            return False, f"mime_mismatch:{mime}"
        elif declared_media_type == "voice" and not mime.startswith("audio/"):
            return False, f"mime_mismatch:{mime}"

    return True, ""
