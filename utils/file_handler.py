import io
import json
from PIL import Image
from pdf2image import convert_from_bytes
from config import POPPLER_PATH


def get_images(file_bytes: bytes, content_type: str) -> list:
    """PDF → list of PIL images. PNG/JPG → single-item list."""
    if content_type == "application/pdf":
        return convert_from_bytes(file_bytes, poppler_path=POPPLER_PATH)
    return [Image.open(io.BytesIO(file_bytes)).convert("RGB")]


def extract_reference_text(file_bytes: bytes, content_type: str, filename: str) -> str:
    """Extract plain text from txt / json / any text-based file."""
    raw = file_bytes.decode("utf-8", errors="ignore")

    if content_type == "application/json" or filename.endswith(".json"):
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return " ".join(str(v) for v in data.values())
            elif isinstance(data, list):
                return " ".join(str(item) for item in data)
        except json.JSONDecodeError:
            pass

    return raw.strip()
