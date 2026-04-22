from fastapi import APIRouter, UploadFile, File
from models import embedder, docs_collection
from utils.file_handler import extract_reference_text
from config import REFERENCE_TYPES
import uuid

router = APIRouter()


@router.post("/add-reference")
async def add_reference(file: UploadFile = File(...)):
    """
    Upload the answer key / reference document.
    Accepts: .txt, .json, or any plain-text file.
    """
    try:
        ctype = file.content_type or "application/octet-stream"
        if ctype not in REFERENCE_TYPES:
            return {"error": f"Reference must be a text/json file, got '{ctype}'"}

        file_bytes = await file.read()
        text       = extract_reference_text(file_bytes, ctype, file.filename)

        if not text:
            return {"error": "File appears to be empty"}

        embedding = embedder.encode(text)
        doc_id    = f"ref_{uuid.uuid4().hex[:8]}"

        docs_collection.add(
            ids=[doc_id],
            documents=[text],
            embeddings=[embedding.tolist()],
            metadatas=[{"filename": file.filename, "type": "reference"}]
        )

        return {
            "status":   "Reference stored ✓",
            "doc_id":   doc_id,
            "filename": file.filename,
            "preview":  text[:200] + ("..." if len(text) > 200 else "")
        }

    except Exception as e:
        return {"error": str(e)}
