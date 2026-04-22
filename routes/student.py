from fastapi import APIRouter, UploadFile, File
from models import embedder, docs_collection
from utils.file_handler import get_images
from utils.ocr import ocr_images
from config import STUDENT_TYPES
import numpy as np

router = APIRouter()


@router.post("/compare")
async def compare(file: UploadFile = File(...), reference_doc_id: str = ""):
    """
    Upload a student's handwritten PNG/JPG/PDF.
    OCR's it, compares against the stored reference, returns confidence score.
    Student text is NOT stored anywhere.
    """
    try:
        ctype = file.content_type or ""
        if ctype not in STUDENT_TYPES:
            return {"error": f"Student file must be PNG, JPG, or PDF, got '{ctype}'"}

        if not reference_doc_id:
            return {"error": "Provide reference_doc_id. Upload a reference first via /add-reference"}

        # OCR the student file
        file_bytes             = await file.read()
        images                 = get_images(file_bytes, ctype)
        student_text, ocr_conf = ocr_images(images)

        if not student_text.strip():
            return {"error": "Could not extract any text from the image"}

        # fetch reference from DB
        ref_result = docs_collection.get(
            ids=[reference_doc_id],
            include=["embeddings", "documents"]
        )
        if not ref_result["ids"]:
            return {"error": f"Reference '{reference_doc_id}' not found. Upload via /add-reference first."}

        # embed student text on the fly — nothing saved
        ref_vec = np.array(ref_result["embeddings"][0])
        stu_vec = np.array(embedder.encode(student_text))

        cosine_sim = float(
            np.dot(ref_vec, stu_vec) /
            (np.linalg.norm(ref_vec) * np.linalg.norm(stu_vec) + 1e-10)
        )

        if cosine_sim >= 0.90:
            verdict = "Excellent match 🟢"
        elif cosine_sim >= 0.75:
            verdict = "Good match 🟡"
        elif cosine_sim >= 0.55:
            verdict = "Partial match 🟠"
        else:
            verdict = "Poor match 🔴"

        return {
            "file":               file.filename,
            "extracted_text":     student_text,
            "ocr_confidence":     ocr_conf,
            "similarity_score":   round(cosine_sim, 4),
            "similarity_percent": f"{round(cosine_sim * 100, 1)}%",
            "verdict":            verdict,
        }

    except Exception as e:
        return {"error": str(e)}