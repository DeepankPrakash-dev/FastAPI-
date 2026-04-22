from fastapi import APIRouter, UploadFile, File
from models import docs_collection
from utils.file_handler import get_images
from utils.ocr import ocr_images
from config import STUDENT_TYPES
import httpx
import os

router = APIRouter()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")  # get from environment or console.groq.com


def build_prompt(reference_text: str, student_text: str) -> str:
    return f"""You are a school teacher grading a student's handwritten answer sheet.

Below is the TEACHER'S GUIDE / MARKING SCHEME:
---
{reference_text}
---

Below is the STUDENT'S ANSWER (extracted via OCR from handwriting, may have minor OCR errors):
---
{student_text}
---

Your job:
1. Read the teacher's guide carefully — understand the marking scheme, key points, and total marks.
2. Read the student's answer and identify which key points they covered, partially covered, or missed.
3. Award marks based on the marking scheme in the guide.
4. Be lenient with OCR noise — if a word looks like an OCR error but the meaning is clear, give benefit of the doubt.
5. Do NOT penalize for grammar or spelling unless the guide specifically says to.

Respond in this exact format:

MARKS AWARDED: [X] / [Total]

QUESTION-WISE BREAKDOWN:
Q1: [marks] / [total] — [one line reason]
Q2: [marks] / [total] — [one line reason]

WHAT THE STUDENT GOT RIGHT:
- [point 1]
- [point 2]

WHAT THE STUDENT MISSED:
- [point 1]
- [point 2]

OVERALL FEEDBACK:
[2-3 sentences of constructive feedback for the student]
"""


@router.post("/grade")
async def grade(file: UploadFile = File(...), reference_doc_id: str = ""):
    """
    Upload a student's handwritten PNG/JPG/PDF.
    Uses the stored teacher's guide as context and calls Groq LLM to grade it.
    """
    try:
        ctype = file.content_type or ""
        if ctype not in STUDENT_TYPES:
            return {"error": f"Student file must be PNG, JPG, or PDF, got '{ctype}'"}

        if not reference_doc_id:
            return {"error": "Provide reference_doc_id. Upload teacher's guide first via /add-reference"}

        # OCR the student file
        file_bytes             = await file.read()
        images                 = get_images(file_bytes, ctype)
        student_text, ocr_conf = ocr_images(images)

        if not student_text.strip():
            return {"error": "Could not extract any text from the image"}

        # fetch teacher's guide from vector DB (RAG — retrieval step)
        ref_result = docs_collection.get(
            ids=[reference_doc_id],
            include=["documents"]
        )
        if not ref_result["ids"]:
            return {"error": f"Reference '{reference_doc_id}' not found. Upload via /add-reference first."}

        reference_text = ref_result["documents"][0]

        # call Groq (RAG — generation step)
        prompt = build_prompt(reference_text, student_text)

        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "content-type":  "application/json",
                    "Authorization": f"Bearer {GROQ_API_KEY}"
                },
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "max_tokens": 1024
                }
            )

        if response.status_code != 200:
            return {"error": f"Groq API error: {response.text}"}

        data    = response.json()
        grading = data["choices"][0]["message"]["content"]

        return {
            "file":           file.filename,
            "ocr_confidence": ocr_conf,
            "extracted_text": student_text,
            "grading":        grading,
        }

    except Exception as e:
        return {"error": str(e)}