# Handwriting Grader API - Complete Documentation

## 🎯 System Overview

This FastAPI application is an **AI-powered handwriting grading system** that uses OCR (Optical Character Recognition) and LLM (Large Language Model) to automatically grade students' handwritten answers against a teacher's reference guide.

**Tech Stack:**
- **Framework:** FastAPI (Python)
- **OCR:** TrOCR (Microsoft's transformer-based OCR for handwriting) + EasyOCR (for text detection/layout)
- **LLM:** Groq API (llama-3.3-70b for intelligent grading)
- **Vector Database:** ChromaDB (for storing and searching reference documents)
- **Embeddings:** SentenceTransformers (all-MiniLM-L6-v2)
- **Image Processing:** OpenCV, Pillow, pdf2image

---

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Application                   │
├─────────────────────────────────────────────────────────┤
│                                                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  Reference   │  │   Student    │  │   Search &   │  │
│  │   Router     │  │   Router     │  │    Grade     │  │
│  │              │  │              │  │    Router    │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  │
│         │                 │                 │           │
│         └─────────────────┼─────────────────┘           │
│                           │                             │
│        ┌──────────────────▼──────────────────┐          │
│        │     ChromaDB Vector Database        │          │
│        │   (Stores references & embeddings)  │          │
│        └───────────────────┬──────────────────┘          │
│                            │                            │
│  ┌────────────────────────┼──────────────────────────┐ │
│  │                        │                          │ │
│  ▼                        ▼                          ▼ │
│ ┌──────────┐         ┌──────────┐         ┌────────────┐│
│ │ TrOCR    │         │Embedder  │         │ Groq LLM   ││
│ │(Read     │         │(Generate │         │(Grade using││
│ │text)     │         │semantics)│         │context)    ││
│ └──────────┘         └──────────┘         └────────────┘│
│                                                           │
└─────────────────────────────────────────────────────────┘
```

---

## 🔌 API Endpoints

### 1. **POST `/add-reference`** (Reference Router)
**Purpose:** Upload and store a teacher's answer key/marking scheme.

**Input:**
- `file`: TXT, JSON, or plain text file (max size depends on your limits)

**Process:**
1. Validates file type (must be text-based)
2. Extracts plain text from the file
3. Generates semantic embedding using SentenceTransformer
4. Stores in ChromaDB with unique ID

**Output:**
```json
{
  "status": "Reference stored ✓",
  "doc_id": "ref_abc12345",
  "filename": "marking_scheme.txt",
  "preview": "First 200 characters of the file..."
}
```

**Use Case:** Teacher uploads the expected answer + marking scheme once per exam.

---

### 2. **POST `/compare`** (Student Router)
**Purpose:** Compare a student's handwritten answer against the stored reference using semantic similarity.

**Input:**
- `file`: PNG, JPG, or PDF of student's handwritten answer
- `reference_doc_id`: ID from `/add-reference` (e.g., "ref_abc12345")

**Process:**
1. Validates file type
2. Extracts images from PDF/PNG/JPG
3. **Preprocessing:** Grayscale → Resize → CLAHE contrast → Denoise → Binarize
4. **Line Detection:** EasyOCR finds text bounding boxes (layout detection only)
5. **Text Reading:** TrOCR reads each detected region
6. Generates embedding of extracted text
7. Compares with reference embedding using cosine similarity
8. Maps similarity score to verdict (🟢/🟡/🟠/🔴)

**Output:**
```json
{
  "file": "student_answer.pdf",
  "extracted_text": "The full OCR'd text from the student's answer...",
  "ocr_confidence": 0.82,
  "similarity_score": 0.8654,
  "similarity_percent": "86.5%",
  "verdict": "Excellent match 🟢"
}
```

**Similarity Thresholds:**
- **≥ 0.90:** Excellent match 🟢
- **≥ 0.75:** Good match 🟡
- **≥ 0.55:** Partial match 🟠
- **< 0.55:** Poor match 🔴

**Use Case:** Quick semantic-based comparison; good for multiple-choice or fill-in-the-blank answers.

---

### 3. **POST `/search`** (Search Router)
**Purpose:** Semantic search across all stored reference documents.

**Input:**
- `query`: Search text (e.g., "conservation of energy")

**Process:**
1. Embeds the query using SentenceTransformer
2. Queries ChromaDB for top 3 matching documents
3. Calculates similarity scores

**Output:**
```json
{
  "query": "conservation of energy",
  "results": [
    {
      "text": "First 200 characters of matching document...",
      "match_score": 0.87
    },
    {
      "text": "First 200 characters of matching document...",
      "match_score": 0.76
    }
  ]
}
```

**Use Case:** Find relevant reference materials within stored documents.

---

### 4. **POST `/grade`** (Grade Router)
**Purpose:** Intelligently grade a student's handwritten answer using an LLM and the teacher's reference guide.

**Input:**
- `file`: PNG, JPG, or PDF of student's handwritten answer
- `reference_doc_id`: ID from `/add-reference`

**Process:**
1. **OCR Step:** Same as `/compare` — extract text from the image
2. **Retrieval Step (RAG):** Fetch the reference document from ChromaDB using the `doc_id`
3. **Generation Step (RAG):** Build a detailed prompt with:
   - Teacher's guide/marking scheme
   - Student's OCR'd text
   - Instructions to be lenient with OCR errors
4. Send prompt to Groq LLM (llama-3.3-70b)
5. Parse the grading response

**Output:**
```json
{
  "file": "student_answer.pdf",
  "ocr_confidence": 0.84,
  "extracted_text": "The OCR'd text...",
  "grading": "MARKS AWARDED: 18 / 20\n\nQUESTION-WISE BREAKDOWN:\nQ1: 10/10 — Correct definition with examples\nQ2: 8/10 — Missing one key point\n\nWHAT THE STUDENT GOT RIGHT:\n- Clear explanation of photosynthesis\n- Correct identification of chloroplasts\n\nWHAT THE STUDENT MISSED:\n- Role of ATP in energy transfer\n\nOVERALL FEEDBACK:\nExcellent understanding of core concepts. Focus on the energy transfer mechanisms in your next revision."
}
```

**Key Features:**
- **Context-Aware:** Grading uses the actual teacher's guide as context
- **Lenient:** Instructions tell the LLM to be forgiving of OCR errors
- **Detailed Feedback:** Provides question-wise marks, strengths, weaknesses, and constructive feedback

**Use Case:** Full automated grading with detailed feedback suitable for complex, subjective answers.

---

## 🔄 Data Flow

### Example Workflow: Grading an Exam

```
1. Teacher uploads marking scheme
   POST /add-reference with marking_scheme.txt
   ↓ Returns doc_id = "ref_xyz789"

2. Student 1 submits answer
   POST /grade with student1_answer.pdf and doc_id = "ref_xyz789"
   ↓ System grades and returns marks + feedback

3. Student 2 submits answer
   POST /grade with student2_answer.pdf and doc_id = "ref_xyz789"
   ↓ System grades and returns marks + feedback

4. (Optional) Search reference if needed
   POST /search with query = "photosynthesis"
   ↓ Returns matching sections from the reference
```

---

## 🧠 How OCR Works (Deep Dive)

### Text Extraction Pipeline

```
Raw Image (PNG/JPG/PDF)
    ↓
[1] PREPROCESSING
    ├─ Grayscale conversion (remove color noise)
    ├─ Resize (upscale if too small, min 1000px on shortest side)
    ├─ CLAHE (adaptive contrast enhancement)
    ├─ Fast NL Means Denoising (remove specks)
    └─ Otsu Binarization (black-on-white threshold)
    ↓
[2] LAYOUT DETECTION (EasyOCR)
    └─ Detects bounding boxes for text regions
    ↓
[3] TEXT READING (TrOCR - Microsoft)
    ├─ For each detected region:
    │  └─ Read using transformer-based OCR
    │     (Specialized for handwriting/cursive)
    └─ Concatenate all text
    ↓
Extracted Text + Average Confidence Score
```

**Why Two Models?**
- **EasyOCR:** Good at finding WHERE text is (layout detection)
- **TrOCR:** Excellent at reading WHAT the text is (especially handwriting)

---

## 💾 Vector Database (ChromaDB)

**Purpose:** Store reference documents + embeddings for semantic search and RAG

**Collection:** `documents`
- **Storage:** Semantic embeddings (768 dimensions from all-MiniLM-L6-v2)
- **Distance Metric:** Cosine similarity
- **Metadata:** filename, type (reference)

**Why Semantic Search?**
- Finds similar meanings, not just keyword matches
- Example: Query "energy transfer" finds "ATP + photosynthesis"

---

## 🛠️ Key Modules

### `main.py`
- FastAPI app initialization
- Registers all routers (reference, student, search, grade)

### `models.py`
- Initializes all ML models
- EasyOCR reader
- TrOCR processor + model
- SentenceTransformer embedder
- ChromaDB client + collection

### `config.py`
- Poppler path (for PDF rendering)
- OCR confidence threshold (0.6)
- File type validation (MIME types)

### `utils/file_handler.py`
- `get_images()`: Converts PDF→images or loads PNG/JPG
- `extract_reference_text()`: Parses TXT/JSON files

### `utils/ocr.py`
- `preprocess()`: Image cleaning (grayscale, resize, contrast, denoise, binarize)
- `crop_region()`: Extracts bounding box from image
- `ocr_images()`: Main OCR pipeline (detect→read→aggregate)

### `routes/reference.py`
- `/add-reference`: Upload and store reference documents

### `routes/student.py`
- `/compare`: Quick semantic comparison

### `routes/grade.py`
- `/grade`: Full LLM-based grading with detailed feedback

### `routes/search.py`
- `/search`: Semantic search across references

---

## 🚀 Setup & Running

```bash
# Install dependencies
pip install -r requirements.txt

# Run the server
uvicorn main:app --reload

# The API will be available at http://localhost:8000
# Interactive docs: http://localhost:8000/docs
```

---

## 📝 Example Usage

### 1. Upload Reference
```bash
curl -X POST http://localhost:8000/add-reference \
  -F "file=@marking_scheme.txt"
```

### 2. Grade a Student Answer
```bash
curl -X POST http://localhost:8000/grade \
  -F "file=@student_answer.pdf" \
  -F "reference_doc_id=ref_abc12345"
```

### 3. Search References
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "photosynthesis"}'
```

---

## ⚠️ Important Notes

1. **Student data not stored:** Student answers are OCR'd on-the-fly and never stored in the database. Only reference documents are stored.
2. **Groq API Key:** Hardcoded in `routes/grade.py`. Move to environment variables before production.
3. **OCR Confidence:** Based on EasyOCR detection confidence. Higher = more reliable.
4. **Similarity Score:** Cosine similarity between embeddings (0.0 to 1.0). Higher = more similar.

---

## 🔍 Troubleshooting

| Issue | Cause | Solution |
|-------|-------|----------|
| "Reference not found" | `reference_doc_id` doesn't exist | Upload a reference first with `/add-reference` |
| "Could not extract text" | Poor image quality or no visible text | Ensure image is clear; try manual OCR if needed |
| Groq API error | API rate limit or network issue | Check API key, wait a moment, retry |
| Very low similarity | Text content is significantly different | This is correct behavior; documents are genuinely different |

---

## 🎓 Learning Resources

- **TrOCR:** Microsoft's transformer-based OCR: [Microsoft Blog](https://microsoft.github.io/unilm/trocr/)
- **EasyOCR:** Text detection: [GitHub](https://github.com/JaidedAI/EasyOCR)
- **ChromaDB:** Vector database: [Docs](https://docs.trychroma.com/)
- **Groq:** Fast LLM inference: [Docs](https://console.groq.com/docs)

---

**Last Updated:** April 2026  
**Author:** DeepankPrakash
