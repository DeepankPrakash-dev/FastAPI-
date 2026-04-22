import easyocr
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# EasyOCR — used only for line detection (bounding boxes), not for reading text
reader = easyocr.Reader(['en'])

# TrOCR large — primary reader, purpose-built for cursive handwriting
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
trocr     = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten")

# Embeddings
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Vector DB
chroma_client   = chromadb.Client(Settings())
docs_collection = chroma_client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}
)