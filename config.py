import os

POPPLER_PATH = r"C:\Program Files\poppler-25.12.0\Library\bin"
os.environ["PATH"] += ";" + POPPLER_PATH

OCR_CONF_THRESHOLD = 0.6

STUDENT_TYPES   = {"application/pdf", "image/png", "image/jpeg", "image/jpg"}
REFERENCE_TYPES = {"text/plain", "application/json", "text/csv", "application/octet-stream"}
