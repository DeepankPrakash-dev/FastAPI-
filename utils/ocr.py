import numpy as np
from PIL import Image, ImageFilter, ImageOps
import cv2
from models import reader, processor, trocr


def preprocess(img: Image.Image) -> Image.Image:
    """
    Clean up the image before OCR:
    1. Grayscale       — removes colour noise
    2. Resize          — scale up small images so TrOCR has more pixels to work with
    3. CLAHE contrast  — evens out lighting across the page
    4. Denoise         — smooths out specks without blurring letter strokes
    5. Binarize        — Otsu threshold → clean black-on-white
    """
    # 1. grayscale
    img_gray = img.convert("L")
    arr = np.array(img_gray)

    # 2. resize — if shorter side < 1000px, scale up
    h, w = arr.shape
    if min(h, w) < 1000:
        scale = 1000 / min(h, w)
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    # 3. CLAHE — adaptive contrast equalisation
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    arr = clahe.apply(arr)

    # 4. denoise
    arr = cv2.fastNlMeansDenoising(arr, h=10)

    # 5. binarize with Otsu
    _, arr = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return Image.fromarray(arr).convert("RGB")


def crop_region(image_array: np.ndarray, bbox) -> Image.Image:
    """Crop a bounding box region from the full page image."""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    x1, y1 = max(0, int(min(xs))), max(0, int(min(ys)))
    x2, y2 = int(max(xs)), int(max(ys))
    return Image.fromarray(image_array[y1:y2, x1:x2]).convert("RGB")


def ocr_images(images: list) -> tuple[str, float]:
    """
    New flow:
    1. Preprocess the full page
    2. EasyOCR detects line/word bounding boxes (it's good at layout detection)
    3. Each crop → TrOCR reads the actual text (it's good at cursive)
    
    EasyOCR is no longer trusted for text — only for finding where the text is.
    TrOCR reads everything.
    """
    all_text    = []
    total_conf  = 0
    total_count = 0

    for img in images:
        # preprocess before anything
        clean_img   = preprocess(img)
        image_array = np.array(clean_img)

        # EasyOCR → bounding boxes only
        results = reader.readtext(image_array)

        for (bbox, _, conf) in results:
            # crop the region and pass to TrOCR regardless of confidence
            crop          = crop_region(image_array, bbox)
            pixel_values  = processor(images=crop, return_tensors="pt").pixel_values
            generated_ids = trocr.generate(pixel_values, max_new_tokens=64)
            text          = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

            all_text.append(text)
            total_conf  += conf
            total_count += 1

    avg_conf = total_conf / total_count if total_count else 0
    return " ".join(all_text), round(avg_conf, 2)