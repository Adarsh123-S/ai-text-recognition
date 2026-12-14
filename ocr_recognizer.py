"""Image / Text Recognition (Basic) - DecodeLabs AI Project 4

Pipeline (Input -> Process -> Output):
1. INPUT:   load an image (your own file, or a generated sample)
2. PROCESS: pre-process with OpenCV, then run Tesseract OCR (pre-trained model)
3. OUTPUT:  print the recognised text with confidence scores and save an
            annotated image with boxes around every detected word

Usage:
    python ocr_recognizer.py                 # creates and reads a sample image
    python ocr_recognizer.py my_photo.png    # reads your own image
"""

import os
import sys

import cv2
import numpy as np
import pytesseract

# On Windows, uncomment and fix this line if Tesseract is not on your PATH:
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

SAMPLE_FILE = "sample_text.png"
OUTPUT_FILE = "output_annotated.png"
MIN_CONFIDENCE = 40  # ignore words the model is less sure about (0-100)


def create_sample_image(path):
    """Generate a simple image containing text so the project runs out of the box."""
    img = np.full((300, 800, 3), 255, dtype=np.uint8)
    cv2.putText(img, "DecodeLabs AI Internship", (40, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
    cv2.putText(img, "Project 4: Text Recognition", (40, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (30, 30, 30), 2)
    cv2.putText(img, "Machines can read now!", (40, 250),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (60, 60, 60), 2)
    cv2.imwrite(path, img)
    print(f"Created sample image: {path}")


def preprocess(image):
    """Convert to grayscale and apply Otsu thresholding to help the OCR engine."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def recognise(image):
    """Run OCR and return a list of (word, confidence, x, y, w, h)."""
    processed = preprocess(image)
    data = pytesseract.image_to_data(processed, output_type=pytesseract.Output.DICT)
    words = []
    for i, text in enumerate(data["text"]):
        text = text.strip()
        conf = float(data["conf"][i])
        if text and conf >= MIN_CONFIDENCE:
            words.append((text, conf, data["left"][i], data["top"][i],
                          data["width"][i], data["height"][i]))
    return words


def annotate(image, words):
    """Draw a green box and the confidence score around every detected word."""
    result = image.copy()
    for text, conf, x, y, w, h in words:
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 160, 0), 2)
        cv2.putText(result, f"{conf:.0f}%", (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
    return result


def main():
    # ---------------- INPUT ----------------
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = SAMPLE_FILE
        create_sample_image(path)

    image = cv2.imread(path)
    if image is None:
        print(f"Error: could not open image '{path}'. Check the file name and path.")
        sys.exit(1)

    height, width = image.shape[:2]
    print("=" * 60)
    print("STEP 1: INPUT")
    print("=" * 60)
    print(f"File: {path}")
    print(f"Size: {width} x {height} pixels, {image.shape[2]} colour channels")
    print(f"Total pixel values the machine sees: {image.size:,}")

    # ---------------- PROCESS ----------------
    print("\n" + "=" * 60)
    print("STEP 2: PROCESS (OpenCV pre-processing + Tesseract OCR)")
    print("=" * 60)
    words = recognise(image)
    print(f"Detected {len(words)} words above {MIN_CONFIDENCE}% confidence")

    # ---------------- OUTPUT ----------------
    print("\n" + "=" * 60)
    print("STEP 3: OUTPUT")
    print("=" * 60)
    if not words:
        print("No readable text found. Try a clearer, higher-contrast image.")
        return

    print(f"{'WORD':<20}{'CONFIDENCE':>12}")
    print("-" * 32)
    for text, conf, *_ in words:
        print(f"{text:<20}{conf:>11.1f}%")

    average = sum(w[1] for w in words) / len(words)
    print("-" * 32)
    print(f"Average confidence: {average:.1f}%")
    print("\nFull recognised text:")
    print(pytesseract.image_to_string(preprocess(image)).strip())

    cv2.imwrite(OUTPUT_FILE, annotate(image, words))
    print(f"\nAnnotated image saved as: {os.path.abspath(OUTPUT_FILE)}")


if __name__ == "__main__":
    main()
