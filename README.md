# Image / Text Recognition (Basic) - Optical Character Recognition

A basic text recognition pipeline built in Python for DecodeLabs AI Industrial Training (Project 4, Batch 2026).

The program loads an image, pre-processes it with OpenCV, reads the text using the pre-trained Tesseract OCR engine (through `pytesseract`), and displays every recognised word with a confidence score. It also saves an annotated image with a box around each detected word.

## Pipeline (Input - Process - Output)

1. **Input:** load an image file (or generate a sample image automatically).
2. **Process:** convert to grayscale and apply Otsu thresholding with OpenCV, then run Tesseract OCR.
3. **Output:** print each word with its confidence percentage, the full recognised text, and save `output_annotated.png`.

## Sample Result

On the generated sample image, 11 words were detected with an average confidence of about 95%.

Note: OCR is not perfect. In this run the word "AI" was read as "Al" (a capital I and a lowercase L look alike), which shows why confidence scores and clear input images matter.

![Annotated output](output_annotated.png)

## Requirements

- Python 3.8+
- Tesseract OCR engine installed on your computer
  - Windows: install from https://github.com/UB-Mannheim/tesseract/wiki
- Python libraries:

```
pip install opencv-python pytesseract numpy
```

If Tesseract is not found, set the `tesseract_cmd` path near the top of `ocr_recognizer.py`.

## Run It

```
python ocr_recognizer.py
```

To read your own image:

```
python ocr_recognizer.py my_photo.png
```

## Key Skills Practiced

- Using a pre-trained model through a library
- Image handling with OpenCV
- Interpreting model output and confidence scores
- Displaying results clearly

## Future Improvements

- Add object detection with MobileNet-SSD
- Support multiple languages
- Build a simple upload interface
