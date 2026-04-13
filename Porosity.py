"""
Porosity.py — Porosity calculation from concrete sample images.

Can be used as an importable module (by analyzer.py / app.py) or run
directly from the command line to process a single image or a folder.

Porosity is defined as the fraction of black pixels after Otsu-style
binary thresholding at a fixed threshold of 127, expressed as a percentage.
"""

import cv2
import numpy as np
import os


# ==============================
# 🔹 CORE FUNCTION: from file path
# ==============================
def calculate_porosity(image_path: str) -> float | None:
    """
    Load an image from *image_path*, convert to grayscale, threshold at 127,
    and return the percentage of black (pore) pixels.

    Returns None if the image cannot be read.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Skipping (cannot read): {image_path}")
        return None

    # Convert to binary — pixels ≤ 127 become 0 (black = pore), rest become 255
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    black_pixels = np.sum(binary == 0)
    total_pixels = binary.size

    return (black_pixels / total_pixels) * 100


# ==============================
# 🔹 VARIANT: from raw bytes (for uploaded files)
# ==============================
def calculate_porosity_from_bytes(file_bytes: bytes) -> float | None:
    """
    Same calculation as calculate_porosity() but accepts raw image bytes
    (e.g. from a Flask file upload) instead of a file path.

    Returns None if the bytes cannot be decoded as an image.
    """
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return None

    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    black_pixels = np.sum(binary == 0)
    total_pixels = binary.size

    return (black_pixels / total_pixels) * 100


# ==============================
# 🔹 BATCH HELPER: process a folder
# ==============================
def calculate_porosity_batch(folder_path: str) -> dict[str, float]:
    """
    Process every supported image in *folder_path*.

    Returns a dict  {filename: porosity_pct}  for all successfully read images.
    Supported extensions: .png  .jpg  .jpeg  .bmp
    """
    results = {}

    files = [
        f
        for f in os.listdir(folder_path)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    ]

    if not files:
        print("No supported images found in folder.")
        return results

    for filename in files:
        img_path = os.path.join(folder_path, filename)
        value = calculate_porosity(img_path)
        if value is not None:
            results[filename] = value
            print(f"{filename} → porosity = {value:.2f}%")

    if results:
        avg = np.mean(list(results.values()))
        print("\n===========================")
        print(f"Average Porosity: {avg:.2f}%")
        print("===========================")

    return results


# ==============================
# 🔹 CLI ENTRY POINT
# ==============================
if __name__ == "__main__":
    # ── Edit this path to run standalone ──────────────────────────────
    path = r"/Users/macbookpro/Desktop/Files/AI/output_images"
    # ──────────────────────────────────────────────────────────────────

    if os.path.isfile(path):
        value = calculate_porosity(path)
        if value is not None:
            print(f"Porosity: {value:.2f}%")

    elif os.path.isdir(path):
        calculate_porosity_batch(path)

    else:
        print("Invalid path — please set a valid image file or folder above.")
