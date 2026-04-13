"""
app.py — Flask backend for the Permeability Analyzer.

All porosity logic (masking + black-pixel calculation) is integrated directly
here — no external Porosity.py or main.py imports needed.

Routes
──────
POST /predict
    form fields : design   (int, 2–18)
                  location (int, 7 | 14 | 28)
    form files  : images[] (≥ 2 image files)
    → JSON with per-image porosity, predicted permeability, and summary stats

POST /graph
    form fields : design, location  (no images required)
    → PNG bytes — permeability-vs-curing-time reference graph
"""

import io
import numpy as np
import cv2
from flask import Flask, request, jsonify, make_response
from flask_cors import CORS
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from analyzer import ImagePermeabilityAnalyzer
from plotter import generate_graph

app = Flask(__name__)
CORS(app)


# ══════════════════════════════════════════════════════════════════════════════
#  INTEGRATED MASKING  (from main.py)
# ══════════════════════════════════════════════════════════════════════════════

# Shades to classify as BLACK (pore)
_BLACK_SHADES_HEX = [
    "#433f34",
    "#241d05",
    "#3d3b28",
    "#383f33",
    "#545445",
    "#46503f",
    "#4a513f",
    "#48443b",
    "#000000",
    "#231d02",
    "#1c1612",
    "#121414",
    "#15180c",
    "#231e17",
    "#28282b",
    "#16100c",
    "#090d08",
    "#2b322d",
    "#13150f",
    "#1f1f1d",
    "#222511",
    "#181a13",
    "#0e110a",
    "#171612",
    "#140f00",
    "#1e1f0f",
]

# Shades to classify as WHITE (matrix)
_WHITE_SHADES_HEX = [
    "#454021",
    "#3a1e06",
    "#5c461f",
    "#473b2c",
    "#6f706c",
    "#53431b",
    "#534a3c",
    "#29241a",
    "#53534e",
]


def _hex_to_bgr(hex_color: str) -> list[int]:
    h = hex_color.lstrip("#")
    return [int(h[i : i + 2], 16) for i in (4, 2, 0)]  # RGB → BGR


def _apply_mask(image_bgr: np.ndarray) -> np.ndarray:
    """
    Apply the colour-range mask from main.py to a BGR image.
    Returns a binary-style BGR image:
      • detected black shades  → pure black  [0, 0, 0]
      • detected white shades  → pure white  [255, 255, 255]
      • everything else        → pure white  (background)
    """
    mask_black = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    mask_white = np.zeros(image_bgr.shape[:2], dtype=np.uint8)

    for shade in _BLACK_SHADES_HEX:
        bgr = np.array(_hex_to_bgr(shade))
        lower = np.clip(bgr - 15, 0, 255)
        upper = np.clip(bgr + 15, 0, 255)
        mask_black = cv2.bitwise_or(mask_black, cv2.inRange(image_bgr, lower, upper))

    for shade in _WHITE_SHADES_HEX:
        bgr = np.array(_hex_to_bgr(shade))
        lower = np.clip(bgr - 15, 0, 255)
        upper = np.clip(bgr + 15, 0, 255)
        mask_white = cv2.bitwise_or(mask_white, cv2.inRange(image_bgr, lower, upper))

    output = np.ones_like(image_bgr) * 255  # default → white
    output[mask_black > 0] = [0, 0, 0]
    output[mask_white > 0] = [255, 255, 255]
    return output


# ══════════════════════════════════════════════════════════════════════════════
#  INTEGRATED POROSITY  (from Porosity.py)
# ══════════════════════════════════════════════════════════════════════════════


def _porosity_from_masked(masked_bgr: np.ndarray) -> float:
    """
    Convert masked BGR image to grayscale, threshold at 127, and return
    the percentage of black (pore) pixels.
    """
    gray = cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    black_pixels = int(np.sum(binary == 0))
    return (black_pixels / binary.size) * 100


def calculate_porosity_from_bytes(file_bytes: bytes) -> float | None:
    """
    Full pipeline for a raw image upload:
      1. Decode bytes → BGR image
      2. Apply colour-range mask  (main.py logic)
      3. Threshold & compute porosity  (Porosity.py logic)

    Returns None if the image cannot be decoded.
    """
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None

    masked = _apply_mask(img)
    return _porosity_from_masked(masked)


# ══════════════════════════════════════════════════════════════════════════════
#  INPUT VALIDATION HELPER
# ══════════════════════════════════════════════════════════════════════════════


def _parse_form():
    try:
        design = int(request.form.get("design", ""))
        location = int(request.form.get("location", ""))
    except (ValueError, TypeError):
        return None, None, "'design' and 'location' must be integers"

    if not (2 <= design <= 18):
        return None, None, "design must be between 2 and 18"
    if location not in (7, 14, 28):
        return None, None, "location must be 7, 14, or 28"

    return design, location, None


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTE 1 — Predict permeability
# ══════════════════════════════════════════════════════════════════════════════


@app.route("/predict", methods=["POST"])
def predict():
    design, location, err = _parse_form()
    if err:
        return jsonify({"error": err}), 400

    uploaded = request.files.getlist("images[]")
    if len(uploaded) < 2:
        return jsonify({"error": "Please upload at least 2 images"}), 400

    file_list = []
    for f in uploaded:
        data = f.read()
        if data:
            file_list.append((f.filename, data))

    if len(file_list) < 2:
        return jsonify({"error": "Could not read uploaded files"}), 400

    # ── Run the analyzer (now uses the integrated porosity function) ─────────
    analyzer = ImagePermeabilityAnalyzer(porosity_fn=calculate_porosity_from_bytes)

    perm_data = analyzer.get_permeability_range(design, location)
    if perm_data is None:
        return (
            jsonify({"error": f"No database entry for A-{design:02d}-{location}"}),
            404,
        )

    perm_min, perm_max, expected_mean = perm_data

    ok, msg = analyzer.load_data_from_uploads(file_list, perm_min, perm_max)
    if not ok:
        return jsonify({"error": msg}), 422

    try:
        analyzer.split_and_train()
    except ValueError as e:
        return jsonify({"error": str(e)}), 500

    per_image = []
    for name, porosity in zip(analyzer.image_names, analyzer.porosity_values.flatten()):
        perm_val = analyzer.predict_exponential(float(porosity))
        per_image.append(
            {
                "image": name,
                "porosity": round(float(porosity), 4),
                "predicted_permeability": round(float(perm_val), 4),
            }
        )

    mean_perm = float(np.mean([p["predicted_permeability"] for p in per_image]))
    mean_porosity = float(np.mean([p["porosity"] for p in per_image]))

    return jsonify(
        {
            "design": f"A-{design:02d}-{location}",
            "permeability_range": [round(perm_min, 4), round(perm_max, 4)],
            "expected_mean_db": round(expected_mean, 4),
            "calculated_mean": round(mean_perm, 4),
            "mean_porosity": round(mean_porosity, 4),
            "num_images": len(per_image),
            "per_image": per_image,
        }
    )


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTE 2 — Return graph PNG
# ══════════════════════════════════════════════════════════════════════════════


@app.route("/graph", methods=["POST"])
def graph():
    design, location, err = _parse_form()
    if err:
        return jsonify({"error": err}), 400

    analyzer = ImagePermeabilityAnalyzer()

    try:
        png_bytes = generate_graph(design, location, analyzer.permeability_database)
    except ValueError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        return jsonify({"error": f"Graph generation failed: {e}"}), 500

    resp = make_response(png_bytes)
    resp.headers["Content-Type"] = "image/png"
    resp.headers["Content-Disposition"] = (
        f'inline; filename="perm_A{design:02d}_{location}.png"'
    )
    return resp


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Permeability API running on http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
