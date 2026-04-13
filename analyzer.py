"""
analyzer.py — Image-based permeability analyzer.

Porosity is now computed via a *callable* injected at construction time
(default: a simple grayscale-threshold fallback).  In production, app.py
injects `calculate_porosity_from_bytes` which first applies the colour-range
mask from main.py before thresholding — making app.py the single source of
truth for the full image-processing pipeline.
"""

import cv2
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


# ── Fallback porosity function (no masking, pure Otsu at 127) ────────────────
def _default_porosity_from_bytes(file_bytes: bytes) -> float | None:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return (int(np.sum(binary == 0)) / binary.size) * 100


class ImagePermeabilityAnalyzer:
    def __init__(self, porosity_fn=None):
        """
        Parameters
        ----------
        porosity_fn : callable(bytes) -> float | None
            Function that accepts raw image bytes and returns porosity (%).
            Defaults to a simple grayscale-threshold approach.
            Pass `calculate_porosity_from_bytes` from app.py to enable the
            full mask-then-threshold pipeline.
        """
        self._porosity_fn = porosity_fn or _default_porosity_from_bytes

        self.porosity_values = []
        self.permeability_values = []
        self.image_names = []
        self.linear_model = None
        self.exp_a = None
        self.exp_b = None
        self.train_data = None
        self.test_data = None

        self.permeability_database = {
            "A-02-7": {"range": (26, 36), "mean": 31.2},
            "A-03-7": {"range": (26.9, 36.4), "mean": 30.65},
            "A-04-7": {"range": (18.9, 23.5), "mean": 21.2},
            "A-05-7": {"range": (24.67, 35.1), "mean": 29.9},
            "A-06-7": {"range": (44, 49.6), "mean": 46.8},
            "A-07-7": {"range": (38.2, 53.8), "mean": 46},
            "A-08-7": {"range": (34.1, 40), "mean": 37},
            "A-09-7": {"range": (32.52, 36.5), "mean": 34.51},
            "A-10-7": {"range": (41.6, 46.7), "mean": 44.2},
            "A-11-7": {"range": (31.8, 40.5), "mean": 36.15},
            "A-12-7": {"range": (46.5, 51.9), "mean": 49.2},
            "A-13-7": {"range": (71, 73.9), "mean": 72.45},
            "A-14-7": {"range": (71, 74.5), "mean": 72.75},
            "A-15-7": {"range": (74.5, 81), "mean": 77.75},
            "A-16-7": {"range": (90.5, 98.1), "mean": 94.3},
            "A-17-7": {"range": (84, 94), "mean": 89},
            "A-18-7": {"range": (87, 94), "mean": 90},
            "A-02-14": {"range": (20.12, 28.29), "mean": 24.21},
            "A-03-14": {"range": (23.8, 29), "mean": 26.25},
            "A-04-14": {"range": (19.9, 30.8), "mean": 25.4},
            "A-05-14": {"range": (27.4, 30.2), "mean": 28.8},
            "A-06-14": {"range": (57.4, 64), "mean": 40},
            "A-07-14": {"range": (31.8, 42.1), "mean": 36.95},
            "A-08-14": {"range": (18.34, 28.1), "mean": 23.22},
            "A-09-14": {"range": (23.8, 33), "mean": 28.4},
            "A-10-14": {"range": (28.3, 40.9), "mean": 34.6},
            "A-11-14": {"range": (31.9, 38.1), "mean": 35},
            "A-12-14": {"range": (43.7, 47.3), "mean": 45},
            "A-13-14": {"range": (50.3, 60.6), "mean": 55.54},
            "A-14-14": {"range": (29.4, 34.8), "mean": 50},
            "A-15-14": {"range": (62.27, 67.23), "mean": 65},
            "A-16-14": {"range": (73.2, 79.13), "mean": 76.165},
            "A-17-14": {"range": (68.71, 78), "mean": 73.4},
            "A-18-14": {"range": (48.1, 61.2), "mean": 54.65},
            "A-02-28": {"range": (7.5, 14.7), "mean": 11.1},
            "A-03-28": {"range": (8.82, 15.7), "mean": 12.26},
            "A-04-28": {"range": (15.7, 26.6), "mean": 21.18},
            "A-05-28": {"range": (18.6, 29.2), "mean": 23.9},
            "A-06-28": {"range": (31.7, 39), "mean": 33.85},
            "A-07-28": {"range": (29.1, 36.2), "mean": 32.65},
            "A-08-28": {"range": (23.68, 30), "mean": 26.84},
            "A-09-28": {"range": (26, 34), "mean": 30},
            "A-10-28": {"range": (28, 36), "mean": 32},
            "A-11-28": {"range": (35, 40), "mean": 37.5},
            "A-12-28": {"range": (56.3, 60), "mean": 38.2},
            "A-13-28": {"range": (36.4, 40.8), "mean": 38.6},
            "A-14-28": {"range": (37.8, 47.3), "mean": 42.55},
            "A-15-28": {"range": (58.5, 65.2), "mean": 61.85},
            "A-16-28": {"range": (62.3, 74), "mean": 68.15},
            "A-17-28": {"range": (36, 41.1), "mean": 38.55},
            "A-18-28": {"range": (40.8, 52), "mean": 46.4},
        }

    # ── Database lookup ────────────────────────────────────────────────────
    def get_permeability_range(self, design: int, location: int):
        key = f"A-{design:02d}-{location}"
        if key not in self.permeability_database:
            return None
        data = self.permeability_database[key]
        perm_min, perm_max = data["range"]
        if perm_min > perm_max:
            perm_min, perm_max = perm_max, perm_min
        return perm_min, perm_max, data["mean"]

    # ── Load data from (filename, bytes) list ─────────────────────────────
    def load_data_from_uploads(
        self,
        file_list: list[tuple[str, bytes]],
        perm_min: float,
        perm_max: float,
    ) -> tuple[bool, str]:
        if len(file_list) < 2:
            return False, "Please upload at least 2 images"

        temp_porosity, temp_names = [], []
        for name, data in file_list:
            porosity = self._porosity_fn(data)  # ← injected pipeline
            if porosity is not None:
                temp_porosity.append(porosity)
                temp_names.append(name)

        if len(temp_porosity) < 2:
            return False, "Could not decode enough valid images"

        por_min, por_max = min(temp_porosity), max(temp_porosity)
        if por_max == por_min:
            return (
                False,
                "All uploaded images have identical porosity — cannot fit regression",
            )

        slope = (perm_max - perm_min) / (por_max - por_min)
        intercept = perm_min - slope * por_min

        self.porosity_values = np.array(temp_porosity).reshape(-1, 1)
        self.permeability_values = np.array(
            [slope * p + intercept for p in temp_porosity]
        )
        self.image_names = temp_names
        return True, "OK"

    # ── Train/test split + model fitting ──────────────────────────────────
    def split_and_train(self, test_size: float = 0.2, random_state: int = 42):
        X_train, X_test, y_train, y_test, n_train, n_test = train_test_split(
            self.porosity_values,
            self.permeability_values,
            self.image_names,
            test_size=test_size,
            random_state=random_state,
        )
        self.train_data = (X_train, y_train, n_train)
        self.test_data = (X_test, y_test, n_test)

        self.linear_model = LinearRegression()
        self.linear_model.fit(X_train, y_train)

        if np.any(y_train <= 0):
            raise ValueError(
                "Permeability values must be > 0 for exponential regression"
            )
        log_y = np.log(y_train)
        exp_model = LinearRegression()
        exp_model.fit(X_train, log_y)
        self.exp_b = exp_model.coef_[0]
        self.exp_a = np.exp(exp_model.intercept_)

    # ── Predict using exponential model ──────────────────────────────────
    def predict_exponential(self, porosity: float) -> float | None:
        if self.exp_a is None:
            return None
        return float(self.exp_a * np.exp(self.exp_b * porosity))
