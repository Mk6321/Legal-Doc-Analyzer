from __future__ import annotations

from pathlib import Path

import cv2

CORNER_THRESHOLD = 15
MARGIN_RATIO = 0.06
MIN_LINE_LENGTH_RATIO = 0.05
MIN_LINE_LENGTH_FLOOR = 40


def has_table(image_path: str | Path, debug: bool = False) -> bool:
    """Return True if the page image appears to contain a real table grid.

    Pipeline:
      1. Grayscale read + 6% margin crop (drops stamp-paper border art).
      2. Adaptive threshold to highlight strokes.
      3. Morphology with kernels sized to ~5% of page width, so only
         macroscopic horizontal/vertical lines survive — barcodes, serial
         boxes, and other micro-grids are filtered out.
      4. Count discrete intersection clusters via connectedComponents.
    """
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return False

    h, w = gray.shape[:2]
    margin_y = int(h * MARGIN_RATIO)
    margin_x = int(w * MARGIN_RATIO)
    cropped_img = gray[margin_y : h - margin_y, margin_x : w - margin_x]
    if cropped_img.size == 0:
        return False

    h, w = cropped_img.shape
    min_line_length = int(w * MIN_LINE_LENGTH_RATIO)
    min_line_length = max(min_line_length, MIN_LINE_LENGTH_FLOOR)

    binary = cv2.adaptiveThreshold(
        cropped_img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        5,
    )

    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_line_length, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_line_length))

    horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)
    vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vert_kernel)

    intersections = cv2.bitwise_and(horizontal_lines, vertical_lines)

    num_labels, _labels = cv2.connectedComponents(intersections)
    logical_corners = num_labels - 1  # subtract the background label

    if debug:
        print(
            f"[triage] {Path(image_path).name}: corners={logical_corners} "
            f"min_line_length={min_line_length} (threshold>={CORNER_THRESHOLD})"
        )

    return logical_corners >= CORNER_THRESHOLD
