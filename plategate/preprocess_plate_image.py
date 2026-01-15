import cv2
import numpy as np
import os
import tempfile
from pathlib import Path
from typing import Optional

def preprocess_plate_image_pro(
    image_path: str,
    output_path: Optional[str] = None,
    enhance_red: bool = True,       # Optimization: use Green channel extraction to physically suppress red
    enhance_contrast: bool = True,  # Optimization: use adaptive CLAHE for more stable results
    convert_colors: bool = False,   # For blue plates with white text, grayscale is usually sufficient (kept for compatibility)
    sharpen: bool = False,          # Recommended OFF by default; modern OCR models are sensitive to sharpening noise
) -> str:
    """
    Professional license plate preprocessing:
    Uses optical channel characteristics to suppress red interference
    while preserving character edges.
    """
    # 1. Read image
    img = cv2.imread(image_path)
    if img is None:
        return image_path
    
    result = img.copy()

    # === Core improvement: professional red suppression (via Green channel) ===
    # Logic:
    # Police plates are usually white background with black text + red markings.
    #
    # Color values (BGR):
    # White = (255,255,255)
    # Black = (0,0,0)
    # Red   = (0,0,255)
    #
    # B channel:
    #   White=255, Black=0, Red=0 → red becomes black (works, but poor on blue plates)
    #
    # G channel:
    #   White=255, Black=0, Red=0 → red becomes black (BEST choice)
    #   Also preserves white characters well on blue plates
    #
    # R channel:
    #   White=255, Black=0, Red=255 → red becomes white (unusable)
    
    is_grayscale = False
    
    if enhance_red:
        # Split channels
        b, g, r = cv2.split(result)
        # Directly use the Green channel as grayscale
        # This magically converts red areas into black
        # while keeping clean character edges (no jagged artifacts)
        result = g
        is_grayscale = True
    elif convert_colors:
        # If red suppression is disabled but blue plates need handling,
        # simple grayscale conversion is usually sufficient
        result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        is_grayscale = True

    # === 2. Professional contrast enhancement (CLAHE) ===
    # Standard global contrast enhancement often causes overexposure.
    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # handles uneven illumination well (e.g., partial shadows on plates).
    if enhance_contrast and is_grayscale:
        # clipLimit controls contrast strength
        # tileGridSize controls the size of local regions
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        result = clahe.apply(result)
    
    # === 3. Sharpening (optional, recommended only for severely blurred images) ===
    if sharpen:
        # Mild sharpening kernel (Laplacian / USM-style)
        kernel = np.array([[0, -1, 0], 
                           [-1, 5, -1], 
                           [0, -1, 0]])
        result = cv2.filter2D(result, -1, kernel)

    # === 4. Output handling ===
    if output_path is None:
        suffix = Path(image_path).suffix
        if not suffix: suffix = ".jpg" # Prevent missing file extension
        fd, output_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
    
    cv2.imwrite(output_path, result)
    return output_path
