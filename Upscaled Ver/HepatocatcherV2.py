#Rework on Hepatocatcher through Python 3 
#Instead of notebook to check increase control over previously abstracted variables
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hepatocatcher 2.0 -- a smart filter that finds and counts hepatocytes in histology images.

Pipeline (same three steps as the original project, each one improved):

  1. Segmentation  : colour-aware signal (grey or H&E hematoxylin channel), denoising,
                     contrast equalisation (CLAHE), automatic polarity, Otsu or adaptive
                     threshold, morphological clean-up, and a distance-transform watershed
                     that splits touching cells.
  2. Edge detection: Canny edges computed on the *smoothed grey signal* (not on the binary
                     mask) and used as one of the evidence terms for each detected cell.
  3. Classification: every region is described by its area, circularity, solidity and edge
                     support. Size limits adapt to each image (zoom independent) and every
                     region receives a status and a confidence score.

Outputs per image (in --output): overlay with numbered green contours and the count,
a 2x2 panel (original / segmentation / edges / result), the binary mask, and a CSV with
one row per detected region. A summary.csv covers the whole batch.

Examples
    python hepatocatcher.py SampleTestImage.png
    python hepatocatcher.py images/ -o results --channel hed
    python hepatocatcher.py photo.png --interactive
    python hepatocatcher.py --selftest
For more details, consult README.txt
"""

from __future__ import annotations

import argparse
import base64
import csv
import dataclasses
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import color, feature, measure, segmentation

try:  # the graphical interface is optional
    import tkinter as tk
    from tkinter import filedialog, ttk
    from tkinter import font as tkfont
except ImportError:
    tk = None

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
GREEN, RED, WHITE, DARK = (0, 200, 0), (40, 40, 220), (255, 255, 255), (30, 30, 30)


# --------------------------------------------------------------------------------------
# Language (French / English). Texts drawn with OpenCV stay ASCII (its fonts have no accents).
# --------------------------------------------------------------------------------------
LANG = "fr"

STRINGS = {
    "en": {
        "desc": "Hepatocatcher 2.0 - find and count hepatocytes.",
        "help_inputs": "image file(s) and/or folder(s) (none = open the graphical interface)",
        "help_output": "output folder",
        "help_lang": "language of messages and interface: fr or en",
        "help_channel": "'hed' = hematoxylin channel (for H&E stained colour images)",
        "help_polarity": "are cells darker or brighter than the background? (auto = minority class)",
        "help_blur": "denoising sigma in pixels (0 = off)",
        "help_noclahe": "disable contrast equalisation",
        "help_nosplit": "do not split touching cells",
        "help_flatten": "correct uneven illumination or staining gradients (try it if one side is darker)",
        "help_min_area": "minimum cell area in px^2 (default: automatic)",
        "help_max_area": "maximum cell area in px^2 (default: automatic)",
        "help_exclude": "do not count cells cut by the image border",
        "help_show_rejected": "draw rejected regions in red",
        "help_interactive": "open the graphical interface with live sliders",
        "help_selftest": "run a built-in test on synthetic images",
        "no_image": "No image given. Example: python hepatocatcher.py SampleTestImage.png   (or --help)",
        "no_tk": "The graphical interface needs Tkinter, which is not installed here.",
        "warn_not_found": "warning: not found: %s",
        "err_line": "%-30s ERROR: %s",
        "result_line": "%-30s count=%-4d (border=%d, with merged-cell estimate=%d)  typical area=%d px  "
                       "sharpness=%.0f  cells are %s",
        "bright": "bright", "dark": "dark",
        "saved_in": "Results saved in: %s",
        "test_grey": "grey image", "test_he": "H&E-style colour image", "test_adaptive": "adaptive threshold",
        "test_i18n": "French/English texts complete",
        "test_line": "[%s] %-26s true=%d counted=%d (diff %d)  with merged-cell estimate=%d",
        "test_line_simple": "[%s] %s",
        "selftest_note": "Note: this only checks the pipeline on SYNTHETIC images; validate on your real images.",
        "cv_no_gui": "OpenCV has no graphical window support here (headless build?). "
                     "Install 'opencv-python' instead of 'opencv-python-headless'.",
        "cv_count": "count = %d (possible merged cells: ~%d)",
        "cv_saved": "saved to %s",
        "cv_win": "Hepatocatcher (Esc/q = quit, s = save)",
        "cv_min_area": "Min area px (0=auto)", "cv_max_area": "Max area px (0=auto)",
        "cv_min_circ": "Min circularity %", "cv_min_sol": "Min solidity %", "cv_blur": "Blur x0.1 px",
        "overlay_label": "Hepatocytes: %d",
        "panel_1": "1. Original", "panel_2": "2. Segmentation", "panel_3": "3. Edges (Canny)", "panel_4": "4. Result",
        # ----- graphical interface -----
        "gui_subtitle_none": "No image loaded", "gui_open": "Open image...", "gui_save": "Save results",
        "gui_reset": "Reset", "gui_count_caption": "hepatocytes counted",
        "gui_estimate": "about %d counting merged cells",
        "gui_tab_detection": "Detection", "gui_tab_image": "Image",
        "gui_view_result": "Result", "gui_view_original": "Original", "gui_view_mask": "Mask",
        "gui_view_edges": "Edges",
        "gui_min_area": "Min area (px²)", "gui_max_area": "Max area (px²)", "gui_min_circ": "Min circularity",
        "gui_min_sol": "Min solidity", "gui_blur": "Smoothing", "gui_auto": "auto",
        "gui_split": "Split touching cells", "gui_exclude": "Ignore cells cut by the border",
        "gui_show_rejected": "Show rejected regions", "gui_clahe": "Equalise contrast",
        "gui_flatten": "Even out lighting",
        "gui_channel": "Channel", "gui_polarity": "Cells are", "gui_threshold": "Threshold",
        "gui_ch_gray": "Grey", "gui_ch_hed": "Hematoxylin (H&E)", "gui_pol_auto": "Detect automatically",
        "gui_pol_dark": "Dark", "gui_pol_bright": "Bright", "gui_th_otsu": "Otsu", "gui_th_adaptive": "Adaptive",
        "gui_analysing": "Analysing...", "gui_done": "Analysis done in %.1f s", "gui_saved": "Results saved in: %s",
        "gui_open_error": "Cannot open this image: %s",
        "gui_empty_title": "Open an image to get started", "gui_empty_hint": "Ctrl+O  -  PNG, JPG, TIFF, BMP",
        "gui_typical": "Typical area", "gui_sharp": "Sharpness",
        "gui_theme_light": "Light", "gui_theme_night": "Night", "gui_images": "Images",
        "st_accepted": "accepted", "st_too_small": "too small", "st_too_large": "too large",
        "st_not_round": "not round", "st_not_convex": "not convex", "st_border": "border",
    },
    "fr": {
        "desc": "Hepatocatcher 2.0 - détecte et compte les hépatocytes.",
        "help_inputs": "fichier(s) image et/ou dossier(s) (aucun = ouvre l'interface graphique)",
        "help_output": "dossier de sortie",
        "help_lang": "langue des messages et de l'interface : fr ou en",
        "help_channel": "'hed' = canal hématoxyline (pour les images couleur colorées H&E)",
        "help_polarity": "les cellules sont-elles plus sombres ou plus claires que le fond ? (auto = classe minoritaire)",
        "help_blur": "lissage anti-bruit en pixels (0 = désactivé)",
        "help_noclahe": "désactive l'égalisation du contraste",
        "help_nosplit": "ne pas séparer les cellules qui se touchent",
        "help_flatten": "corrige un éclairage ou une coloration inégaux (utile si un côté est plus sombre)",
        "help_min_area": "aire minimale d'une cellule en px^2 (défaut : automatique)",
        "help_max_area": "aire maximale d'une cellule en px^2 (défaut : automatique)",
        "help_exclude": "ne pas compter les cellules coupées par le bord de l'image",
        "help_show_rejected": "dessine les régions rejetées en rouge",
        "help_interactive": "ouvre l'interface graphique avec curseurs en direct",
        "help_selftest": "lance un test intégré sur des images synthétiques",
        "no_image": "Aucune image. Exemple : python hepatocatcher.py SampleTestImage.png   (ou --help)",
        "no_tk": "L'interface graphique nécessite Tkinter, qui n'est pas installé ici.",
        "warn_not_found": "attention : introuvable : %s",
        "err_line": "%-30s ERREUR : %s",
        "result_line": "%-30s comptage=%-4d (bord=%d, avec estimation des cellules fusionnées=%d)  aire typique=%d px  "
                       "netteté=%.0f  cellules %s",
        "bright": "claires", "dark": "sombres",
        "saved_in": "Résultats enregistrés dans : %s",
        "test_grey": "image grise", "test_he": "image couleur style H&E", "test_adaptive": "seuil adaptatif",
        "test_i18n": "textes français/anglais complets",
        "test_line": "[%s] %-26s réel=%d compté=%d (écart %d)  avec estimation des fusions=%d",
        "test_line_simple": "[%s] %s",
        "selftest_note": "Note : ce test ne vérifie le programme que sur des images SYNTHÉTIQUES ; "
                         "valide-le sur tes vraies images.",
        "cv_no_gui": "OpenCV n'a pas de fenêtres graphiques ici (version headless ?). "
                     "Installe 'opencv-python' au lieu de 'opencv-python-headless'.",
        "cv_count": "comptage = %d (cellules possiblement fusionnées : ~%d)",
        "cv_saved": "enregistré dans %s",
        "cv_win": "Hepatocatcher (Echap/q = quitter, s = enregistrer)",
        "cv_min_area": "Aire min px (0=auto)", "cv_max_area": "Aire max px (0=auto)",
        "cv_min_circ": "Circularite min %", "cv_min_sol": "Solidite min %", "cv_blur": "Lissage x0.1 px",
        "overlay_label": "Hepatocytes : %d",
        "panel_1": "1. Original", "panel_2": "2. Segmentation", "panel_3": "3. Contours (Canny)", "panel_4": "4. Resultat",
        # ----- interface graphique -----
        "gui_subtitle_none": "Aucune image chargée", "gui_open": "Ouvrir une image…", "gui_save": "Enregistrer",
        "gui_reset": "Réinitialiser", "gui_count_caption": "hépatocytes comptés",
        "gui_estimate": "environ %d en comptant les cellules fusionnées",
        "gui_tab_detection": "Détection", "gui_tab_image": "Image",
        "gui_view_result": "Résultat", "gui_view_original": "Original", "gui_view_mask": "Masque",
        "gui_view_edges": "Contours",
        "gui_min_area": "Aire min. (px²)", "gui_max_area": "Aire max. (px²)", "gui_min_circ": "Circularité min.",
        "gui_min_sol": "Solidité min.", "gui_blur": "Lissage", "gui_auto": "auto",
        "gui_split": "Séparer les cellules collées", "gui_exclude": "Ignorer les cellules coupées par le bord",
        "gui_show_rejected": "Montrer les régions rejetées", "gui_clahe": "Égaliser le contraste",
        "gui_flatten": "Uniformiser l'éclairage",
        "gui_channel": "Canal", "gui_polarity": "Les cellules sont", "gui_threshold": "Seuil",
        "gui_ch_gray": "Gris", "gui_ch_hed": "Hématoxyline (H&E)", "gui_pol_auto": "Détection auto",
        "gui_pol_dark": "Sombres", "gui_pol_bright": "Claires", "gui_th_otsu": "Otsu", "gui_th_adaptive": "Adaptatif",
        "gui_analysing": "Analyse en cours…", "gui_done": "Analyse terminée en %.1f s",
        "gui_saved": "Résultats enregistrés dans : %s",
        "gui_open_error": "Impossible d'ouvrir cette image : %s",
        "gui_empty_title": "Ouvre une image pour commencer", "gui_empty_hint": "Ctrl+O  -  PNG, JPG, TIFF, BMP",
        "gui_typical": "Aire typique", "gui_sharp": "Netteté",
        "gui_theme_light": "Clair", "gui_theme_night": "Nuit", "gui_images": "Images",
        "st_accepted": "acceptées", "st_too_small": "trop petites", "st_too_large": "trop grandes",
        "st_not_round": "pas rondes", "st_not_convex": "pas convexes", "st_border": "au bord",
    },
}


def set_language(lang):
    global LANG
    LANG = lang if lang in STRINGS else "en"


def tr(key, *args):
    """Translated text for the current language (falls back to English)."""
    text = STRINGS.get(LANG, STRINGS["en"]).get(key) or STRINGS["en"][key]
    return text % args if args else text



# --------------------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------------------
@dataclass
class Params:
    """All tunable settings in one place (no more hard-coded numbers scattered in the code)."""
    channel: str = "gray"            # gray | hed (H&E hematoxylin channel via colour deconvolution)
    polarity: str = "auto"           # auto | dark | bright : are the cells darker/brighter than background?
    threshold: str = "otsu"          # otsu | adaptive (adaptive helps with uneven staining/lighting)
    blur_sigma: float = 1.5          # Gaussian denoising strength (pixels), 0 = off
    clahe: bool = True               # local contrast equalisation
    flatten: bool = False            # remove slow illumination/staining gradients before thresholding
    split_touching: bool = True      # watershed on the distance transform
    min_area: float | None = None    # pixels^2; None = automatic (relative to the image's typical cell)
    max_area: float | None = None
    min_circularity: float = 0.55    # 4*pi*area/perimeter^2, capped at 1.0
    min_solidity: float = 0.80       # area / convex-hull area
    exclude_border: bool = False     # do not count cells cut by the image border
    max_side: int = 1600             # larger images are downscaled to this size for speed


@dataclass
class Cell:
    label: int
    cx: float
    cy: float
    area: float
    circularity: float
    solidity: float
    eccentricity: float
    edge_support: float
    touches_border: bool
    bbox: tuple
    status: str = "rejected"
    confidence: float = 0.0


@dataclass
class Result:
    cells: list = field(default_factory=list)
    labels: np.ndarray | None = None
    mask: np.ndarray | None = None
    edges: np.ndarray | None = None
    overlay: np.ndarray | None = None
    count: int = 0
    count_border: int = 0
    estimate_with_clusters: int = 0
    ref_area: float = 0.0
    focus: float = 0.0
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_image(path, max_side=1600):
    """Read an image robustly (unicode paths, 16-bit, alpha, grey) and return (BGR uint8, scale)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("cannot read image: %s" % path)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return img, scale


# --------------------------------------------------------------------------------------
# Step 1 -- segmentation
# --------------------------------------------------------------------------------------
def extract_signal(bgr, params):
    """Return (signal, gray, is_hed). The signal is a uint8 image in which cells are the 'objects'."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if params.channel == "hed":
        hed = color.rgb2hed(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))[..., 0]
        lo, hi = np.percentile(hed, (1, 99))
        norm = np.clip((hed - lo) / max(hi - lo, 1e-6), 0, 1)
        return (norm * 255).astype(np.uint8), gray, True   # nuclei are bright
    return gray.copy(), gray, False


def preprocess(signal, params, is_hed):
    """Denoise, equalise contrast, decide polarity. Returns (work image where cells are BRIGHT, info)."""
    blur = cv2.GaussianBlur(signal, (0, 0), params.blur_sigma) if params.blur_sigma > 0 else signal.copy()
    if params.clahe:
        blur = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(blur)
    t_raw, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright_fraction = float((blur > t_raw).mean())
    if is_hed or params.polarity == "bright":
        bright = True
    elif params.polarity == "dark":
        bright = False
    else:
        bright = bright_fraction < 0.5      # objects are the minority class
    work = blur if bright else cv2.bitwise_not(blur)
    otsu, _ = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return work, {"objects_are": "bright" if bright else "dark", "otsu": float(otsu)}


def foreground_mask(work, otsu, params):
    if params.threshold == "adaptive":
        block = int(max(31, min(work.shape[:2]) // 8)) | 1
        local = cv2.adaptiveThreshold(work, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, block, -4)
        mask = (local > 0) & (work > 0.6 * otsu)
    else:
        mask = work > otsu
    return clean_mask(mask)


def clean_mask(mask):
    """Opening to remove specks, hole filling, and removal of tiny objects."""
    m = mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_size = max(12, int(0.00015 * m.size))
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_size
    return keep[lab]


def typical_radius(mask):
    """Median inscribed radius (px) of the connected objects: a cheap estimate of cell size."""
    comp, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return 0.0
    dist = ndi.distance_transform_edt(mask)
    return float(np.median(np.asarray(ndi.maximum(dist, comp, index=np.arange(1, n + 1)))))


def flatten_illumination(work, r_typ):
    """Subtract a very blurred copy (scale = several cell radii) to remove slow brightness gradients."""
    background = cv2.GaussianBlur(work.astype(np.float32), (0, 0), max(10.0, 3.0 * r_typ))
    flat = cv2.normalize(work.astype(np.float32) - background, None, 0, 255, cv2.NORM_MINMAX)
    return flat.astype(np.uint8)


def split_touching(mask, params):
    """Split touching cells with a distance-transform watershed. Returns (labels, typical radius)."""
    structure = np.ones((3, 3))
    comp, n = ndi.label(mask, structure=structure)
    if n == 0:
        return comp.astype(np.int32), 0.0
    dist = ndi.distance_transform_edt(mask)
    maxima = np.asarray(ndi.maximum(dist, comp, index=np.arange(1, n + 1)))
    r_typ = float(np.median(maxima))
    if not params.split_touching:
        return comp.astype(np.int32), r_typ
    smooth = cv2.GaussianBlur(dist.astype(np.float32), (0, 0), max(1.0, 0.15 * r_typ))
    peaks = feature.peak_local_max(smooth, min_distance=max(3, int(round(0.7 * r_typ))),
                                   threshold_abs=max(1.5, 0.4 * r_typ), labels=comp,
                                   exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for i, (r, c) in enumerate(peaks, 1):
        markers[r, c] = i
    ws = segmentation.watershed(-smooth, markers, mask=mask).astype(np.int32)
    missing = mask & (ws == 0)             # components that received no marker keep their own label
    if missing.any():
        extra, _ = ndi.label(missing, structure=structure)
        extra = extra.astype(np.int32)
        extra[extra > 0] += int(ws.max())
        ws = np.where(missing, extra, ws).astype(np.int32)
    return ws, r_typ


# --------------------------------------------------------------------------------------
# Step 2 -- edge detection
# --------------------------------------------------------------------------------------
def detect_edges(work, otsu):
    """Canny on the smoothed signal, thresholds derived from Otsu (no magic numbers)."""
    return cv2.Canny(work, 0.5 * otsu, max(otsu, 1.0))


# --------------------------------------------------------------------------------------
# Step 3 -- classification
# --------------------------------------------------------------------------------------
def measure_cells(labels, edge_map):
    h, w = labels.shape
    n = int(labels.max())
    boundary = segmentation.find_boundaries(labels, mode="inner") & (labels > 0)
    edges_dilated = cv2.dilate(edge_map, np.ones((3, 3), np.uint8)) > 0
    lab_b = labels[boundary]
    total = np.bincount(lab_b, minlength=n + 1).astype(float)
    hit = np.bincount(lab_b, weights=edges_dilated[boundary].astype(float), minlength=n + 1)
    support = np.divide(hit, total, out=np.zeros_like(hit), where=total > 0)

    cells = []
    for p in measure.regionprops(labels):
        area = float(p.area)
        try:
            perimeter = float(p.perimeter_crofton)
        except AttributeError:                      # older scikit-image
            perimeter = float(p.perimeter)
        circ = min(1.0, 4.0 * math.pi * area / perimeter ** 2) if perimeter > 0 else 0.0
        minr, minc, maxr, maxc = p.bbox
        cells.append(Cell(label=int(p.label), cx=float(p.centroid[1]), cy=float(p.centroid[0]),
                          area=area, circularity=float(circ), solidity=float(p.solidity),
                          eccentricity=float(p.eccentricity), edge_support=float(support[p.label]),
                          touches_border=bool(minr == 0 or minc == 0 or maxr == h or maxc == w),
                          bbox=tuple(int(v) for v in p.bbox)))
    return cells


def classify(cells, params):
    """Give every region a status + confidence. Returns the reference (typical) cell area."""
    if not cells:
        return 0.0
    plausible = [c.area for c in cells
                 if c.circularity >= params.min_circularity and c.solidity >= params.min_solidity]
    ref = float(np.median(plausible if len(plausible) >= 3 else [c.area for c in cells]))
    low = params.min_area if params.min_area else 0.35 * ref
    high = params.max_area if params.max_area else 2.5 * ref
    for c in cells:
        size_score = math.exp(-0.5 * (math.log(max(c.area, 1.0) / max(ref, 1.0)) / 0.5) ** 2)
        c.confidence = round(0.4 * c.circularity + 0.3 * c.solidity + 0.2 * size_score
                             + 0.1 * c.edge_support, 3)
        if c.area < low:
            c.status = "too_small"
        elif c.area > high:
            c.status = "too_large"                  # probably several merged cells
        elif c.circularity < params.min_circularity:
            c.status = "not_round"
        elif c.solidity < params.min_solidity:
            c.status = "not_convex"
        elif params.exclude_border and c.touches_border:
            c.status = "border"
        else:
            c.status = "accepted"
    return ref


# --------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------
def draw_overlay(bgr, labels, cells, count, show_rejected=False):
    out = bgr.copy()
    for c in cells:
        accepted = c.status == "accepted"
        if not accepted and not show_rejected:
            continue
        minr, minc, maxr, maxc = c.bbox
        crop = (labels[minr:maxr, minc:maxc] == c.label).astype(np.uint8)
        contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, GREEN if accepted else RED, 2 if accepted else 1,
                         offset=(minc, minr))
    scale = max(0.4, min(out.shape[:2]) / 900.0)
    for i, c in enumerate([c for c in cells if c.status == "accepted"], 1):
        cv2.putText(out, str(i), (int(c.cx) - 6, int(c.cy) + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * scale + 0.1, WHITE, 1, cv2.LINE_AA)
    label = tr("overlay_label", count)
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale + 0.2, 2)
    cv2.rectangle(out, (8, 8), (20 + tw, 20 + th + base), DARK, -1)
    cv2.putText(out, label, (14, 14 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale + 0.2, WHITE, 2,
                cv2.LINE_AA)
    return out


def make_panel(original, mask, edges, overlay, tile_height=420):
    def tile(img, title):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w * tile_height / h), tile_height), interpolation=cv2.INTER_AREA)
        img = cv2.copyMakeBorder(img, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=DARK)   # title strip above
        cv2.putText(img, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
        return img
    tiles = [tile(original, tr("panel_1")), tile((mask * 255).astype(np.uint8), tr("panel_2")),
             tile(edges, tr("panel_3")), tile(overlay, tr("panel_4"))]
    width = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, width - t.shape[1], cv2.BORDER_CONSTANT, value=DARK)
             for t in tiles]
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


# --------------------------------------------------------------------------------------
# Whole pipeline
# --------------------------------------------------------------------------------------
def analyse(bgr, params, show_rejected=False):
    signal, gray, is_hed = extract_signal(bgr, params)
    work, info = preprocess(signal, params, is_hed)
    if params.flatten:                      # 2-pass: rough size estimate, then illumination correction
        r0 = typical_radius(foreground_mask(work, info["otsu"], params))
        if r0 > 0:
            work = flatten_illumination(work, r0)
            info["otsu"] = float(cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    mask = foreground_mask(work, info["otsu"], params)
    labels, r_typ = split_touching(mask, params)
    edges = detect_edges(work, info["otsu"])
    cells = measure_cells(labels, edges)
    ref = classify(cells, params)

    accepted = [c for c in cells if c.status == "accepted"]
    merged = [c for c in cells if c.status == "too_large"]
    estimate = len(accepted) + sum(max(2, int(round(c.area / ref))) for c in merged) if ref else 0
    res = Result(cells=cells, labels=labels, mask=mask, edges=edges, count=len(accepted),
                 count_border=sum(c.touches_border for c in accepted),
                 estimate_with_clusters=estimate, ref_area=ref,
                 focus=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                 info=dict(info, typical_radius_px=round(r_typ, 1)))
    res.overlay = draw_overlay(bgr, labels, cells, res.count, show_rejected)
    return res


def save_outputs(name, bgr, res, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    def write(path, img):
        ok, buf = cv2.imencode(".png", img)
        if ok:
            buf.tofile(str(path))
    write(out_dir / ("%s_overlay.png" % name), res.overlay)
    write(out_dir / ("%s_mask.png" % name), (res.mask * 255).astype(np.uint8))
    write(out_dir / ("%s_panel.png" % name), make_panel(bgr, res.mask, res.edges, res.overlay))
    with open(out_dir / ("%s_cells.csv" % name), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "status", "confidence", "x", "y", "area_px", "circularity",
                         "solidity", "eccentricity", "edge_support", "touches_border"])
        for c in res.cells:
            writer.writerow([c.label, c.status, c.confidence, round(c.cx, 1), round(c.cy, 1),
                             int(c.area), round(c.circularity, 3), round(c.solidity, 3),
                             round(c.eccentricity, 3), round(c.edge_support, 3), int(c.touches_border)])


# --------------------------------------------------------------------------------------
# Graphical interface (Tkinter): calm colours, rounded cards, live preview, FR/EN switch
# --------------------------------------------------------------------------------------
THEMES = {   # warm palette inspired by liver tissue: burgundy, brown, copper, blush
    "clair": {
        "bg": "#F6EEEA", "card": "#FFFBF9", "hero": "#7B2D32", "hero_text": "#FBEFEA",
        "hero_sub": "#EBC3BB", "text": "#3A2321", "muted": "#7E6560", "accent": "#A8472A",
        "line": "#EADBD5", "next_bg": "#F4E1DA", "star": "#92404A",
        "switch_on": "#7B2D32", "switch_off": "#D9C6C0", "knob": "#FFFFFF",
    },
    "nuit": {
        "bg": "#1E1210", "card": "#2B1A17", "hero": "#5A1F25", "hero_text": "#F6E7E2",
        "hero_sub": "#DDB0A7", "text": "#F1E2DD", "muted": "#B08F88", "accent": "#E5995F",
        "line": "#3A2420", "next_bg": "#3A201D", "star": "#7C2F36",
        "switch_on": "#D0605A", "switch_off": "#4B3531", "knob": "#F7EEEA",
    },
}
STATUS_COLORS = {"accepted": "#3FA66B", "too_small": "#B8902F", "too_large": "#D0833A",
                 "not_round": "#B5524B", "not_convex": "#8B6BB0", "border": "#5B8DB8"}
STATUS_ORDER = ("accepted", "too_small", "too_large", "not_round", "not_convex", "border")


def mix(c1, c2, f):
    """Mix two #RRGGBB colours (f=0 -> c1, f=1 -> c2)."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(a[i] + (b[i] - a[i]) * f) for i in range(3))


def rounded_rect(cv, x1, y1, x2, y2, r, **kw):
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return cv.create_polygon(pts, smooth=True, **kw)


def draw_star(cv, cx, cy, r, color, tags=""):
    """Eight-pointed star outline (two rotated squares) -- a discreet geometric motif."""
    for rot in (0, 45):
        pts = []
        for i in range(4):
            a = math.radians(rot + 45 + 90 * i)
            pts += [cx + r * math.cos(a), cy + r * math.sin(a)]
        cv.create_polygon(pts, outline=color, fill="", width=2, tags=tags)
    cv.create_oval(cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.55, outline=color, width=2, tags=tags)


def png_b64(img):
    """PNG as a base64 string: Tkinter can display it without Pillow."""
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("cannot encode image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def pick_font(root):
    try:
        families = set(tkfont.families(root))
    except Exception:
        families = set()
    for name in ("Segoe UI Variable Display", "Segoe UI Variable", "Segoe UI", "SF Pro Display",
                 "Helvetica Neue", "Inter", "Cantarell", "Ubuntu", "DejaVu Sans"):
        if name in families:
            return name
    return "TkDefaultFont"


def make_fonts(family):
    return {"small": (family, 9, "bold"), "body": (family, 11), "bold": (family, 11, "bold"),
            "title": (family, 17, "bold"), "huge": (family, 44, "bold"), "empty": (family, 16, "bold")}


if tk is not None:

    def apply_style(root, t, f):
        s = ttk.Style(root)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure("TCombobox", fieldbackground=t["bg"], background=t["card"], foreground=t["text"],
                    arrowcolor=t["text"], bordercolor=t["line"], lightcolor=t["line"],
                    darkcolor=t["line"], padding=4)
        s.map("TCombobox", fieldbackground=[("readonly", t["bg"])], foreground=[("readonly", t["text"])])
        for name, bg, fg, hover in (("Soft", t["hero"], t["hero_text"], t["star"]),
                                    ("Ghost", t["card"], t["text"], t["next_bg"]),
                                    ("Gold", t["accent"], "#1D2B2B", mix(t["accent"], "#FFFFFF", 0.2))):
            s.configure(name + ".TButton", background=bg, foreground=fg, bordercolor=t["line"],
                        lightcolor=bg, darkcolor=bg, focuscolor=bg, padding=(14, 8), font=f["body"])
            s.map(name + ".TButton", background=[("active", hover), ("disabled", t["line"])])
        root.option_add("*TCombobox*Listbox.background", t["card"])
        root.option_add("*TCombobox*Listbox.foreground", t["text"])
        root.option_add("*TCombobox*Listbox.selectBackground", t["hero"])
        root.option_add("*TCombobox*Listbox.selectForeground", t["hero_text"])

    class Card(tk.Canvas):
        """Rounded card; put the widgets in card.body."""

        def __init__(self, parent, bg, fill, radius=22, pad=14):
            super().__init__(parent, bg=bg, highlightthickness=0, bd=0, height=40)
            self.fill, self.radius, self.pad = fill, radius, pad
            self.body = tk.Frame(self, bg=fill)
            self._win = self.create_window(pad, pad, window=self.body, anchor="nw")
            self.bind("<Configure>", self._redraw)
            self.body.bind("<Configure>", self._resize)

        def _resize(self, _event=None):
            self.configure(height=self.body.winfo_reqheight() + 2 * self.pad)

        def _redraw(self, event):
            self.delete("bg")
            rounded_rect(self, 1, 1, event.width - 1, event.height - 1, self.radius,
                         fill=self.fill, outline="", tags="bg")
            self.tag_lower("bg")
            self.itemconfigure(self._win, width=max(event.width - 2 * self.pad, 10))

    class Switch(tk.Canvas):
        """Modern pill switch bound to a BooleanVar."""

        def __init__(self, parent, var, theme, bg, command=None):
            super().__init__(parent, width=46, height=26, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
            self.var, self.t, self.command = var, theme, command
            self.bind("<Button-1>", self.toggle)
            self.draw()

        def toggle(self, _event=None):
            self.var.set(not self.var.get())
            self.draw()
            if self.command:
                self.command()

        def draw(self):
            self.delete("all")
            on = self.var.get()
            rounded_rect(self, 1, 1, 45, 25, 12, fill=self.t["switch_on"] if on else self.t["switch_off"], outline="")
            x = 33 if on else 13
            self.create_oval(x - 9, 4, x + 9, 22, fill=self.t["knob"], outline="")

    class FlatSlider(tk.Canvas):
        """Flat slider with title and value; integer values; calls command(value) while dragging."""

        def __init__(self, parent, theme, fonts, bg, title, lo, hi, value, fmt, command):
            super().__init__(parent, height=46, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
            self.t, self.f, self.title, self.lo, self.hi = theme, fonts, title, lo, hi
            self.value, self.fmt, self.command = value, fmt, command
            self.bind("<Configure>", lambda _e: self.redraw())
            self.bind("<Button-1>", self._from_event)
            self.bind("<B1-Motion>", self._from_event)

        def _from_event(self, event):
            w = self.winfo_width()
            frac = min(1.0, max(0.0, (event.x - 9) / float(max(w - 18, 1))))
            new = int(round(self.lo + frac * (self.hi - self.lo)))
            if new != self.value:
                self.value = new
                self.redraw()
                self.command(new)

        def redraw(self):
            self.delete("all")
            w = self.winfo_width()
            if w < 40:
                return
            t, y = self.t, 33
            self.create_text(0, 10, text=self.title, anchor="w", fill=t["text"], font=self.f["body"])
            self.create_text(w, 10, text=self.fmt(self.value), anchor="e", fill=t["accent"], font=self.f["bold"])
            rounded_rect(self, 9, y - 3, w - 9, y + 3, 3, fill=t["switch_off"], outline="")
            fx = 9 + (w - 18) * (self.value - self.lo) / float(max(self.hi - self.lo, 1))
            if fx - 9 > 8:
                rounded_rect(self, 9, y - 3, fx, y + 3, 3, fill=t["switch_on"], outline="")
            self.create_oval(fx - 9, y - 9, fx + 9, y + 9, fill=t["knob"], outline=t["switch_on"], width=2)

    class GuiApp(tk.Tk):
        """Hepatocatcher window: preview on the left, count + controls on the right."""

        def __init__(self, path=None, params=None, out_dir="hepatocatcher_results"):
            super().__init__()
            self.title("Hepatocatcher")
            self.geometry("1180x760")
            self.minsize(980, 640)
            self.theme = "clair"
            self.out_dir = Path(out_dir)
            self.fam = pick_font(self)
            self.f = make_fonts(self.fam)
            self.p = self._state_from_params(params or Params())
            self.bgr = None
            self.path = None
            self.result = None
            self.view = "result"
            self.tab = "detection"
            self._job = None
            self._busy = False
            self._dirty = False
            self._box = None
            self._photo = None
            self._vars = []
            self.build_ui()
            self.bind_all("<Control-o>", lambda _e: self.open_dialog())
            self.bind_all("<Control-s>", lambda _e: self.save())
            if path:
                self.load_path(path)

        # ---------- state ----------
        @staticmethod
        def _state_from_params(p):
            return {"min_area": int(p.min_area or 0), "max_area": int(p.max_area or 0),
                    "min_circ": int(round(p.min_circularity * 100)), "min_sol": int(round(p.min_solidity * 100)),
                    "blur": int(round(p.blur_sigma * 10)), "split": bool(p.split_touching),
                    "exclude": bool(p.exclude_border), "show_rejected": True, "clahe": bool(p.clahe),
                    "flatten": bool(p.flatten), "channel": p.channel, "polarity": p.polarity,
                    "threshold": p.threshold}

        def current_params(self):
            s = self.p
            return Params(channel=s["channel"], polarity=s["polarity"], threshold=s["threshold"],
                          blur_sigma=s["blur"] / 10.0, clahe=s["clahe"], flatten=s["flatten"],
                          split_touching=s["split"], min_area=s["min_area"] or None,
                          max_area=s["max_area"] or None, min_circularity=s["min_circ"] / 100.0,
                          min_solidity=s["min_sol"] / 100.0, exclude_border=s["exclude"], max_side=1000)

        # ---------- building ----------
        def chip(self, parent, text, active, command):
            t = self.t
            label = tk.Label(parent, text=text, font=self.f["bold"] if active else self.f["body"], padx=14, pady=5,
                             cursor="hand2", bg=t["hero"] if active else t["line"],
                             fg=t["hero_text"] if active else t["text"])
            label.bind("<Button-1>", lambda _e: command())
            return label

        def build_ui(self):
            for child in self.winfo_children():
                child.destroy()
            t = self.t = THEMES[self.theme]
            f = self.f
            self.configure(bg=t["bg"])
            apply_style(self, t, f)
            root = tk.Frame(self, bg=t["bg"])
            root.pack(fill="both", expand=True, padx=20, pady=16)

            header = tk.Frame(root, bg=t["bg"])
            header.pack(fill="x")
            left = tk.Frame(header, bg=t["bg"])
            left.pack(side="left")
            tk.Label(left, text="Hepatocatcher", font=f["title"], bg=t["bg"], fg=t["text"]).pack(anchor="w")
            self.v_sub = tk.StringVar(value=self.path.name if self.path else tr("gui_subtitle_none"))
            tk.Label(left, textvariable=self.v_sub, font=f["body"], bg=t["bg"], fg=t["muted"]).pack(anchor="w")
            right = tk.Frame(header, bg=t["bg"])
            right.pack(side="right")
            self.chip(right, "FR", LANG == "fr", lambda: self.set_lang("fr")).pack(side="left", padx=2)
            self.chip(right, "EN", LANG == "en", lambda: self.set_lang("en")).pack(side="left", padx=(2, 16))
            self.chip(right, tr("gui_theme_light"), self.theme == "clair",
                      lambda: self.set_theme("clair")).pack(side="left", padx=2)
            self.chip(right, tr("gui_theme_night"), self.theme == "nuit",
                      lambda: self.set_theme("nuit")).pack(side="left", padx=2)

            body = tk.Frame(root, bg=t["bg"])
            body.pack(fill="both", expand=True, pady=(14, 0))
            side = tk.Frame(body, bg=t["bg"], width=350)
            side.pack(side="right", fill="y", padx=(16, 0))
            side.pack_propagate(False)
            main = tk.Frame(body, bg=t["bg"])
            main.pack(side="left", fill="both", expand=True)

            views = tk.Frame(main, bg=t["bg"])
            views.pack(fill="x", pady=(0, 8))
            for key in ("result", "original", "mask", "edges"):
                self.chip(views, tr("gui_view_" + key), self.view == key,
                          lambda k=key: self.set_view(k)).pack(side="left", padx=(0, 6))
            self.canvas = tk.Canvas(main, bg=t["bg"], highlightthickness=0, bd=0)
            self.canvas.pack(fill="both", expand=True)
            self.canvas.bind("<Configure>", lambda _e: self.render())

            hero = Card(side, t["bg"], t["hero"], radius=24, pad=18)
            hero.pack(fill="x")
            self.v_count = tk.StringVar(value="-")
            tk.Label(hero.body, textvariable=self.v_count, font=f["huge"], bg=t["hero"],
                     fg=t["hero_text"]).pack(anchor="w")
            tk.Label(hero.body, text=tr("gui_count_caption"), font=f["body"], bg=t["hero"],
                     fg=t["hero_sub"]).pack(anchor="w")
            self.v_est = tk.StringVar(value="")
            tk.Label(hero.body, textvariable=self.v_est, font=f["body"], bg=t["hero"], fg=t["hero_sub"],
                     wraplength=300, justify="left").pack(anchor="w", pady=(2, 6))
            self.pills = tk.Frame(hero.body, bg=t["hero"])
            self.pills.pack(anchor="w", fill="x")
            self.v_stats = tk.StringVar(value="")
            tk.Label(hero.body, textvariable=self.v_stats, font=f["small"], bg=t["hero"],
                     fg=t["hero_sub"]).pack(anchor="w", pady=(8, 0))

            tabs = tk.Frame(side, bg=t["bg"])
            tabs.pack(fill="x", pady=(12, 6))
            self.chip(tabs, tr("gui_tab_detection"), self.tab == "detection",
                      lambda: self.set_tab("detection")).pack(side="left", padx=(0, 6))
            self.chip(tabs, tr("gui_tab_image"), self.tab == "image",
                      lambda: self.set_tab("image")).pack(side="left")
            self.panel = Card(side, t["bg"], t["card"], radius=22, pad=16)
            self.panel.pack(fill="x")
            self.fill_panel()

            buttons = tk.Frame(side, bg=t["bg"])
            buttons.pack(fill="x", pady=12)
            ttk.Button(buttons, text=tr("gui_open"), style="Soft.TButton", command=self.open_dialog).pack(side="left")
            ttk.Button(buttons, text=tr("gui_save"), style="Gold.TButton", command=self.save).pack(side="left", padx=8)
            ttk.Button(buttons, text=tr("gui_reset"), style="Ghost.TButton", command=self.reset).pack(side="right")
            self.v_status = tk.StringVar(value="")
            tk.Label(side, textvariable=self.v_status, font=f["body"], bg=t["bg"], fg=t["muted"],
                     wraplength=330, justify="left").pack(anchor="w")
            self.update_stats()

        def fill_panel(self):
            body = self.panel.body
            for child in body.winfo_children():
                child.destroy()
            t, f, s = self.t, self.f, self.p
            bg = t["card"]
            self._vars = []

            def slider(key, label_key, lo, hi, fmt):
                FlatSlider(body, t, f, bg, tr(label_key), lo, hi, s[key], fmt,
                           lambda v, k=key: self.set_param(k, v)).pack(fill="x", pady=(0, 2))

            def switch(key, label_key):
                row = tk.Frame(body, bg=bg)
                row.pack(fill="x", pady=4)
                tk.Label(row, text=tr(label_key), font=f["body"], bg=bg, fg=t["text"], wraplength=250,
                         justify="left").pack(side="left")
                var = tk.BooleanVar(value=bool(s[key]))
                self._vars.append(var)
                Switch(row, var, t, bg, command=lambda v=var, k=key: self.set_param(k, bool(v.get()))).pack(
                    side="right")

            def combo(key, label_key, options):
                tk.Label(body, text=tr(label_key), font=f["body"], bg=bg, fg=t["text"]).pack(anchor="w", pady=(6, 2))
                current = next((tr(lbl) for code, lbl in options if code == s[key]), tr(options[0][1]))
                var = tk.StringVar(value=current)
                self._vars.append(var)
                cb = ttk.Combobox(body, textvariable=var, values=[tr(lbl) for _, lbl in options], state="readonly")
                cb.pack(fill="x")
                cb.bind("<<ComboboxSelected>>",
                        lambda _e, k=key, v=var, o=options: self.set_param(
                            k, next((c for c, lbl in o if tr(lbl) == v.get()), o[0][0])))

            auto = lambda v: tr("gui_auto") if v == 0 else "%d" % v
            if self.tab == "detection":
                slider("min_area", "gui_min_area", 0, 3000, auto)
                slider("max_area", "gui_max_area", 0, 30000, auto)
                slider("min_circ", "gui_min_circ", 0, 100, lambda v: "%d %%" % v)
                slider("min_sol", "gui_min_sol", 0, 100, lambda v: "%d %%" % v)
                switch("split", "gui_split")
                switch("exclude", "gui_exclude")
                switch("show_rejected", "gui_show_rejected")
            else:
                combo("channel", "gui_channel", [("gray", "gui_ch_gray"), ("hed", "gui_ch_hed")])
                combo("polarity", "gui_polarity", [("auto", "gui_pol_auto"), ("dark", "gui_pol_dark"),
                                                   ("bright", "gui_pol_bright")])
                combo("threshold", "gui_threshold", [("otsu", "gui_th_otsu"), ("adaptive", "gui_th_adaptive")])
                tk.Frame(body, bg=bg, height=8).pack()
                slider("blur", "gui_blur", 0, 50, lambda v: "%.1f px" % (v / 10.0))
                switch("clahe", "gui_clahe")
                switch("flatten", "gui_flatten")

        # ---------- user actions ----------
        def set_lang(self, lang):
            set_language(lang)
            self.build_ui()
            self.render()

        def set_theme(self, theme):
            self.theme = theme
            self.build_ui()
            self.render()

        def set_view(self, view):
            self.view = view
            self.build_ui()
            self.render()

        def set_tab(self, tab):
            self.tab = tab
            self.build_ui()
            self.render()

        def set_param(self, key, value):
            self.p[key] = value
            self.schedule()

        def reset(self):
            self.p = self._state_from_params(Params())
            self.build_ui()
            self.render()
            self.schedule(10)

        def open_dialog(self):
            path = filedialog.askopenfilename(
                title=tr("gui_open"),
                filetypes=[(tr("gui_images"), "*.png *.jpg *.jpeg *.tif *.tiff *.bmp"), ("*", "*.*")])
            if path:
                self.load_path(path)

        def load_path(self, path):
            try:
                bgr, _ = load_image(path, 1000)
            except Exception as exc:
                self.v_status.set(tr("gui_open_error", exc))
                return
            self.bgr, self.path, self.result = bgr, Path(path), None
            self.v_sub.set(self.path.name)
            self.update_stats()
            self.render()
            self.schedule(10)

        def save(self):
            if self.result is None or self.path is None:
                return
            save_outputs(self.path.stem, self.bgr, self.result, self.out_dir)
            self.v_status.set(tr("gui_saved", str(self.out_dir.resolve())))

        # ---------- computing (in a thread, with a short delay so dragging a slider stays smooth) ----------
        def schedule(self, delay=160):
            if self._job is not None:
                self.after_cancel(self._job)
            self._job = self.after(delay, self.start_compute)

        def start_compute(self):
            self._job = None
            if self.bgr is None:
                return
            if self._busy:
                self._dirty = True
                return
            self._busy, self._dirty, self._box = True, False, None
            self.v_status.set(tr("gui_analysing"))
            params, show, bgr = self.current_params(), bool(self.p["show_rejected"]), self.bgr

            def work():
                try:
                    t0 = time.time()
                    self._box = ("ok", analyse(bgr, params, show_rejected=show), time.time() - t0)
                except Exception as exc:  # shown in the status line, the window stays alive
                    self._box = ("err", str(exc), 0.0)

            threading.Thread(target=work, daemon=True).start()
            self.after(60, self._poll)

        def _poll(self):
            if self._box is None:
                self.after(60, self._poll)
                return
            kind, payload, seconds = self._box
            self._busy = False
            if kind == "ok":
                self.result = payload
                self.v_status.set(tr("gui_done", seconds))
                self.update_stats()
                self.render()
            else:
                self.v_status.set(str(payload))
            if self._dirty:
                self.start_compute()

        # ---------- display ----------
        def update_stats(self):
            r = self.result
            for child in self.pills.winfo_children():
                child.destroy()
            if r is None:
                self.v_count.set("-")
                self.v_est.set("")
                self.v_stats.set("")
                return
            self.v_count.set(str(r.count))
            self.v_est.set(tr("gui_estimate", r.estimate_with_clusters) if r.estimate_with_clusters > r.count else "")
            self.v_stats.set("%s: %d px²   |   %s: %.0f" % (tr("gui_typical"), r.ref_area, tr("gui_sharp"), r.focus))
            counts = {}
            for c in r.cells:
                counts[c.status] = counts.get(c.status, 0) + 1
            row, in_row = None, 0
            for status in STATUS_ORDER:
                n = counts.get(status, 0)
                if not n:
                    continue
                if row is None or in_row == 3:
                    row = tk.Frame(self.pills, bg=self.t["hero"])
                    row.pack(anchor="w")
                    in_row = 0
                # pastel pill + dark text: readable on the burgundy card and distinct from it
                tk.Label(row, text="%d %s" % (n, tr("st_" + status)), font=self.f["small"],
                         bg=mix(STATUS_COLORS[status], "#FFFFFF", 0.6), fg="#2A1816",
                         padx=8, pady=2).pack(side="left", padx=(0, 4), pady=2)
                in_row += 1

        def view_image(self):
            r = self.result
            if self.view == "original" or r is None:
                return self.bgr
            if self.view == "mask":
                return cv2.cvtColor((r.mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            if self.view == "edges":
                return cv2.cvtColor(r.edges, cv2.COLOR_GRAY2BGR)
            return r.overlay

        def render(self):
            cv = self.canvas
            w, h = cv.winfo_width(), cv.winfo_height()
            if w < 50 or h < 50:
                return
            t = self.t
            cv.delete("all")
            rounded_rect(cv, 1, 1, w - 1, h - 1, 22, fill=t["card"], outline="")
            if self.bgr is None:
                draw_star(cv, w / 2, h / 2 - 70, 42, t["line"])
                cv.create_text(w / 2, h / 2 + 10, text=tr("gui_empty_title"), fill=t["text"], font=self.f["empty"])
                cv.create_text(w / 2, h / 2 + 40, text=tr("gui_empty_hint"), fill=t["muted"], font=self.f["body"])
                return
            img = self.view_image()
            ih, iw = img.shape[:2]
            scale = min((w - 28) / float(iw), (h - 28) / float(ih))
            shown = cv2.resize(img, (max(1, int(iw * scale)), max(1, int(ih * scale))),
                               interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            self._photo = tk.PhotoImage(data=png_b64(shown))
            cv.create_image(w // 2, h // 2, image=self._photo)

    def run_gui(path, params, out_dir):
        GuiApp(path, params, out_dir).mainloop()


# --------------------------------------------------------------------------------------
# Fallback interactive mode (OpenCV sliders), used only when Tkinter is not available
# --------------------------------------------------------------------------------------
def run_interactive_cv(path, params, out_dir):
    bgr, _ = load_image(path, 1000)
    win = tr("cv_win")
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    except cv2.error:
        print(tr("cv_no_gui"))
        return
    controls = [(tr("cv_min_area"), int(params.min_area or 0), 3000),
                (tr("cv_max_area"), int(params.max_area or 0), 30000),
                (tr("cv_min_circ"), int(params.min_circularity * 100), 100),
                (tr("cv_min_sol"), int(params.min_solidity * 100), 100),
                (tr("cv_blur"), int(params.blur_sigma * 10), 50)]
    for label, value, maximum in controls:
        cv2.createTrackbar(label, win, value, maximum, lambda _v: None)
    last, res = None, None
    while True:
        values = tuple(cv2.getTrackbarPos(label, win) for label, _, _ in controls)
        if values != last:
            last = values
            p = dataclasses.replace(params, min_area=values[0] or None, max_area=values[1] or None,
                                    min_circularity=values[2] / 100.0, min_solidity=values[3] / 100.0,
                                    blur_sigma=values[4] / 10.0)
            res = analyse(bgr, p, show_rejected=True)
            cv2.imshow(win, res.overlay)
            print(tr("cv_count", res.count, res.estimate_with_clusters))
        key = cv2.waitKey(40) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("s") and res is not None:
            save_outputs(Path(path).stem + "_interactive", bgr, res, out_dir)
            print(tr("cv_saved", out_dir))
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------------------
# Self-test on a synthetic image with a known number of cells
# --------------------------------------------------------------------------------------
def make_synthetic(n=60, size=(600, 800), seed=0, he_style=False):
    """Fake 'histology' image: dark round cells on a bright, unevenly lit background, with noise."""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    centers = []
    for _ in range(40000):
        if len(centers) >= n:
            break
        r = rng.uniform(13, 21)
        x, y = rng.uniform(r + 4, w - r - 4), rng.uniform(r + 4, h - r - 4)
        if all(math.hypot(x - cx, y - cy) >= 0.95 * (r + cr) for cx, cy, cr in centers):
            centers.append((x, y, r))
    layer = np.zeros((h, w), np.float32)
    for x, y, r in centers:
        cv2.ellipse(layer, (int(x), int(y)), (int(r), int(r * rng.uniform(0.8, 1.0))),
                    rng.uniform(0, 180), 0, 360, float(rng.uniform(0.75, 1.0)), -1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (0, 0), 1.2)
    light = 1.0 - 0.12 * (xx / w * 0.6 + yy / h * 0.4)           # uneven illumination
    if he_style:
        bg, fg = np.array([215, 190, 235], np.float32), np.array([150, 70, 110], np.float32)  # BGR pink / purple
        img = bg[None, None] * (1 - layer[..., None]) + fg[None, None] * layer[..., None]
        img *= light[..., None]
    else:
        img = (205 * (1 - layer) + 70 * layer) * light
    img += rng.normal(0, 5, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return (img if he_style else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)), len(centers)


def run_selftest():
    ok_all = True
    for name, kwargs, params in ((tr("test_grey"), {}, Params()),
                                 (tr("test_he"), {"he_style": True}, Params(channel="hed")),
                                 (tr("test_adaptive"), {}, Params(threshold="adaptive"))):
        img, truth = make_synthetic(**kwargs)
        res = analyse(img, params)
        err = abs(res.count - truth)
        ok = err <= max(3, int(0.10 * truth))
        ok_all &= ok
        print(tr("test_line", "PASS" if ok else "FAIL", name, truth, res.count, err, res.estimate_with_clusters))
    same_keys = set(STRINGS["en"]) == set(STRINGS["fr"])
    ok_all &= same_keys
    print(tr("test_line_simple", "PASS" if same_keys else "FAIL", tr("test_i18n")))
    print(tr("selftest_note"))
    return 0 if ok_all else 1


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------
def collect_images(inputs):
    paths = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTENSIONS)
        elif p.exists():
            paths.append(p)
        else:
            print(tr("warn_not_found", item), file=sys.stderr)
    return paths


def detect_language(argv):
    """Read --lang before the real parser is built, so --help is translated too."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--lang", choices=sorted(STRINGS), default="fr")
    ns, _ = pre.parse_known_args(argv)
    return ns.lang


def build_parser():
    ap = argparse.ArgumentParser(description=tr("desc"))
    ap.add_argument("inputs", nargs="*", help=tr("help_inputs"))
    ap.add_argument("-o", "--output", default="hepatocatcher_results", help=tr("help_output"))
    ap.add_argument("--lang", choices=sorted(STRINGS), default="fr", help=tr("help_lang"))
    ap.add_argument("--channel", choices=["gray", "hed"], default="gray", help=tr("help_channel"))
    ap.add_argument("--polarity", choices=["auto", "dark", "bright"], default="auto", help=tr("help_polarity"))
    ap.add_argument("--threshold", choices=["otsu", "adaptive"], default="otsu")
    ap.add_argument("--blur", type=float, default=1.5, help=tr("help_blur"))
    ap.add_argument("--no-clahe", action="store_true", help=tr("help_noclahe"))
    ap.add_argument("--no-split", action="store_true", help=tr("help_nosplit"))
    ap.add_argument("--flatten", action="store_true", help=tr("help_flatten"))
    ap.add_argument("--min-area", type=float, help=tr("help_min_area"))
    ap.add_argument("--max-area", type=float, help=tr("help_max_area"))
    ap.add_argument("--min-circularity", type=float, default=0.55)
    ap.add_argument("--min-solidity", type=float, default=0.80)
    ap.add_argument("--exclude-border", action="store_true", help=tr("help_exclude"))
    ap.add_argument("--show-rejected", action="store_true", help=tr("help_show_rejected"))
    ap.add_argument("--interactive", action="store_true", help=tr("help_interactive"))
    ap.add_argument("--selftest", action="store_true", help=tr("help_selftest"))
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    set_language(detect_language(argv))
    args = build_parser().parse_args(argv)
    if args.selftest:
        return run_selftest()
    images = collect_images(args.inputs)
    params = Params(channel=args.channel, polarity=args.polarity, threshold=args.threshold,
                    blur_sigma=args.blur, clahe=not args.no_clahe, flatten=args.flatten,
                    split_touching=not args.no_split,
                    min_area=args.min_area, max_area=args.max_area,
                    min_circularity=args.min_circularity, min_solidity=args.min_solidity,
                    exclude_border=args.exclude_border)
    out_dir = Path(args.output)

    if args.interactive or not args.inputs:          # graphical interface
        if tk is not None:
            run_gui(images[0] if images else None, params, out_dir)
            return 0
        if images:                                   # no Tkinter: OpenCV sliders as a fallback
            run_interactive_cv(images[0], params, out_dir)
            return 0
        print(tr("no_tk"))
        print(tr("no_image"))
        return 2
    if not images:
        print(tr("no_image"))
        return 2

    rows = []
    for path in images:
        try:
            bgr, scale = load_image(path, params.max_side)
            t0 = time.time()
            res = analyse(bgr, params, args.show_rejected)
        except Exception as exc:  # one bad file must not stop the batch
            print(tr("err_line", path.name, exc))
            continue
        save_outputs(path.stem, bgr, res, out_dir)
        rows.append([path.name, res.count, res.count_border, res.estimate_with_clusters,
                     int(res.ref_area), round(res.focus, 1), res.info["objects_are"],
                     round(scale, 3), round(time.time() - t0, 2)])
        print(tr("result_line", path.name, res.count, res.count_border, res.estimate_with_clusters,
                 res.ref_area, res.focus, tr(res.info["objects_are"])))
    if rows:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "count", "count_touching_border", "estimate_with_merged_cells",
                             "typical_area_px", "sharpness_laplacian_var", "cells_are", "scale", "seconds"])
            writer.writerows(rows)
        print(tr("saved_in", out_dir.resolve()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
