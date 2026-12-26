"""Crop the content region that needs a reference and extract its Canny edges."""
import cv2
import numpy as np
from PIL import Image

EXPAND = 0.15                  # context added on each side, as a fraction of the box size
CANNY_LOW, CANNY_HIGH = 50, 200
SIMPLE_RES, SIMPLE_SIGMA = 192, 1.5


def region_bbox(mask, clusters, width, height):
    """Box (x0, y0, x1, y1) in image pixels around the given clusters of a 2-D cluster map."""
    ys, xs = np.nonzero(np.isin(mask, clusters))
    h, w = mask.shape
    return (int(xs.min() * width / w), int(ys.min() * height / h),
            int((xs.max() + 1) * width / w), int((ys.max() + 1) * height / h))


def _square(bbox, width, height):
    """Square around bbox, shifted to stay inside the image. It only leaves the image if its side is longer."""
    x0, y0, x1, y1 = bbox
    side = max(x1 - x0, y1 - y0)

    def place(center, limit):
        if side > limit:
            return int(round((limit - side) / 2))
        return min(max(int(round(center - side / 2)), 0), limit - side)

    left, top = place((x0 + x1) / 2, width), place((y0 + y1) / 2, height)
    return left, top, left + side, top + side


def crop_region(image, bbox, size):
    """Expand bbox, make it square and resize. Parts outside the image repeat the border pixels."""
    img = np.asarray(image.convert("RGB"))
    h, w = img.shape[:2]
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"bbox {tuple(bbox)} is empty or outside the {w}x{h} image")
    dx, dy = EXPAND * (x1 - x0), EXPAND * (y1 - y0)
    expanded = (max(0, int(round(x0 - dx))), max(0, int(round(y0 - dy))),
                min(w, int(round(x1 + dx))), min(h, int(round(y1 + dy))))
    left, top, right, bottom = _square(expanded, w, h)
    pad_x, pad_y = (max(0, -left), max(0, right - w)), (max(0, -top), max(0, bottom - h))
    img = np.pad(img, (pad_y, pad_x, (0, 0)), mode="edge")
    crop = img[top + pad_y[0]:bottom + pad_y[0], left + pad_x[0]:right + pad_x[0]]
    return Image.fromarray(crop).resize((size, size), Image.LANCZOS)


def canny_edges(crop):
    """Plain Canny at full resolution (variant N2)."""
    edges = cv2.Canny(cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR), CANNY_LOW, CANNY_HIGH)
    return Image.fromarray(cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB))


def simple_edges(crop):
    """Simplified Canny (variant N4, default): Canny on a small blurred copy, redrawn as 1 px lines at full size."""
    img = np.asarray(crop)
    small = cv2.resize(img, (SIMPLE_RES, SIMPLE_RES), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), SIMPLE_SIGMA)
    edges = cv2.Canny(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), CANNY_LOW, CANNY_HIGH) > 0
    out = np.zeros(img.shape[:2], np.uint8)
    scale = img.shape[0] / SIMPLE_RES

    def point(y, x):
        return int((x + 0.5) * scale), int((y + 0.5) * scale)

    for y, x in zip(*np.nonzero(edges)):
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            v, u = y + dy, x + dx
            if not (v < SIMPLE_RES and 0 <= u < SIMPLE_RES and edges[v, u]):
                continue
            if dy and dx and (edges[y, u] or edges[v, x]):  # already connected through a direct neighbour
                continue
            cv2.line(out, point(y, x), point(v, u), 255, 1)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_GRAY2RGB))


EDGES = {"simple": simple_edges, "canny": canny_edges}
