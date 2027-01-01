"""Stabilize the background, collect unmasked observations, fill gaps once per shot."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def _read(root, i, mode=cv.IMREAD_COLOR):
    name = f"{i:06d}.png"
    image = cv.imread(str(root / "source" / name), mode)
    mask = cv.imread(str(root / "masks" / name), cv.IMREAD_GRAYSCALE)
    if image is None or mask is None or image.shape[:2] != mask.shape:
        raise ValueError(f"Missing frame or mismatched mask: {name}")
    return image, cv.threshold(mask, 127, 255, cv.THRESH_BINARY)[1]


def _anchor(gray, mask, transform):
    good = cv.bitwise_not(cv.dilate(mask, np.ones((9, 9), np.uint8)))
    points = cv.goodFeaturesToTrack(gray, 320, .012, 8, mask=good, blockSize=5)
    return gray, points, transform


def _match(ref, gray, mask):
    """Track the visible scene outside the actor. Reject weak or implausible fits."""
    before, p, base = ref
    if p is None or len(p) < 8:
        return None
    q, ok, errors = cv.calcOpticalFlowPyrLK(before, gray, p, None,
                                           winSize=(21, 21), maxLevel=3)
    keep = (ok.ravel() > 0) & (errors.ravel() < 24)
    xy = q.reshape(-1, 2)
    h, w = gray.shape
    x, y = xy.T
    keep &= (x >= 0) & (y >= 0) & (x < w) & (y < h)
    ids = np.flatnonzero(keep)
    x, y = xy[ids].astype(int).T
    ids = ids[mask[y, x] == 0]
    if len(ids) < 8:
        return None
    fit, inliers = cv.estimateAffinePartial2D(q[ids], p[ids],
                                             ransacReprojThreshold=1.6)
    if fit is None or int(inliers.sum()) < max(8, .42 * len(ids)):
        return None
    if not .80 < np.linalg.norm(fit[0, :2]) < 1.25:
        return None
    return base @ np.vstack((fit, (0., 0., 1.)))


def _register(root, start, end):
    """Map each frame back to its shot reference. Periodically refresh the anchor."""
    maps = []
    last = np.eye(3)
    for i in range(start, end):
        image, mask = _read(root, i, cv.IMREAD_GRAYSCALE)
        h, w = mask.shape
        if i == start:
            shape = (h, w)
            scale = min(1., 640 / max(w, h))
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            shrink = np.diag((size[0] / w, size[1] / h, 1.))
            expand = np.linalg.inv(shrink)
        if (h, w) != shape:
            raise ValueError("Frame sizes differ within a shot")
        gray = cv.resize(image, size, interpolation=cv.INTER_AREA)
        occluded = cv.resize(mask, size, interpolation=cv.INTER_NEAREST)
        if i == start:
            ref = _anchor(gray, occluded, last)
        else:
            current = _match(ref, gray, occluded)
            if current is None:
                # Textureless scene or track loss: hold the last transform.
                ref = _anchor(gray, occluded, last)
            else:
                last = current
                if (i - start) % 48 == 0:
                    ref = _anchor(gray, occluded, last)
        maps.append(expand @ last @ shrink)
    return shape[::-1], maps


def _build(root, start, size, maps):
    # Cap memory even for UHD. Padding samples just outside the initial framing.
    scale = min(1., 1440 / max(size))
    w, h = (max(1, round(x * scale)) for x in size)
    padding = min(96, max(w, h) // 10)
    dims = (w + 2 * padding, h + 2 * padding)
    space = np.array([[scale, 0., padding], [0., scale, padding], [0., 0., 1.]])
    transforms = [space @ a for a in maps]
    colors = np.zeros((*dims[::-1], 3), np.float32)
    weights = np.zeros(dims[::-1], np.float32)
    # Soft reliability near silhouettes prevents small mask errors becoming seams.
    for j in np.linspace(0, len(maps) - 1, min(len(maps), 36), dtype=int):
        image, mask = _read(root, start + j)
        a = transforms[j][:2]
        visible = cv.bitwise_not(mask)
        clear = cv.erode(visible, np.ones((5, 5), np.uint8))
        valid = cv.warpAffine(clear, a, dims)
        wt = cv.GaussianBlur(valid, (17, 17), 5).astype(np.float32) / 255.
        wt[valid < 255] = 0.
        obs = cv.warpAffine(image, a, dims)
        colors += obs * wt[:, :, None]
        weights += wt
    if not weights.any():
        raise ValueError(f"No background visible from frame {start}. Supply a clean plate.")
    colors /= np.maximum(.0001, weights[:, :, None])
    plate = np.uint8(np.clip(colors + .5, 0., 255.))
    # Fill never-observed pixels only once, in reference space.
    gaps = np.uint8(weights < .001) * 255
    plate = cv.inpaint(plate, gaps, 4, cv.INPAINT_NS)
    return plate, transforms


def _apply(image, mask, plate, transform):
    x, y, w, h = cv.boundingRect(mask)
    if not w or not h:
        return image
    rect = np.s_[y:y + h, x:x + w]
    a = transform[:2].copy()
    a[:, 2] += a[:, :2] @ (x, y)
    patch = cv.warpAffine(plate, a, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                          borderMode=cv.BORDER_REPLICATE)
    # Feather inside the expanded mask. Everything outside stays bit-identical.
    alpha = cv.GaussianBlur(mask, (7, 7), 1.3, borderType=cv.BORDER_REPLICATE)[rect]
    alpha = np.minimum(alpha, mask[rect]).astype(np.float32)[:, :, None] / 255.
    image[rect] = np.uint8(.5 + image[rect] * (1. - alpha) + patch * alpha)
    return image


def clean(folder):
    """Create clean/NNNNNN.png from source and masks. cuts.json lists new shot starts."""
    root = Path(folder)
    n = len(list((root / "source").glob("[0-9]" * 6 + ".png")))
    if not n:
        raise ValueError("No six-digit source PNG sequence")
    cuts = root / "cuts.json"
    starts = json.loads(cuts.read_text(encoding="utf-8")) if cuts.is_file() else []
    if not isinstance(starts, list) or any(type(i) is not int or not 0 <= i < n for i in starts):
        raise ValueError("Expected a list of zero-based shot starts in cuts.json")
    bounds = sorted({0, *starts, n})
    dest = root / "clean"
    dest.mkdir(exist_ok=True)
    for start, end in zip(bounds, bounds[1:]):
        size, maps = _register(root, start, end)
        plate, transforms = _build(root, start, size, maps)
        for i, a in enumerate(transforms, start):
            result = _apply(*_read(root, i), plate, a)
            target = dest / f"{i:06d}.png"
            if not cv.imwrite(str(target), result, [cv.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Could not write {target}")
