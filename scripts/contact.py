"""Contact shadows, an optional screen-space reflection and a keyed water edge."""
import cv2 as cv
import numpy as np


def _line(keys, frame, width, water=False):
    if keys is None:
        return None
    if isinstance(keys, (int, float)):
        keys = [[0, keys]]
    a = np.asarray(keys, dtype=float)
    if (a.ndim != 2 or not len(a) or a.shape[1] not in ((2, 4) if water else (2,))
            or not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0)
            or (a.shape[1] == 4 and np.any(a[:, 2] >= a[:, 3]))):
        raise ValueError("Use a pixel y or increasing [frame,y] keys (water can add left,right)")
    if water and frame < a[0, 0]:
        return None
    values = [float(np.interp(frame, a[:, 0], col)) for col in a[:, 1:].T]
    return values if len(values) == 3 else [values[0], -width, 2*width]


def _contacts(pose, alpha):
    """Anchor each shadow to a visible sole near the corresponding tracked foot."""
    if pose is None or not len(pose):
        return []
    h, w = alpha.shape
    joints = np.asarray(pose, dtype=float)
    radius = max(3, int(.18 * np.linalg.norm(joints[11, :2] - joints[23, :2])))
    radius = min(radius, max(3, int(.075 * min(w, h))))
    feet = []
    for side in (0, 1):
        foot = joints[[27+side, 29+side, 31+side]]
        if foot[:, 3].mean() < .5:
            continue
        x = round(foot[:, 0].mean())
        y = round(foot[:, 1].max())
        if not (0 <= x < w and 0 <= y < h-1):
            continue
        l, t = max(0, x-radius), max(0, y-2*radius)
        v, u = np.nonzero(alpha[t:y+radius+1, l:x+radius+1] >= 96)
        # Restrict the search when the two feet overlap in projection.
        core = np.abs(u+l-x) <= radius*.72
        if core.any():
            v, u = v[core], u[core]
        if not len(v) or v.max()+t >= min(h-1, y+radius):
            continue
        sole = u[v >= v.max()-max(1, .08*radius)]
        cx, cy = float(l+np.mean(sole)), float(t+v.max()+.5)
        if not feet or np.hypot(cx-feet[0][0], cy-feet[0][1]) > radius*.42:
            feet.append((cx, cy, radius))
    return feet


def _shadow(bg, x, y, radius, opacity):
    h, w = bg.shape[:2]
    l, r = max(0, int(x-2*radius)), min(w, int(x+2*radius+1))
    t, b = max(0, int(y-radius)), min(h, int(y+radius+1))
    yy, xx = np.ogrid[t:b, l:r]
    dx, dy = ((xx-x)/radius)**2, ((yy-y)/radius)**2
    core = np.exp(-5*dx - dy*min(120, radius**2))
    soft = np.exp(-1.4*dx - 15*dy)
    shade = opacity * (.67*core + .33*soft)
    bg[t:b, l:r] = np.uint8(.5 + bg[t:b, l:r]*(1-shade[..., None]))


def _mirror(bg, layer, line, opacity):
    """Approximate a rough reflective surface, filtering premultiplied pixels."""
    h, w = bg.shape[:2]
    start = max(0, int(np.ceil(line)))
    if start >= h or line <= 0:
        return
    crop = bg[start:].astype('f')
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    scale = max(.6, min(h, w)/720)
    grain = gray - cv.GaussianBlur(gray, (0, 0), 2*scale)
    distance = np.arange(len(crop), dtype='f')[:, None] / h
    bend = np.clip(grain/20, -1, 1) * np.minimum(1, distance*15) * scale
    u = np.arange(w, dtype='f')[None, :] + bend
    v = 2*line - np.arange(start, h, dtype='f')[:, None] + 2*bend
    rgba = layer.astype('f') / 255
    rgba[:, :, :3] *= rgba[:, :, 3:]
    mirror = cv.remap(rgba, u, v, cv.INTER_LINEAR)
    mirror = cv.GaussianBlur(mirror, (0, 0), 1.6*scale, sigmaY=2.8*scale)
    # Leave high-frequency features of the plate visible through the reflection.
    weight = opacity * np.exp(-4*distance) / (1+np.abs(grain)/24)
    crop += weight[..., None]*(255*mirror[:, :, :3] - crop*mirror[:, :, 3:])
    bg[start:] = np.uint8(np.clip(crop+.5, 0, 255))


def apply(background, layer, pose, index, options):
    """Return BGR background and straight BGRA foreground. Never edit the inputs."""
    if options is None:
        options = {}
    shadow = float(options.get("shadow", .30))
    reflection = float(options.get("reflection", 0))
    if not (0 <= shadow <= 1 and 0 <= reflection <= 1):
        raise ValueError("shadow and reflection must be in [0,1]")
    h, w = background.shape[:2]
    water = _line(options.get("waterline"), index, w, water=True)
    ground = _line(options.get("ground"), index, w)
    feet = _contacts(pose, layer[:, :, 3]) if shadow or reflection else []
    bg = background.copy()
    if water:
        edge, left, right = water
        layer = layer.copy()
        blur = max(1., min(h, w)/480)
        y, x = np.ogrid[:h, :w]
        # Keep reaching arms just beyond the opening. Lower the near rim
        # progressively at the sides so a submerged knee cannot reappear below it.
        outside = np.maximum(0, np.maximum(left-x, x-right))
        rim = edge + np.minimum(.077*h, outside*1.1)
        depth = (y-rim)/blur
        # Feather the cut. A narrow glint follows only the intersecting surface.
        layer[:, :, 3] = np.uint8(.5 + layer[:, :, 3]*(1-np.clip(.5+.5*depth, 0, 1)))
        band = np.s_[max(0, int(edge-4*blur)):max(0, int(edge+.077*h+4*blur+1))]
        glint = (.16*np.exp(-.8*(depth[band]+.5)**2))[..., None]
        rgb = layer[band, :, :3]
        rgb[:] = np.uint8(.5 + rgb + (255-rgb)*glint)
    if reflection:
        line = water[0] if water else ground[0] if ground else max((f[1] for f in feet), default=0)
        _mirror(bg, layer, line, reflection)
    if shadow and feet:
        floor = ground[0] if ground else max(f[1] for f in feet)
        for x, y, radius in feet:
            strength = shadow*np.exp(-((floor-y)/(radius*(.55 if ground else 1.6)))**2)
            if water and left <= x <= right:
                strength *= np.clip((edge-y+blur)/(.65*radius), 0., 1.)
            if strength > .002:
                _shadow(bg, x, floor if ground else y, radius, strength)
    return bg, layer
