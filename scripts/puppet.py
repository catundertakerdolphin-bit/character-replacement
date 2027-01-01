"""A lightweight cutout rig for a front-facing full body PNG in a relaxed A pose."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def _perp(d):
    return np.array([d[1], -d[0]], dtype=np.float32)


def _unit(d):
    n = np.linalg.norm(d)
    return d / n if n > 1e-5 else np.array([0., 1.])


def _guess(mask):
    h, w = mask.shape
    # Scan horizontal runs. Ignore isolated pixels and sub-pixel seams.
    runs = []
    for row in mask:
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        runs.append([(a, b) for a, b in edges.reshape(-1, 2) if b - a > .008 * h])

    center = (w - 1) / 2
    widths = mask.sum(axis=1).astype('f')
    smooth = cv.GaussianBlur(widths[:, None], (1, 0), .007 * h)[:, 0]
    neck = int(.125*h) + np.argmin(smooth[int(.125*h):int(.34*h)])
    if smooth[neck] >= .83 * smooth[int(.33*h):int(.46*h)].max():
        neck = .165 * h
    shoulder = np.clip(neck + .047*h, .19*h, .35*h)

    # The wrists and the head may be off center. Locate the spine on rows
    # with a clear gap between each arm and the chest.
    mids = [np.mean(max(row, key=lambda r:r[1]-r[0]))
            for row in runs[int(.259*h):int(.4*h)] if len(row)==3]
    if mids:
        center = float(np.median(mids))
    def split(y):
        return (len(runs[y]) >= 2 and not mask[y, int(center)] and
                runs[y][0][0] < center < runs[y][-1][1])

    crotch = next((i for i in range(int(.47*h), int(.74*h))
                   if all(split(i + t) for t in range(int(.02*h)+1))), .57*h)
    hip = np.clip(crotch - .043*h, shoulder + .217*h, .66*h)
    def narrow(lo, hi, fallback):
        band = smooth[int(lo*h):int(hi*h)]
        if len(band)<3:
            return fallback
        k = np.argmin(band)
        if .07*len(band) < k < .93*len(band) and band[k] < .91*band.max():
            return int(lo*h)+k
        return fallback
    knee = narrow(min(.685, max(.58, hip/h+.08)), .748, (hip+.949*h)/2)
    ankle = narrow(.802,.943,.946*h)
    p = {0: [center, neck * .59]}
    for side in (0, 1):
        sign = 1 - 2*side  # MediaPipe anatomical left is screen right.
        arm = []
        for y in range(int(shoulder), int(min(.73*h, hip+.15*h))):
            if len(runs[y]) < 2:
                continue
            a, b = runs[y][-1 if side == 0 else 0]
            if ((a+b)/2-center)*sign > .099*h and b-a < .112*h:
                arm.append([y, (a+b)/2, (a if side == 0 else b)])
        if len(arm) > .055*h:
            rows, mid, inside = np.array(arm).T
            first = runs[int(shoulder)]
            edge = first[-1][1] if side==0 else first[0][0]
            sy = np.clip((edge - center)*sign - .018*h, .062*h, .120*h)
            wy = max(rows[-1]-.049*h, shoulder+.104*h)
            ey = shoulder+.515*(wy-shoulder)
            ex, wx = np.interp([ey, wy], rows, mid)
        else:
            sy = min(.106*h, .31*w)
            ey, wy = shoulder+.145*h, shoulder+.275*h
            ex, wx = center+sign*.365*w, center+sign*.441*w
        p[11+side] = [center+sign*sy, shoulder]
        p[13+side] = [ex, ey]
        p[15+side] = [wx, wy]
        for k, y in [(23, hip), (25, knee), (27, ankle)]:
            parts = runs[int(y)]
            x = center + sign*.054*h
            if k != 23 and len(parts) >= 2:
                x = np.mean(parts[-1 if side == 0 else 0])
            p[k+side] = [x, y]
    return {k: np.asarray(x, dtype='f') for k, x in p.items()}


class Puppet:
    """Map pixel-space MediaPipe poses to an articulated, depth-sorted sprite."""

    def __init__(self, path, joints=None):
        img = cv.imread(str(path), cv.IMREAD_UNCHANGED)
        if img is None or img.ndim != 3 or img.shape[2] != 4 or img.dtype != np.uint8:
            raise ValueError("Supply an 8-bit transparent RGBA PNG of one standing character")
        a = img[:, :, 3]
        x, y, w, h = cv.boundingRect((a > 12).astype('u1'))
        if h < 64 or w < 12 or a.min() > 12 or a.max() < 49 or w > 3*h:
            raise ValueError("Expected transparent background and a visible full-body character")
        scale = min(1., 1300/max(h,w))
        art = img[y:y+h, x:x+w].astype('f')
        # Premultiply before either resampling pass, then unpremultiply exactly once.
        art[:, :, :3] *= art[:, :, 3:] / 255
        if scale < 1:
            art = cv.resize(art, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        h, w = art.shape[:2]
        mask = art[:, :, 3] > 48
        self.source = p = _guess(mask)
        if joints is not None:
            points = json.loads(Path(joints).read_text(encoding='utf-8'))
            if not isinstance(points, dict):
                raise ValueError("Joints JSON must map landmark IDs to [x, y]")
            for key, val in points.items():
                pt = np.asarray(val, dtype='f')
                if int(key) not in p or pt.shape != (2,) or not np.isfinite(pt).all():
                    raise ValueError(f"Unexpected joint or coordinates for {key}")
                p[int(key)] = (pt - np.array([x, y], 'f'))*scale
        p[-1] = (p[11]+p[12])*.5
        p[-2] = (p[23]+p[24])*.5
        if not (p[11][0] > p[12][0] and p[23][0] > p[24][0] and p[-2][1] > p[-1][1]):
            raise ValueError("Expected a front-facing A pose with anatomical left on image right")
        yy, xx = np.indices((h,w), dtype='f')
        self.parts = []

        def part(seg, i, j, kind):
            if np.linalg.norm(p[j]-p[i]) < 2:
                raise ValueError(f"Coincident source joints {i}, {j}")
            # A small overlap prevents cracks at the attachment.
            matte = (seg & mask).astype('u1')
            # Suppress little disconnected slivers from adjoining body parts.
            count,labels,stats,_ = cv.connectedComponentsWithStats(matte)
            if count>2:
                areas = stats[:,cv.CC_STAT_AREA]
                retain = areas > .04*areas[1:].max()
                retain[0] = False
                matte = retain[labels].astype('u1')
            matte = cv.dilate(matte, np.ones((5,5),'u1'))
            l, t, dx, dy = cv.boundingRect(matte & (art[:,:,3] > 0).astype('u1'))
            if not dx:
                raise ValueError(f"No pixels for segment {i}, {j}. Check the PNG joint positions")
            roi = np.s_[t:t+dy, l:l+dx]
            self.parts.append((i, j, kind, art[roi]*matte[roi][:,:,None],
                               np.array([l,t], 'f')))

        def split(seg, i, j, k, kind):
            # Both halves include the rotating socket.
            d = _unit(p[k]-p[i])
            u = xx-p[j][0]
            v = yy-p[j][1]
            socket = u*u+v*v < (h*(.024 if kind=='arm' else .036))**2
            dist = u*d[0]+v*d[1]
            part(seg & ((dist <= 0) | socket), i, j, kind)
            part(seg & ((dist >= 0) | socket), j, k, kind)

        torso = art[:,:,3] > 0
        for side in (0,1):
            i = 11+side
            s,e,r = p[i],p[i+2],p[i+4]
            sign = 1-2*side
            # Follow the inside of the arm, snapping to a nearby transparent gap.
            inner = np.interp(np.arange(h), [s[1],e[1],r[1]], [s[0],e[0],r[0]])
            inner -= sign*.046*h
            inner = np.clip(inner, 0, w-1)
            for row in range(max(0, int(s[1])), min(h, int(r[1]+.097*h))):
                blanks = np.flatnonzero(~mask[row])
                candidates = blanks[(blanks-inner[row])*sign < .04*h]
                if len(candidates):
                    pos = candidates[np.argmin(np.abs(candidates-inner[row]))]
                    if abs(pos-inner[row]) < .052*h:
                        inner[row] = pos
            cutoff = s[1] - .016*h
            arm = torso & ((xx-inner[:,None])*sign>0) & (yy>=cutoff) & (yy<r[1]+.096*h)
            split(arm, i, i+2, i+4, 'arm')
            # A short overlap on the inner shoulder holds the sleeve while the
            # arm rotates, without copying a static stub outside the silhouette.
            support = (yy < s[1]+.060*h) & ((xx-s[0])*sign < 0)
            torso &= ~arm | support
        self.soles = {}
        mid = (p[23][0]+p[24][0])*.5
        for side in (0,1):
            i = 23+side
            leg = torso & (yy >= p[i][1]-.004*h) & ((xx>=mid) if side==0 else (xx<mid))
            split(leg, i, i+2, i+4, 'leg')
            self.soles[i+4] = np.flatnonzero(leg.any(axis=1))[-1]-p[i+4][1]
        neck = p[-1][1]-.016*h
        # Trim the outer edges of the neck near the shoulder line.
        ridge = np.abs(xx-p[-1][0])
        head = (yy <= neck-.007*h) | (ridge < .051*h)
        part(torso & head & (yy <= neck+.012*h), -1, 0, 'head')
        overlap = (yy < p[-2][1]+.013*h) | (np.abs(xx-mid)<.035*h)
        part(torso & (yy >= neck) & (yy < p[-2][1]+.046*h) & overlap, -2, -1, 'torso')

    def render(self, pose, width, height):
        """Accept a 33×4 pixel pose, return straight BGRA uint8 at canvas size."""
        q = np.asarray(pose, dtype='f')
        if q.shape != (33,4) or not np.isfinite(q).all():
            raise ValueError("Expected 33 finite x, y, z, visibility tuples")
        p = self.source
        dst = {i:q[i,:3].copy() for i in p if i >= 0}
        dst[-1] = (dst[11]+dst[12])*.5
        dst[-2] = (dst[23]+dst[24])*.5
        axis = dst[-1][:2] - dst[-2][:2]
        length = np.linalg.norm(axis)
        span = np.linalg.norm(dst[11][:2]-dst[12][:2])
        scale = max(length/np.linalg.norm(p[-1]-p[-2]), .72*span/np.linalg.norm(p[11]-p[12]))
        result = np.zeros((height,width,4), 'u1')
        if scale < 1e-5:
            return result
        facing = 1 if (dst[11][:2]-dst[12][:2]) @ _perp(-axis) >= 0 else -1
        # Match torso width to the projected shoulders without flattening a side view.
        shoulder = dst[11][:2]-dst[12][:2]
        across = _perp(-_unit(axis))*facing
        ratio = (shoulder@across)/np.linalg.norm(p[11]-p[12])
        breadth = np.clip(ratio, .69*scale, 1.04*scale)
        # Constrain shoulder sockets to the torso. Keep elbow and wrist tracks.
        for s in (11,12):
            dst[s][:2] += across*(breadth-ratio)*(p[s][0]-p[-1][0])
        # Anchor the sole to the visible heel/toe line when the shin is upright.
        for ankle in (27,28):
            foot = q[[ankle,ankle+2,ankle+4]]
            shin = dst[ankle][:2]-dst[ankle-2][:2]
            if foot[:,3].min() > .55 and _unit(shin)[1] > .75:
                ratio = self.soles[ankle]/np.linalg.norm(p[ankle]-p[ankle-2])
                bottom = shin[1]*ratio + dst[ankle][1]
                delta = (foot[1:,1].max()-bottom)/(1+ratio)
                dst[ankle][1] += np.clip(delta,-.10*length,.10*length)

        # Positive z is farther from the viewer. Bias ties towards the face and arms.
        def depth(part):
            i,j,kind = part[:3]
            return (dst[i][2]+dst[j][2])*.5 + length*{
                'arm':-.05, 'leg':.08, 'torso':0, 'head':-.14}[kind]

        canvas = np.zeros((height,width,4), 'f')
        for i,j,kind,img,offset in sorted(self.parts, key=depth, reverse=True):
            d = p[j]-p[i]
            a = _unit(d)
            v = dst[j][:2]-dst[i][:2]
            side = (breadth if kind == 'torso' else scale)*facing
            if kind == 'head':
                # Keep the skull rigid even when the nose moves closer to the neck.
                up = _unit(axis)
                lateral = _perp(-up)
                # In a bowed pose the nose can project below the shoulders.
                # Keep the head upright and shorten its projected neck.
                tilt = np.clip((v@lateral)/max(1.,.55*length),-.45,.45)
                bow = np.clip((v@up)/max(1., .25*length),0.,1.)
                side *= .72+.28*bow
                v = _unit(up+lateral*tilt)*np.linalg.norm(d)*abs(side)
            b = _unit(v)
            long = b * max(np.linalg.norm(v)/np.linalg.norm(d), .09*scale)
            cross = _perp(b)*side
            if kind == 'torso':
                # Preserve shoulder tilt independently of the spine angle.
                lean = (shoulder@b)/np.linalg.norm(p[11]-p[12])
                cross -= b*np.clip(lean, -.45*scale, .45*scale)
            mat = np.outer(long,a) + np.outer(cross,_perp(a))
            t = dst[i][:2] + mat@(offset-p[i])
            h,w = img.shape[:2]
            corners = np.array([[0,0],[w,0],[w,h],[0,h]])@mat.T+t
            x0,y0 = np.maximum(np.floor(corners.min(axis=0)-2),0).astype(int)
            x1,y1 = np.minimum(np.ceil(corners.max(axis=0)+2),[width,height]).astype(int)
            if x1<=x0 or y1<=y0:
                continue
            sprite = cv.warpAffine(img,np.column_stack((mat,t-[x0,y0])),(x1-x0,y1-y0))
            roi = canvas[y0:y1,x0:x1]
            roi[:] = sprite + roi*(1-sprite[:,:,3:]/255)
        alpha = canvas[:,:,3]
        x,y,w,h = cv.boundingRect((alpha > .5).astype('u1'))
        if w:
            roi = canvas[y:y+h,x:x+w]
            roi[:,:,:3] *= 255/np.maximum(roi[:,:,3:],.5)
            result[y:y+h,x:x+w] = np.clip(roi+.5,0,255).astype('u1')
        return result
