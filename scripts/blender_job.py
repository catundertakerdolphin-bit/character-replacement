"""Bridge from the tracking environment to Blender's bundled Python."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import cv2 as cv
import numpy as np

from track import write


def executable(override):
    requested = override or os.environ.get("BLENDER")
    if requested:
        candidates = [requested]
    else:
        candidates = [shutil.which("blender")]
        candidates += sorted(Path("/Applications").glob("Blender*.app/Contents/MacOS/Blender"), reverse=True)
        candidates += sorted(Path(os.environ.get("PROGRAMFILES", "C:/Program Files")).glob(
            "Blender Foundation/Blender */blender.exe"), reverse=True)
    found = []
    for candidate in filter(None, candidates):
        version = subprocess.check_output([str(candidate), "--version"], text=True)
        match = re.search(r"Blender (\d+)\.(\d+)", version)
        if match and int(match[1]) >= 4:
            found.append(((int(match[1]), int(match[2])), str(candidate)))
    if not found:
        raise ValueError("Blender 4+ required. Install Blender or pass --blender /path/to/blender")
    return max(found)[1]


def lighting(root, indices):
    # Broad key and fill estimate from unmasked source pixels, shared across the take.
    values = []
    for i in np.linspace(0, len(indices)-1, min(7, len(indices)), dtype=int):
        name = f"{indices[i]:06d}.png"
        img = cv.resize(cv.imread(str(root / "source" / name)), (96, 96), interpolation=cv.INTER_AREA)
        valid = np.ones((96,96), bool)
        if (root / "masks" / name).exists():
            valid = cv.resize(cv.imread(str(root / "masks" / name), 0), (96,96)) < 64
        if valid.sum() < 100:
            continue
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        bright = valid & (gray >= np.percentile(gray[valid], 80))
        rgb = np.median(img[bright][:, ::-1], axis=0)
        values.append([*rgb, float(gray[valid].mean()), float(np.where(bright)[1].mean())])
    r,g,b,lum,x = np.median(values, axis=0) if values else (220., 220., 220., 132., 38.)
    tint = np.clip(np.array([r,g,b])/max(r,g,b,1.), .62, 1.)
    return {"key_color": tint.tolist(), "key_side": 1 if x > 50 else -1,
            "ambient": (.32*tint).tolist(), "exposure": float(np.clip((lum-135)/105, -1., .65))}


def build(args, meta, poses, options, indices):
    root = args.out
    exe = executable(args.blender)
    height, width = cv.imread(str(root / "source" / "000000.png")).shape[:2]
    samples = int(options.get("samples", 12))
    if not 1 <= samples <= 4096:
        raise ValueError("Use 1 to 4096 Cycles samples")
    if not any(poses[i] for i in indices):
        raise ValueError("No visible poses in the selected frames")
    for i, p in enumerate(poses):
        if p == []:
            continue
        if np.shape(p) != (33,4) or not np.isfinite(p).all():
            raise ValueError(f"Bad or missing pose at {i}. Repair poses.json before rendering.")
    stage = lighting(root, list(range(len(poses))))
    for key in ("armature","bones","key_side","exposure","key_color","ambient","waterline"):
        if key in options:
            stage[key] = options[key]
    stage.update(size=[width,height], samples=samples, indices=indices,
                 character=str(args.character.resolve()),
                 fps=meta["scale"]/float(np.median(meta["ticks"])))
    (root / "stage.json").write_text(json.dumps(stage, indent=2))
    layers = root / "layers"
    layers.mkdir(exist_ok=True)
    for i in indices:
        if poses[i] == []:
            write(layers / f"{i:06d}.png", np.zeros((height,width,4), np.uint8))
    log = root / "blender.log"
    print(f"Rendering {len(indices)} frames with {exe}. Log: {log}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run([exe, "--background", "--factory-startup", "--disable-autoexec",
                                 "--python-exit-code", "1", "--python",
                                 str(Path(__file__).with_name("stage.py").resolve()), "--", str(root)],
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f"Blender failed. See {log}\n"+log.read_text(errors="replace")[-1200:])
    return layers
