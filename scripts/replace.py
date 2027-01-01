"""Replace a single actor with a Blender rig, articulated PNG or RGBA sequence."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from media import extract, export, timeline
from blender_job import build
from plate import clean
from puppet import Puppet
from track import track, write

MODEL = Path.home() / ".cache/character-replacement/pose_landmarker_full.task"


def read(path, size, channels):
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if (image is None or image.shape[:2] != size or image.dtype != np.uint8 or
            (1 if image.ndim == 2 else image.shape[2]) != channels):
        raise ValueError(f"Expected {size[1]}x{size[0]}, 8-bit, {channels} channel(s): {path}")
    return image


def composite(back, front, alpha):
    a = alpha[:, :, None].astype(np.float32)/255
    return np.uint8(.5 + back*(1-a) + front*a)


def protect(root, regions, count):
    if not regions:
        return
    h, w = cv.imread(str(root / "source" / "000000.png")).shape[:2]
    keep = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in regions:
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"Protected rectangle falls outside {w}x{h}")
        keep[y1:y2, x1:x2] = 255
    for i in range(count):
        write(root / "holdout" / f"{i:06d}.png", keep)


def prepare(args, meta, fingerprint):
    root = args.out
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose an empty --out directory, or use --resume for this shot.")
    root.mkdir(parents=True, exist_ok=True)
    for directory in ("source", "masks", "holdout", "occlusion", "frames"):
        (root / directory).mkdir()
    cuts = sorted(set(args.cuts))
    if any(i < 1 or i >= len(meta["times"]) for i in cuts):
        raise ValueError("Cuts must be zero-based starts of new shots after frame 0.")
    (root / "cuts.json").write_text(json.dumps(cuts))
    extract(args.video, root, meta)
    (root / "shot.json").write_text(json.dumps({**meta, "sha256": fingerprint}))
    protect(root, args.protect, len(meta["times"]))
    complete_layers = (args.character and args.character.is_dir() and
                       args.background and args.background.is_dir())
    if args.prepare_only or not complete_layers:
        track(root, meta["times"], cuts, args.model)


def render(args, meta):
    count = len(meta["times"])
    indices = sorted(set(args.preview)) if args.preview else list(range(count))
    if not all(0 <= i < count for i in indices):
        raise ValueError(f"Preview frames must be between 0 and {count-1}")
    options = json.loads(args.scene.read_text()) if args.scene else {}
    if not isinstance(options, dict):
        raise ValueError("The scene settings must be a JSON object")
    root = args.out
    seq = args.character.is_dir()
    is_rig = not seq and args.character.suffix.lower() in {".blend", ".glb", ".fbx"}
    layers = args.character if seq else None
    poses = None
    if (root / "poses.json").is_file():
        poses = json.loads((root / "poses.json").read_text())
    if not seq:
        if poses is None:
            raise ValueError("Run --prepare-only with a fresh folder to track this actor first.")
        if len(poses) != count:
            raise ValueError("Expected one entry per source frame in poses.json")
        missing = [i for i, p in enumerate(poses) if p is None]
        if missing:
            raise ValueError(f"Lost track on frames {missing[:12]}. Repair poses and masks, "
                             "then use --resume. See SKILL.md.")
        if is_rig:
            layers = build(args, meta, poses, options, indices)
        else:
            puppet = Puppet(args.character, args.joints)
    if not args.background:
        for i in range(count):
            if not (root / "masks" / f"{i:06d}.png").is_file():
                raise ValueError(f"Missing person mask at frame {i}. Repair masks or supply --background")
        clean(root)
    base = args.background or root / "clean"
    dest = root / ("preview" if args.preview else "frames")
    dest.mkdir(exist_ok=True)
    for i in indices:
        name = f"{i:06d}.png"
        original = cv.imread(str(root / "source" / name))
        h, w = size = original.shape[:2]
        bg = read(base / name if base.is_dir() else base, size, 3)
        if args.background and base.is_file():
            mask = read(root / "masks" / name, size, 1)
            bg = composite(original, bg, mask)
        if layers:
            layer = read(layers / name, size, 4)
        elif poses[i] == []:
            layer = np.zeros((h, w, 4), np.uint8)
        else:
            layer = puppet.render(poses[i], w, h)
        if is_rig or any(k in options for k in ("shadow","ground","reflection","waterline")):
            from contact import apply
            bg, layer = apply(bg, layer, poses[i] if poses else None, i, options)
        occlusion = root / "occlusion" / name
        if occlusion.exists():
            visibility = 1 - read(occlusion, size, 1).astype(np.float32)/255
            layer[:, :, 3] = np.uint8(.5+layer[:, :, 3]*visibility)
        output = composite(bg, layer[:, :, :3], layer[:, :, 3])
        keep = root / "holdout" / name
        if keep.exists():
            output = composite(output, original, read(keep, size, 1))
        if args.preview:
            output = np.hstack((original, output))
        write(dest / name, output)
    if args.preview:
        print(f"Selected side-by-side frames: {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("character", type=Path, nargs="?", help="Rigged .blend/.glb/.fbx, full-body PNG or RGBA frames")
    parser.add_argument("--out", required=True, type=Path, help="New shot directory")
    parser.add_argument("--blender", help="Blender 4+ executable (auto-detected by default)")
    parser.add_argument("--scene", type=Path, help="Optional JSON settings for rig, light and surface")
    parser.add_argument("--preview", nargs="+", type=int, help="Render selected frame indices, skip MP4")
    parser.add_argument("--model", type=Path, default=MODEL, help="MediaPipe Pose Landmarker .task")
    parser.add_argument("--joints", type=Path, help="PNG joint overrides in JSON")
    parser.add_argument("--cuts", nargs="+", type=int, default=[], help="Zero-based new shot starts")
    parser.add_argument("--protect", nargs=4, type=int, action="append",
                        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="Restore this rectangle from the input, repeat for more titles")
    parser.add_argument("--background", type=Path, help="Aligned BGR frames or a still for a locked shot")
    parser.add_argument("--prepare-only", action="store_true", help="Extract motion and masks, then stop")
    parser.add_argument("--resume", action="store_true", help="Reuse source, poses and masks in --out")
    args = parser.parse_args()
    if not args.prepare_only and not args.character:
        parser.error("Supply a rigged model, PNG or folder of rendered frames")
    if args.resume and (args.prepare_only or args.cuts or args.protect):
        parser.error("On --resume edit cuts.json, poses.json or holdout/ directly")
    if args.character and not args.character.exists():
        parser.error("Character file or folder not found")
    if args.background and not args.background.exists():
        parser.error("Background file or folder not found")
    args.video = args.video.resolve(strict=True)
    args.out = args.out.resolve()
    with args.video.open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
    if args.resume:
        meta = json.loads((args.out / "shot.json").read_text())
        if meta["sha256"] != fingerprint:
            parser.error("This work folder belongs to a different video.")
    else:
        meta = timeline(args.video)
        prepare(args, meta, fingerprint)
    if args.prepare_only:
        print(f"Tracking data in {args.out}")
        return
    render(args, meta)
    if not args.preview:
        export(args.video, args.out, meta)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
