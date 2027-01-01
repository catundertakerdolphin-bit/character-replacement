"""Track one person per shot and save editable, source-space landmarks and mattes."""
import json

import cv2 as cv
import numpy as np


def write(path, pixels):
    if not cv.imwrite(str(path), pixels, [cv.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Could not write {path}")


def track(root, timing, cuts, model):
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    if not model.is_file():
        raise ValueError(f"Missing pose model: {model}. See SKILL.md for the download.")
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=.3, min_pose_presence_confidence=.3,
        min_tracking_confidence=.35, output_segmentation_masks=True)
    poses = []
    report = {"interpolated": [], "missing": [], "weak": []}
    for start, stop in zip([0] + cuts, cuts + [len(timing)]):
        with vision.PoseLandmarker.create_from_options(options) as detector:
            for i in range(start, stop):
                name = f"{i:06d}.png"
                frame = cv.imread(str(root / "source" / name))
                h, w = frame.shape[:2]
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv.cvtColor(frame, cv.COLOR_BGR2RGB))
                prediction = detector.detect_for_video(image, round(timing[i] * 1000))
                if not prediction.pose_landmarks or not prediction.segmentation_masks:
                    poses.append(None)
                    continue
                matte = prediction.segmentation_masks[0].numpy_view().reshape(h, w)
                radius = max(3, round(min(h, w) * .012))
                kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1,)*2)
                mask = cv.dilate((matte > .3).astype(np.uint8)*255, kernel)
                if not mask.any():
                    poses.append(None)
                    continue
                write(root / "masks" / name, mask)
                pose = np.array([[p.x*w, p.y*h, p.z*w, p.visibility]
                                 for p in prediction.pose_landmarks[0]])
                if np.min(pose[[11, 12, 23, 24, 27, 28], 3]) < .4:
                    report["weak"].append(i)
                poses.append(pose)
        _repair(root, poses, start, stop, timing, report)
    data = [None if p is None else p.round(4).tolist() for p in poses]
    (root / "poses.json").write_text(json.dumps(data, allow_nan=False))
    (root / "review.json").write_text(json.dumps(report, indent=2))
    print("Tracking:", {k: len(v) for k, v in report.items()}, flush=True)


def _repair(root, poses, start, stop, timing, report):
    """Bridge only short, bounded dropouts. Never invent a person entering or leaving."""
    valid = [i for i in range(start, stop) if poses[i] is not None]
    for left, right in zip(valid, valid[1:]):
        if right-left <= 1 or right-left > 4 or timing[right]-timing[left] > .18:
            continue
        m1, m2 = [cv.imread(str(root / "masks" / f"{i:06d}.png"), 0)
                  for i in (left, right)]
        for i in range(left+1, right):
            t = (timing[i]-timing[left])/(timing[right]-timing[left])
            poses[i] = poses[left]*(1-t) + poses[right]*t
            write(root / "masks" / f"{i:06d}.png", cv.max(m1, m2))
            report["interpolated"].append(i)
    report["missing"].extend(i for i in range(start, stop) if poses[i] is None)
    # Damp small oscillations, bypass fast motion and impact frames.
    previous = poses[start]
    for i in range(start+1, stop-1):
        p, after = poses[i], poses[i+1]
        if previous is not None and p is not None and after is not None:
            span = max(10, np.linalg.norm(p[11, :2]-p[23, :2]))
            delta = (previous[:, :3]+after[:, :3])/2 - p[:, :3]
            gain = .4*np.exp(-np.linalg.norm(delta[:, :2], axis=1)/(.05*span))
            poses[i] = p.copy()
            poses[i][:, :3] += delta*gain[:, None]
        previous = p
