---
name: character-replacement
description: Replace one person in an existing video with a supplied character, preserving the original camera, action timing and sound. Use for full-body character replacement, motion transfer, removal of the original actor, or Russian requests like «замени человека в видео моим персонажем», «перенеси движения» and «вставь героя вместо актёра». Use Blender to animate a rigged .blend, .glb or .fbx character and composite the render, or accept an articulated PNG draft or rendered RGBA frames. For face-only changes or a new scene, use another workflow.
---

# Character Replacement

Work locally. Use the user's video and character. Keep originals untouched. Ask only for missing material or which actor to follow when a shot contains more than one. If the user wants the sample robot, create it locally as described below. Never publish user footage or send it to a remote model by default.

## Choose the route

1. Inspect the beginning, action peak, recovery, last frame and each cut. Note frame indices for contact, release, impact and occlusion. Check for text, mirrors, shadows, moving foreground, and changes of camera. Use zero-based frames after automatic rotation.
2. For a rigged model or the sample robot, use the bundled Blender workflow. Read [3D settings and finishing](references/finishing.md). Check bone mapping, visibility and contacts on selected frames, then render the full shot. Keep the framing, edit rhythm and audio of the source. Do not silently downgrade to a cutout.
3. For a full-body transparent PNG, make an articulated 2D draft. Prefer a front-facing A pose, both feet visible, hands clear of the torso. A single PNG lacks rigging and hidden surfaces. For a full 3D result use a supplied rig or the bundled robot with the user's agreement.
4. Preserve the source voice and timing unless the user requests a change. Treat an existing approved dub as the sound master if supplied.

## Set up once

Run from the skill directory. Use absolute paths for the user's assets and an empty work folder outside the skill. Check disk space for several full-size PNG sequences. Use Python 3.11 or 3.12, FFmpeg with libx264 and ffprobe. Substitute the installed interpreter path for python3.12 if needed. Reuse a working environment if present. The following setup is for macOS or Linux.

```bash
CACHE="$HOME/.cache/character-replacement"
mkdir -p "$CACHE"
python3.12 -m venv "$CACHE/venv"
PY="$CACHE/venv/bin/python"
"$PY" -m pip install -r requirements.txt
MODEL="$CACHE/pose_landmarker_full.task"
if [ ! -s "$MODEL" ]; then
  curl -fLsS --retry 2 https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -o "$MODEL.part" && mv "$MODEL.part" "$MODEL"
fi
```

Use `--model /absolute/path/pose.task` for an existing MediaPipe Pose Landmarker model. Skip the model download for a rendered sequence paired with a complete background sequence.

## Make the shot

For 3D, use a compatible installed Blender. Let the bundled finder pick a recent executable if multiple installations exist.

```bash
BLENDER=$("$PY" -c 'import sys; sys.path.insert(0, "scripts"); import blender_job; print(blender_job.executable(None))')
export BLENDER
```

For the included robot, choose a fresh absolute HERO path ending in .blend outside OUT and run:

```bash
"$BLENDER" --factory-startup -b --disable-autoexec --python-exit-code 1 -P scripts/make_robot.py -- "$HERO"
```

Set VIDEO, HERO and OUT to absolute paths. Run the bundled script yourself. The file type selects 3D, PNG or a folder of rendered layers.

```bash
"$PY" scripts/replace.py "$VIDEO" "$HERO" --out "$OUT"
```

- For 3D first append `--preview 0 24 61` using real indices of representative frames. Inspect the side-by-side PNGs in preview/. For the full export omit --preview and add --resume. A preview does not produce a movie.
- Use `--scene` with an external JSON file for per-shot settings including light, shadows, reflection and water. Reuse the same settings on --resume. Use an occlusion/ grayscale mask (white hides the 3D render and reveals the clean background) when the original actor would contaminate a source holdout.
- Add `--cuts 82 156` for new shot starts. Use actual indices. The tracker and background reconstruction reset at each cut.
- Add `--protect 90 40 620 120` to keep a fixed title rectangle from the source (left, top, right, bottom in pixels, exclusive right and bottom). Only protect a rectangle if the actor never crosses it. Use a tight grayscale holdout for overlapping letters.
- Use `--prepare-only` without HERO to get motion, masks and timestamps before rendering. After editing, rerun with HERO and `--resume` in the same OUT. This rebuilds clean frames, composites and exports. Keep manual clean frames in a separate directory and pass `--background` again.
- An aligned background directory replaces the full background. A single clean RGB image with `--background` fills only the actor mask in a locked-off shot.
- A folder of full-canvas straight-alpha RGBA PNGs can replace HERO. All image sequences start at `000000.png`, with 8-bit pixels and the decoded source size. Use a transparent frame when the character is hidden.

## Inspect and repair

Read `review.json` when present. Compare the input with `compare.mp4` at normal speed and frame by frame around flagged areas. Inspect `clean/` for remnants of the actor. Check the background under captions, gaps in elbows and knees, feet sliding, mirrored bodies, dark fringes, and objects that should occlude the character. Correct visible problems and rerender before delivery.

- `poses.json` holds 33 MediaPipe landmarks per frame as [x pixels, y pixels, relative z scaled by image width, visibility]. A null entry requires repair. Use [] only on frames with no visible character. Set the corresponding person mask correctly, including an all-black mask for an empty scene.
- `masks/` is the removal area (white removes the actor). Extend it to cover unwanted cast shadows and reflections. `holdout/` restores original pixels on top of the result (white keeps the source). Paint only foreground pixels. See the finishing notes for submerged limbs.
- For wrong PNG pivots, supply `--joints /path/joints.json`. Use a JSON object with keys as strings and values [x, y] in the uncropped PNG. IDs are 0 head, 11/12 shoulders, 13/14 elbows, 15/16 wrists, 23/24 hips, 25/26 knees, 27/28 ankles. Odd IDs are the character's left, on the viewer's right. Partial overrides are enough.
- When a region was hidden for the entire shot, use a supplied or repaired plate. Automatic filling approximates the texture. Never claim an inferred detail is original footage.

For 3D also deliver the editable `animation.blend`. Deliver the local `result.mp4` and the silent side-by-side `compare.mp4`. Verify length, first audio track and the contact frames. AAC-LC is copied. Other sound formats are encoded as AAC. Mention actual edits and any remaining issues. Label a PNG draft clearly. Do not claim that a 2D draft is a 3D render.
