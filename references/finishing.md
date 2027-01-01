# Blender workflow

Use a trusted rigged .blend, .glb or .fbx. The script runs Blender in background mode with automatic embedded scripts disabled. It imports the model into an empty scene, detaches the armature from any parent and replaces constraints and animation on the imported skeleton. Keep the input separate. Control rigs that depend on IK constraints, drivers or plugins need a simple FK deform version or a custom retarget. A static mesh has no joints to animate.

## Render in two passes

1. Inspect the source and choose real frame indices around motion, ground contact, turning, entry into water and recovery. Add cuts before tracking. Create settings outside OUT if needed. The settings file is optional.
2. Render selected frames. If tracking has already run, use --resume instead of --cuts. Check the side-by-side PNGs, actor silhouettes and the frame numbers in review.json.
3. Correct the track and the scene settings as needed. On the full run keep the same video, OUT and settings. The final command reuses the editable poses and masks, and rebuilds animation.blend and the layers. Save manual Blender edits to a separate file before rerunning.

```bash
"$PY" scripts/replace.py "$VIDEO" "$HERO" --out "$OUT" --scene "$SETTINGS" --preview 0 28 55
"$PY" scripts/replace.py "$VIDEO" "$HERO" --out "$OUT" --scene "$SETTINGS" --resume
```

## Optional JSON settings

For example, in a shot where the character first enters water on frame 80 and the surface moves up in the image, start with these settings and adapt them to the actual pixels.

```json
{
  "samples": 12,
  "shadow": 0.32,
  "reflection": 0.25,
  "ground": [[0, 880], [79, 863]],
  "waterline": [[80, 860, 260, 480], [96, 730, 205, 515]]
}
```

- Omit waterline for dry scenes. Enter y in pixels as a number, or give increasing [frame, y] or [frame, y, left, right] keys. Water starts at the first key and holds at the last. Left and right mark the flat central span. The edge slopes down beyond it to accommodate arms reaching over the rim. For irregular edges omit the straight waterline and supply per-frame 8-bit grayscale occlusion/ masks. White hides the character behind a clean plate. Use holdout/ to bring back uncontaminated original spray or titles. Review adjacent frames for flicker.
- The contact shadow follows visible soles, with default strength 0.30. Set shadow to 0 for airborne action. Ground accepts a y coordinate or [frame, y] keys. The optional reflection uses a softened, texture-displaced screen reflection. Both strengths range from 0 to 1. Remove the actor's original reflection from the clean plate. For close-up glossy ground, render a second reflected camera view and add it to the background sequence instead.
- Use samples 2–4 for a lighting test. Increase samples for the final render. Light color and direction are estimated from the surrounding shot. Override exposure in stops, key_side with -1 or 1, and key_color or ambient with RGB values between 0 and 1 if needed.
- If multiple armatures exist, set armature to the exact object name. Common Blender and Mixamo names are matched automatically. Override ambiguous names with a bones object, for example `{"bones":{"pelvis":"Hips_main","upper_arm.L":"LeftBicep"}}`. Required joints are pelvis, head and upper_arm, forearm, thigh, shin with .L and .R suffixes. Optional joints are spine, chest, neck, hand.L, hand.R, foot.L and foot.R. Each mapped bone must be distinct.

## Finishing

The orthographic camera fits visible 2D joints and uses relative depth hints. Check scale, pelvis height, shoulder tilt and actual planted foot positions. For strong camera perspective, match a perspective camera manually in a separate Blender copy. One Blender frame corresponds to one source sample, starting at frame 1. The MP4 uses the source presentation times even for variable-rate clips. Blender playback itself uses the median frame rate.

To revise the composite without rerendering, pass the completed layers/ folder as HERO with --resume and the same --scene settings. To use a hand-corrected Blender scene, export transparent PNGs to a separate folder, numbering source frame 0 as 000000.png. Each layer must have straight alpha at the full source resolution. Supply --background with the complete sequence of aligned RGB plates when automatic removal cannot recover a moving background. Never use an incomplete preview sequence for a final export.

## Lettering over the actor

If a large head crosses a title, a rectangular source holdout will cut the head off. For fixed outlined lettering, pick a frame with a clean view, crop closely around each line, isolate the outline by contrast, then fill only the bright glyphs. Preserve the holes in the letters. Feather by roughly one pixel and save the same grayscale holdout across the title's duration. For changing subtitles use separate masks per caption interval. Inspect frames just before and after each text change and never restore an entire patch containing the original person.
