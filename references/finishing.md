# Finishing a shot with a rig

1. **Prepare.** Run the tracker with `--prepare-only`. Read `shot.json` for display times, `cuts.json` for shot boundaries and `poses.json` for screen coordinates. A landmark's relative z is a depth hint. It cannot give an absolute camera solve.
2. **Match the camera.** Work on a copy of the supplied rig. Use the decoded source as a camera background. Match resolution, horizon and lens to fixed scene features. Track the environment independently of the person. Use the first source frame as Blender frame 1. For variable-rate footage evaluate animation at the source display times and output one frame per input sample.
3. **Transfer movement.** Map the actual rig's pelvis, spine, shoulders, elbows, wrists, knees and ankles. Fit root depth and scale first. Drive limbs with IK and pole targets. Pin each planted foot to a ground point until release. Compare pelvis height, head direction and hand paths at takeoff, impact and recovery. Key hidden joints from the last reliable pose and the first visible pose after occlusion. Keep the same contact frame.
4. **Render.** Match the direction and softness of incident light to the plate. Render with transparency and straight alpha. Match shutter blur to the plate, filtering RGB in premultiplied form before returning to straight alpha. For glossy ground, render a reflected view across the ground plane and attenuate it with the surface texture. Put reflections and contact shadows into a separate aligned background sequence.
5. **Handle intersections.** For a fall through a surface, track the near rim in the plate, animate its visible boundary and hide only the portion behind it. For each pixel use visible alpha = character alpha × (1 − occlusion). A raw source holdout containing the actor brings the actor back. Use a cleaned foreground or depth matte there. Restore only uncontaminated spray, rails, titles or other foreground with `holdout/`. Review these mattes on adjacent frames at quarter speed.
6. **Composite.** Save straight RGBA frames and complete RGB backgrounds in separate directories. Both use `000000.png` onward. Pass both directories to the compositor, adding `--resume` for an already prepared shot.

```bash
"$PY" scripts/replace.py "$VIDEO" "$RGBA_DIR" --background "$BG_DIR" --out "$OUT" --resume
```

Compare source and result immediately before contact, on contact and two frames later. If the actor remains visible, repair the plate first. If the character floats, repair its root or ground constraint before adding a stronger shadow.
