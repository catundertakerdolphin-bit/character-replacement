"""Run inside Blender, from a factory startup with automatic script execution disabled."""
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rig


def import_asset(path, armature):
    # Append only objects into an empty scene. No input compositor or output paths.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    ext = path.suffix.lower()
    if ext == ".blend":
        with bpy.data.libraries.load(str(path), link=False) as (src, dst):
            dst.objects = list(src.objects)
        for obj in dst.objects:
            if obj:
                scene.collection.objects.link(obj)
    elif ext == ".glb":
        bpy.ops.import_scene.gltf(filepath=str(path), import_pack_images=True)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path), use_anim=False)
    else:
        raise ValueError("Use a rigged .blend, .glb or .fbx")
    rigs = [o for o in scene.objects if o.type == "ARMATURE"]
    candidates = [o for o in rigs if not armature or o.name == armature]
    if len(candidates) != 1:
        raise ValueError(f"Choose one armature by name in the shot settings. Found {[o.name for o in rigs]}")
    actor = candidates[0]
    actor.hide_set(False)
    actor.hide_viewport = False
    bpy.context.view_layer.update()
    if actor.parent:
        world = actor.matrix_world.copy()
        actor.parent = None
        actor.matrix_world = world
    actor.animation_data_clear()
    visible = 0
    for obj in scene.objects:
        if obj == actor:
            continue
        parent = obj.parent
        while parent and parent != actor:
            parent = parent.parent
        bound = any(m.type == 'ARMATURE' and m.object == actor for m in obj.modifiers)
        if bound and not parent:
            world = obj.matrix_world.copy()
            obj.parent = actor
            obj.matrix_world = world
        if (not parent and not bound) or obj.type in {'LIGHT', 'CAMERA'}:
            obj.hide_render = True
            obj.hide_set(True)
        elif not obj.hide_render and obj.type in {'MESH', 'CURVE', 'SURFACE'}:
            visible += 1
    if not visible:
        raise ValueError("No visible costume or body bound to this armature")
    return scene, actor


def studio(scene, job):
    width, height = job["size"]
    render = scene.render
    render.resolution_x, render.resolution_y = width, height
    render.resolution_percentage = 100
    render.image_settings.file_format = 'PNG'
    render.image_settings.color_mode = 'RGBA'
    render.image_settings.color_depth = '8'
    render.image_settings.compression = 12
    render.film_transparent = True
    render.engine = 'CYCLES'
    scene.cycles.samples = job["samples"]
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.transparent_max_bounces = 12
    render.use_persistent_data = True
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.exposure = job["exposure"]
    scene.world = bpy.data.worlds.new("Ambient")
    scene.world.color = tuple(job["ambient"])
    camera = bpy.data.cameras.new("Source framing")
    camera.type = 'ORTHO'
    camera.sensor_fit = 'HORIZONTAL'
    camera.ortho_scale = width
    camera.clip_end = 50000
    scene.camera = bpy.data.objects.new("Source framing", camera)
    scene.collection.objects.link(scene.camera)
    scene.camera.location = (width/2, -10000, height/2)
    scene.camera.rotation_euler.x = math.pi/2
    # Large, soft emitters in image units keep the light consistent as the actor moves.
    radius = max(width, height)
    center = Vector((width/2, 0, height/2))
    for label, direction, power, spread, tint in (
        ("Key", (job["key_side"]*.72, -.76, .98), 14., 1.25, job["key_color"]),
        ("Sky", (-job["key_side"]*.54, -.35, .25), 2.4, 1.45, (.80,.88,1.)),
        ("Edge", (.1, .76, .8), 8., 1.15, (.94,.98,1.))):
        lamp = bpy.data.lights.new(label, 'AREA')
        lamp.energy = power * radius**2
        lamp.shape = 'DISK'
        lamp.size = radius * spread
        lamp.color = tint
        light = bpy.data.objects.new(label, lamp)
        scene.collection.objects.link(light)
        light.location = center + Vector(direction) * radius
        light.rotation_euler = (center-light.location).to_track_quat('-Z','Y').to_euler()


def run(folder):
    job = json.loads((folder / "stage.json").read_text())
    source = Path(job["character"])
    scene, actor = import_asset(source, job.get("armature"))
    poses = json.loads((folder / "poses.json").read_text())
    cuts = json.loads((folder / "cuts.json").read_text())
    scene.frame_start, scene.frame_end = 1, len(poses)
    scene.render.fps = round(job["fps"])
    scene.render.fps_base = scene.render.fps/job["fps"]
    studio(scene, job)
    rig.animate(actor, poses, *job["size"], job.get("bones") or {}, cuts, job.get("waterline"))
    for i in cuts:
        scene.timeline_markers.new("Cut", frame=i+1)
    frames = job["indices"]
    scene.frame_set(frames[0]+1)
    dest = folder / "layers"
    dest.mkdir(exist_ok=True)
    scene.render.filepath = str(dest / "#######")
    bpy.context.preferences.filepaths.save_version = 1
    stage = folder / "animation.blend"
    if stage.resolve() == source.resolve():
        raise ValueError("Choose a different output folder. The input rig must stay intact.")
    bpy.ops.wm.save_as_mainfile(filepath=str(stage), relative_remap=True)
    for i in frames:
        if not poses[i]:
            continue
        scene.frame_set(i+1)
        scene.render.filepath = str(dest / f"{i:06d}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    run(Path(sys.argv[sys.argv.index("--")+1]))
