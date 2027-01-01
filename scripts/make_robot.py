"""Generate the sample FK robot. Run with blender -b -P make_robot.py -- robot.blend."""
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def make_robot():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig = bpy.data.objects.new("Pip", bpy.data.armatures.new("Pip"))
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    bones = rig.data.edit_bones

    def bone(name, start, end, parent=None):
        b = bones.new(name)
        b.head, b.tail = start, end
        if parent:
            b.parent = bones[parent]

    prev = None
    for name, z0, z1 in (("pelvis", .91, 1.), ("spine", 1., 1.19), ("chest", 1.19, 1.45),
                         ("neck", 1.45, 1.55), ("head", 1.55, 1.88)):
        bone(name, (0, 0, z0), (0, 0, z1), prev)
        prev = name
    sides = [(".L", 1), (".R", -1)]
    for side, s in sides:
        shoulder, elbow, wrist = (.245*s, 0, 1.41), (.415*s, -.01, 1.17), (.56*s, -.035, .95)
        hip, knee, ankle = (.122*s, 0, .91), (.133*s, -.035, .51), (.145*s, 0, .115)
        bone("upper_arm"+side, shoulder, elbow, "chest")
        bone("forearm"+side, elbow, wrist, "upper_arm"+side)
        bone("hand"+side, wrist, (.62*s, -.05, .83), "forearm"+side)
        bone("thigh"+side, hip, knee, "pelvis")
        bone("shin"+side, knee, ankle, "thigh"+side)
        bone("foot"+side, ankle, (.145*s, -.17, .07), "shin"+side)
    bpy.ops.object.mode_set(mode="OBJECT")

    def paint(name, rgb):
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*rgb, 1.)
        if not mat.node_tree:
            mat.use_nodes = True
        shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        shader.inputs["Base Color"].default_value = (*rgb, 1.)
        shader.inputs["Roughness"].default_value = .32
        return mat

    shell = paint("Porcelain", (.95, .89, .75))
    joint = paint("Graphite", (.025, .045, .065))
    amber = paint("Mango", (1., .24, .012))
    blue = paint("Aqua", (.03, .92, .89))

    def part(key, pos, size, mat, edge=0, direction=None):
        if edge:
            bpy.ops.mesh.primitive_cube_add(size=1)
        else:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=.5)
        obj = bpy.context.object
        obj.data.materials.append(mat)
        for vertex in obj.data.vertices:
            p = Vector(a*b for a, b in zip(vertex.co, size))
            vertex.co = Vector(pos) + (direction @ p if direction else p)
        if edge:
            bevel = obj.modifiers.new("Radius", "BEVEL")
            bevel.width, bevel.segments, bevel.harden_normals = edge, 5, True
        else:
            for face in obj.data.polygons:
                face.use_smooth = True
        obj.parent = rig
        obj.vertex_groups.new(name=key).add(list(range(len(obj.data.vertices))), 1., "REPLACE")
        obj.modifiers.new("Skin", "ARMATURE").object = rig

    part("pelvis", (0, 0, .96), (.36, .24, .18), amber, .07)
    part("spine", (0, 0, 1.11), (.23, .19, .20), joint, .045)
    part("chest", (0, 0, 1.31), (.405, .28, .30), shell, .085)
    part("chest", (0, -.14, 1.32), (.115, .036, .115), amber)
    part("neck", (0, 0, 1.50), (.17, .16, .18), joint)
    part("head", (0, 0, 1.70), (.48, .35, .35), shell, .108)
    part("head", (0, -.144, 1.70), (.414, .128, .218), joint, .062)
    for side, s in sides:
        part("head", (.09*s, -.209, 1.70), (.046, .016, .092), blue, .008)
        part("head", (.232*s, 0, 1.70), (.09, .17, .17), amber)
        for key, width, color in (("upper_arm", .113, shell), ("forearm", .142, amber),
                                  ("thigh", .153, shell), ("shin", .164, shell)):
            b = rig.data.bones[key+side]
            axis = b.tail_local - b.head_local
            part(b.name, b.head_local, (width*.92,)*3, joint)
            part(b.name, b.head_local + .5*axis, (width, width, axis.length-.059), color,
                 .042, axis.to_track_quat("Z", "Y"))
        part("hand"+side, (.586*s, -.047, .902), (.139, .142, .191), joint)
        part("foot"+side, (.145*s, -.051, .079), (.185, .304, .158), amber, .05)


if __name__ == "__main__":
    target, = sys.argv[sys.argv.index("--")+1:]
    output = Path(target).resolve()
    if output.suffix != ".blend" or output.exists():
        raise ValueError("Choose a new .blend path")
    make_robot()
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
