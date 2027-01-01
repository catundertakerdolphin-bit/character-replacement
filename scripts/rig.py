"""Bake source-space landmarks onto a Blender FK skeleton. One sample per frame."""
import math
import re

import numpy as np
from mathutils import Matrix, Quaternion, Vector

X, FORWARD, UP = Vector((1, 0, 0)), Vector((0, -1, 0)), Vector((0, 0, 1))


def _name(name):
    return re.sub(r'[^a-z0-9]', '', name.split(':')[-1].lower()).removeprefix('mixamorig')


def _match(arm, overrides):
    names = {_name(b.name): b for b in arm.pose.bones}
    aliases = {'pelvis': ['pelvis', 'hips', 'hip'], 'spine': ['spine', 'spine01'],
               'chest': ['chest', 'spine2', 'spine03', 'spine1', 'spine02'],
               'neck': ['neck', 'neck01'], 'head': ['head']}
    for side, long in (('L', 'left'), ('R', 'right')):
        for key, options in {'upper_arm': ['upperarm', 'arm'], 'forearm': ['forearm', 'lowerarm'],
                             'hand': ['hand', 'wrist'], 'thigh': ['thigh', 'upleg', 'upperleg'],
                             'shin': ['shin', 'leg', 'lowerleg', 'calf'], 'foot': ['foot']}.items():
            aliases[key+'.'+side] = [alias for option in options for alias in
                                     (option+side.lower(), long+option, side.lower()+option)]
    found = {}
    for key, variants in aliases.items():
        if overrides and key in overrides:
            bone = arm.pose.bones.get(overrides[key])
            if bone is None:
                raise ValueError(f'No bone named {overrides[key]} for {key}')
        else:
            bone = next((names[n] for n in variants if n in names), None)
        if bone:
            found[key] = bone
    missing = [k for k in aliases if k not in found and
               k.split('.')[0] not in ('neck', 'spine', 'chest', 'hand', 'foot')]
    if missing:
        raise ValueError('Provide a bone mapping for: ' + ', '.join(missing))
    if len(set(b.name for b in found.values())) != len(found):
        raise ValueError('Each mapped joint needs a different FK bone')
    return found


def _unit(v, fallback):
    return v.normalized() if v.length > 1e-5 else fallback.copy()


def _frame(right, up):
    z = _unit(up, UP)
    y = _unit(z.cross(right), -FORWARD)
    x = _unit(y.cross(z), X)
    return Matrix((x, y, z)).transposed().to_quaternion()


def _length(v):
    return math.hypot(v.x, v.z)


def _limit(v, limit):
    return max(-limit, min(limit, v))


def _ik(root, mid, end, a, b, pole):
    """Match the distal screen target, retain fixed bone lengths and a stable bend."""
    d = end-root
    projected = _length(d)
    reach = (a+b)*.9995
    depth_limit = math.sqrt(max(0., reach*reach-projected*projected))
    d.y = _limit(d.y, depth_limit)
    axis = _unit(d, -UP)
    dist = max(abs(a-b)+1e-5, min(reach, d.length))
    along = (a*a-b*b+dist*dist)/(2*dist)
    hint = mid-root
    bend = hint-axis*hint.dot(axis)
    guide = pole-axis*pole.dot(axis)
    # A hint within a few pixels of the projected axis has unreliable twist.
    radial = _unit(bend + guide*(a+b)*.14, FORWARD)
    elbow = axis*along + radial*math.sqrt(max(0., a*a-along*along))
    return elbow, axis*dist-elbow


def _scales(poses, rest_height, cuts):
    """Get camera scale from visible upright samples. Avoid resizing a crouching rig."""
    result = np.zeros(len(poses))
    for lo, hi in zip([0]+cuts, cuts+[len(poses)]):
        spans, widths, all_widths = [], [], []
        for row in poses[lo:hi]:
            if not row:
                continue
            p = np.asarray(row)
            width = np.linalg.norm((p[11]-p[12])[:2])
            all_widths.append(width)
            if min(p[27,3], p[28,3]) > .65 and min(p[23,3], p[24,3]) > .7:
                shoulder = (p[11,:2]+p[12,:2])*.5
                foot = p[[27,28,29,30,31,32],1].max()
                spans.append(foot-shoulder[1])
                widths.append(width)
        if not all_widths:
            continue
        if spans and np.percentile(spans, 75) > np.median(widths)*1.8:
            span = np.percentile(spans, 75)
        else:
            span = np.percentile(all_widths, 80)*3.35
        result[lo:hi] = max(span, 1.)/rest_height
    return result


def animate(armature, poses, width, height, mapping=None, cuts=None, waterline=None):
    """Keyframe a working copy of a simple FK rig in an orthographic pixel scene."""
    arm, cuts = armature, sorted(set(cuts or []))
    bones = _match(arm, mapping)
    print('Mapped FK bones:', {k:v.name for k,v in bones.items()})
    arm.animation_data_clear()
    arm.parent = None
    arm.data.pose_position = 'POSE'
    for c in arm.constraints:
        c.mute = True
    arm.rotation_mode = 'QUATERNION'
    arm.delta_location = (0,0,0)
    arm.delta_rotation_quaternion = Quaternion()
    arm.delta_scale = (1,1,1)
    for bone in arm.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
        for constraint in bone.constraints:
            constraint.mute = True
    head = {k:b.bone.head_local.copy() for k,b in bones.items()}
    center = (head['thigh.L']+head['thigh.R'])*.5
    shoulder = (head['upper_arm.L']+head['upper_arm.R'])*.5
    to_camera = _frame(head['upper_arm.L']-head['upper_arm.R'], shoulder-center).inverted()
    arm.rotation_quaternion = to_camera
    rest = {k:to_camera @ v for k,v in head.items()}
    tail = {k:to_camera @ b.bone.tail_local for k,b in bones.items()}
    canonical = {k:to_camera @ b.bone.matrix_local.to_quaternion() for k,b in bones.items()}
    foot_low = min(tail.get('foot.'+s, tail['shin.'+s]).z for s in 'LR')
    rest_height = (to_camera @ shoulder).z-foot_low
    if rest_height <= 1e-6:
        raise ValueError('Collapsed rest skeleton. Check the hip and shoulder mapping.')
    scales = _scales(poses, rest_height, cuts)
    keys = {b.name:k for k,b in bones.items()}
    parents = {k:next((keys[p.name] for p in b.parent_recursive if p.name in keys), None)
               for k,b in bones.items()}
    for b in bones.values():
        b.rotation_mode = 'QUATERNION'
    for k, b in bones.items():
        if k.split('.')[0] in ('upper_arm','forearm','hand'):
            b.bone.inherit_scale = 'NONE'
    if isinstance(waterline, (int, float)):
        waterline = [[0, waterline]]
    previous, pins = {}, {}
    for i, row in enumerate(poses):
        frame = i+1
        if i in cuts or not row:
            previous.clear()
            pins.clear()
        if not row:
            arm.scale = (0.,)*3
            arm.keyframe_insert('scale', frame=frame)
            continue
        if len(row) != 33 or not np.isfinite(row).all():
            raise ValueError(f'Invalid tracked pose on frame {i}')
        scale = float(scales[i])
        arm.scale = (scale,)*3
        arm.keyframe_insert('scale', frame=frame)
        # Depth from a monocular track is relative and often overestimated.
        p = [Vector((x, z*.24, height-y)) for x,y,z,_ in row]
        water = None
        if waterline and waterline[0][0] <= i:
            water = height-float(np.interp(i,[k[0] for k in waterline],[k[1] for k in waterline]))
        shoulders = (p[11]+p[12])*.5
        hips = (p[23]+p[24])*.5
        right = p[11]-p[12]
        torso = shoulders-hips
        torso.y = _limit(torso.y, _length(torso)*.55)
        if min(row[23][3], row[24][3]) < .45:
            torso = torso*.35 + UP*(rest_height*scale*.24)
        hip_rot = _frame(p[23]-p[24], torso*.4 + UP*torso.length*.6)
        chest = _frame(right, torso)
        rot = {'pelvis': hip_rot, 'spine': hip_rot.slerp(chest,.6), 'chest': chest}
        ears = (p[7]+p[8])*.5
        face = p[0]-ears
        # Use face/ear geometry for pitch instead of aiming a neck at a lowered nose.
        size = max(1., rest_height*scale)
        mouth = p[0].z-(p[9].z+p[10].z)*.5
        pitch = _limit((-face.z - 1.8*mouth)/(size*.062), .86)
        yaw = _limit(face.x/(size*.05), .95)
        upright = _frame(right, UP)
        view = upright.slerp(chest, .3)
        direction = _frame(X, UP).slerp(view,.65) if right.x > 0 else view
        head_rot = direction @ Quaternion(UP, yaw*.72) @ Quaternion(X,pitch)
        rot['head'] = head_rot
        rot['neck'] = chest.slerp(head_rot,.5)
        pos = {}
        def origin(k):
            if k not in pos:
                parent = parents[k]
                if parent:
                    pos[k] = origin(parent) + (rot[parent] @ (rest[k]-rest[parent]))*scale
                else:
                    pos[k] = rest[k]*scale
            return pos[k]
        # Anchor at visible shoulders even if the hips are submerged or outside frame.
        offset = shoulders-(origin('upper_arm.L')+origin('upper_arm.R'))*.5
        offset.y = 0.
        arm.location = offset
        arm.keyframe_insert('location', frame=frame)
        for side, s in enumerate(('.L','.R')):
            for leg, pair in ((False, ('upper_arm','forearm')), (True, ('thigh','shin'))):
                top, lower = (key+s for key in pair)
                end = ('foot' if leg else 'hand')+s
                a, b, c = [j+side for j in ((23,25,27) if leg else (11,13,15))]
                root = origin(top)+offset
                middle, goal = p[b].copy(), p[c].copy()
                middle.y += root.y-p[a].y
                goal.y += root.y-p[a].y
                base = rot.get(parents[top], Quaternion())
                if leg and end in bones:
                    toe = p[31+side].copy()
                    if row[c][3] > .65 and row[31+side][3] > .5:
                        if s in pins and _length(toe-pins[s]) < rest_height*scale*.012:
                            toe.x, toe.z = pins[s].x, pins[s].z
                        else:
                            pins[s] = toe.copy()
                    else:
                        pins.pop(s,None)
                    foot = tail[end]-rest[end]
                    # Preserve the rig's footwear angle, including pointed ballet shoes.
                    orient = _frame(p[23]-p[24], UP)
                    foot_target = orient @ foot * scale
                    if foot_target.z < -.5*foot.length*scale:
                        goal.x = toe.x-foot_target.x
                        goal.z = toe.z-foot_target.z
                    else:
                        goal.z = min(goal.z, toe.z-foot_target.z)
                    rot[end] = orient
                u = rest[lower]-rest[top]
                v = rest.get(end, tail[lower])-rest[lower]
                reach = scale*(u.length+v.length)
                stretch = 1.
                if leg:
                    # MediaPipe may fold hidden feet up to the water surface. Transition
                    # the invisible chain back under the hips as the body descends.
                    relax = _limit((.52-row[c][3])/.35, 1.)
                    if water is not None:
                        relax = max(relax, min(1., (.88-(root.z-water)/reach)/.52))
                    if relax > 0:
                        middle = middle.lerp(root-UP*u.length*scale + FORWARD*.08*reach, relax)
                        goal = goal.lerp(root-UP*.98*reach, relax)
                else:
                    # Accommodate modest arm-proportion differences without enlarging hands.
                    stretch = max(1., min(1.22, _length(goal-root)/reach))
                    for segment in (top,lower):
                        bones[segment].scale = (1.,stretch,1.)
                        bones[segment].keyframe_insert('scale', frame=frame, group=bones[segment].name)
                guide = base @ (FORWARD if leg else -FORWARD)
                first, second = _ik(root, middle, goal, u.length*scale*stretch,
                                    v.length*scale*stretch, guide)
                upper = (base @ u).rotation_difference(first) @ base
                rot[top] = upper
                rot[lower] = (upper @ v).rotation_difference(second) @ upper
                if not leg and end in bones:
                    rot[end] = rot[lower]
        for k,b in bones.items():
            parent = rot.get(parents[k], Quaternion())
            q = canonical[k].inverted() @ parent.inverted() @ rot[k] @ canonical[k]
            q.normalize()
            if k in previous:
                q.make_compatible(previous[k])
            previous[k] = q.copy()
            b.rotation_quaternion = q
            b.keyframe_insert('rotation_quaternion', frame=frame, group=b.name)
    return {k:b.name for k,b in bones.items()}
