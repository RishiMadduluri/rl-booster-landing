"""Detailed Blender models of a Falcon 9 Block 5 first stage and a Super Heavy booster (Block 1/2), landing configuration.

Every dimension is in metres and comes from VEHICLE_SPECS below, which cites its source or says it is an estimate.
The model's origin is the stage's centre of mass, body +z toward the nose, so the sim's position and quaternion
drive it directly. No logos, names or markings of any real company are modelled.
"""
import bpy, bmesh, math
from mathutils import Vector, Matrix, Euler, Quaternion

# [pub] = published figure, source in the note; [est] = estimate from photos or public analyses.
VEHICLE_SPECS = {
    "falcon9_b5": dict(
        radius=1.83,            # [pub] 3.66 m diameter (SpaceX Falcon 9 page; Wikipedia "Falcon 9 Block 5")
        tank_top=42.6,          # [pub] stage length 42.6 m (Wikipedia spec table; Spaceflight101 "Falcon 9 FT")
        interstage=4.5,         # [est] Spaceflight101 gives ~4.5 m; total ~47 m with interstage
        n_engines=9,            # [pub] 9 Merlin 1D, octaweb: 8 around 1 centre
        bell_exit_d=0.92,       # [pub] Merlin 1D sea-level nozzle diameter 0.92 m (Wikipedia "SpaceX Merlin")
        ring_radius=1.25,       # [est] outer engine ring radius from photos of the octaweb
        bell_len=1.35,          # [est] bell length below the heat shield
        centre_drop=0.30,       # [pub, qualitative] centre engine sits slightly lower (Spaceflight101); size [est]
        legs=4,                 # [pub]
        leg_len=8.3,            # [est] sized so the deployed span is ~18 m [pub, Spaceflight101] with feet ~2 m below the bells
        leg_deploy_deg=119.0,   # [est] from photos of landed stages: legs ~61 degrees from straight down
        fin_w=1.2, fin_h=1.5,   # [est] titanium grid fins, ~4 ft x 5 ft from photos; titanium [pub] (Wikipedia "Grid fin")
        fin_depth=0.28,         # [est]
        fin_from_top=1.4,       # [est] fin hinge line below the top of the interstage
        feet_below_bells=2.0,   # [est] landed stages stand with the engines ~2 m off the deck
    ),
    "superheavy_b2": dict(
        radius=4.5,             # [pub] 9 m diameter (Wikipedia "SpaceX Super Heavy")
        tank_top=69.0,          # [pub] 69 m without the vented interstage
        interstage=1.8,         # [pub] vented hot-staging interstage adds 1.8 m (71 m total)
        n_engines=33,           # [pub] 33 Raptor 2: inner 13 on the thrust puck, outer 20 on the first ring
        bell_exit_d=1.3,        # [est] Raptor 2 sea-level nozzle ~1.3 m
        bell_len=1.6,           # [est]
        grid_fins=4,            # [pub] four electrically actuated stainless-steel fins, ~3 t each (Block 1/2)
        fin_w=4.0, fin_h=6.0,   # [est] from photos against the 9 m body
        fin_depth=0.9,          # [est]
        fin_from_top=3.2,       # [est]
        chines=4,               # [pub] four aerodynamic chines on the oxygen tank (from Booster 7)
        pin_from_top=5.0,       # [est] catch hardpoints between the grid fins, just below them
    ),
}


def mat(name, color, rough=0.5, metal=0.0, emit=None, strength=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = strength
    return m


def _nodes(m):
    return m.node_tree.nodes, m.node_tree.links, m.node_tree.nodes["Principled BSDF"]


def sooty_white(name="f9_paint", seed=0.0):
    """White paint with the soot of a flown booster: darker low on the stage and on one side, streaked along the
    body by the re-entry plume, with cleaner vertical bands. Object Z is height above the bell exits (m)."""
    m = bpy.data.materials.new(name); m.use_nodes = True; N, L, b = _nodes(m)
    b.inputs["Roughness"].default_value = 0.6
    for nm in ("Specular IOR Level", "Specular"):
        if nm in b.inputs: b.inputs[nm].default_value = 0.25
    tc = N.new("ShaderNodeTexCoord"); sep = N.new("ShaderNodeSeparateXYZ"); L.new(tc.outputs["Object"], sep.inputs[0])
    # height term: heavy soot below ~10 m, fading by ~34 m
    h = N.new("ShaderNodeMapRange"); h.inputs["From Min"].default_value = 2; h.inputs["From Max"].default_value = 18
    h.inputs["To Min"].default_value = 0.7; h.inputs["To Max"].default_value = 0.0; L.new(sep.outputs["Z"], h.inputs["Value"])
    # side term: the windward side picks up more soot during the entry burn
    sd = N.new("ShaderNodeMapRange"); sd.inputs["From Min"].default_value = -1.83; sd.inputs["From Max"].default_value = 1.83
    sd.inputs["To Min"].default_value = -0.18; sd.inputs["To Max"].default_value = 0.18; L.new(sep.outputs["X"], sd.inputs["Value"])
    # streaks: noise stretched along the body
    mp = N.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (0.35, 0.35, 0.22); mp.inputs["Location"].default_value = (seed, 0, 0)   # soft blotches, no streaks
    L.new(tc.outputs["Object"], mp.inputs[0])
    nz = N.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 2.5; nz.inputs["Detail"].default_value = 6; nz.inputs["Roughness"].default_value = 0.65
    L.new(mp.outputs[0], nz.inputs[0])
    st = N.new("ShaderNodeMapRange"); st.inputs["From Min"].default_value = 0.35; st.inputs["From Max"].default_value = 0.65
    st.inputs["To Min"].default_value = -0.12; st.inputs["To Max"].default_value = 0.12; L.new(nz.outputs["Fac"], st.inputs["Value"])
    fine = N.new("ShaderNodeTexNoise"); fine.inputs["Scale"].default_value = 6; fine.inputs["Detail"].default_value = 3
    fm = N.new("ShaderNodeMath"); fm.operation = "MULTIPLY"; fm.inputs[1].default_value = 0.0; L.new(fine.outputs["Fac"], fm.inputs[0])
    a1 = N.new("ShaderNodeMath"); a1.operation = "ADD"; L.new(h.outputs[0], a1.inputs[0]); L.new(sd.outputs[0], a1.inputs[1])
    a2 = N.new("ShaderNodeMath"); a2.operation = "ADD"; L.new(a1.outputs[0], a2.inputs[0]); L.new(st.outputs[0], a2.inputs[1])
    a3 = N.new("ShaderNodeMath"); a3.operation = "ADD"; a3.use_clamp = True; L.new(a2.outputs[0], a3.inputs[0]); L.new(fm.outputs[0], a3.inputs[1])
    ramp = N.new("ShaderNodeValToRGB"); L.new(a3.outputs[0], ramp.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position = 0.12; e[0].color = (0.86, 0.865, 0.875, 1)
    e[1].position = 0.92; e[1].color = (0.035, 0.032, 0.03, 1)
    mid = e.new(0.5); mid.color = (0.32, 0.30, 0.28, 1)
    L.new(ramp.outputs[0], b.inputs["Base Color"])
    rr = N.new("ShaderNodeMapRange"); rr.inputs["To Min"].default_value = 0.62; rr.inputs["To Max"].default_value = 0.9
    L.new(a3.outputs[0], rr.inputs["Value"]); L.new(rr.outputs[0], b.inputs["Roughness"])
    return m


def stainless(name="ss", soot=True):
    """Unpainted stainless steel with heat tint and soot toward the engine end (object Z = height above the bells)."""
    m = bpy.data.materials.new(name); m.use_nodes = True; N, L, b = _nodes(m)
    b.inputs["Metallic"].default_value = 0.92
    tc = N.new("ShaderNodeTexCoord"); sep = N.new("ShaderNodeSeparateXYZ"); L.new(tc.outputs["Object"], sep.inputs[0])
    mp = N.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (0.3, 0.3, 0.3); L.new(tc.outputs["Object"], mp.inputs[0])
    nz = N.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 3; nz.inputs["Detail"].default_value = 8; L.new(mp.outputs[0], nz.inputs[0])
    h = N.new("ShaderNodeMapRange"); h.inputs["From Min"].default_value = 0; h.inputs["From Max"].default_value = 10
    h.inputs["To Min"].default_value = 0.7; h.inputs["To Max"].default_value = 0.0; L.new(sep.outputs["Z"], h.inputs["Value"])
    a = N.new("ShaderNodeMath"); a.operation = "MULTIPLY_ADD"; a.use_clamp = True
    L.new(nz.outputs["Fac"], a.inputs[0]); a.inputs[1].default_value = 0.12; L.new(h.outputs[0], a.inputs[2])
    ramp = N.new("ShaderNodeValToRGB"); L.new(a.outputs[0], ramp.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position = 0.15; e[0].color = (0.6, 0.605, 0.62, 1)      # stainless reads mid-grey, not white
    e[1].position = 0.95; e[1].color = (0.06, 0.05, 0.045, 1)
    t = e.new(0.55); t.color = (0.55, 0.47, 0.38, 1)        # straw-to-brown heat tint
    L.new(ramp.outputs[0], b.inputs["Base Color"])
    rr = N.new("ShaderNodeMapRange"); rr.inputs["To Min"].default_value = 0.34; rr.inputs["To Max"].default_value = 0.7
    L.new(a.outputs[0], rr.inputs["Value"]); L.new(rr.outputs[0], b.inputs["Roughness"])
    return m


def _obj_from_bm(name, bm, material, parent=None):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    if material: me.materials.append(material)
    if parent: o.parent = parent
    return o


def _cyl(name, r, z0, z1, material, parent, seg=96, x=0.0, y=0.0, cap=True, smooth=True):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=cap, segments=seg, radius1=r, radius2=r, depth=z1 - z0)
    bmesh.ops.translate(bm, verts=bm.verts, vec=(x, y, (z0 + z1) / 2))
    if smooth:
        for f in bm.faces: f.smooth = True
    return _obj_from_bm(name, bm, material, parent)


def _box(name, size, loc, material, parent, rot=None):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if rot is not None:
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=rot.to_matrix() if isinstance(rot, Euler) else rot)
    bmesh.ops.translate(bm, verts=bm.verts, vec=loc)
    return _obj_from_bm(name, bm, material, parent)


def _lathe(name, profile, material, parent, seg=48, smooth=True):
    """Surface of revolution through (r, z) points."""
    bm = bmesh.new(); rings = []
    for (rr, zz) in profile:
        ring = [bm.verts.new((rr * math.cos(2 * math.pi * i / seg), rr * math.sin(2 * math.pi * i / seg), zz)) for i in range(seg)]
        rings.append(ring)
    for a, b in zip(rings[:-1], rings[1:]):
        for i in range(seg):
            f = bm.faces.new((a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i])); f.smooth = smooth
    return _obj_from_bm(name, bm, material, parent)


def grid_fin(name, W, H, D, cells, material, t_frac=0.018, frame_frac=0.055):
    """Lattice grid fin: diagonal plates clipped to a W x H rectangle inside a heavier frame. Local x = span
    (outward from the body), z = along the body, y = depth (the airflow direction)."""
    parts = []; span = (W + H) * 0.75; pitch = W / cells; t = max(W, H) * t_frac
    for dirn in (1, -1):
        for i in range(int(span * 2 / pitch) + 2):
            off = -span + i * pitch
            bpy.ops.mesh.primitive_cube_add(size=1); o = bpy.context.active_object; o.scale = (span * 2.2, D, t)
            o.rotation_euler = (0, dirn * math.pi / 4, 0); bpy.ops.object.transform_apply(rotation=True, scale=True)
            o.location = (off / math.sqrt(2), 0, dirn * off / math.sqrt(2)); bpy.ops.object.transform_apply(location=True)
            parts.append(o)
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts: o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]; bpy.ops.object.join(); lat = bpy.context.active_object
    bpy.ops.mesh.primitive_cube_add(size=1); clip = bpy.context.active_object; clip.scale = (W * 0.99, D * 1.5, H * 0.99)
    m = lat.modifiers.new("clip", "BOOLEAN"); m.operation = "INTERSECT"; m.object = clip; m.solver = "FAST"
    bpy.context.view_layer.objects.active = lat; bpy.ops.object.modifier_apply(modifier="clip"); bpy.data.objects.remove(clip)
    fr = max(W, H) * frame_frac; frames = []
    for (sx, sz, x, z) in ((W, fr, 0, H / 2), (W, fr, 0, -H / 2), (fr, H, W / 2, 0), (fr * 1.8, H * 1.05, -W / 2, 0)):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 0, z)); f = bpy.context.active_object; f.scale = (sx, D * 1.08, sz)
        bpy.ops.object.transform_apply(scale=True); frames.append(f)
    bpy.ops.object.select_all(action="DESELECT")
    for o in frames + [lat]: o.select_set(True)
    bpy.context.view_layer.objects.active = lat; bpy.ops.object.join(); lat.name = name
    lat.data.materials.clear(); lat.data.materials.append(material)
    return lat


def _empty(name, parent, loc=(0, 0, 0), rot=(0, 0, 0)):
    e = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(e)
    e.parent = parent; e.location = loc; e.rotation_euler = rot
    return e


def build_falcon9(rig, z_c):
    """z_c: height of the centre of mass above the outer bell exits. Returns handles for animation."""
    S = VEHICLE_SPECS["falcon9_b5"]; r = S["radius"]
    paint = sooty_white(); carbon = mat("f9_interstage", (0.018, 0.018, 0.02), 0.45)
    heat = mat("f9_heatshield", (0.03, 0.028, 0.026), 0.85); bellm = mat("merlin_bell", (0.07, 0.06, 0.055), 0.45, 0.6)
    legm = mat("f9_leg", (0.02, 0.02, 0.022), 0.4, 0.1); ti = mat("ti_gridfin", (0.23, 0.21, 0.2), 0.42, 1.0)
    strut = mat("strut", (0.3, 0.3, 0.32), 0.35, 0.9); pad = mat("pad", (0.12, 0.12, 0.13), 0.6, 0.5)
    base = _empty("f9_base", rig, (0, 0, -z_c))           # children use "height above bell exits"
    hs = S["bell_len"]                                    # heat shield plane
    body = _cyl("f9_tank", r, hs + 0.9, S["tank_top"], paint, base)
    _cyl("f9_skirt", r * 1.01, hs, hs + 0.9, heat, base)                       # octaweb skirt
    _cyl("f9_heatshield", r * 0.995, hs - 0.02, hs + 0.02, heat, base)
    for zz in (11.0, 25.5, 38.5):                                              # dome weld lines
        _cyl(f"f9_band{zz}", r * 1.003, zz - 0.06, zz + 0.06, mat(f"band{zz}", (0.5, 0.5, 0.5), 0.6), base, cap=False)
    _box("f9_raceway", (0.16, 0.34, S["tank_top"] - hs - 1.5), (0, r + 0.06, (S["tank_top"] + hs + 1.5) / 2), paint, base)
    top = S["tank_top"] + S["interstage"]
    _cyl("f9_interstage", r * 1.004, S["tank_top"], top, carbon, base, cap=False)
    _cyl("f9_interstage_in", r * 0.96, S["tank_top"], top - 0.05, carbon, base, cap=False)
    _cyl("f9_dome", r * 0.95, S["tank_top"] - 0.1, S["tank_top"] + 0.05, mat("dome", (0.25, 0.25, 0.27), 0.5, 0.7), base)
    _cyl("f9_pusher", 0.35, S["tank_top"], S["tank_top"] + 1.2, strut, base)
    # engines: 8 on a ring and one in the centre, sitting a little lower
    prof = [(0.46, 0.0), (0.42, 0.25), (0.34, 0.6), (0.24, 1.0), (0.17, hs - 0.05), (0.2, hs + 0.2)]
    for k in range(8):
        a = 2 * math.pi * k / 8 + math.pi / 8
        b = _lathe(f"merlin{k}", prof, bellm, base); b.location = (S["ring_radius"] * math.cos(a), S["ring_radius"] * math.sin(a), 0)
    gim = _empty("gimbal", base, (0, 0, hs - 0.2 - S["centre_drop"]))
    cprof = [(rr, zz - (hs - 0.2)) for rr, zz in prof]
    _lathe("merlin_c", cprof, bellm, gim)
    # grid fins: four, aligned with the legs, at the top of the interstage
    fin_z = top - S["fin_from_top"]; fins = []
    for k in range(4):
        a = k * math.pi / 2
        piv = _empty(f"finpiv{k}", base, (math.cos(a) * (r + 0.05), math.sin(a) * (r + 0.05), fin_z), (0, 0, a))
        g = grid_fin(f"fin{k}", S["fin_w"], S["fin_h"], S["fin_depth"], 9, ti); g.parent = piv; g.location = (S["fin_w"] / 2 + 0.12, 0, 0)
        _box(f"finact{k}", (0.3, 0.45, 0.9), (math.cos(a) * (r + 0.1), math.sin(a) * (r + 0.1), fin_z - 1.0), carbon, base, Euler((0, 0, a)))
        fins.append(g)
    for k, a in enumerate((math.pi / 4, 5 * math.pi / 4)):                    # nitrogen thruster pods
        _box(f"rcs{k}", (0.35, 0.8, 0.55), (math.cos(a) * (r + 0.12), math.sin(a) * (r + 0.12), top - 2.6), carbon, base, Euler((0, 0, a)))
    # legs: hinge at the base, telescoping pusher strut, foot pad that stays level
    legs = []; L = S["leg_len"]; zh = hs + 0.35
    for k in range(4):
        a = k * math.pi / 2
        hinge = _empty(f"leghinge{k}", base, (math.cos(a) * (r + 0.18), math.sin(a) * (r + 0.18), zh), (0, 0, a))
        piv = _empty(f"legpiv{k}", hinge); piv.rotation_mode = "XYZ"
        bm = bmesh.new()      # tapered leg with a curved outer face that hugs the tank when stowed
        w0, w1, th = 1.3, 0.62, 0.5
        prof2 = []
        for i in range(7):
            u = i / 6; w = w0 + (w1 - w0) * u; z = 0.15 + (L - 0.4) * u
            prof2.append((w, z))
        rings = []
        for w, z in prof2:
            ring = []
            for j in range(9):
                yy = -w / 2 + w * j / 8
                bulge = 0.06 * (1 - (2 * j / 8 - 1) ** 2)
                ring.append(bm.verts.new((th + bulge, yy, z)))
            for j in range(8, -1, -1):
                yy = -w / 2 + w * j / 8
                ring.append(bm.verts.new((0.02, yy, z)))
            rings.append(ring)
        n = len(rings[0])
        for ra, rb in zip(rings[:-1], rings[1:]):
            for j in range(n):
                f = bm.faces.new((ra[j], ra[(j + 1) % n], rb[(j + 1) % n], rb[j])); f.smooth = True
        bm.faces.new(rings[0][::-1]); bm.faces.new(rings[-1])
        leg = _obj_from_bm(f"leg{k}", bm, legm, piv)
        footp = _empty(f"footpiv{k}", piv, (0.25, 0, L))
        foot = _cyl(f"foot{k}", 0.55, -0.18, 0.12, pad, footp, seg=32)
        s_out = _cyl(f"strut_o{k}", 0.1, 0.0, 1.0, strut, hinge, seg=16)
        s_in = _cyl(f"strut_i{k}", 0.065, 0.0, 1.0, strut, hinge, seg=16)
        legs.append(dict(piv=piv, footp=footp, s_out=s_out, s_in=s_in, L=L, leg=leg, foot=foot))
    deploy = math.radians(S["leg_deploy_deg"])

    def set_legs(dep, frame):
        th = deploy * dep
        for lg in legs:
            lg["piv"].rotation_euler = (0, th, 0); lg["piv"].keyframe_insert("rotation_euler", frame=frame)
            lg["footp"].rotation_euler = (0, -th, 0)      # the pad stays level with the deck
            lg["footp"].keyframe_insert("rotation_euler", frame=frame)
            # strut from a body anchor 6.3 m up the tank to 55% along the leg
            p_body = Vector((-0.1, 0, 6.3))
            q = Vector((0.3, 0, 0.55 * lg["L"])); q.rotate(Euler((0, th, 0)))
            d = q - p_body; ln = d.length; rot = d.to_track_quat("Z", "Y")
            for o, f in ((lg["s_out"], 0.55), (lg["s_in"], 1.0)):
                o.rotation_mode = "QUATERNION"; o.location = p_body; o.rotation_quaternion = rot; o.scale = (1, 1, ln * f)
                o.keyframe_insert("location", frame=frame); o.keyframe_insert("rotation_quaternion", frame=frame); o.keyframe_insert("scale", frame=frame)

    return dict(r=r, fin_z=fin_z - z_c, top=top - z_c, gim=gim, fins=fins, set_legs=set_legs,
                plume_z0=-(hs - 0.2) - 0.05, kind="falcon9", engine_lit=[gim])


def build_superheavy(rig, z_c):
    S = VEHICLE_SPECS["superheavy_b2"]; r = S["radius"]
    ss = stainless("sh_steel"); dark = mat("sh_dark", (0.05, 0.05, 0.055), 0.55, 0.6)
    bellm = mat("raptor_bell", (0.12, 0.1, 0.09), 0.4, 0.8); finm = stainless("sh_fin")
    base = _empty("sh_base", rig, (0, 0, -z_c))
    skirt = 2.6
    _cyl("sh_tank", r, skirt, S["tank_top"], ss, base, seg=128)
    _cyl("sh_skirt", r * 1.005, S["bell_len"], skirt, ss, base, seg=128)
    for i in range(int(S["tank_top"] / 1.83)):                     # 1.83 m welded rings [pub]
        z = skirt + i * 1.83
        _cyl(f"sh_weld{i}", r * 1.002, z - 0.025, z + 0.025, dark, base, seg=128, cap=False)
    top = S["tank_top"] + S["interstage"]
    # vented hot-staging interstage: a ring of vent openings
    _cyl("sh_hsr_in", r * 0.97, S["tank_top"], top, dark, base, seg=128, cap=False)
    for k in range(24):
        a = 2 * math.pi * k / 24
        _box(f"hsr_post{k}", (0.35, 0.5, S["interstage"]), (math.cos(a) * r, math.sin(a) * r, S["tank_top"] + S["interstage"] / 2), ss, base, Euler((0, 0, a)))
    _cyl("sh_hsr_top", r * 1.004, top - 0.25, top, ss, base, seg=128, cap=False)
    # chines: four strakes on the lower (oxygen) tank; brushed and sooty, so their flat faces don't flash white
    chm = mat("sh_chine", (0.3, 0.3, 0.31), 0.62, 0.7)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        _box(f"chine{k}", (0.55, 0.25, 30.0), (math.cos(a) * (r + 0.24), math.sin(a) * (r + 0.24), skirt + 17), chm, base, Euler((0, 0, a)))
    # engines: 3 centre, 10 inner ring (gimbaled), 20 outer ring (fixed) behind a shroud
    prof = [(S["bell_exit_d"] / 2, 0.0), (0.58, 0.35), (0.45, 0.8), (0.3, S["bell_len"] - 0.1), (0.32, S["bell_len"] + 0.3)]
    gim = _empty("gimbal", base, (0, 0, S["bell_len"] - 0.1))
    lit = []
    for k in range(3):
        a = 2 * math.pi * k / 3
        e = _empty(f"rc{k}", gim, (0.85 * math.cos(a), 0.85 * math.sin(a), 0)); lit.append(e)
        _lathe(f"raptor_c{k}", [(rr, zz - (S["bell_len"] - 0.1)) for rr, zz in prof], bellm, e)
    for k in range(10):
        a = 2 * math.pi * k / 10
        b = _lathe(f"raptor_i{k}", prof, bellm, base); b.location = (2.35 * math.cos(a), 2.35 * math.sin(a), 0)
    for k in range(20):
        a = 2 * math.pi * k / 20
        b = _lathe(f"raptor_o{k}", prof, bellm, base); b.location = (3.85 * math.cos(a), 3.85 * math.sin(a), 0)
    _cyl("sh_puck", 3.0, S["bell_len"] + 0.1, S["bell_len"] + 0.4, dark, base)
    fin_z = top - S["fin_from_top"]; fins = []
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        piv = _empty(f"finpiv{k}", base, (math.cos(a) * (r + 0.1), math.sin(a) * (r + 0.1), fin_z), (0, 0, a))
        g = grid_fin(f"fin{k}", S["fin_w"], S["fin_h"], S["fin_depth"], 8, finm, t_frac=0.012, frame_frac=0.05)
        g.parent = piv; g.location = (S["fin_w"] / 2 + 0.25, 0, 0); fins.append(g)
    pin_z = top - S["pin_from_top"]
    for k in range(2):                                      # catch hardpoints facing the arms (+/- y)
        a = math.pi / 2 + k * math.pi
        _box(f"pin{k}", (1.6, 1.2, 0.9), (math.cos(a) * (r + 0.7), math.sin(a) * (r + 0.7), pin_z), dark, base, Euler((0, 0, a)))
    return dict(r=r, fin_z=fin_z - z_c, top=top - z_c, gim=gim, fins=fins, set_legs=lambda dep, frame: None,
                plume_z0=-0.0, kind="superheavy", engine_lit=lit, pin_z=pin_z - z_c)
