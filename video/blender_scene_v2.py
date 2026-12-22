"""Blender scene for webcast-style booster landing videos (Blender 4.x, EEVEE or Cycles).

Run (headless):
  xvfb-run -a blender -b -noaudio --python video/blender_scene.py -- \
      --traj video/traj/landing.json --camera onboard_top --start 0 --end 34 --fps 30 --res 960x540 --out /tmp/frames/onboard_
Cameras: onboard_top (interstage cam looking down the side past a grid fin, like a landing webcast),
onboard_engine (low on the body looking down at legs, plume and deck), chase (third person),
deck (fixed on the drone ship looking up), tracker (long lens ~3 km away), tower / arm (catch).
The sim's frame is ENU with z up, which is Blender's frame too, so positions and quaternions copy straight over.
No logos, names or markings of any real company are modelled.
"""
import bpy, json, math, sys, random, os
from mathutils import Vector, Quaternion, Euler, Matrix

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
def arg(name, default):
    return argv[argv.index(name) + 1] if name in argv else default
TRAJ = arg("--traj", "video/traj/landing.json"); CAM = arg("--camera", "chase")
FPS = int(arg("--fps", "30")); RES = arg("--res", "960x540"); OUT = arg("--out", "/tmp/frames/f_")
T0 = float(arg("--start", "0")); T1 = float(arg("--end", "1e9")); ENGINE = arg("--engine", "BLENDER_EEVEE")
SAMPLES = int(arg("--samples", "16")); SEED = int(arg("--seed", "3"))
random.seed(SEED)
D = json.load(open(TRAJ)); F = D["frames"]; V = D["vehicle"]
T1 = min(T1, F[-1]["t"])

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = ENGINE
sc.render.fps = FPS
w, h = map(int, RES.split("x")); sc.render.resolution_x, sc.render.resolution_y = w, h
sc.render.film_transparent = False
# AgX rolls bright steel off gently instead of clipping it to white (Filmic blew the stainless out)
try:
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
except TypeError:
    sc.view_settings.view_transform = "Filmic"; sc.view_settings.look = "Medium High Contrast"
if ENGINE == "BLENDER_EEVEE":
    e = sc.eevee; e.taa_render_samples = SAMPLES; e.use_bloom = True; e.bloom_threshold = 3.0; e.bloom_intensity = 0.10
    e.bloom_radius = 7.0; e.use_ssr = True; e.use_soft_shadows = True; e.shadow_cascade_size = "2048"; e.use_gtao = True
    e.use_motion_blur = True; e.motion_blur_shutter = 0.4
else:
    sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = False

def mat(name, color, rough=0.5, metal=0.0, emit=None, strength=0.0, alpha=1.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = strength
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha; m.blend_method = "BLEND"; m.shadow_method = "NONE"
    return m

def soot_paint():
    """White paint that darkens and streaks toward the engine end, the way a flown booster looks."""
    m = bpy.data.materials.new("paint"); m.use_nodes = True; nt = m.node_tree; N = nt.nodes; L = nt.links
    b = N["Principled BSDF"]; b.inputs["Roughness"].default_value = 0.55
    tc = N.new("ShaderNodeTexCoord"); sep = N.new("ShaderNodeSeparateXYZ"); L.new(tc.outputs["Object"], sep.inputs[0])
    ramp = N.new("ShaderNodeValToRGB"); mr = N.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -25; mr.inputs["From Max"].default_value = -6
    L.new(sep.outputs["Z"], mr.inputs["Value"])
    noise = N.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 3.0; noise.inputs["Detail"].default_value = 8
    mapn = N.new("ShaderNodeMapping"); mapn.inputs["Scale"].default_value = (6, 6, 0.4)
    L.new(tc.outputs["Object"], mapn.inputs[0]); L.new(mapn.outputs[0], noise.inputs[0])
    add = N.new("ShaderNodeMath"); add.operation = "ADD"
    mul = N.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 0.35
    L.new(noise.outputs["Fac"], mul.inputs[0]); L.new(mr.outputs[0], add.inputs[0]); L.new(mul.outputs[0], add.inputs[1])
    L.new(add.outputs[0], ramp.inputs[0])
    ramp.color_ramp.elements[0].position = 0.25; ramp.color_ramp.elements[0].color = (0.05, 0.045, 0.04, 1)
    ramp.color_ramp.elements[1].position = 0.85; ramp.color_ramp.elements[1].color = (0.86, 0.87, 0.89, 1)
    L.new(ramp.outputs[0], b.inputs["Base Color"])
    return m

def add_mesh(op, name, material=None, parent=None, **kw):
    op(**kw); o = bpy.context.active_object; o.name = name
    if material: o.data.materials.append(material)
    if parent: o.parent = parent
    return o

# ------------------------------------------------------------------ world: sky, sun, sea
world = bpy.data.worlds.new("sky"); sc.world = world; world.use_nodes = True
wn = world.node_tree.nodes; sky = wn.new("ShaderNodeTexSky"); sky.sky_type = "NISHITA"
sky.sun_elevation = math.radians(22); sky.sun_rotation = math.radians(205); sky.altitude = 30; sky.air_density = 1.0
sky.dust_density = 0.8; sky.ozone_density = 1.0
world.node_tree.links.new(sky.outputs[0], wn["Background"].inputs[0]); wn["Background"].inputs[1].default_value = 0.35
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sc.collection.objects.link(sun)
sun.data.energy = 3.5; sun.data.angle = math.radians(1.0)
sun.rotation_euler = Euler((math.radians(90 - 22), 0, math.radians(205 + 180)), "XYZ")
seam = bpy.data.materials.new("sea"); seam.use_nodes = True; nt = seam.node_tree; b = nt.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.006, 0.02, 0.035, 1); b.inputs["Roughness"].default_value = 0.12
wave = nt.nodes.new("ShaderNodeTexWave"); wave.inputs["Scale"].default_value = 0.02; wave.inputs["Distortion"].default_value = 6
nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 0.15
mixb = nt.nodes.new("ShaderNodeMath"); mixb.operation = "ADD"
nt.links.new(wave.outputs["Fac"], mixb.inputs[0]); nt.links.new(nz.outputs["Fac"], mixb.inputs[1])
bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.25
nt.links.new(mixb.outputs[0], bump.inputs["Height"]); nt.links.new(bump.outputs[0], b.inputs["Normal"])
sea = add_mesh(bpy.ops.mesh.primitive_plane_add, "sea", seam, size=40000, location=(0, 0, -4.4))
if not D["catch"]:   # a patch of simulated ocean with foam around the drone ship, blended into the far sea
    ocm = bpy.data.materials.new("ocean"); ocm.use_nodes = True; on = ocm.node_tree; ob = on.nodes["Principled BSDF"]
    ob.inputs["Base Color"].default_value = (0.006, 0.02, 0.035, 1); ob.inputs["Roughness"].default_value = 0.12
    at = on.nodes.new("ShaderNodeAttribute"); at.attribute_name = "foam"
    fr = on.nodes.new("ShaderNodeMapRange"); fr.inputs["From Min"].default_value = 0.95; fr.inputs["From Max"].default_value = 2.5
    on.links.new(at.outputs["Fac"], fr.inputs["Value"])
    mx = on.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.inputs[6].default_value = (0.006, 0.02, 0.035, 1); mx.inputs[7].default_value = (0.75, 0.78, 0.8, 1)
    on.links.new(fr.outputs[0], mx.inputs[0]); on.links.new(mx.outputs[2], ob.inputs["Base Color"])
    bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, -4.0)); oc = bpy.context.active_object; oc.name = "ocean"
    om = oc.modifiers.new("ocean", "OCEAN"); om.geometry_mode = "GENERATE"; om.size = 1.0; om.spatial_size = 160
    om.repeat_x = om.repeat_y = 4; om.resolution = 7; om.wave_scale = 0.55; om.choppiness = 1.1; om.wind_velocity = 11
    om.use_foam = True; om.foam_layer_name = "foam"; om.foam_coverage = 0.0; om.damping = 0.4
    oc.location = (-320, -320, -4.0); oc.data.materials.append(ocm)
    om.time = 0.0; om.keyframe_insert("time", frame=1); om.time = (T1 - T0); om.keyframe_insert("time", frame=int(round((T1 - T0) * FPS)) + 1)
    for fc in oc.animation_data.action.fcurves:
        for kp in fc.keyframe_points: kp.interpolation = "LINEAR"
    bpy.ops.object.shade_smooth()

# ------------------------------------------------------------------ drone ship or tower
deckm = mat("deck", (0.07, 0.072, 0.075), 0.8, 0.3); hullm = mat("hull", (0.03, 0.032, 0.035), 0.7, 0.4)
whitem = mat("paint_white", (0.85, 0.86, 0.88), 0.6); yellow = mat("yellow", (0.75, 0.55, 0.02), 0.5)
if not D["catch"]:
    add_mesh(bpy.ops.mesh.primitive_cube_add, "hull", hullm, size=1, location=(0, 0, -3.6), scale=(91, 52, 7))
    add_mesh(bpy.ops.mesh.primitive_cube_add, "deck", deckm, size=1, location=(0, 0, -0.15), scale=(91, 52, 0.3))
    pr = D["pad_radius"]
    for rr in (pr, pr * 1.9):
        bpy.ops.mesh.primitive_circle_add(vertices=96, radius=rr, fill_type="NOTHING", location=(0, 0, 0.02))
        c = bpy.context.active_object; c.name = "ring"
        bpy.ops.object.convert(target="CURVE"); c.data.bevel_depth = 0.45; c.data.materials.append(whitem)
        c.scale.z = 0.02
    for ang in (45, -45):
        add_mesh(bpy.ops.mesh.primitive_cube_add, "x", whitem, size=1, location=(0, 0, 0.03), scale=(pr * 3.2, 1.6, 0.04),
                 rotation=(0, 0, math.radians(ang)))
    for y in (-25.5, 25.5):
        add_mesh(bpy.ops.mesh.primitive_cube_add, "edge", yellow, size=1, location=(0, y, 0.05), scale=(91, 1.0, 0.25))
    for x in (-43, 43):
        add_mesh(bpy.ops.mesh.primitive_cube_add, "wall", deckm, size=1, location=(x, 0, 2.5), scale=(2, 22, 5))
    for x, y in ((-30, 22), (30, -22), (35, 22)):
        add_mesh(bpy.ops.mesh.primitive_cylinder_add, "bollard", yellow, radius=0.5, depth=1.0, location=(x, y, 0.5))
else:
    tx, ty = D["tower_xy"]; ch = D["catch_height"]
    steel = mat("steel", (0.25, 0.27, 0.3), 0.45, 0.7)
    ground = mat("ground", (0.36, 0.31, 0.23), 0.95); pad = mat("pad", (0.13, 0.13, 0.135), 0.85)
    gn = ground.node_tree; nz = gn.nodes.new("ShaderNodeTexNoise"); gtc = gn.nodes.new("ShaderNodeTexCoord")
    gn.links.new(gtc.outputs["Object"], nz.inputs["Vector"]); nz.inputs["Scale"].default_value = 0.02; nz.inputs["Detail"].default_value = 10
    rp = gn.nodes.new("ShaderNodeValToRGB"); rp.color_ramp.elements[0].color = (0.05, 0.055, 0.035, 1); rp.color_ramp.elements[1].color = (0.3, 0.27, 0.19, 1)
    e_ = rp.color_ramp.elements.new(0.5); e_.color = (0.12, 0.13, 0.08, 1)      # scrub and sand, not a flat grey plane
    nz.inputs["Scale"].default_value = 0.035; nz.inputs["Roughness"].default_value = 0.65
    gn.links.new(nz.outputs["Fac"], rp.inputs[0]); gn.links.new(rp.outputs[0], gn.nodes["Principled BSDF"].inputs["Base Color"])
    add_mesh(bpy.ops.mesh.primitive_plane_add, "ground", ground, size=1400, location=(-450, 0, 0.01))   # coastline: the sea starts ~250 m east of the pad
    for x0, y0, sx, sy in ((-120, 60, 40, 25), (90, -140, 30, 30), (160, 80, 22, 50)):   # a few low buildings around the site
        add_mesh(bpy.ops.mesh.primitive_cube_add, "bldg", pad, size=1, location=(x0, y0, 6), scale=(sx, sy, 12))
    add_mesh(bpy.ops.mesh.primitive_cylinder_add, "pad", pad, vertices=48, radius=38, depth=0.6, location=(tx, ty, 0.3))
    # lattice tower: corner columns, a ring every 9 m and an X brace on each face
    Wt, Ht = 9.0, 146.0; RV = V["radius"]; cxT, cyT = tx + RV + 10.17, ty; parts = []
    def beam(p0, p1, th):
        p0, p1 = Vector(p0), Vector(p1); mid = (p0 + p1) / 2; d = p1 - p0
        bpy.ops.mesh.primitive_cube_add(size=1, location=mid); o = bpy.context.active_object
        o.scale = (th, th, d.length); o.rotation_mode = "QUATERNION"; o.rotation_quaternion = d.to_track_quat("Z", "Y")
        parts.append(o)
    cs = [(cxT - Wt / 2, cyT - Wt / 2), (cxT + Wt / 2, cyT - Wt / 2), (cxT + Wt / 2, cyT + Wt / 2), (cxT - Wt / 2, cyT + Wt / 2)]
    for (x, y) in cs: beam((x, y, 0), (x, y, Ht), 0.9)
    for lv in range(int(Ht // 9)):
        z0, z1 = lv * 9.0, lv * 9.0 + 9.0
        for i in range(4):
            (xa, ya), (xb, yb) = cs[i], cs[(i + 1) % 4]
            beam((xa, ya, z1), (xb, yb, z1), 0.45)
            beam((xa, ya, z0), (xb, yb, z1), 0.3); beam((xb, yb, z0), (xa, ya, z1), 0.3)
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts: o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]; bpy.ops.object.join(); tw = bpy.context.active_object; tw.name = "tower"
    tw.data.materials.append(steel)
    darkm = mat("rubber", (0.025, 0.025, 0.028), 0.9); railm = mat("rail", (0.55, 0.42, 0.08), 0.4, 0.6)
    def joined(name, members, material, parent=None):
        """members: (p0, p1, thickness) beams in local coordinates -> one mesh object (optionally parented)."""
        objs = []
        for p0, p1, th in members:
            p0, p1 = Vector(p0), Vector(p1); d = p1 - p0
            bpy.ops.mesh.primitive_cube_add(size=1, location=(p0 + p1) / 2); o = bpy.context.active_object
            o.scale = th if isinstance(th, tuple) else (th, th, d.length)
            o.rotation_mode = "QUATERNION"; o.rotation_quaternion = d.to_track_quat("Z", "Y"); objs.append(o)
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs: o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]; bpy.ops.object.join(); o = bpy.context.active_object
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True); o.name = name
        o.data.materials.append(material)
        if parent: o.parent = parent
        return o
    # carriage on the tower face: a braced frame riding two rails
    cxc = cxT - Wt / 2 - 1.2; cw, chh = 11.0, 8.0; mem = []
    for y in (-cw / 2, cw / 2):
        mem.append(((cxc, cyT + y, ch - chh / 2), (cxc, cyT + y, ch + chh / 2), 0.7))
    for z in (ch - chh / 2, ch, ch + chh / 2):
        mem.append(((cxc, cyT - cw / 2, z), (cxc, cyT + cw / 2, z), 0.6))
    mem += [((cxc, cyT - cw / 2, ch - chh / 2), (cxc, cyT + cw / 2, ch + chh / 2), 0.35), ((cxc, cyT + cw / 2, ch - chh / 2), (cxc, cyT - cw / 2, ch + chh / 2), 0.35)]
    joined("carriage", mem, steel)
    for y in (-3.0, 3.0):
        add_mesh(bpy.ops.mesh.primitive_cube_add, "rail", darkm, size=1, location=(cxT - Wt / 2 - 0.45, cyT + y, Ht / 2), scale=(0.35, 0.5, Ht))
    arms = []
    L_arm = 12 + 4 * RV; wA = 1.4 + 0.3 * RV; hA = 2.4 + 0.5 * RV
    for s in (-1, 1):
        piv = bpy.data.objects.new(f"armpiv{s}", None); sc.collection.objects.link(piv); piv.location = (tx + RV + 5.67, ty + s * (RV + 2.4), ch)
        # box truss: four chords, verticals and diagonals on every face, tapering slightly toward the tip
        mem = []; nb = max(6, int(L_arm / 2.6)); yi = -s * wA / 2; yo = s * wA / 2
        def zt(x): return hA / 2 * (1 - 0.25 * (-x / L_arm))
        for yy in (yi, yo):
            for sg in (-1, 1):
                mem.append(((0, yy, sg * zt(0)), (-L_arm, yy, sg * zt(-L_arm)), 0.42))
        for i in range(nb + 1):
            x = -L_arm * i / nb; z = zt(x)
            for yy in (yi, yo): mem.append(((x, yy, -z), (x, yy, z), 0.26))
            for sg in (-1, 1): mem.append(((x, yi, sg * z), (x, yo, sg * z), 0.22))
            if i < nb:
                x2 = -L_arm * (i + 1) / nb; z2 = zt(x2); f = 1 if i % 2 else -1
                for yy in (yi, yo): mem.append(((x, yy, f * z), (x2, yy, -f * z2), 0.18))
                for sg in (-1, 1): mem.append(((x, yi if i % 2 else yo, sg * z), (x2, yo if i % 2 else yi, sg * z2), 0.15))
        arm = joined(f"arm{s}", mem, steel, piv)
        # catch rail along the top inner edge (where the pins come to rest) and bumper pads on the inner face
        rail = add_mesh(bpy.ops.mesh.primitive_cube_add, "catchrail", railm, size=1, location=(-L_arm * 0.55, yi * 0.7, zt(-L_arm * 0.55) + 0.25),
                        scale=(L_arm * 0.62, wA * 0.55, 0.32)); rail.parent = piv
        for xx in (-0.35, -0.55, -0.75):
            bp = add_mesh(bpy.ops.mesh.primitive_cube_add, "bumper", darkm, size=1, location=(L_arm * xx, yi - s * 0.25, 0), scale=(1.6, 0.5, hA * 0.55)); bp.parent = piv
        hinge = add_mesh(bpy.ops.mesh.primitive_cylinder_add, "hinge", steel, vertices=24, radius=0.9, depth=hA + 1.6, location=(0, 0, 0)); hinge.parent = piv
        act = add_mesh(bpy.ops.mesh.primitive_cylinder_add, "actuator", darkm, vertices=16, radius=0.32, depth=7.0, location=(-3.2, yo + s * 0.5, -0.4),
                       rotation=(0, math.radians(90), 0)); act.parent = piv
        arms.append((piv, s))

# ------------------------------------------------------------------ booster (detailed model, video/vehicles_blender.py)
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[sys.argv.index("--python") + 1])))
import vehicles_blender as VB
KIND = arg("--vehicle", D.get("vehicle_kind", "falcon9"))
rig = bpy.data.objects.new("booster", None); sc.collection.objects.link(rig); rig.rotation_mode = "QUATERNION"
if KIND == "superheavy":
    z_c = float(D.get("vis_com_height", 24.0))
    HND = VB.build_superheavy(rig, z_c)
else:
    z_c = V["l_bottom"] - VB.VEHICLE_SPECS["falcon9_b5"]["feet_below_bells"]
    HND = VB.build_falcon9(rig, z_c)
r = HND["r"]; fin_z = HND["fin_z"]; gim = HND["gim"]; fins = HND["fins"]; below = z_c; above = HND["top"]
# plume: emissive core + softer outer sheath + a light that paints the deck
def plume_mat(name, col, strength, alpha):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; N = nt.nodes
    for n in list(N): N.remove(n)
    out = N.new("ShaderNodeOutputMaterial"); em = N.new("ShaderNodeEmission"); tr = N.new("ShaderNodeBsdfTransparent")
    mix = N.new("ShaderNodeMixShader"); em.inputs[0].default_value = (*col, 1); em.inputs[1].default_value = strength
    tc = N.new("ShaderNodeTexCoord"); sep = N.new("ShaderNodeSeparateXYZ"); ramp = N.new("ShaderNodeValToRGB")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0]); nt.links.new(sep.outputs["Z"], ramp.inputs[0])
    ramp.color_ramp.elements[0].color = (1 - alpha, 1 - alpha, 1 - alpha, 1); ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    nt.links.new(ramp.outputs[0], mix.inputs[0]); nt.links.new(em.outputs[0], mix.inputs[1]); nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0]); m.blend_method = "BLEND"; m.shadow_method = "NONE"
    return m
methalox = KIND == "superheavy"
cm = plume_mat("core", (0.75, 0.7, 1.0) if methalox else (1.0, 0.85, 0.6), 30 if methalox else 40, 0.05)
shm = plume_mat("sheath", (0.95, 0.55, 0.35) if methalox else (1.0, 0.45, 0.12), 4 if methalox else 8, 0.7 if methalox else 0.6)
PL = []
for e in HND["engine_lit"]:
    c_ = add_mesh(bpy.ops.mesh.primitive_cone_add, "plume_core", cm, e, vertices=32, radius1=0.12, radius2=0.55, depth=1.0, location=(0, 0, HND["plume_z0"] - 0.5))
    s_ = add_mesh(bpy.ops.mesh.primitive_cone_add, "plume_sheath", shm, e, vertices=32, radius1=0.42, radius2=1.3, depth=1.0, location=(0, 0, HND["plume_z0"] - 0.5))
    PL.append((c_, s_))
glow = bpy.data.objects.new("glow", bpy.data.lights.new("glow", "POINT")); sc.collection.objects.link(glow)
glow.parent = gim; glow.location = (0, 0, HND["plume_z0"] - 6); glow.data.color = (1.0, 0.62, 0.3); glow.data.shadow_soft_size = 3
splash = add_mesh(bpy.ops.mesh.primitive_cylinder_add, "splash", plume_mat("splash", (1.0, 0.7, 0.45), 1.5, 0.92), None,
                  vertices=48, radius=1, depth=1, location=(0, 0, 0.6))

smokem = bpy.data.materials.new("smoke"); smokem.use_nodes = True; sn = smokem.node_tree; sb = sn.nodes["Principled BSDF"]
sb.inputs["Base Color"].default_value = (0.62, 0.6, 0.58, 1); sb.inputs["Roughness"].default_value = 1.0
lw = sn.nodes.new("ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value = 0.35
inv = sn.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0; sn.links.new(lw.outputs["Facing"], inv.inputs[1])
pw = sn.nodes.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 2.2; sn.links.new(inv.outputs[0], pw.inputs[0])
ml = sn.nodes.new("ShaderNodeMath"); ml.operation = "MULTIPLY"; ml.inputs[1].default_value = 0.26; sn.links.new(pw.outputs[0], ml.inputs[0])
sn.links.new(ml.outputs[0], sb.inputs["Alpha"]); smokem.blend_method = "BLEND"; smokem.shadow_method = "NONE"; smokem.show_transparent_back = False
cloudtex = bpy.data.textures.new("cloud", "CLOUDS"); cloudtex.noise_scale = 0.6
PUFFS = []
for i in range(14):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0, location=(0, 0, -50)); pf = bpy.context.active_object
    dm = pf.modifiers.new("d", "DISPLACE"); dm.texture = cloudtex; dm.strength = 0.35
    pf.data.materials.append(smokem); bpy.ops.object.shade_smooth()
    ang = 2 * math.pi * i / 14 + random.uniform(-0.2, 0.2); PUFFS.append((pf, ang, random.uniform(0.7, 1.3)))
# shock diamonds in the core of the plume
SHOCK = []
for e in HND["engine_lit"]:
    for j in range(4):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=1.0); sd_ = bpy.context.active_object
        sd_.parent = e; sd_.data.materials.append(plume_mat(f"shock{j}", (1.0, 0.92, 0.75), 25, 0.2)); SHOCK.append((sd_, j))
plume_hit = [None]
# ------------------------------------------------------------------ animation from the trajectory
def frame_at(t):
    lo, hi = 0, len(F) - 1
    if t >= F[-1]["t"]: return F[-1], F[-1], 0.0
    while hi - lo > 1:
        m = (lo + hi) // 2
        if F[m]["t"] <= t: lo = m
        else: hi = m
    a, b = F[lo], F[hi]; return a, b, (t - a["t"]) / max(b["t"] - a["t"], 1e-6)

n_frames = int(round((T1 - T0) * FPS)) + 1
sc.frame_start, sc.frame_end = 1, n_frames
ign_t = D["events"].get("ignition") or 0.0
td_t = D["events"].get("touchdown") or F[-1]["t"]
# arms: swing closed smoothly over ~2.4 s once the pins are within ~16 m above the arms (or in time for the catch)
t_close = None
if D["catch"]:
    for fr in F:
        pz = Vector((0, 0, D["pin_height"])); pz.rotate(Quaternion(fr["quat"])); pz += Vector(fr["pos"])
        if pz.z - D["catch_height"] < 16 and math.hypot(pz.x - D["tower_xy"][0], pz.y - D["tower_xy"][1]) < 5:
            t_close = fr["t"]; break
    t_cap = D["events"].get("captured", F[-1]["t"])
    t_close = min(t_close if t_close is not None else 1e9, t_cap - 2.6)
states = []
for k in range(n_frames):
    t = T0 + k / FPS
    a, b, u = frame_at(t)
    pos = Vector(a["pos"]).lerp(Vector(b["pos"]), u)
    q = Quaternion(a["quat"]).slerp(Quaternion(b["quat"]), u)
    thr = 0.0 if not a.get("lit", True) else a["thrust"] + (b["thrust"] - a["thrust"]) * u
    gx = a["gimbal"][0]; gy = a["gimbal"][1]
    alt = pos.z - V["l_bottom"]
    states.append((t, pos, q, thr, gx, gy, alt, a))
    f = k + 1
    rig.location = pos; rig.rotation_quaternion = q
    rig.keyframe_insert("location", frame=f); rig.keyframe_insert("rotation_quaternion", frame=f)
    gim.rotation_euler = Euler((gx, gy, 0), "XYZ"); gim.keyframe_insert("rotation_euler", frame=f)
    flick = 1 + 0.07 * math.sin(t * 61.0) + 0.04 * random.random()
    Lc = (5 + 22 * thr) * flick if thr > 0.02 else 0.001
    z0 = HND["plume_z0"]
    for core, sheath in PL:
        core.scale = (1 + 0.3 * thr, 1 + 0.3 * thr, Lc); core.location = (0, 0, z0 - Lc / 2)
        sheath.scale = (1 + 0.6 * thr, 1 + 0.6 * thr, Lc * 0.8); sheath.location = (0, 0, z0 - Lc * 0.4)
        for o in (core, sheath):
            o.keyframe_insert("scale", frame=f); o.keyframe_insert("location", frame=f)
    glow.data.energy = 8e4 * thr * flick; glow.data.keyframe_insert("energy", frame=f)
    lt = D["events"].get("legs")    # legs swing out over ~2 s from the logged deploy time
    dep = 0.0 if lt is None else min(max((t - lt) / 2.2, 0), 1)
    dep = dep * dep * (3 - 2 * dep)
    HND["set_legs"](dep, f)
    fx, fy = a["fins"][0], a["fins"][1]
    for i, g in enumerate(fins):
        g.rotation_euler = ((fx if i % 2 else fy) * 0.35, 0, 0); g.keyframe_insert("rotation_euler", frame=f)
    # ground splash when the plume reaches the deck
    nz = Vector((0, 0, -z_c - 0.4)); nz.rotate(q); nz += pos
    hgt = max(nz.z, 0.0); reach = 6 + 26 * thr
    s = max(0.0, 1 - hgt / max(reach, 1e-3)) * thr if not D["catch"] else 0.0
    splash.location = (nz.x, nz.y, 0.5); splash.scale = (2 + 26 * s, 2 + 26 * s, 0.6 + 1.5 * s)
    splash.hide_render = s < 0.02
    splash.keyframe_insert("location", frame=f); splash.keyframe_insert("scale", frame=f); splash.keyframe_insert("hide_render", frame=f)
    for sd_, j in SHOCK:
        zz = z0 - (1.2 + 1.5 * j) * (0.6 + 0.6 * thr)
        sc_ = (0.18 + 0.12 * thr) * (1 - 0.18 * j) if thr > 0.02 else 0.001
        sd_.location = (0, 0, zz); sd_.scale = (sc_, sc_, sc_ * 1.8)
        sd_.keyframe_insert("location", frame=f); sd_.keyframe_insert("scale", frame=f)
    if s > 0.15 and plume_hit[0] is None:
        plume_hit[0] = t
    for pf, ang, k_ in PUFFS:
        if plume_hit[0] is None:
            pf.location = (0, 0, -50); pf.scale = (0.01, 0.01, 0.01)
        else:
            age = t - plume_hit[0]; rad = (4 + 9 * min(age, 4) ** 0.6) * k_
            wind = Vector((a["wind"][0], a["wind"][1], 0)) * age * 0.6 if "wind" in a else Vector((0, 0, 0))
            pf.location = Vector((nz.x + rad * math.cos(ang), nz.y + rad * math.sin(ang), 1.5 + 1.8 * min(age, 6))) + wind
            sz = (1.6 + 1.7 * min(age, 5) ** 0.7) * k_        # thin steam, not cotton balls hiding the deck
            pf.scale = (sz, sz, sz * 0.7)
        pf.keyframe_insert("location", frame=f); pf.keyframe_insert("scale", frame=f)
    if D["catch"]:
        x_ = min(max((t - t_close) / 2.4, 0.0), 1.0); close = x_ * x_ * (3 - 2 * x_)
        for piv, s_ in arms:
            piv.rotation_euler = (0, 0, -s_ * (0.55 - 0.5 * close)); piv.keyframe_insert("rotation_euler", frame=f)   # open outward, close on the pins

# ------------------------------------------------------------------ cameras
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.clip_start = 0.1; cam.data.clip_end = 30000; cam.data.sensor_width = 36
def look(cam_pos, target, up=Vector((0, 0, 1)), roll=0.0):
    d = (target - cam_pos).normalized()
    rot = d.to_track_quat("-Z", "Y")
    if roll: rot = rot @ Quaternion((0, 0, 1), roll)
    return rot
cam.rotation_mode = "QUATERNION"
prev_q = None; prev_pos = None
OB_AZ = math.radians(float(arg("--onboard-az", "0" if KIND == "superheavy" else "45")))
TRACK = Vector((-1500, 1100, 8))
# Camera smoothing must not restart where one render process hands over to the next: warm the smoothed cameras up
# from the start of the shot (--seg-start), keyframing only this process's frames.
SEG0 = float(arg("--seg-start", str(T0)))
pre = []
for k in range(int(round((T0 - SEG0) * FPS))):
    tt = SEG0 + k / FPS; a_, b_, u_ = frame_at(tt)
    p_ = Vector(a_["pos"]).lerp(Vector(b_["pos"]), u_); q_ = Quaternion(a_["quat"]).slerp(Quaternion(b_["quat"]), u_)
    th_ = 0.0 if not a_.get("lit", True) else a_["thrust"]
    pre.append((tt, p_, q_, th_, a_["gimbal"][0], a_["gimbal"][1], p_.z - V["l_bottom"], a_))
def smooth_noise(t, seed):
    """Deterministic, band-limited wobble in [-1, 1]: no frame-to-frame jitter, same in every render process."""
    return (math.sin(2 * math.pi * 1.3 * t + seed) * 0.5 + math.sin(2 * math.pi * 2.9 * t + 2.1 * seed) * 0.3
            + math.sin(2 * math.pi * 5.3 * t + 3.7 * seed) * 0.2)
for k, (t, pos, q, thr, gx, gy, alt, a) in enumerate(pre + states):
    f = k + 1 - len(pre)
    amp = 0.0012 + 0.0025 * thr
    shake = Vector((smooth_noise(t, 0.3), smooth_noise(t, 1.7), 0)) * amp
    if CAM == "onboard_top":
        # on the interstage just above a grid fin, looking down the side toward the engine end and the sea
        # camera boom between two fins, a grid fin in the near foreground at the side of the frame
        Rz = Matrix.Rotation(OB_AZ, 3, "Z")
        cp = Rz @ Vector((r + 0.9, 0.0, fin_z + 1.6)); cp.rotate(q); cp += pos
        tgt = Rz @ Vector((r - 0.9, 0.0, -45.0)); tgt.rotate(q); tgt += pos
        upv = Rz @ Vector((1, 0, 0)); upv.rotate(q)
        d = (tgt - cp).normalized(); right = d.cross(upv).normalized(); upv2 = right.cross(d)
        rot = Matrix((right, upv2, -d)).transposed().to_quaternion()
        cam.data.lens = 12.0; cam.location = cp; cam.rotation_quaternion = rot @ Quaternion(Vector((1, 0, 0)), shake.x) @ Quaternion(Vector((0, 1, 0)), shake.y)
    elif CAM == "onboard_engine":
        cp = Vector((r + 0.3, 0.6, -below + 9.0)); cp.rotate(q); cp += pos
        tgt = Vector((r + 4.0, 1.0, -below - 40.0)); tgt.rotate(q); tgt += pos
        upv = Vector((1, 0, 0)); upv.rotate(q)
        d = (tgt - cp).normalized(); right = d.cross(upv).normalized(); upv2 = right.cross(d)
        cam.data.lens = 13.0; cam.location = cp; cam.rotation_quaternion = Matrix((right, upv2, -d)).transposed().to_quaternion() @ Quaternion(Vector((1, 0, 0)), shake.x * 2)
    elif CAM == "aerial":
        # fixed high camera beside the drone ship: the pad, the deck edges and the stage all in frame, so a miss reads
        cp = Vector((58.0, -92.0, 48.0)); cam.location = cp; cam.data.lens = 26
        want = look(cp, Vector((pos.x * 0.45, pos.y * 0.45, min(max(pos.z * 0.5, 9.0), 230.0))))
        cq = want if prev_q is None else prev_q.slerp(want, 0.1)
        cam.rotation_quaternion = cq; prev_q = cq.copy()
    elif CAM == "cine":
        # slow orbit that tightens as the stage comes down; long lens, heavy smoothing
        if D["catch"]:     # stay on the open side, away from the tower
            th_ = math.radians(150 + 1.6 * (t - SEG0)); dist = 185 + 0.05 * max(alt, 0)
        else:
            th_ = math.radians(-60 + 2.2 * (t - SEG0)); dist = 70 + 0.05 * max(alt, 0)
        want = pos + Vector((dist * math.cos(th_), dist * math.sin(th_), -6 + 0.02 * max(alt, 0)))
        want.z = max(want.z, 4.0)
        cp = want if prev_pos is None else prev_pos.lerp(want, 0.08)
        if D["catch"]:      # the 71 m stage needs a wider frame: whole stage plus the plume in shot
            cam.data.lens = 35; cam.location = cp; cam.rotation_quaternion = look(cp, pos + Vector((0, 0, -1)))
        else:
            cam.data.lens = 50; cam.location = cp; cam.rotation_quaternion = look(cp, pos + Vector((0, 0, -6)))
        prev_pos = cp.copy()
    elif CAM == "chase":
        off = Vector((75, -95, 18 if alt > 200 else 10)) * (2.0 if D["catch"] else 1.0)
        want = pos + off
        cp = want if prev_pos is None else prev_pos.lerp(want, 0.12)
        cam.data.lens = 45; cam.location = cp; cam.rotation_quaternion = look(cp, pos + Vector((0, 0, -4)))
        prev_pos = cp.copy()
    elif CAM == "deck":
        cp = Vector((36, -21, 2.4)); cam.location = cp; cam.data.lens = 16
        tgt = Vector((pos.x * 0.55, pos.y * 0.55, max(pos.z - 8, 14) * 0.8))
        since = t - td_t
        j = Vector((smooth_noise(t, 0.9), smooth_noise(t, 2.3), 0)) * (0.012 * (1.2 - since) if 0 < since < 1.2 else 0)
        cam.rotation_quaternion = look(cp, tgt) @ Quaternion(Vector((1, 0, 0)), j.x) @ Quaternion(Vector((0, 1, 0)), j.y)
    elif CAM == "tracker":
        dist = (pos - TRACK).length; cam.location = TRACK
        cam.data.lens = max(35, min(2400, 36 * dist / 130))     # keep ~130 m of sky across the frame
        want = look(TRACK, pos)
        cq = want if prev_q is None else prev_q.slerp(want, 0.18)
        cam.rotation_quaternion = cq; prev_q = cq.copy()
    elif CAM == "catch_wide":
        # exterior three-quarter view from the open side: the tower top, both arms and the stage all in frame,
        # held through the arms closing, the catch, shutdown and settling
        tx, ty = D["tower_xy"]; ch = D["catch_height"]
        cp = Vector((tx - 165.0, ty - 185.0, 62.0)); cam.location = cp; cam.data.lens = 40
        want = look(cp, Vector((tx + 3.0, ty, ch - 14.0)).lerp(pos + Vector((0, 0, 8)), 0.3))
        cq = want if prev_q is None else prev_q.slerp(want, 0.06)
        cam.rotation_quaternion = cq; prev_q = cq.copy()
    elif CAM in ("tower", "arm"):
        tx, ty = D["tower_xy"]; ch = D["catch_height"]
        RV = V["radius"]
        if CAM == "tower":     # from the base of the tower, looking up past the arms
            cp = Vector((tx + RV + 4, ty - 3 * RV - 14, 4)); cam.data.lens = 20
            tgt = Vector((tx, ty, ch)).lerp(pos, 0.6)
        else:                  # on the arm carriage, looking across at the stage coming down between the arms
            cp = Vector((tx + RV + 1.0, ty + 1.5, ch + 26.0)); cam.data.lens = 16    # high on the tower face, looking down at the arms
            tgt = Vector((tx, ty, ch - 6)).lerp(pos + Vector((0, 0, D["pin_height"] - 10)), 0.35)
        cam.location = cp; cam.rotation_quaternion = look(cp, tgt)
    # depth precision: a 0.1 m near plane with a 2-3 km long-lens shot z-fights the hull into streaks, so push the
    # near plane out with the distance to the stage (but keep close-ups and the sea under low cameras)
    dcam = (cam.location - pos).length
    cam.data.clip_start = max(0.1, (0.35 if CAM == "tracker" else 0.04) * dcam)
    if f >= 1:
        cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f)
        cam.data.keyframe_insert("lens", frame=f); cam.data.keyframe_insert("clip_start", frame=f)

for o in bpy.data.objects:   # step the keyframes linearly: they already come at the video frame rate
    if o.animation_data and o.animation_data.action:
        for fc in o.animation_data.action.fcurves:
            for kp in fc.keyframe_points: kp.interpolation = "LINEAR"
sc.render.image_settings.file_format = "PNG"
if "--resume" in argv:          # keep frames already on disk (a render interrupted part way)
    sc.render.use_overwrite = False; sc.render.use_placeholder = True
sc.render.filepath = OUT
FRAME = arg("--frame", "")
if FRAME:
    sc.frame_set(int(FRAME)); sc.render.filepath = OUT + f"{int(FRAME):05d}.png"; bpy.ops.render.render(write_still=True)
else:
    bpy.ops.render.render(animation=True)
print("DONE", CAM, n_frames)
