"""A small private garage at night, built in code around a glTF/GLB car.

  python garage.py --car car.glb --layer 5 --out still.png
  python garage.py --car car.glb --layer 6 --frame 30 --out f.png
  python garage.py --car car.glb --layer 6 --frames 0-59 --out move_%04d.png

Runs with the `bpy` package, or inside Blender:
  blender -b -P garage.py -- --car car.glb --layer 5 --out still.png

Layers are cumulative: 1 boxes, 2 shapes, 3 materials, 4 clutter, 5 light,
6 camera. Everything except the car is modelled here. Units are metres; the
camera looks along +Y at the back wall.
"""
import argparse
import math
import random
import sys

import bpy
from mathutils import Matrix, Vector, noise

ROOM_X, BACK_Y, FRONT_Y, CEIL = 2.75, 3.2, -9.0, 4.35
D = bpy.data


def parse():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--car", required=True, help="path to a .glb/.gltf car")
    p.add_argument("--car-yaw", type=float, default=0, help="extra turn in degrees if your car does not face -Y")
    p.add_argument("--layer", type=int, choices=range(1, 7), default=6)
    p.add_argument("--out", default="garage.png", help="PNG path; use %%04d with --frames")
    p.add_argument("--frame", type=int, default=0, help="position on the camera move (layer 6)")
    p.add_argument("--frames", help="render a range in one go, e.g. 0-59")
    p.add_argument("--length", type=int, default=60, help="number of frames in the camera move")
    p.add_argument("--sway", action="store_true", help="swing the lamp, one cycle per 48 frames")
    p.add_argument("--lamp", type=float, default=1, help="lamp brightness, 0 = off (layers 5 and 6)")
    p.add_argument("--text", default="", help="chalk text for the board; empty by default")
    p.add_argument("--size", default="1080x1920")
    p.add_argument("--samples", type=int, default=96)
    return p.parse_args(argv)


# ------------------------------------------------------------ node helpers
class Nodes:
    """Tiny wrapper that keeps procedural materials readable."""

    def __init__(self, mat):
        self.t = mat.node_tree
        self.bsdf = next(n for n in self.t.nodes if n.type == "BSDF_PRINCIPLED")

    def add(self, kind, out=0, props=None, **inputs):
        n = self.t.nodes.new("ShaderNode" + kind)
        for k, v in (props or {}).items():
            setattr(n, k, v)
        for k, v in inputs.items():
            key = int(k[1:]) if k[0] == "i" and k[1:].isdigit() else k.replace("_", " ")
            self.set(n.inputs[key], v)
        return n.outputs[out]

    def set(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, sock)
        else:
            sock.default_value = v

    def math(self, op, a, b=0.0):
        return self.add("Math", props={"operation": op}, i0=a, i1=b)

    def step(self, v, lo, hi, a=0.0, b=1.0):
        return self.add("MapRange", props={"interpolation_type": "SMOOTHSTEP"}, i0=v, i1=lo, i2=hi, i3=a, i4=b)

    def mix(self, fac, a, b):
        n = self.t.nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        for i, v in ((0, fac), (6, a), (7, b)):
            self.set(n.inputs[i], v)
        return n.outputs[2]

    def noise(self, vec, scale, detail=6.0, rough=0.6):
        return self.add("TexNoise", Vector=vec, Scale=scale, Detail=detail, Roughness=rough)

    def bump(self, height, strength, dist=0.01):
        self.set(self.bsdf.inputs["Normal"], self.add("Bump", Height=height, Strength=strength, Distance=dist))


def rgb(h):
    """'#rrggbb' to linear RGBA."""
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c) + (1.0,)


def new_mat(name, color, rough=0.6, metal=0.0, emit=0.0):
    m = D.materials.new(name)
    m.use_nodes = True
    b = Nodes(m).bsdf
    b.inputs["Base Color"].default_value = rgb(color)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = rgb(color)
        b.inputs["Emission Strength"].default_value = emit
    return m


def worn(name, color, wear, rough=0.5, metal=0.0, scale=7.0, amount=0.5):
    """Paint or metal with noise-driven wear showing a second colour."""
    m = new_mat(name, color, rough, metal)
    n = Nodes(m)
    p = n.add("TexCoord", "Object")
    k = n.step(n.noise(p, scale, 9, .68), .62 - .2 * amount, .72 - .1 * amount)
    fine = n.noise(p, scale * 9, 3)
    n.set(n.bsdf.inputs["Base Color"], n.mix(k, rgb(color), rgb(wear)))
    n.set(n.bsdf.inputs["Roughness"], n.math("ADD", n.math("MULTIPLY", fine, .3), rough - .12))
    n.bump(fine, .15, .004)
    return m


def wood(name, dark, light, axis=0):
    m = new_mat(name, light, .62)
    n = Nodes(m)
    s = [16.0, 16.0, 16.0]
    s[axis] = .9
    p = n.add("Mapping", Vector=n.add("TexCoord", "Object"), Scale=s)
    g = n.noise(p, 1.6, 9, .65)
    n.set(n.bsdf.inputs["Base Color"], n.mix(n.step(g, .3, .7), rgb(dark), rgb(light)))
    n.bump(g, .35, .004)
    return m


def brick_mat():
    m = new_mat("brick", "#8d8a80", .85)
    n = Nodes(m)
    p = n.add("NewGeometry", "Position")
    s = n.t.nodes.new("ShaderNodeSeparateXYZ")
    n.set(s.inputs[0], p)
    uv = n.add("CombineXYZ", X=n.math("ADD", s.outputs[0], s.outputs[1]), Y=s.outputs[2])
    warp = n.noise(p, 9, 4)
    b = n.t.nodes.new("ShaderNodeTexBrick")
    n.set(b.inputs["Vector"], uv)
    for k, v in {"Scale": 1.0, "Brick Width": .25, "Row Height": .078, "Mortar Size": .007, "Mortar Smooth": .4,
                 "Color1": rgb("#a5a092"), "Color2": rgb("#918c80"), "Mortar": rgb("#6d6a61")}.items():
        b.inputs[k].default_value = v
    # green dado to 1.25 m with a chipped edge, then grime
    edge = n.math("ADD", s.outputs[2], n.math("MULTIPLY", warp, .03))
    chips = n.step(n.noise(p, 6, 8, .7), .60, .64)
    dado = n.math("MULTIPLY", n.step(edge, 1.262, 1.266, 1, 0), n.math("SUBTRACT", 1, chips))
    green = n.mix(b.outputs["Fac"], rgb("#476257"), rgb("#33493f"))
    c = n.mix(dado, b.outputs["Color"], green)
    grime = n.step(n.noise(p, 1.1, 8, .65), .42, .72, 0, .6)
    n.set(n.bsdf.inputs["Base Color"], n.mix(grime, c, rgb("#3f3a31")))
    n.bump(n.math("ADD", n.math("MULTIPLY", b.outputs["Fac"], -1), n.math("MULTIPLY", warp, .5)), .6, .008)
    return m


OIL = [(-.95, -2.75, .34), (-.62, -3.05, .16), (1.35, -2.3, .26), (.2, -3.55, .22), (-1.75, -.9, .4), (.75, -3.0, .10)]


def floor_mat(dirty):
    m = new_mat("concrete", "#77746d", .7)
    n = Nodes(m)
    p = n.add("NewGeometry", "Position")
    big, mid, fine = n.noise(p, .7, 8, .6), n.noise(p, 5, 9, .7), n.noise(p, 60, 4, .7)
    c = n.mix(n.step(big, .3, .7), rgb("#69665f"), rgb("#8b877e"))
    c = n.mix(n.step(mid, .5, .75, 0, .45), c, rgb("#56534d"))
    rough = n.math("ADD", n.math("MULTIPLY", mid, .4), .34)
    h = n.math("ADD", n.math("MULTIPLY", mid, .3), n.math("MULTIPLY", fine, .2))
    if dirty:
        warp = n.add("TexNoise", "Color", Vector=p, Scale=2.4, Detail=8.0, Roughness=.65)
        off = n.add("VectorMath", props={"operation": "SUBTRACT"}, i0=warp, i1=(.5, .5, .5))
        off = n.add("VectorMath", props={"operation": "MULTIPLY"}, i0=off, i1=(.42, .42, 0))
        q = n.add("VectorMath", props={"operation": "ADD"}, i0=p, i1=off)
        cell = n.add("TexVoronoi", props={"feature": "DISTANCE_TO_EDGE", "voronoi_dimensions": "2D"}, Vector=q, Scale=.52)
        width = n.step(n.noise(p, .9, 3), .40, .62, .0002, .0065)
        crack = n.step(n.math("DIVIDE", cell, width), .5, 1.1, 1, 0)
        c = n.mix(n.math("MULTIPLY", crack, .9), c, rgb("#1b1917"))
        h = n.math("SUBTRACT", h, n.math("MULTIPLY", crack, 1.4))
        oil = 0.0
        for x, y, r in OIL:
            d = n.add("VectorMath", 1, {"operation": "DISTANCE"}, i0=q, i1=(x, y, 0))
            oil = n.math("MAXIMUM", oil, n.step(d, r * .55, r, 1, 0))
        oil = n.math("MULTIPLY", oil, n.step(mid, .25, .6, .55, 1))
        c = n.mix(n.math("MULTIPLY", oil, .82), c, rgb("#1d1a17"))
        rough = n.math("SUBTRACT", rough, n.math("MULTIPLY", oil, .3))
    n.set(n.bsdf.inputs["Base Color"], c)
    n.set(n.bsdf.inputs["Roughness"], rough)
    n.bump(h, .5, .006)
    return m


MAT = {}


def materials(layer):
    MAT.update(
        brick=brick_mat(), floor=floor_mat(layer >= 4),
        beam=wood("beam", "#33241a", "#6b4c33", 0), beam_y=wood("beam_y", "#33241a", "#6b4c33", 1),
        plank=wood("plank", "#6b4a2d", "#a87b4c", 0), plank_z=wood("plank_z", "#6b4a2d", "#a87b4c", 2),
        ceiling=wood("ceiling", "#75695a", "#a3947f", 1), handle=wood("handle", "#8a5a2c", "#c58f52", 2),
        board=worn("chalkboard", "#26352f", "#3b4a43", .8, scale=2, amount=.7),
        peg=worn("pegboard", "#ddd3bc", "#b9ac90", .75, scale=3),
        steel=worn("steel", "#a9adb0", "#6f6a64", .3, 1), iron=worn("iron", "#4a4b4d", "#5d3a24", .5, .8),
        chrome=new_mat("chrome", "#d8dadc", .13, 1), rubber=worn("rubber", "#1b1b1c", "#37342f", .8, scale=5),
        red=worn("red paint", "#b3221b", "#5b2a20", .35, scale=9, amount=.2),
        blue=worn("blue paint", "#23568c", "#5a4a3c", .4, scale=9, amount=.25),
        green=worn("enamel", "#1f4a3c", "#20211f", .28, scale=12, amount=.1),
        yellow=worn("yellow paint", "#d99a1c", "#5d4426", .42, scale=9, amount=.2),
        orange=new_mat("orange", "#d2571b", .45), white=new_mat("white enamel", "#efece2", .4),
        black=new_mat("black plastic", "#141415", .42), card=worn("cardboard", "#a57d52", "#8a6641", .9, scale=3),
        paper=new_mat("paper", "#e0d6bf", .9), cloth=worn("rag", "#8f3b31", "#4a2a25", .95, scale=9, amount=.6),
        frame=new_mat("window frame", "#cfc9ba", .6), bulb=new_mat("bulb", "#ffd9a0", .3),
        chalk=new_mat("chalk", "#e9e6da", .95), pane=new_mat("pane", "#22334d", .12))


# --------------------------------------------------------------- modelling
class Group:
    """One prop. In layer 1 it is replaced by its own bounding box."""
    all = []

    def __init__(self, name, color, layer=1, loc=(0, 0, 0), rot=0.0, tilt=0.0, proxy=True):
        self.color, self.layer, self.proxy, self.objs = color, layer, proxy, []
        self.root = D.objects.new(name, None)
        bpy.context.scene.collection.objects.link(self.root)
        self.root.location = loc
        self.root.rotation_euler = (math.radians(tilt), 0, math.radians(rot))
        Group.all.append(self)

    def add(self, data, mat, smooth=False, bevel=0.0):
        o = D.objects.new(self.root.name + "_part", data)
        bpy.context.scene.collection.objects.link(o)
        o.parent = self.root
        data.materials.append(MAT[mat])
        if smooth:
            data.shade_smooth()
            data.set_sharp_from_angle(angle=math.radians(38))
        if bevel:
            b = o.modifiers.new("bevel", "BEVEL")
            b.width, b.segments, b.limit_method = bevel, 2, "ANGLE"
        self.objs.append(o)
        return o

    def mesh(self, verts, faces, mat, **kw):
        me = D.meshes.new("m")
        me.from_pydata([tuple(v) for v in verts], [], faces)
        me.validate()
        return self.add(me, mat, **kw)

    def box(self, c, s, mat, bevel=.004, rot=None):
        """Centre, size; rot is an optional (axis, degrees) about the centre."""
        x, y, z = (v / 2 for v in s)
        vs = [Vector((i, j, k)) for i in (-x, x) for j in (-y, y) for k in (-z, z)]
        o = self.mesh(vs, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], mat, bevel=bevel)
        o.location = c
        if rot:
            o.rotation_euler = Matrix.Rotation(math.radians(rot[1]), 3, rot[0]).to_euler()
        return o

    def lathe(self, prof, mat, c=(0, 0, 0), axis=(0, 0, 1), seg=40, closed=False):
        """Revolve (radius, height) points around an axis."""
        q = Vector((0, 0, 1)).rotation_difference(Vector(axis))
        vs, fs, n = [], [], len(prof)
        for i in range(seg):
            a = 2 * math.pi * i / seg
            vs += [Vector(c) + q @ Vector((r * math.cos(a), r * math.sin(a), h)) for r, h in prof]
        for i in range(seg):
            j = (i + 1) % seg
            for k in range(n if closed else n - 1):
                m = (k + 1) % n
                fs.append((i * n + k, j * n + k, j * n + m, i * n + m))
        return self.mesh(vs, fs, mat, smooth=True)

    def rod(self, a, b, r, mat, r2=None, seg=24):
        a, b = Vector(a), Vector(b)
        h, e = (b - a).length, min(r * .15, .004)
        r2 = r if r2 is None else r2
        return self.lathe([(0, 0), (r - e, 0), (r, e), (r2, h - e), (r2 - e, h), (0, h)], mat, a, b - a, seg)

    def tube(self, pts, r, mat, cyclic=False):
        cu = D.curves.new("tube", "CURVE")
        cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.use_fill_caps = "3D", r, 4, True
        sp = cu.splines.new("NURBS")
        sp.points.add(len(pts) - 1)
        for p, q in zip(sp.points, pts):
            p.co = (*q, 1)
        sp.use_endpoint_u, sp.use_cyclic_u, sp.order_u = not cyclic, cyclic, 4
        return self.add(cu, mat)


def tyre(g, r=.33, w=.22, c=(0, 0, 0), axis=(0, 0, 1), rim=False):
    h, i = w / 2, r * .62
    p = [(i, -h * .8), (i + .02, -h), (r * .86, -h), (r * .97, -h * .8)]
    for k in (-.5, 0, .5):                       # three grooves around the tread
        p += [(r, h * (k - .16)), (r - .012, h * (k - .1)), (r - .012, h * (k + .1)), (r, h * (k + .16))]
    p += [(r * .97, h * .8), (r * .86, h), (i + .02, h), (i, h * .8)]
    g.lathe(p, "rubber", c, axis, 64, closed=True)
    # tread blocks on both shoulders
    q = Vector((0, 0, 1)).rotation_difference(Vector(axis))
    for n in range(44):
        a = 2 * math.pi * n / 44
        for s in (-1, 1):
            o = g.box(Vector(c) + q @ Vector((r * .975 * math.cos(a), r * .975 * math.sin(a), s * h * .78)),
                      (.022, r * .085, h * .34), "rubber", 0)
            o.rotation_euler = (q.to_matrix() @ Matrix.Rotation(a, 3, "Z")).to_euler()
    if rim:
        g.lathe([(i, -h * .8), (i - .012, 0), (i, h * .75), (i - .014, h * .86), (i - .024, h * .7), (i - .03, -h * .7)],
                "chrome", c, axis, 64, closed=True)
        g.lathe([(0, h * .55), (.035, h * .55), (.05, h * .4), (.055, 0), (0, 0)], "steel", c, axis)
        for n in range(5):
            a = 2 * math.pi * n / 5 + .3
            for da in (-.16, .16):
                u = q @ Vector((.04 * math.cos(a), .04 * math.sin(a), h * .36))
                v = q @ Vector(((i - .02) * math.cos(a + da), (i - .02) * math.sin(a + da), h * .6))
                g.rod(Vector(c) + u, Vector(c) + v, .016, "steel", .012)
            b = q @ Vector((.032 * math.cos(a), .032 * math.sin(a), h * .5))
            g.rod(Vector(c) + b, Vector(c) + b + q @ Vector((0, 0, .02)), .007, "iron", seg=6)


def room(layer):
    g = Group("room", "#cfe3ee", proxy=False)
    y0, y1, x = FRONT_Y, BACK_Y, ROOM_X
    parts = {
        "floor": ([(-x, y0, 0), (x, y0, 0), (x, y1, 0), (-x, y1, 0)], "floor", "#e8d9b5"),
        "back": ([(-x, y1, 0), (x, y1, 0), (x, y1, CEIL), (-x, y1, CEIL)], "brick", "#bfe0ea"),
        "left": ([(-x, y0, 0), (-x, y1, 0), (-x, y1, CEIL), (-x, y0, CEIL)], "brick", "#a9d3e2"),
        "right": ([(x, y1, 0), (x, y0, 0), (x, y0, CEIL), (x, y1, CEIL)], "brick", "#a9d3e2"),
        "ceiling": ([(-x, y1, CEIL), (x, y1, CEIL), (x, y0, CEIL), (-x, y0, CEIL)], "ceiling", "#f3efe4")}
    if layer >= 5:
        parts["front"] = ([(x, y0, 0), (-x, y0, 0), (-x, y0, CEIL), (x, y0, CEIL)], "brick", "#ffffff")
    for name, (vs, mat, flat) in parts.items():
        o = g.mesh(vs, [(0, 1, 2, 3)], mat)
        o["flat"] = flat
        if layer < 5 and name != "floor":        # let daylight through the shell
            o.visible_shadow = o.visible_diffuse = False
    for i, y in enumerate((2.55, 1.25, -.05, -1.35, -2.65, -3.95)):
        o = g.box((0, y, CEIL - .11), (2 * x, .13, .22), "beam", .008)
        o["flat"] = "#e7a95b"
        o.visible_shadow = layer >= 5
    o = g.box((0, .6, CEIL - .29), (.17, 2 * abs(BACK_Y), .16), "beam_y", .008)
    o["flat"] = "#d08f43"
    if layer >= 2:                               # skirting and conduit
        g.box((0, BACK_Y - .012, .06), (2 * x, .024, .12), "beam", .003)["flat"] = "#ffffff"
        g.rod((1.37, BACK_Y - .03, 1.2), (1.37, BACK_Y - .03, CEIL), .012, "steel")
        g.box((1.37, BACK_Y - .035, 1.2), (.09, .06, .13), "white", .008)


def window():
    g = Group("window", "#5aa9e6", loc=(-1.72, BACK_Y - .02, 3.0))
    g.box((0, .012, 0), (1.0, .01, .72), "pane", 0)
    for z in (-.38, .38):
        g.box((0, -.01, z), (1.1, .07, .06), "frame")
    for x in (-.52, 0, .52):
        g.box((x, -.01, 0), (.05 if x else .03, .06, .74), "frame")
    g.box((0, -.01, .02), (1.0, .05, .025), "frame")
    g.box((0, -.05, -.42), (1.2, .14, .03), "frame")


def board(text):
    g = Group("board", "#3fae6a", loc=(.28, BACK_Y - .03, 2.22))
    g.box((0, 0, 0), (2.0, .02, .9), "board", 0)
    for z in (-.47, .47):
        g.box((0, -.01, z), (2.08, .045, .06), "plank")
    for x in (-1.01, 1.01):
        g.box((x, -.01, 0), (.06, .045, .9), "plank_z")
    g.box((0, -.05, -.505), (1.5, .08, .015), "plank")
    if text:
        cu = D.curves.new("chalk", "FONT")
        cu.body, cu.size, cu.align_x, cu.align_y, cu.extrude = text.replace("\\n", "\n"), .3, "CENTER", "CENTER", .0008
        o = g.add(cu, "chalk")
        o.location, o.rotation_euler = (0, -.013, 0), (math.pi / 2, 0, 0)
        o["keep"] = True
        bpy.context.view_layer.update()
        o.scale = [min(1, 1.75 / max(o.dimensions.x, .01))] * 3


def bench():
    g = Group("bench", "#f2a541", loc=(-1.35, 2.84, 0))
    for y in (-.2, .0, .2):
        g.box((0, y, .9), (2.3, .195, .06), "plank", .006)
    for x in (-1.05, 1.05):
        for y in (-.24, .24):
            g.box((x, y, .435), (.09, .09, .87), "plank_z", .006)
    g.box((0, -.25, .8), (2.1, .035, .13), "plank")
    g.box((0, 0, .22), (2.1, .5, .03), "plank")
    for x in (-.6, .0, .6):                       # drawers
        g.box((x, -.275, .8), (.5, .02, .1), "plank")
        g.rod((x - .05, -.3, .8), (x + .05, -.3, .8), .008, "iron")
    v = Group("vice", "#5a7fd6", loc=(-.62, 2.68, .93), rot=8)
    v.lathe([(0, 0), (.075, 0), (.075, .02), (.04, .035), (.04, .06), (0, .06)], "blue")
    v.box((0, 0, .09), (.08, .2, .07), "blue", .01)
    for y in (-.13, -.04):
        v.box((0, y, .14), (.15, .035, .09), "blue", .006)
    v.rod((0, -.24, .09), (0, -.1, .09), .013, "steel")
    v.rod((-.08, -.23, .09), (.08, -.23, .09), .007, "steel")


def shelves(layer):
    g = Group("shelves", "#c86bd1", loc=(2.06, 2.92, 0))
    for x in (-.55, .55):
        for y in (-.21, .21):
            g.box((x, y, 1.2), (.04, .04, 2.4), "iron", .003)
    for z in (.18, .72, 1.26, 1.80, 2.36):
        g.box((0, 0, z), (1.12, .46, .03), "plank", .003)
    if layer < 4:
        return
    rnd = random.Random(4)
    c = Group("shelf stuff", "#ffffff", 4, (2.06, 2.92, 0))
    for z in (.195, .735, 1.275, 1.815, 2.375):
        x = -.5
        while x < .36:
            kind = rnd.choice("bbcjtp") if z < 2 else rnd.choice("bbt")
            y = rnd.uniform(-.1, -.03)
            if kind == "b":
                w, h = rnd.uniform(.2, .34), rnd.uniform(.14, .3)
                c.box((x + w / 2, y, z + h / 2), (w, .3, h), rnd.choice(["card", "card", "blue", "iron"]), .006, ("Z", rnd.uniform(-5, 5)))
                c.box((x + w / 2, y - .153, z + h * .55), (w * .45, .004, h * .35), "paper", 0)
            elif kind == "p":                     # paint tins, stacked
                w = .17
                for k in range(rnd.choice([1, 2])):
                    tin(c, (x + .085, y, z + k * .185), .08, .18, rnd.choice(["steel", "white", "green"]))
            elif kind == "c":
                w = .15
                oil_can(c, (x + .07, y, z), rnd.choice(["red", "yellow", "blue"]))
            elif kind == "j":
                w = .13
                for yy in (y - .1, y + .05):
                    c.lathe([(0, 0), (.045, 0), (.05, .01), (.05, .1), (.04, .115), (0, .115)], "handle", (x + .06, yy, z))
                    c.rod((x + .06, yy, z + .11), (x + .06, yy, z + .135), .044, "steel")
            else:
                w = .3
                tool_box(c, (x + .15, y, z), rnd.choice(["red", "blue"]))
            x += w + rnd.uniform(.02, .06)


def tin(g, c, r, h, mat):
    g.lathe([(0, 0), (r, 0), (r + .004, .006), (r, .012), (r, h - .012), (r + .004, h - .006), (r, h), (r - .01, h), (r - .014, h - .008), (0, h - .008)], mat, c)


def oil_can(g, c, mat):
    """Flat one-litre can with a pouring neck and a label."""
    x, y, z = c
    g.box((x, y, z + .11), (.13, .07, .22), mat, .012)
    g.box((x, y - .0365, z + .11), (.1, .002, .11), "paper", 0)
    g.box((x, y - .038, z + .125), (.08, .002, .03), "black", 0)
    g.rod((x + .03, y, z + .215), (x + .03, y, z + .255), .016, "black")


def tool_box(g, c, mat):
    x, y, z = c
    g.box((x, y, z + .07), (.3, .18, .14), mat, .008)
    g.box((x, y, z + .155), (.31, .19, .03), mat, .01)
    g.tube([(x - .07, y, z + .17), (x - .07, y, z + .215), (x + .07, y, z + .215), (x + .07, y, z + .17)], .008, "black")
    for d in (-.09, .09):
        g.box((x + d, y - .096, z + .14), (.03, .006, .045), "steel", .002)


def pegboard(layer):
    X, Z = -1.72, 1.86
    g = Group("tool board", "#ffe27a", loc=(X, BACK_Y - .03, Z))
    g.box((0, 0, 0), (1.72, .02, 1.12), "peg", .003)
    if layer < 2:
        return
    # peg holes as a single mesh of small dark squares
    vs, fs = [], []
    for i in range(33):
        for k in range(21):
            a, b = -.8 + i * .05, -.5 + k * .05
            j = len(vs)
            vs += [(a - .004, -.0106, b - .004), (a + .004, -.0106, b - .004), (a + .004, -.0106, b + .004), (a - .004, -.0106, b + .004)]
            fs.append((j, j + 1, j + 2, j + 3))
    g.mesh(vs, fs, "black")
    if layer < 4:
        return
    t = Group("tools", "#ffffff", 4, (X, BACK_Y - .065, Z))
    y = 0
    for i in range(6):                            # spanners, big to small
        x, s = -.05 + i * .13, 1.25 - i * .12
        z = .44
        ring = [(.022 * s, -.006), (.036 * s, -.006), (.036 * s, .006), (.022 * s, .006)]
        t.lathe(ring, "chrome", (x, y, z), (0, 1, 0), closed=True)
        zz = z - .3 * s
        t.box((x, y, (z - .035 * s + zz) / 2), (.021 * s, .008, z - zz - .035 * s), "chrome", .002)
        for d in (-1, 1):
            t.box((x + d * .021 * s, y, zz - .022 * s), (.017 * s, .012, .055 * s), "chrome", .003, ("Y", d * 14))
        t.box((x, y, zz + .002), (.05 * s, .012, .022 * s), "chrome", .003)
    for i, m in enumerate(["red", "yellow", "blue", "orange", "green"]):   # screwdrivers
        x, s = .0 + i * .1, 1.15 - .1 * i
        t.lathe([(0, 0), (.012, 0), (.019, .015), (.017, .09), (.011, .11), (0, .11)], m, (x, y, -.1), seg=10)
        t.rod((x, y, -.1 - .17 * s), (x, y, -.1), .0055, "chrome")
    # hammer and mallet
    for x, head, r in ((-.72, "iron", .026), (-.52, "rubber", .042)):
        t.rod((x, y, .02), (x, y, .4), .014, "handle", .012)
        t.rod((x - .085, y, .4), (x + .075, y, .4), r, head)
    t.box((-.62, y, .4), (.03, .012, .03), "iron", .003, ("Y", 45))
    # hand saw
    t.mesh([(-.78, 0, -.12), (-.27, 0, -.2), (-.27, 0, -.26), (-.78, 0, -.3), (-.78, .003, -.12), (-.27, .003, -.2), (-.27, .003, -.26), (-.78, .003, -.3)],
           [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6)], "steel")
    t.tube([(-.76, 0, -.11), (-.84, 0, -.13), (-.83, 0, -.22), (-.83, 0, -.31), (-.75, 0, -.3), (-.77, 0, -.2)], .014, "handle", True)
    # pliers
    for x, m in ((.57, "red"), (.73, "blue")):
        for d in (-1, 1):
            t.tube([(x, y, -.17), (x + d * .032, y, -.22), (x + d * .036, y, -.3), (x + d * .02, y, -.37)], .0095, m)
            t.box((x + d * .011, y, -.125), (.02, .014, .08), "steel", .004, ("Y", -d * 5))
        t.rod((x, y - .012, -.17), (x, y + .01, -.17), .019, "steel")
    # tape, coiled cable
    t.lathe([(.035, -.02), (.06, -.02), (.06, .02), (.035, .02)], "yellow", (.12, y, -.45), (0, 1, 0), closed=True)
    t.lathe([(.035, -.02), (.055, -.02), (.055, .02), (.035, .02)], "black", (.27, y, -.45), (0, 1, 0), closed=True)
    for k in range(5):
        t.tube([(-.08 + (.1 + .004 * k) * math.cos(a), -.008 * k, -.38 + (.1 + .005 * k) * math.sin(a))
                for a in [2 * math.pi * j / 10 for j in range(10)]], .006, "orange", True)


def lamp():
    """Everything hangs from a pivot in the ceiling so it can swing."""
    g = Group("lamp", "#ffb000", loc=(.2, -1.45, CEIL - .22), proxy=True)
    L = -1.42
    g.rod((0, 0, L + .1), (0, 0, 0), .007, "black", seg=8)
    g.rod((0, 0, -.03), (0, 0, .0), .05, "black")
    g.rod((0, 0, L + .02), (0, 0, L + .13), .032, "black")
    out = [(.032, .04), (.06, .035), (.11, .0), (.21, -.07), (.285, -.14), (.29, -.15)]
    g.lathe([(r, L + z) for r, z in out], "green", seg=64)
    g.lathe([(r - .004, L + z - .004) for r, z in out], "white", seg=64)
    g.lathe([(.284, L - .154), (.293, L - .154), (.293, L - .146), (.284, L - .146)], "steel", seg=64, closed=True)
    g.lathe([(0, L + .03), (.014, L + .02), (.017, L - .01), (.02, L - .07), (.04, L - .11), (.042, L - .135), (.03, L - .162), (0, L - .174)], "bulb")
    g.objs[-1].visible_shadow = False
    g.bulb_z = L - .135
    return g


def tyres():
    g = Group("tyres", "#5b5f66", loc=(-1.8, .0, 0))
    for k, (x, y) in enumerate([(0, 0), (.03, -.02), (-.02, .02)]):
        tyre(g, .34, .215, (x, y, .11 + k * .218))
    tyre(g, .32, .2, (.02, -.47, .312), (.12, -1, .12))


def jack():
    g = Group("jack", "#e8433f", loc=(-1.12, -2.25, 0), rot=-28)
    for y in (-.13, .13):
        g.box((0, y, .1), (.62, .018, .1), "red", .008)
    for x in (-.27, .27):
        for y in (-.16, .16):
            g.rod((x, y - .02, .045), (x, y + .02, .045), .045 if x < 0 else .035, "iron")
        g.rod((x, -.16, .045), (x, .16, .045), .011, "steel")
    g.box((-.06, 0, .15), (.44, .09, .05), "red", .008, ("Y", 14))
    g.rod((-.25, 0, .2), (-.25, 0, .235), .055, "iron")
    g.rod((-.1, 0, .09), (.24, 0, .09), .04, "steel")
    g.box((.24, 0, .14), (.1, .22, .1), "red", .01)
    g.rod((.26, 0, .16), (.62, 0, .78), .016, "steel")["noproxy"] = True
    g.rod((.56, 0, .675), (.64, 0, .815), .022, "black")["noproxy"] = True


def compressor():
    g = Group("compressor", "#3d7de0", loc=(1.86, -.2, 0), rot=72)
    prof = [(0, -.42), (.1, -.415), (.17, -.38), (.19, -.33), (.19, .33), (.17, .38), (.1, .415), (0, .42)]
    g.lathe(prof, "blue", (0, 0, .33), (1, 0, 0), 48)
    for x in (-.27, .27):
        g.box((x, 0, .1), (.04, .3, .12), "iron")
    for y in (-.2, .2):
        g.rod((-.27, y - .025, .09), (-.27, y + .025, .09), .09, "rubber")
    g.box((0, 0, .54), (.62, .24, .02), "iron")
    g.rod((-.27, 0, .66), (.0, 0, .66), .095, "black")
    for k in range(6):
        g.box((.17, 0, .6 + k * .035), (.16, .17, .012), "steel", .002)
    g.box((.17, 0, .69), (.12, .13, .24), "iron", .008)
    g.lathe([(.02, 0), (.13, 0), (.14, .01), (.14, .03), (.13, .04), (.02, .04)], "black", (.17, -.16, .68), (0, 1, 0))
    g.rod((.38, -.05, .55), (.38, -.05, .64), .01, "chrome")
    g.rod((.38, -.075, .66), (.38, -.045, .66), .035, "white")
    g.tube([(-.42, -.1, .4), (-.56, -.1, .55), (-.56, -.1, .72), (-.56, .1, .72), (-.56, .1, .55), (-.42, .1, .4)], .012, "black")


def foreground():
    w = Group("spare wheel", "#ffffff", 4, (-.76, -3.3, 0), rot=20)
    tyre(w, .29, .2, (0, 0, .1), rim=True)
    b = Group("wheel brace", "#ffffff", 4, (-.05, -3.6, .018), rot=24)
    for a, c in (((-.21, 0, 0), (.21, 0, 0)), ((0, -.21, .004), (0, .21, .004))):
        b.rod(a, c, .009, "chrome")
        for p, o in ((a, c), (c, a)):
            p, o = Vector(p), Vector(o)
            b.rod(p, p + (p - o).normalized() * .05, .016, "chrome", seg=6)
    n = Group("nuts", "#ffffff", 4, (.22, -3.42, 0))
    for x, y in ((0, 0), (.06, .05), (.03, -.07), (-.07, .06)):
        n.lathe([(.007, 0), (.013, 0), (.013, .016), (.007, .016)], "chrome", (x, y, 0), seg=6, closed=True)


def clutter():
    g = Group("bench stuff", "#ffffff", 4, (-1.35, 2.84, .93))
    oil_can(g, (-.02, .02, 0), "yellow")
    oil_can(g, (.15, .06, 0), "red")
    tin(g, (.36, .05, 0), .07, .16, "white")
    for k, d in enumerate((-.03, 0, .035)):
        g.rod((.36 + d, .05, .1), (.36 + d * 2.4, .04, .3), .006, ["handle", "red", "black"][k])
    tool_box(g, (-.78, .0, 0), "red")
    g.lathe([(0, 0), (.036, 0), (.04, .09), (.036, .09), (.033, .01), (0, .01)], "white", (-.42, -.14, 0))
    g.tube([(-.38, -.14, .075), (-.345, -.14, .07), (-.345, -.14, .03), (-.383, -.14, .02)], .005, "white")
    g.box((.62, -.05, .02), (.24, .17, .04), "blue", .003, ("Z", 17))
    g.box((.62, -.05, .05), (.2, .15, .02), "paper", .002, ("Z", 8))
    under = Group("under bench", "#ffffff", 4, (-1.35, 2.84, .235))
    for x, m in ((-.8, "card"), (-.35, "blue"), (.15, "card"), (.65, "iron")):
        under.box((x, -.03, .14), (.38, .36, .28), m, .008)
    f = Group("floor cans", "#ffffff", 4, (1.4, -2.0, 0), rot=-14)
    f.box((0, .05, .16), (.24, .13, .32), "red", .022)       # jerrycan
    f.box((0, -.018, .16), (.15, .01, .2), "red", .02)
    f.tube([(-.07, .05, .31), (-.07, .05, .365), (.04, .05, .365), (.04, .05, .31)], .011, "red")
    f.rod((.085, .05, .3), (.1, .05, .36), .02, "black")
    oil_can(f, (-.24, .0, 0), "yellow")
    tin(f, (-.12, -.22, 0), .075, .1, "steel")
    b = Group("bucket", "#ffffff", 4, (-1.62, -1.15, 0))
    b.lathe([(0, .01), (.1, .01), (.105, 0), (.14, .26), (.147, .262), (.147, .27), (.136, .27), (.1, .02), (0, .02)], "steel")
    b.tube([(-.14, 0, .25), (-.15, -.1, .2), (0, -.19, .15), (.15, -.1, .2), (.14, 0, .25)], .004, "iron")
    # extension lead from the socket, down the wall and across the floor
    e = Group("lead", "#ffffff", 4)
    e.tube([(1.37, 3.13, 1.18), (1.36, 3.08, .7), (1.4, 3.02, .1), (1.42, 2.7, .01), (1.3, 2.0, .01), (1.5, 1.2, .01), (1.35, .4, .01),
            (1.62, -.5, .01), (1.32, -1.2, .01), (1.1, -2.2, .01), (1.35, -2.75, .01), (.95, -3.05, .01), (.62, -2.8, .01), (.8, -2.55, .012)], .0085, "orange")
    e.box((.8, -2.53, .025), (.06, .16, .045), "black", .01, ("Z", -20))
    clock = Group("clock", "#ffffff", 4, (.95, BACK_Y - .02, 3.12))
    clock.rod((0, .01, 0), (0, -.03, 0), .15, "black", seg=48)
    clock.rod((0, -.028, 0), (0, -.033, 0), .135, "white", seg=48)
    for k in range(12):
        a = math.pi * k / 6
        clock.box((.115 * math.sin(a), -.035, .115 * math.cos(a)), (.008, .003, .025), "black", 0, ("Y", 30 * k))
    clock.box((-.018, -.036, .03), (.01, .003, .08), "black", 0, ("Y", -32))
    clock.box((.035, -.037, .035), (.007, .003, .11), "black", 0, ("Y", 45))


def rag():
    """A sheet dropped edge-on by the cloth solver, so its folds are real."""
    g = Group("rag", "#ffffff", 4, (.52, -3.22, 0), rot=35)
    n, s = 44, .46
    vs = []
    for i in range(n + 1):
        for j in range(n + 1):
            u, v = (i / n - .5) * s, j / n * s
            w = noise.noise(Vector((u * 7, v * 7, 3)))
            vs.append((u * (1 - .45 * v / s), .05 * w + .3 * (v - s / 2), .04 + v * .9))
    fs = [(i * (n + 1) + j, (i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1, i * (n + 1) + j + 1) for i in range(n) for j in range(n)]
    o = g.mesh(vs, fs, "cloth", smooth=True)
    ground = g.box((0, 0, -.05), (3, 3, .1), "floor", 0)
    ground.modifiers.new("hit", "COLLISION")
    ground.collision.thickness_outer = .003
    c = o.modifiers.new("cloth", "CLOTH")
    c.settings.quality, c.settings.mass, c.settings.bending_stiffness = 8, .12, .08
    c.collision_settings.use_self_collision = True
    c.collision_settings.self_distance_min = c.collision_settings.distance_min = .003
    sc = bpy.context.scene
    for f in range(1, 61):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        o.evaluated_get(dg)
    done = D.meshes.new_from_object(o.evaluated_get(dg))
    o.modifiers.clear()
    o.data = done
    done.shade_smooth()
    t = o.modifiers.new("thick", "SOLIDIFY")
    t.thickness = .002
    o.modifiers.new("smooth", "SUBSURF").render_levels = 1
    g.objs.remove(ground)
    D.objects.remove(ground)
    sc.frame_set(1)


# --------------------------------------------------------------- the car
def load_car(path, yaw):
    """Import, scale to 4.5 m, stand it on the floor and park it."""
    before = set(D.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in D.objects if o not in before]
    for o in [o for o in new if o.type in {"LIGHT", "CAMERA"}]:
        new.remove(o)
        D.objects.remove(o)
    g = Group("car", "#e2231a")
    for o in new:
        if o.parent is None:
            o.parent = g.root
    root, meshes = g.root, [o for o in new if o.type == "MESH" and not o.hide_render]
    g.objs = meshes
    root.rotation_euler.z = math.radians(yaw)

    def bounds():
        bpy.context.view_layer.update()
        ps = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
        return [min(p[i] for p in ps) for i in range(3)], [max(p[i] for p in ps) for i in range(3)]
    lo, hi = bounds()
    root.scale = [4.5 / (hi[1] - lo[1])] * 3
    lo, hi = bounds()
    root.location = (-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])
    lo, hi = bounds()
    g.size = [hi[i] - lo[i] for i in range(3)]
    park = D.objects.new("park", None)
    bpy.context.scene.collection.objects.link(park)
    root.parent = park
    park.location, park.rotation_euler = (.05, .1, 0), (0, 0, math.radians(CAR_TURN))
    g.park = park
    return g


CAR_TURN = 17


# --------------------------------------------------------- looks per layer
def flat_mat(color):
    m = D.materials.get("flat " + color)
    return m or new_mat("flat " + color, color, .55)


def make_boxes(car):
    """Layer 1: swap every prop for a box of one flat colour."""
    bpy.context.view_layer.update()
    for g in list(Group.all):
        if not g.proxy:
            for o in g.objs:
                o.data.materials.clear()
                o.data.materials.append(flat_mat(o.get("flat", g.color)))
            continue
        if g is car:
            continue
        inv = g.root.matrix_world.inverted()
        ps = [inv @ o.matrix_world @ Vector(c) for o in g.objs if not (o.get("keep") or o.get("noproxy")) for c in o.bound_box]
        lo, hi = ([f(p[i] for p in ps) for i in range(3)] for f in (min, max))
        for o in list(g.objs):
            if not o.get("keep"):
                g.objs.remove(o)
                D.objects.remove(o)
        MAT["_"] = flat_mat(g.color)
        parts = [(lo, hi)]
        if g.root.name == "lamp":                 # a block on a string, not one tall box
            parts = [((lo[0], lo[1], lo[2]), (hi[0], hi[1], lo[2] + .24)), ((-.012, -.012, lo[2] + .24), (.012, .012, 0))]
        for a, b in parts:
            for o in g.objs:                      # chalk text moves to the front of the box
                o.location.y = lo[1] - .002
            g.box([(p + q) / 2 for p, q in zip(a, b)], [q - p for p, q in zip(a, b)], "_", .012)
    for o in car.objs:
        o.hide_render = True
    b = Group("car box", car.color)
    b.root.parent = car.park
    MAT["_"] = flat_mat(car.color)
    x, y, z = car.size
    b.box((0, 0, z * .37), (x * .84, y * .9, z * .44), "_", .03)
    b.box((0, .25, z * .78), (x * .68, y * .42, z * .4), "_", .03)
    MAT["_"] = flat_mat("#33363d")
    for sx in (-1, 1):
        for sy in (-.32, .30):
            b.box((sx * x * .4, y * sy, .31), (.24, .62, .62), "_", .03)


def make_clay():
    """Layer 2: real shapes in one matte grey, a little darker for glass."""
    clay, dark = new_mat("clay", "#b9b5ad", .85), new_mat("dark clay", "#6f6e6b", .5)
    for g in Group.all:
        for o in g.objs:
            if o.get("keep"):
                continue
            for i, m in enumerate(o.data.materials):
                name = m.name.lower() if m else ""
                o.data.materials[i] = dark if any(k in name for k in ("glass", "tire", "rubber", "board", "pane")) else clay


# ------------------------------------------------------------------- light
def light(kind, name, loc, power, color, size=1.0, target=None, hidden=True):
    d = D.lights.new(name, kind)
    d.energy, d.color = power, rgb(color)[:3]
    if kind == "AREA":
        d.shape, d.size = "DISK", size
    elif kind == "SUN":
        d.angle = size
    else:
        d.shadow_soft_size = size
    o = D.objects.new(name, d)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    if target:
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    if hidden:
        o.visible_camera = o.visible_glossy = False
    return o


def lighting(layer, lamp_group, level):
    sc = bpy.context.scene
    w = sc.world = D.worlds.new("world")
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    if layer < 5:
        bg.inputs[0].default_value = rgb("#dfeaf5")
        bg.inputs[1].default_value = {1: 1.2, 2: .8, 3: 1.2, 4: 1.2}[layer]
        light("SUN", "daylight", (0, 0, 9), {1: 4.2, 2: 3.4, 3: 4.5, 4: 4.5}[layer], "#fff1dc", .12, (1.5, 3.2, 0))
        sc.objects["daylight"].location = (-2.2, -5, 9)
        return
    bg.inputs[1].default_value = 0
    lit = Nodes(MAT["bulb"]).bsdf
    lit.inputs["Emission Color"].default_value = rgb("#ffc98a")
    lit.inputs["Emission Strength"].default_value = 90 * level
    if level:
        o = light("POINT", "lamp light", (0, 0, lamp_group.bulb_z), 1000 * level, "#ffcb98", .035)
        o.parent = lamp_group.root
    pane = Nodes(MAT["pane"]).bsdf
    pane.inputs["Emission Color"].default_value = rgb("#4f7fc0")
    pane.inputs["Emission Strength"].default_value = .22
    # Three weak helpers the camera cannot see: moonlight from the window,
    # a floor bounce for the bumper, and a cool rim behind the car.
    light("AREA", "helper moon", (-1.72, 3.05, 3.0), 9, "#7fa8e8", .9, (-.6, -1.5, 0))
    light("AREA", "helper bounce", (.3, -5.6, 1.1), 26, "#ffd2a6", 2.2, (.4, -1.5, .5)).visible_glossy = True
    light("AREA", "helper rim", (1.2, 2.5, 3.4), 16, "#8fb2ea", .8, (.0, .2, .9)).data.spread = math.radians(95)


# ------------------------------------------------------------------ camera
def camera():
    sc = bpy.context.scene
    d = D.cameras.new("cam")
    o = D.objects.new("cam", d)
    sc.collection.objects.link(o)
    sc.camera = o
    d.sensor_fit, d.sensor_width, d.clip_start = "HORIZONTAL", 36, .05
    return o


def place_camera(cam, t):
    """t = 0 is the shared view of layers 1-5, t = 1 the end of the push."""
    t = t * t * (3 - 2 * t)
    a, b = Vector((-.1, -8.1, 1.7)), Vector((.03, -7.5, 1.54))
    cam.location = a.lerp(b, t)
    target = Vector((.02, 0, 1.55)).lerp(Vector((.07, 0, 1.4)), t)
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 62
    cam.data.shift_y = .12


def main():
    a = parse()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    materials(a.layer)
    room(a.layer)
    window()
    board(a.text)
    bench()
    shelves(a.layer)
    pegboard(a.layer)
    hanging = lamp()
    tyres()
    jack()
    compressor()
    if a.layer >= 4:
        clutter()
        foreground()
        rag()
    car = load_car(a.car, a.car_yaw)
    if a.layer == 1:
        make_boxes(car)
    elif a.layer == 2:
        make_clay()
    lighting(a.layer, hanging, a.lamp)
    cam = camera()

    r, c = sc.render, sc.cycles
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y = map(int, a.size.split("x"))
    r.image_settings.file_format = "PNG"
    r.use_persistent_data = True
    c.samples, c.use_adaptive_sampling, c.adaptive_threshold = a.samples, True, .02
    c.use_denoising, c.denoiser = True, "OPENIMAGEDENOISE"
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = 8, 4, 4, 6
    c.sample_clamp_indirect, c.caustics_reflective, c.caustics_refractive = 4, False, False
    if a.layer == 1:                              # plain sRGB keeps the toy colours bright
        sc.view_settings.view_transform, sc.view_settings.exposure = "Standard", -.45
    else:
        sc.view_settings.view_transform, sc.view_settings.look = "AgX", "AgX - Medium High Contrast"
        sc.view_settings.exposure = .25 if a.layer < 5 else .3

    first, last = map(int, a.frames.split("-")) if a.frames else (a.frame, a.frame)
    for f in range(first, last + 1):
        place_camera(cam, f / max(a.length - 1, 1) if a.layer == 6 else 0)
        if a.sway:
            hanging.root.rotation_euler.y = math.radians(5) * math.sin(2 * math.pi * f / 48)
        r.filepath = bpy.path.abspath(a.out % f if "%" in a.out else a.out)
        bpy.ops.render.render(write_still=True)
        print("rendered", r.filepath, flush=True)


if __name__ == "__main__":
    main()
