"""Build the portable WC-01 stop-and-pick workcell. Dimensions are in metres."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
PARTS = ("red", "blue", "yellow")
BINS = {name: (0.455, y) for name, y in zip(PARTS, (-0.104, 0.139, 0.382))}
HEIGHTS = (0.052, 0.058, 0.048)
BELT_Y = -0.48
BEAM_X = 0.164
COLORS = ((0.94, 0.068, 0.034), (0.025, 0.27, 0.98), (1, 0.69, 0.012))
INK, AL, DARK, GOLD = (
    (0.045, 0.096, 0.13),
    (0.61, 0.68, 0.71),
    (0.026, 0.037, 0.044),
    (1, 0.57, 0.028),
)


def vec(a):
    return " ".join(f"{x:.10g}" for x in a)


def geom(parent, name, pos, size, color, kind="box", *, solid=False, **attrs):
    params = dict(pos=vec(pos), size=vec(size), type=kind, rgba=vec((*color, 1)))
    if name:
        params["name"] = name
    if not solid:
        params.update(contype="0", conaffinity="0", group="2", density="0")
    return ET.SubElement(parent, "geom", **(params | attrs))


def proxy(world, name, pos, size, kind="box"):
    return geom(
        world, name, pos, size, INK, kind, solid=True, rgba="0 0 0 0", group="3"
    )


def conveyor(world):
    def box(p, s, c):
        return geom(world, None, p, s, c)

    y = BELT_Y
    geom(
        world,
        "belt",
        (-0.35, y, 0.783),
        (0.90, 0.20, 0.017),
        (0.085, 0.165, 0.170),
        solid=True,
        surfacevel="0 0 0",
        friction="1.1 .002 .0001",
        solref=".006 1",
    )
    box((-0.35, y, 0.706), (0.885, 0.187, 0.056), INK)
    for side in (-1, 1):
        edge = y + side * 0.21
        geom(
            world,
            f"rail_{side}",
            (-0.35, edge, 0.753),
            (0.918, 0.009, 0.066),
            AL,
            solid=True,
        )
        for z in (0.715, 0.755, 0.792):
            box((-0.35, edge + side * 0.010, z), (0.915, 0.0016, 0.004), DARK)
        box((-0.35, edge, 0.82), (0.918, 0.009, 0.002), INK)
        for x in np.linspace(-1.2, 0.5, 11):
            geom(
                world,
                None,
                (x, edge + side * 0.011, 0.736),
                (0.008, 0.003),
                INK,
                "cylinder",
                quat=".7071 .7071 0 0",
            )
        for x in (-1.11, -0.39, 0.42):
            leg = y + side * 0.165
            geom(world, None, (x, leg, 0.36), (0.026, 0.026, 0.33), AL, solid=True)
            for i in (-1, 1):
                box(
                    (x + i * 0.012, leg + side * 0.026, 0.36),
                    (0.003, 0.001, 0.318),
                    INK,
                )
            box((x, leg, 0.041), (0.031, 0.031, 0.018), INK)
            geom(world, None, (x, leg, 0.013), (0.042, 0.013), DARK, "cylinder")
            box((x, leg, 0.615), (0.034, 0.034, 0.045), INK)
            box((x, leg, 0.64), (0.0345, 0.0345, 0.006), GOLD)
            if side == 1:
                box((x, y, 0.17), (0.022, 0.163, 0.022), AL)
        box((-0.345, y + side * 0.165, 0.216), (0.79, 0.02, 0.021), AL)
        for x in (-1.218, 0.518):
            if side == 1:
                geom(
                    world,
                    None,
                    (x, y, 0.744),
                    (0.054, 0.20),
                    AL,
                    "cylinder",
                    quat=".7071 .7071 0 0",
                )
            for k, (radius, color) in enumerate(
                ((0.046, INK), (0.031, AL), (0.015, DARK))
            ):
                geom(
                    world,
                    None,
                    (x, edge + side * (0.012 + 0.005 * k), 0.743),
                    (radius, 0.004),
                    color,
                    "cylinder",
                    quat=".7071 .7071 0 0",
                )
        for x in np.arange(-1.2, 0.53, 0.10):
            box(
                (x, y + side * 0.185, 0.8002),
                (0.012, 0.003, 0.0002),
                (0.54, 0.72, 0.72),
            )
        box((BEAM_X, edge, 0.832), (0.019, 0.013, 0.036), INK)
        box((BEAM_X, edge, 0.867), (0.012, 0.009, 0.002), (0.06, 0.94, 0.64))
    for x in (-1.0, -0.86, -0.72):
        for side in (-1, 1):
            geom(
                world,
                None,
                (x, y - 0.221, 0.738),
                (0.008, 0.001, 0.021),
                GOLD,
                euler=vec((0, side * 0.58, 0)),
            )
    for k in range(9):
        box((-1.09 + 0.019 * k, y - 0.287, 0.697), (0.007, 0.064, 0.052), INK)
    geom(
        world,
        "drive",
        (-1.017, y - 0.287, 0.697),
        (0.056, 0.078),
        AL,
        "cylinder",
        solid=True,
        quat=".7071 .7071 0 0",
    )
    geom(
        world,
        None,
        (-1.017, y - 0.374, 0.697),
        (0.052, 0.014),
        GOLD,
        "cylinder",
        quat=".7071 .7071 0 0",
    )
    geom(world, "end_stop", (0.52, y, 0.829), (0.012, 0.20, 0.029), GOLD, solid=True)
    for i in range(8):
        geom(
            world,
            None,
            (0.507, y - 0.177 + 0.05 * i, 0.829),
            (0.001, 0.012, 0.03),
            INK,
            euler="-.35 0 0",
        )
    ET.SubElement(
        world,
        "site",
        name="gate",
        pos=vec((BEAM_X, y - 0.197, 0.824)),
        zaxis="0 1 0",
        size=".001",
        rgba="0 0 0 0",
    )


def storage(world):
    for idx, (name, (x, y)) in enumerate(BINS.items()):
        tint = tuple(0.72 * t for t in COLORS[idx])
        geom(
            world,
            name + "_floor",
            (x, y, 0.781),
            (0.15, 0.1, 0.006),
            INK,
            solid=True,
            solref=".004 1",
            solimp=".97 .99 .001",
        )
        for s in (-1, 1):
            for axis in ("x", "y"):
                p = (x + s * 0.145, y) if axis == "x" else (x, y + s * 0.095)
                size = (0.005, 0.10) if axis == "x" else (0.14, 0.005)
                geom(
                    world,
                    f"{name}_{axis}_{s}",
                    (*p, 0.841),
                    (*size, 0.054),
                    tint,
                    solid=True,
                )
                geom(
                    world,
                    None,
                    (*p, 0.891),
                    (size[0] + 0.003, size[1] + 0.003, 0.005),
                    COLORS[idx],
                )
            for off in (-0.098, -0.068, 0.068, 0.098):
                geom(
                    world,
                    None,
                    (x + off, y + s * 0.102, 0.838),
                    (0.003, 0.003, 0.046),
                    tint,
                )
            geom(world, None, (x + s * 0.151, y, 0.842), (0.002, 0.057, 0.018), INK)
            for n in range(idx + 1):
                geom(
                    world,
                    None,
                    (x + s * 0.154, y + 0.018 * (n - idx * 0.5), 0.842),
                    (0.0015, 0.005, 0.010),
                    (0.97, 0.98, 0.91),
                )
            geom(world, None, (x, y + s * 0.102, 0.841), (0.047, 0.002, 0.014), INK)
    proxy(world, "bench", (0.22, 0.165, 0.7525), (0.46, 0.4, 0.0225))
    proxy(world, "mount", (0, 0, 0.7875), (0.131, 0.0125), "cylinder")
    proxy(world, "cabinet", (0.97, 0.76, 0.72), (0.245, 0.228, 0.72))
    proxy(world, "lamp", (1.109, 0.78, 1.64), (0.045, 0.20), "cylinder")
    proxy(world, "rear_guard", (0, 1.28, 0.965), (1.46, 0.022, 0.915))
    proxy(world, "left_guard", (-1.46, 0.055, 0.965), (0.022, 1.225, 0.915))
    proxy(world, "right_guard", (1.45, 0.88, 0.965), (0.022, 0.4, 0.915))
    proxy(world, "ground", (0, 0, 0), (3, 3, 0.1), "plane")


def parts(root, world):
    asset = ET.SubElement(root, "asset")
    vertices = [
        [0.027 * np.cos(a), 0.027 * np.sin(a), z]
        for z in (-0.024, 0.024)
        for a in np.arange(6) * np.pi / 3
    ]
    ET.SubElement(asset, "mesh", name="hex_stock", vertex=vec(np.ravel(vertices)))
    for i, name in enumerate(PARTS):
        body = ET.SubElement(
            world,
            "body",
            name=name,
            pos=vec((-0.07 - i * 0.38, BELT_Y, 0.8002 + HEIGHTS[i] / 2)),
        )
        ET.SubElement(body, "freejoint", name=name + "_free")
        kind = ("box", "cylinder", "mesh")[i]
        dim = ((0.031, 0.023, 0.026), (0.024, 0.029), (0.01,))[i]
        g = geom(
            body,
            name + "_stock",
            (0, 0, 0),
            dim,
            COLORS[i],
            kind,
            solid=True,
            mass=(".090", ".112", ".076")[i],
            condim="4",
            friction=(".95 .003 .0001", "1.02 .003 .0001", "1.1 .003 .0001")[i],
            solref=".006 1",
            solimp=".95 .99 .001",
        )
        if i == 2:
            del g.attrib["size"]
            g.set("mesh", "hex_stock")
        if i == 0:
            for j in range(5):
                geom(
                    body,
                    None,
                    (0.003 * j - 0.006, 0, 0.0261),
                    (0.0008, 0.008, 0.0001),
                    INK,
                )
        else:
            geom(
                body,
                None,
                (0, 0, HEIGHTS[i] / 2 + 0.0001),
                (0.010, 0.00012),
                AL,
                "cylinder",
            )
            geom(
                body,
                None,
                (0, 0, HEIGHTS[i] / 2 + 0.00025),
                (0.006, 0.0001),
                INK,
                "cylinder",
            )


def camera(world, name, eye, target, fovy):
    z = np.subtract(eye, target)
    z = z / np.linalg.norm(z)
    x = np.cross([0, 0, 1], z) if z[2] < 0.9999 else np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    ET.SubElement(
        world,
        "camera",
        name=name,
        pos=vec(eye),
        xyaxes=vec([*x, *np.cross(z, x)]),
        fovy=str(fovy),
    )


def cameras(world):
    camera(world, "global", (1.05, -3.25, 2.36), (-0.08, -0.04, 0.89), 40)
    camera(world, "hero", (0.59, -2.47, 2.17), (-0.04, -0.09, 1.012), 41)
    camera(world, "top", (0.14, -0.35, 2), (0.14, -0.35, 0.8), 65)
    camera(world, "side", (-0.28, -2.55, 1.15), (-0.05, -0.12, 0.97), 36)
    camera(world, "debug", (-1.15, -1.65, 2.45), (0, -0.15, 0.8), 48)


def build():
    from robot import assemble
    from factory import decorate

    root = ET.Element("mujoco", model="WC-01 | Vision sorting")
    world = ET.SubElement(root, "worldbody")
    assemble(root, world)
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.attrib.update(
        timestep=".002", integrator="implicitfast", cone="elliptic", impratio="10"
    )
    decorate(root, world)
    ET.SubElement(root.find("visual"), "rgba", rangefinder="0 0 0 0")
    conveyor(world)
    storage(world)
    cameras(world)
    parts(root, world)
    sensors = ET.SubElement(root, "sensor")
    ET.SubElement(sensors, "rangefinder", name="photoeye", site="gate", cutoff=".40")
    xml = ROOT / "scene.xml"
    ET.indent(root)
    ET.ElementTree(root).write(xml, encoding="unicode")
    return root, xml


if __name__ == "__main__":
    from motion import Arm, PARK

    root, path = build()
    m = mj.MjModel.from_xml_path(str(path))
    arm = Arm(m)
    q = m.qpos0.copy()
    q[:6] = arm.ik(PARK)
    key = ET.SubElement(root, "keyframe")
    ET.SubElement(
        key, "key", name="ready", qpos=vec(q), ctrl=vec([*arm.hold(q[:6]), 0])
    )
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode")
    m = mj.MjModel.from_xml_path(str(path))
    print(
        f"{path.name} built with {m.njnt} joints, {m.ngeom} geoms and {m.ncam} cameras."
    )
