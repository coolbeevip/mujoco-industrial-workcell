"""Visual-only factory shell. The workcell builder supplies the collision shapes."""

from math import cos, pi, sin
from xml.etree.ElementTree import SubElement


def _numbers(values):
    return " ".join(f"{value:.7g}" for value in values)


def _lighting(root, world, asset):
    if root.find("statistic") is None:
        SubElement(root, "statistic", center="0 0 .85", extent="3.5")
    visual = root.find("visual")
    if visual is None:
        visual = SubElement(root, "visual")
    settings = {
        "global": dict(
            offwidth="1280", offheight="960", azimuth="124", elevation="-24"
        ),
        "quality": dict(shadowsize="2048", offsamples="4"),
        "map": dict(znear=".002", zfar="20", shadowscale="1.3", shadowclip="1.6"),
        "headlight": dict(
            ambient=".33 .35 .39", diffuse=".28 .29 .31", specular=".12 .12 .12"
        ),
    }
    for tag, attributes in settings.items():
        if visual.find(tag) is None:
            SubElement(visual, tag, **attributes)
    SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        width="256",
        height="1536",
        rgb1=".28 .46 .67",
        rgb2=".83 .88 .93",
    )
    SubElement(
        world,
        "light",
        name="factory_key",
        type="directional",
        pos="1 -2 4",
        dir="-.29 .4 -1",
        diffuse=".57 .54 .48",
        specular=".43 .4 .38",
        castshadow="true",
    )
    SubElement(
        world,
        "light",
        name="factory_fill",
        type="directional",
        pos="-2 1 3",
        dir=".65 -.42 -1",
        diffuse=".24 .3 .36",
        specular=".22 .24 .27",
        castshadow="false",
    )


class _Workshop:
    def __init__(self, world, asset):
        self.world = world
        self.asset = asset
        # RGB, specular strength, emissive fraction.
        finishes = {
            "paint": ("1 .68 .025", 0.28, 0),
            "mark": (".96 .74 .14", 0.08, 0),
            "orange": (".94 .22 .04", 0.15, 0),
            "ink": (".042 .067 .095", 0.18, 0),
            "mesh": (".066 .086 .099", 0.08, 0),
            "plinth": (".10 .15 .20", 0.24, 0),
            "steel": (".36 .44 .50", 0.54, 0),
            "alloy": (".63 .71 .74", 0.52, 0),
            "white": (".83 .87 .87", 0.23, 0),
            "porcelain": (".93 .96 .95", 0.12, 0.03),
            "blue": (".025 .30 .48", 0.27, 0),
            "teal": (".027 .48 .57", 0.29, 0),
            "glass": (".51 .69 .77", 0.16, 0.22),
            "wall": (".42 .51 .56", 0.04, 0),
            "lamp": (".77 .98 1", 0.11, 0.72),
            "screen": (".026 .095 .145", 0.23, 0.08),
            "indicator": (".01 .82 .88", 0.16, 0.46),
            "stop": (".82 .035 .022", 0.28, 0),
        }
        for name, (color, specular, emission) in finishes.items():
            SubElement(
                asset,
                "material",
                name="fx_" + name,
                rgba=color + " 1",
                specular=str(specular),
                shininess=".45",
                emission=str(emission),
            )

    def geom(self, kind, pos, color, **kwargs):
        if color:
            kwargs["material"] = "fx_" + color
        SubElement(
            self.world,
            "geom",
            type=kind,
            pos=_numbers(pos),
            group="2",
            contype="0",
            conaffinity="0",
            density="0",
            **kwargs,
        )

    def box(self, pos, dims, color, **kwargs):
        self.geom("box", pos, color, size=_numbers(v / 2 for v in dims), **kwargs)

    def disc(self, pos, radius, height, color, **kwargs):
        self.geom("cylinder", pos, color, size=_numbers((radius, height / 2)), **kwargs)

    def millwork(self, name, bars):
        """Batch disjoint rectangular bars in one visual mesh for repeated patterns."""
        vertices, faces = [], []
        for x, y, z, w, d, h in bars:
            start = len(vertices) // 3
            for k in (-1, 1):
                for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                    vertices.extend((x + i * w / 2, y + j * d / 2, z + k * h / 2))
            for a, b, c, e in [
                (3, 2, 1, 0),
                (4, 5, 6, 7),
                (0, 1, 5, 4),
                (1, 2, 6, 5),
                (2, 3, 7, 6),
                (3, 0, 4, 7),
            ]:
                faces.extend(start + index for index in (a, b, c, a, c, e))
        SubElement(
            self.asset,
            "mesh",
            name=name,
            vertex=_numbers(vertices),
            face=" ".join(map(str, faces)),
        )

    def floor(self):
        SubElement(
            self.asset,
            "texture",
            type="2d",
            name="fx_epoxy",
            width="256",
            height="256",
            builtin="checker",
            rgb1=".405 .45 .48",
            rgb2=".39 .435 .46",
        )
        SubElement(
            self.asset,
            "material",
            name="fx_slab",
            texture="fx_epoxy",
            texrepeat=".5 .5",
            texuniform="true",
            specular=".21",
            shininess=".16",
            reflectance=".055",
        )
        self.geom("plane", (0, 0, 0), "slab", size="8 8 .5", name="factory_floor")
        for side in (-1, 1):
            self.box((1.56 * side, 0, 0.0006), (0.059, 3.18, 0.001), "mark")
            self.box((0, 1.56 * side, 0.0006), (3.06, 0.059, 0.001), "mark")
            self.box((side * 2.54, 0, 0.0006), (0.043, 12, 0.001), "white")
        for i in range(10):
            for side in (-1, 1):
                self.box(
                    (side * (0.66 + i * 0.081), -1.434, 0.0006),
                    (0.044, 0.155, 0.001),
                    "mark",
                    quat=_numbers((cos(0.31), 0, 0, -side * sin(0.31))),
                )
        for x in (-1.33, 1.33):
            self.box((x, -0.96, 0.0006), (0.042, 0.39, 0.001), "white")
            self.box((x * 0.9248, -1.134, 0.0006), (0.16, 0.042, 0.001), "white")

    def bench(self):
        self.box(
            (0.22, 0.165, 0.7525), (0.92, 0.80, 0.045), "alloy", name="factory_bench"
        )
        self.box((0.22, 0.165, 0.728), (0.907, 0.787, 0.006), "ink")
        self.disc((0, 0, 0.7845), 0.131, 0.019, "steel")
        self.disc((0, 0, 0.797), 0.128, 0.006, "alloy")
        for i in range(8):
            angle = i * pi / 4 + pi / 8
            self.disc(
                (0.108 * cos(angle), 0.108 * sin(angle), 0.8015), 0.006, 0.003, "ink"
            )
        # Extrusions have two slot reveals per exposed face and adjustable feet.
        for sx in (-1, 1):
            x = 0.22 + sx * 0.401
            for sy in (-1, 1):
                y = 0.165 + sy * 0.341
                self.disc((x, y, 0.015), 0.056, 0.03, "ink")
                self.disc((x, y, 0.046), 0.017, 0.04, "steel")
                self.box((x, y, 0.074), (0.082, 0.082, 0.02), "plinth")
                self.box((x, y, 0.405), (0.08, 0.08, 0.64), "alloy")
                for sign in (-1, 1):
                    self.box(
                        (x + 0.02 * sign, y + sy * 0.04, 0.405),
                        (0.007, 0.001, 0.64),
                        "steel",
                    )
                    self.box(
                        (x + sx * 0.04, y + 0.02 * sign, 0.405),
                        (0.001, 0.007, 0.64),
                        "steel",
                    )
                self.disc((x, y, 0.7755), 0.0065, 0.001, "steel")
            for z in (0.184, 0.684):
                self.box((x, 0.165, z), (0.079, 0.602, 0.08), "alloy")
                self.box((0.22, 0.165 + sx * 0.341, z), (0.722, 0.079, 0.08), "alloy")
                for off in (-0.02, 0.02):
                    self.box(
                        (x + sx * 0.04, 0.165, z + off), (0.002, 0.602, 0.006), "steel"
                    )
                    self.box(
                        (0.22, 0.165 + sx * 0.381, z + off),
                        (0.722, 0.002, 0.006),
                        "steel",
                    )
        self.box((0.22, 0.165, 0.428), (0.758, 0.612, 0.431), "plinth")
        self.box((0.602, 0.165, 0.428), (0.009, 0.589, 0.405), "steel")
        for i in range(11):
            self.box((0.607, 0.165, 0.278 + i * 0.012), (0.003, 0.39, 0.006), "ink")
        self.box((0.612, 0.165, 0.559), (0.013, 0.155, 0.019), "ink")
        self.box((0.62, 0.165, 0.559), (0.003, 0.139, 0.01), "alloy")
        # Flexible control loom routed below the rear edge of the bench.
        for line, color in enumerate(("ink", "blue", "ink")):
            path = [
                (x, 0.474 + i * 0.022 + 0.021 * line, z + line * 0.018)
                for i, (x, z) in enumerate(
                    (
                        (0.577, 0.601),
                        (0.638, 0.578),
                        (0.681, 0.459),
                        (0.708, 0.351),
                        (0.748, 0.309),
                        (0.779, 0.306),
                    )
                )
            ]
            for start, end in zip(path, path[1:]):
                SubElement(
                    self.world,
                    "geom",
                    type="capsule",
                    fromto=_numbers((*start, *end)),
                    size=".008",
                    material="fx_" + color,
                    group="2",
                    contype="0",
                    conaffinity="0",
                    density="0",
                )

    def signage(self):
        # A fabricated workstation marker with stencil lettering on the rear fence.
        self.box((-0.975, 1.254, 1.544), (0.778, 0.02, 0.238), "alloy")
        self.box((-0.975, 1.24, 1.544), (0.765, 0.011, 0.225), "ink")
        self.box((-0.728, 1.231, 1.544), (0.192, 0.007, 0.176), "blue")
        for i in range(3):
            self.box(
                (-1.298 + i * 0.033, 1.23, 1.545),
                (0.019, 0.008, 0.112),
                "paint",
                quat=_numbers((cos(0.145), 0, sin(0.145), 0)),
            )
        # Seven-segment stencil. Dimensions are given as full widths and heights.
        bars = [
            (0, 0.048, 0.061, 0.014),
            (0.024, 0.023, 0.013, 0.039),
            (0.024, -0.023, 0.013, 0.039),
            (0, -0.048, 0.061, 0.014),
            (-0.024, -0.023, 0.013, 0.039),
            (-0.024, 0.023, 0.013, 0.039),
            (0, 0, 0.061, 0.014),
        ]
        text = [
            (-1.137, "0345"),
            (-1.049, "03456"),
            (-0.961, "345"),
            (-0.873, "345"),
            (-0.764, "012345"),
            (-0.711, "12"),
        ]
        letters = []
        for x, segments in text:
            for segment in segments:
                dx, z, w, h = bars[int(segment)]
                letters.append((x + dx, -0.004, z, w, 0.007, h))
        self.millwork("fx_cell_01", letters)
        self.geom("mesh", (0, 1.225, 1.544), "porcelain", mesh="fx_cell_01")
        for x in (-1.341, -0.608):
            for z in (1.454, 1.634):
                self.disc(
                    (x, 1.233, z),
                    0.0055,
                    0.006,
                    "alloy",
                    quat=".70710678 .70710678 0 0",
                )
        # Entry hazard placard on the infeed side, facing the operator.
        self.box((-1.429, -0.77, 1.314), (0.02, 0.258, 0.244), "white")
        self.box((-1.414, -0.77, 1.314), (0.012, 0.238, 0.224), "paint")
        self.box((-1.405, -0.77, 1.25), (0.007, 0.18, 0.014), "ink")
        for side in (-1, 1):
            self.box(
                (-1.405, -0.77 + side * 0.043, 1.319),
                (0.007, 0.014, 0.169),
                "ink",
                quat=_numbers((cos(0.264), side * sin(0.264), 0, 0)),
            )
        self.box((-1.402, -0.77, 1.32), (0.007, 0.015, 0.058), "ink")
        self.box((-1.402, -0.77, 1.274), (0.007, 0.015, 0.013), "ink")

    def fence(self):
        # Two layers of welded wire, with a pitch of about 55 by 80 mm.
        panels = [
            (-1.46, 1.28, 0.97, 3, 0),
            (-1.46, -1.17, 2.45 / 3, 3, 1),
            (1.45, 0.48, 0.80, 1, 1),
        ]
        posts = set()
        for index, (x, y, width, count, lateral) in enumerate(panels):
            dx, dy = (0, 1) if lateral else (1, 0)
            rotation = "0.70710678 0 0 0.70710678" if lateral else "1 0 0 0"
            mesh = f"fx_wire_{index}"
            span = width - 0.082
            n = round(span / 0.055)
            wires = [
                ((i / n - 0.5) * span, 0.00165, 0, 0.0032, 0.0032, 1.64)
                for i in range(1, n)
            ]
            wires.extend(
                (0, -0.00165, (i - 10) * 0.082, span, 0.0032, 0.0032)
                for i in range(1, 20)
            )
            self.millwork(mesh, wires)
            for i in range(count + 1):
                posts.add((round(x + dx * i * width, 5), round(y + dy * i * width, 5)))
            for i in range(count):
                cx, cy = x + dx * (i + 0.5) * width, y + dy * (i + 0.5) * width
                self.geom("mesh", (cx, cy, 0.973), "mesh", mesh=mesh, quat=rotation)
                for sign in (-1, 1):
                    self.box(
                        (cx, cy, 0.973 + sign * 0.827),
                        (width - 0.048, 0.029, 0.033),
                        "ink",
                        quat=rotation,
                    )
                    self.box(
                        (
                            cx + dx * sign * (span / 2 + 0.007),
                            cy + dy * sign * (span / 2 + 0.007),
                            0.973,
                        ),
                        (0.017, 0.026, 1.63),
                        "ink",
                        quat=rotation,
                    )
        for x, y in sorted(posts):
            self.box((x, y, 0.016), (0.124, 0.124, 0.032), "plinth")
            self.box((x, y, 0.948), (0.056, 0.056, 1.832), "paint")
            self.box((x, y, 1.872), (0.061, 0.061, 0.016), "ink")
            for z in (0.148, 1.801):
                self.box((x, y, z), (0.059, 0.059, 0.056), "plinth")

    def cabinet(self):
        x, y = 0.97, 0.78
        self.box((x, y, 0.058), (0.475, 0.402, 0.116), "plinth")
        self.box((x, y, 0.766), (0.49, 0.41, 1.30), "white", name="factory_plc")
        self.box((x, y, 1.427), (0.497, 0.417, 0.022), "alloy")
        self.box((x, 0.572, 0.768), (0.458, 0.008, 1.258), "ink")
        self.box((x, 0.563, 0.768), (0.448, 0.012, 1.248), "white")
        for z in (0.274, 0.759, 1.29):
            self.box((0.739, 0.565, z), (0.017, 0.021, 0.065), "steel")
        # HMI fascia, trend display, process bars and operator switches.
        self.box((x, 0.55, 1.16), (0.387, 0.024, 0.286), "plinth")
        self.box((x, 0.536, 1.164), (0.338, 0.007, 0.222), "screen")
        self.box((x, 0.531, 1.247), (0.316, 0.003, 0.022), "teal")
        for i, width in enumerate((0.13, 0.068, 0.149, 0.11)):
            z = 1.205 - 0.039 * i
            self.box((0.916, 0.53, z), (0.18, 0.003, 0.016), "plinth")
            self.box((0.826 + width / 2, 0.528, z), (width, 0.002, 0.016), "indicator")
            self.box(
                (1.082, 0.53, z), (0.062, 0.003, 0.016), "white" if i != 2 else "orange"
            )
        front = dict(quat=".70710678 .70710678 0 0")
        for i, color in enumerate(("indicator", "blue", "ink", "stop")):
            button = 0.82 + 0.093 * i
            last = i == 3
            self.disc(
                (button, 0.55, 0.934),
                0.044 if last else 0.026,
                0.015,
                "paint" if last else "steel",
                **front,
            )
            self.disc(
                (button, 0.535, 0.934), 0.031 if last else 0.019, 0.02, color, **front
            )
        self.box((1.162, 0.54, 0.686), (0.018, 0.036, 0.146), "plinth")
        self.box((0.924, 0.554, 0.313), (0.309, 0.016, 0.199), "alloy")
        for i in range(10):
            self.box((0.924, 0.544, 0.235 + i * 0.017), (0.282, 0.007, 0.008), "plinth")
        # Hazard placard.
        self.box((0.902, 0.554, 0.684), (0.148, 0.008, 0.144), "paint")
        self.box((0.902, 0.548, 0.706), (0.017, 0.006, 0.055), "ink")
        self.disc((0.902, 0.548, 0.651), 0.009, 0.006, "ink", **front)
        for elevation in (0.32, 1.19):
            self.box((1.221, 0.78, elevation), (0.019, 0.246, 0.215), "alloy")
            for i in range(11):
                self.box(
                    (1.232, 0.78, elevation - 0.08 + i * 0.016),
                    (0.007, 0.218, 0.008),
                    "steel",
                )
        self.disc((1.109, y, 1.449), 0.05, 0.023, "plinth")
        self.disc((1.109, y, 1.515), 0.015, 0.13, "steel")
        for i, (name, rgba) in enumerate(
            [
                ("green", ".03 1 .45 1"),
                ("amber", ".48 .24 .02 1"),
                ("red", ".47 .04 .025 1"),
            ]
        ):
            self.disc(
                (1.109, y, 1.614 + 0.083 * i),
                0.04,
                0.07,
                None,
                name="signal_" + name,
                rgba=rgba,
            )
        for i in range(4):
            self.disc((1.109, y, 1.572 + 0.083 * i), 0.043, 0.014, "ink")

    def hall(self):
        self.box((0, 3.67, 2.48), (13, 0.15, 5), "wall")
        self.box((-4.77, 0, 2.48), (0.15, 8, 5), "wall")
        self.box((0, 3.57, 0.548), (12, 0.065, 1.096), "plinth")
        self.box((0, 3.523, 1.091), (12, 0.048, 0.045), "teal")
        for i in range(5):
            x = -4.44 + 2.05 * i
            self.box((x, 3.41, 2.3), (0.194, 0.327, 4.6), "steel")
            self.box((x, 3.24, 2.3), (0.117, 0.02, 4.6), "plinth")
            self.box((x, 3.405, 0.334), (0.231, 0.369, 0.668), "paint")
            self.box((x + 1.025, 3.531, 2.22), (1.73, 0.082, 1.774), "plinth")
            self.box((x + 1.025, 3.475, 2.22), (1.63, 0.038, 1.671), "glass")
            for offset in (-0.408, 0, 0.408):
                self.box(
                    (x + 1.025 + offset, 3.442, 2.22), (0.029, 0.04, 1.681), "steel"
                )
            for z in (1.948, 2.492):
                self.box((x + 1.025, 3.442, z), (1.67, 0.04, 0.029), "steel")
        for i, color in enumerate(("steel", "blue", "steel")):
            self.disc(
                (0, 3.09, 3.31 + 0.157 * i),
                0.054,
                11,
                color,
                quat=".70710678 0 .70710678 0",
            )
        for i in range(4):
            y = 2.6 - i * 1.56
            self.box((-4.43, y, 2.28), (0.43, 0.17, 4.56), "steel")
            self.box((0, y, 4.013), (10, 0.172, 0.244), "plinth")
            self.box((0, y, 3.858), (7.8, 0.158, 0.068), "white")
            self.box((0, y, 3.82), (7.53, 0.12, 0.021), "lamp")
        # The neighboring aisle has utility pipes, rolled steel shelves and totes.
        for j, color in enumerate(("ink", "blue", "steel")):
            self.disc(
                (-4.087, 0, 1.841 + j * 0.128),
                0.046,
                7.5,
                color,
                quat=".70710678 .70710678 0 0",
            )
        for x in (-3.936, -3.316):
            for y in (-0.92, 0.643, 2.205):
                self.box((x, y, 1.002), (0.072, 0.072, 2.004), "blue")
        for z in (0.119, 0.724, 1.329):
            self.box((-3.63, 0.643, z), (0.63, 3.13, 0.079), "orange")
            for j in range(6):
                if (j in (0, 3) and z > 1) or (z < 0.6 and j == 1):
                    continue
                y = -0.65 + j * 0.51
                self.box((-3.63, y, z + 0.201), (0.55, 0.439, 0.322), "plinth")
                self.box((-3.63, y, z + 0.371), (0.574, 0.451, 0.034), "steel")
                self.box((-3.352, y, z + 0.245), (0.012, 0.194, 0.043), "ink")
                self.box((-3.35, y, z + 0.147), (0.013, 0.118, 0.071), "white")


def decorate(root, world):
    """Populate a workcell with presentation geometry in visibility group two."""
    asset = SubElement(root, "asset")
    _lighting(root, world, asset)
    workshop = _Workshop(world, asset)
    workshop.floor()
    workshop.bench()
    workshop.fence()
    workshop.signage()
    workshop.cabinet()
    workshop.hall()
