"""Mount the Menagerie Robotiq 2F-85 on the UR5e wrist flange."""

from pathlib import Path
from xml.etree import ElementTree as ET


VENDOR = Path(__file__).resolve().parent / "vendor"


def _model(directory, filename):
    model = ET.parse(VENDOR / directory / filename).getroot()
    for mesh in model.findall("asset/mesh"):
        mesh.set("file", f"vendor/{directory}/assets/{mesh.get('file')}")
    return model


def assemble(root, world):
    """Add the six arm drives, coupled gripper and tool sensors to an MJCF tree."""
    arm = _model("universal_robots_ur5e", "ur5e.xml")
    hand = _model("robotiq_2f85", "2f85.xml")
    compiler = arm.find("compiler")
    del compiler.attrib["meshdir"]
    root.append(compiler)
    # Both models use 'visual', 'collision', 'black' and 'base' in shared namespaces.
    for node in hand.iter():
        for attr in ("class", "material", "body1", "body2", "name"):
            if node.get(attr) in {"visual", "collision", "black", "base"}:
                node.set(attr, "rq_" + node.get(attr))
    base = arm.find("worldbody/body")
    base.set("pos", "0 0 .8")
    world.append(base)
    wrist = base.find(".//body[@name='wrist_3_link']")
    flange = wrist.find("site[@name='attachment_site']")
    adapter = ET.SubElement(
        wrist,
        "body",
        name="flange_adapter",
        pos=flange.get("pos"),
        quat=flange.get("quat"),
    )
    adapter.append(hand.find("worldbody/body"))
    ET.SubElement(adapter, "site", name="ft_site", size=".002", group="5")
    tool = adapter.find(".//body[@name='rq_base']")
    tool.find("site[@name='pinch']").set("name", "tcp")
    ET.SubElement(
        tool,
        "camera",
        name="wrist",
        pos=".065 0 .044",
        xyaxes="0 1 0 .101 0 .065",
        fovy="65",
    )
    for tag in ("default", "asset", "actuator", "contact", "tendon", "equality"):
        section = ET.SubElement(root, tag)
        section.extend(arm.findall(tag + "/*"))
        section.extend(hand.findall(tag + "/*"))
    sensors = ET.SubElement(root, "sensor")
    for tag in ("force", "torque"):
        ET.SubElement(sensors, tag, name="wrist_" + tag, site="ft_site")
    for side in ("left", "right"):
        pad = tool.find(f".//body[@name='{side}_pad']")
        name = side + "_touch"
        ET.SubElement(
            pad,
            "site",
            name=name,
            type="box",
            pos="0 -.0026 .01875",
            size=".012 .005 .019",
            group="5",
            rgba="0 0 0 0",
        )
        ET.SubElement(sensors, "touch", name=name, site=name)
