"""Synchronous WC-01 environment. Only step() advances the authoritative world."""

import copy
from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from build import ROOT, PARTS, HEIGHTS, BINS, COLORS

DT = 0.02
DEFAULT_TASK = "Sort each part into its matching color bin."


def load_model(root):
    """Compile with relative virtual paths so the MJB is independent of checkout location."""
    xml = (root / "scene.xml").read_text(encoding="utf-8")
    assets = {
        name: (root / name).read_bytes()
        for node in ET.fromstring(xml).iter()
        if (name := node.get("file"))
    }
    return mj.MjModel.from_xml_string(xml, assets=assets)


@lru_cache(maxsize=1)
def _baseline():
    return load_model(ROOT)


def pairing(order):
    if len(order) != 3 or set(order) != set(PARTS):
        raise ValueError("Expected a permutation of red, blue, yellow")
    return list(order)


class Workcell:
    def __init__(
        self,
        seed=0,
        *,
        randomize=False,
        count=3,
        speed=0.18,
        timeout=60.0,
        order=PARTS,
        destinations=PARTS,
    ):
        if (
            count not in (1, 2, 3)
            or not 0.05 <= speed <= 0.3
            or not 0.02 <= timeout <= 3600
        ):
            raise ValueError("Expected 1–3 parts, 0.05–0.30 m/s and 0.02–3600 s")
        self.options = dict(
            randomize=randomize,
            count=count,
            speed=speed,
            timeout=timeout,
            order=pairing(order),
            destinations=pairing(destinations),
        )
        self.reset(seed)

    @classmethod
    def restore(cls, config):
        return cls(seed=config["seed"], **config["options"])

    def reset(self, seed=None):
        if seed is None:
            seed = self.config["seed"]
        rng = np.random.default_rng(seed)
        m = self.model = copy.copy(_baseline())
        d = self.data = mj.MjData(m)
        opts = self.options
        self.ticks = 0
        self.reason = None
        self.done = False
        self.count = opts["count"]
        self.order = list(opts["order"])
        self.routes = dict(zip(PARTS, opts["destinations"]))
        self.speed = opts["speed"]
        self.belt = m.geom("belt").id
        self.bounds = np.vstack((m.actuator_ctrlrange, [0.0, 0.30]))
        self.stock = {m.geom(k + "_stock").id: k for k in PARTS}
        self.pads = {
            m.geom(side + "_pad" + n).id: side
            for side in ("left", "right")
            for n in ("1", "2")
        }
        self.floors = {m.geom(k + "_floor").id: k for k in PARTS}
        in_arm = np.zeros(m.nbody, dtype=bool)
        in_arm[m.body("base").id] = True
        for body in range(1, m.nbody):
            in_arm[body] |= in_arm[m.body_parentid[body]]
        self.robot = set(np.flatnonzero(in_arm[m.geom_bodyid]).tolist())
        self.lamps = [m.geom("signal_" + k).id for k in ("red", "amber", "green")]
        self.lamp_colors = m.geom_rgba[self.lamps, :3].copy()
        self.status = -1
        self._signal(1)
        self.items = {
            k: dict(
                held=0,
                picked=False,
                transported=False,
                settled=0,
                placed=False,
                dropped=False,
                max_lift_m=0.0,
                dual_steps=0,
                released=False,
                placed_at_s=None,
            )
            for k in PARTS
        }
        self.collisions = set()
        self.penetration = 0.0
        self.lost = set()
        params = {}
        if opts["randomize"]:
            rng.shuffle(self.order)
            self.speed = float(rng.uniform(0.05, opts["speed"]))
            m.light_diffuse[:] *= rng.uniform(0.86, 1.08, size=(m.nlight, 1))
            m.cam_pos[m.camera("top").id, :2] += rng.uniform(-0.008, 0.008, 2)
            m.dof_damping[:6] *= rng.uniform(0.92, 1.08, 6)
            for k, col in zip(PARTS, COLORS):
                b = m.body(k).id
                ratio = rng.uniform(0.84, 1.16)
                m.body_mass[b] *= ratio
                m.body_inertia[b] *= ratio
                g = m.geom(k + "_stock")
                g.friction[0] *= rng.uniform(0.89, 1.12)
                g.rgba[:3] = np.minimum(1, np.array(col) * rng.uniform(0.88, 1.06))
            mj.mj_setConst(m, d)
        # mj_setConst recomputes this optimization flag from the initially stopped belt.
        m.flg_surfacevel = 1
        mj.mj_resetDataKeyframe(m, d, m.key("ready").id)
        for i, k in enumerate(self.order):
            j = d.joint(k + "_free")
            j.qpos[0] = -0.07 - i * 0.38
            if opts["randomize"]:
                yaw = rng.uniform(-0.08, 0.08)
                j.qpos[:2] += rng.uniform([-0.025, -0.015], [0.025, 0.015])
                j.qpos[3:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            g = m.geom(k + "_stock")
            params[k] = dict(
                pose=j.qpos.tolist(),
                mass_kg=float(m.body_mass[m.body(k).id]),
                friction=float(g.friction[0]),
                rgba=g.rgba.tolist(),
            )
        mj.mj_forward(m, d)
        if d.ncon and np.min(d.contact.dist) < -0.0001:
            raise ValueError("Invalid randomized reset with penetration")
        instruction = (
            DEFAULT_TASK
            if list(opts["destinations"]) == list(PARTS)
            else " ".join(
                f"Place the {k} part in the {v} bin." for k, v in self.routes.items()
            )
        )
        if self.count < 3:
            instruction = f"Process only the first {self.count} part(s). " + instruction
        self.config = dict(
            seed=int(seed),
            instruction=instruction,
            options=copy.deepcopy(opts),
            order=self.order.copy(),
            speed=self.speed,
            parts=params,
            top_xyz=m.cam_pos[m.camera("top").id].tolist(),
            light=m.light_diffuse.tolist(),
            damping=m.dof_damping[:6].tolist(),
        )
        return self.observe(), copy.deepcopy(self.config)

    def _signal(self, index):
        if self.status != index:
            self.model.geom_rgba[self.lamps, :3] = self.lamp_colors * 0.18
            self.model.geom_rgba[self.lamps[index], :3] = self.lamp_colors[index]
            self.status = index

    def abort(self, reason):
        """Stop the controller between actions. Record this as an external stop."""
        self.reason = reason
        self.done = True
        self._signal(0)

    def observe(self):
        d = self.data
        tcp = d.site("tcp")
        width = (
            np.linalg.norm(d.geom("right_pad1").xpos - d.geom("left_pad1").xpos) - 0.008
        )
        return dict(
            joints=d.qpos[:6].copy(),
            velocity=d.qvel[:6].copy(),
            tcp=np.r_[tcp.xpos, tcp.xmat],
            wrench=np.r_[d.sensor("wrist_force").data, d.sensor("wrist_torque").data],
            gripper=np.array(
                [width, d.sensor("left_touch").data[0], d.sensor("right_touch").data[0]]
            ),
            belt=np.array(
                [self.model.geom_surfacevel[self.belt, 0], d.sensor("photoeye").data[0]]
            ),
            last_control=d.ctrl.copy(),
        )

    def ground_truth(self):
        return dict(
            part_poses=np.stack([self.data.joint(k + "_free").qpos for k in PARTS]),
            placed=np.array([self.items[k]["placed"] for k in PARTS]),
        )

    def _contacts(self):
        d = self.data
        touch = {k: set() for k in PARTS}
        support = set()
        if d.ncon:
            self.penetration = max(self.penetration, -float(min(d.contact.dist)))
        for a, b in d.contact.geom.tolist():
            if b in self.stock:
                a, b = b, a
            if a in self.stock:
                k = self.stock[a]
                if b in self.pads:
                    touch[k].add(self.pads[b])
                elif b in self.floors:
                    support.add((k, self.floors[b]))
                elif b not in self.robot:
                    continue
                else:
                    self.collisions.add((a, b))
            elif a in self.robot or b in self.robot:
                self.collisions.add(tuple(sorted((a, b))))
        return touch, support

    def _measure(self, touch, support):
        for k in self.order[: self.count]:
            ix = PARTS.index(k)
            item = self.items[k]
            pos = self.data.body(k).xpos
            velocity = self.data.joint(k + "_free").qvel
            dest = self.routes[k]
            error = np.linalg.norm(pos[:2] - BINS[dest])
            dual = len(touch[k]) == 2
            lift = float(pos[2] - 0.8 - HEIGHTS[ix] / 2)
            item["max_lift_m"] = max(lift, item["max_lift_m"])
            if dual:
                item["dual_steps"] += 1
            item["held"] = item["held"] + 1 if dual and lift > 0.075 else 0
            if item["held"] >= 6:
                item["picked"] = True
            if item["picked"] and dual and lift > 0.075 and error < 0.07:
                item["transported"] = True
            if item["picked"] and not touch[k] and not item["released"]:
                if error < 0.07 and self.data.ctrl[6] < 90 and item["transported"]:
                    item["released"] = True
                elif lift < 0.055:
                    item["dropped"] = True
            if (pos[2] < 0.68 or pos[0] > 0.455 and pos[1] < -0.30) and not item[
                "picked"
            ]:
                self.lost.add(k)
            good = (
                item["released"]
                and not touch[k]
                and (k, dest) in support
                and error < 0.055
                and abs(pos[2] - 0.787 - HEIGHTS[ix] / 2) < 0.004
                and self.data.body(k).xmat[8] > 0.96
                and np.linalg.norm(velocity[:3]) < 0.015
                and np.linalg.norm(velocity[3:]) < 0.25
            )
            item["settled"] = item["settled"] + 1 if good else 0
            item["placed"] = item["settled"] >= 15
            if item["placed"] and item["placed_at_s"] is None:
                item["placed_at_s"] = self.ticks * DT

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode ended. Call reset().")
        a = np.asarray(action, dtype=float)
        if (
            a.shape != (8,)
            or not np.isfinite(a).all()
            or np.any(a < self.bounds[:, 0])
            or np.any(a > self.bounds[:, 1])
        ):
            raise ValueError(
                "Expected 6 arm targets, grip in [0,255], belt in [0,0.30]"
            )
        m, d = self.model, self.data
        m.geom_surfacevel[self.belt, 0] = a[7]
        self._signal(2 if a[7] else 1)
        d.ctrl[:] = a[:7]
        for _ in range(10):
            mj.mj_step(m, d)
            touch, support = self._contacts()
        if (
            np.any(d.warning.number)
            or not np.isfinite(d.qpos).all()
            or not np.isfinite(d.qvel).all()
        ):
            raise FloatingPointError("Invalid dynamics or MuJoCo warning")
        self.ticks += 1
        mj.mj_forward(m, d)
        self._measure(touch, support)
        if self.collisions:
            self.reason = "unexpected_collision"
        elif self.lost:
            self.reason = "missed_part"
        elif any(i["dropped"] for i in self.items.values()):
            self.reason = "dropped_part"
        elif sum(i["placed"] for i in self.items.values()) == self.count:
            self.reason = "success"
        terminated = self.reason is not None
        truncated = not terminated and self.ticks * DT >= self.options["timeout"]
        if truncated:
            self.reason = "timeout"
        self.done = terminated or truncated
        if self.done:
            self._signal(2 if self.reason == "success" else 0)
        reward = float(self.reason == "success") - float(
            terminated and self.reason != "success"
        )
        return self.observe(), reward, terminated, truncated, {"reason": self.reason}
