"""Run a stop-and-pick policy against the WC-01 environment."""

import argparse
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import time

import numpy as np

from build import PARTS, BINS, BELT_Y, BEAM_X
from motion import Arm, PARK
from recording import Cameras, Recorder, replay
from workcell import Workcell, DT


class DetectionError(ValueError):
    pass


def locate(rgb, camera_xyz, fovy):
    """Detect the dominant stock color in the calibrated stop zone using RGB only."""
    h, w = rgb.shape[:2]
    x, y, z = camera_xyz
    scale = (z - 0.853) * 2 * np.tan(np.deg2rad(fovy) / 2) / h
    v, u = np.ogrid[:h, :w]
    X, Y = x + (u - (w - 1) / 2) * scale, y - (v - (h - 1) / 2) * scale
    roi = (np.abs(X - BEAM_X) < 0.085) & (np.abs(Y - BELT_Y) < 0.085)
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    masks = [
        roi & (r > 85) & (r > g * 2.0) & (r > b * 2),
        roi & (b > 75) & (b > 1.7 * r) & (b > 1.6 * g),
        roi & (r > 80) & (g > 60) & (r > b * 2) & (g > b * 2) & (g > 0.50 * r),
    ]
    index = int(np.argmax([m.sum() for m in masks]))
    rows, cols = np.where(masks[index])
    if len(rows) < 15:
        raise DetectionError("No stock detected in the top camera stop zone")
    return PARTS[index], [float(X[0, cols].mean()), float(Y[rows, 0].mean())]


class EndCycle(Exception):
    pass


class Script:
    def __init__(self, env, on_step, cameras=None, probe=False):
        self.env = env
        self.arm = Arm(env.model)
        self.q = env.data.qpos[:6].copy()
        self.callback = on_step
        self.cameras = cameras
        self.probe = probe
        self.obs = env.observe()
        self.grip = 0.0
        self.attempts = []
        self.phase = "ready"

    def tick(self, servo, speed=0.0):
        action = np.r_[servo, self.grip, speed]
        obs, r, term, trunc, _ = self.env.step(action)
        self.obs = obs
        if self.callback:
            self.callback(action, obs, r, term, trunc)
        if term or trunc:
            raise EndCycle

    def hold(self, n, speed=0.0):
        cmd = self.arm.hold(self.q)
        for _ in range(n):
            self.tick(cmd, speed)

    def go(self, xyz, seconds):
        target = self.arm.ik(xyz, self.q)
        start = self.q.copy()
        n = max(round(seconds / DT), int(np.max(abs(target - start)) * 58))
        for i in range(1, n + 1):
            u = i / n
            delta = target - start
            self.q = start + delta * (u**3 * (10 - 15 * u + 6 * u * u))
            velocity = delta * (30 * u * u * (1 - u) ** 2 / (n * DT))
            self.tick(self.arm.hold(self.q) + 0.19 * velocity)
        self.hold(9)

    def vertical(self, xy, z0, z1, seconds):
        # Joint interpolation bows sideways. Keep the open pads clear on descent.
        n = round(seconds / DT)
        for i in range(1, n + 1):
            u = i / n
            z = z0 + (z1 - z0) * u**3 * (10 - 15 * u + 6 * u * u)
            target = self.arm.ik([*xy, z], self.q)
            velocity = (target - self.q) / DT
            self.q = target
            self.tick(self.arm.hold(self.q) + 0.19 * velocity)
        self.hold(9)

    def find(self, index):
        if self.cameras is None:
            # Fixture baseline uses known feed order and nominal gate geometry.
            k = self.env.order[index]
            return k, [BEAM_X - (0.031, 0.024, 0.027)[PARTS.index(k)] + 0.0035, BELT_Y]
        cam = self.env.model.camera("top")
        return locate(self.cameras.rgb(self.env.data, "top"), cam.pos, cam.fovy[0])

    def cycle(self):
        for index in range(self.env.count):
            self.phase = "feed"
            while not 0 < self.obs["belt"][1] < 0.33:
                self.hold(1, self.env.speed)
            self.hold(12)
            for attempt in range(2):
                self.phase = "localize"
                try:
                    name, xy = self.find(index)
                except DetectionError:
                    self.env.abort("detection_failed")
                    return
                if self.probe and not index and not attempt:
                    xy[0] += 0.085
                log = dict(part=name, xy=xy, attempt=attempt + 1, contact=False)
                self.attempts.append(log)
                self.phase = "approach"
                self.go([*xy, 1.061], 0.84)
                self.vertical(xy, 1.061, 0.825, 1.0)
                self.hold(18)
                self.phase = "grasp"
                self.grip = 149.0
                self.hold(32)
                width, left, right = self.obs["gripper"]
                log.update(width_m=float(width), forces_N=[float(left), float(right)])
                if min(left, right) > 0.4 and width > 0.026:
                    log["contact"] = True
                    break
                self.grip = 0.0
                self.hold(26)
                self.vertical(xy, 0.825, 1.061, 0.88)
                self.go(PARK, 0.82)
            else:
                self.env.abort("grip_failed")
                return
            self.phase = "lift"
            self.vertical(xy, 0.825, 1.064, 1.1)
            self.phase = "transfer"
            dest = BINS[self.env.routes[name]]
            self.go([*dest, 1.064], 1.45)
            self.phase = "lower"
            self.vertical(dest, 1.064, 0.824, 1.0)
            self.hold(15)
            self.phase = "release"
            self.grip = 0.0
            self.hold(37)
            self.phase = "return"
            self.vertical(dest, 0.824, 1.064, 0.94)
            self.go(PARK, 0.95)
        self.env.abort("placement_not_verified")


def metrics(env, attempts, phase):
    rows = []
    for name in env.order[: env.count]:
        d = env.data.body(name)
        dest = env.routes[name]
        yaw = np.arctan2(d.xmat[3], d.xmat[0])
        period = dict(red=np.pi, yellow=np.pi / 3, blue=0)[name]
        item = env.items[name].copy()
        item.update(
            part=name,
            bin=dest,
            error_mm=float(np.linalg.norm(d.xpos[:2] - BINS[dest]) * 1000),
            yaw_error_deg=float(
                np.rad2deg(abs((yaw + period / 2) % period - period / 2))
            )
            if period
            else None,
        )
        rows.append(item)
    placed = sum(i["placed"] for i in rows)
    retries = [a for a in attempts if a["attempt"] > 1]

    def label(g):
        geom = env.model.geom(g)
        return geom.name or env.model.body(geom.bodyid[0]).name

    return dict(
        seed=env.config["seed"],
        success=env.reason == "success",
        reason=env.reason,
        phase=phase,
        seconds=env.ticks * DT,
        placed=placed,
        parts=rows,
        attempts=attempts,
        retries=len(retries),
        recovered=sum(env.items[a["part"]]["placed"] for a in retries),
        collisions=[[label(a), label(b)] for a, b in sorted(env.collisions)],
        max_penetration_mm=env.penetration * 1000,
        misses=len(env.lost),
    )


def demo(env, on_step=None, cameras=None, probe=False):
    script = Script(env, on_step, cameras, probe)
    try:
        script.cycle()
    except EndCycle:
        pass
    return metrics(env, script.attempts, script.phase)


def external(env, spec, callback, cameras):
    """Create one policy per episode. No model, evaluator or object labels cross this API."""
    module, factory = spec.split(":", 1)
    policy = getattr(importlib.import_module(module), factory)()
    while not env.done:
        images = {name: cameras.rgb(env.data, name).copy() for name in cameras.names}
        a = np.array(
            policy(env.config["instruction"], env.observe(), images),
            dtype=float,
            copy=True,
        )
        obs, r, t, tr, _ = env.step(a)
        callback(a, obs, r, t, tr)
    return metrics(env, [], "external")


def summary(results):
    items = [item for r in results for item in r["parts"]]
    placed = [item for item in items if item["placed"]]
    picked = sum(i["picked"] for i in items)
    elapsed = sum(r["seconds"] for r in results)
    retries = sum(r["retries"] for r in results)

    def ratio(a, b):
        return a / b if b else None

    def mean(v):
        return float(np.mean(v)) if v else None

    return dict(
        episodes=len(results),
        parts=len(items),
        placed=len(placed),
        pick_rate=picked / len(items),
        place_rate=ratio(len(placed), picked),
        task_rate=sum(r["success"] for r in results) / len(results),
        cycle_seconds=ratio(elapsed, len(placed)),
        throughput_per_hour=3600 * len(placed) / elapsed,
        mean_error_mm=mean([i["error_mm"] for i in placed]),
        mean_yaw_error_deg=mean(
            [i["yaw_error_deg"] for i in placed if i["yaw_error_deg"] is not None]
        ),
        drop_rate=ratio(sum(i["dropped"] for i in items), picked),
        collision_rate=sum(bool(r["collisions"]) for r in results) / len(results),
        retries=retries,
        recovery_rate=ratio(sum(r["recovered"] for r in results), retries),
        miss_rate=sum(r["misses"] for r in results) / len(items),
    )


def run_episode(args, spec, seed, path):
    env = Workcell(
        seed,
        randomize=args.randomize,
        count=args.count,
        speed=args.speed,
        timeout=args.timeout,
        order=args.order.split(","),
        destinations=args.destinations.split(","),
    )
    env.config.update(policy=spec, probe=args.probe)
    render = spec != "fixture" or args.images
    with Cameras(env.model) if render else nullcontext() as cameras:
        rec = Recorder(env, path, cameras if args.images else None, args.stride)
        if spec in ("fixture", "vision"):
            result = demo(
                env, rec.append, cameras if spec == "vision" else None, args.probe
            )
        else:
            result = external(env, spec, rec.append, cameras)
        rec.finish(result)
    if not result["success"] and args.failure_video and not args.images:
        replay(path, Workcell.restore, record_to=path / "failure", stride=args.stride)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        action="append",
        help="vision (default), fixture, or module:factory. Repeat to compare.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--speed",
        type=float,
        default=0.18,
        help="Belt speed in m/s, upper bound when randomized",
    )
    parser.add_argument("--count", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument(
        "--order", default="red,blue,yellow", help="Feed order before randomization"
    )
    parser.add_argument(
        "--destinations",
        default="red,blue,yellow",
        help="Destination colors for red, blue, yellow respectively",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Offset the first grasp by 85 mm to exercise re-detection",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--images", action="store_true", help="Save calibrated frames, labels and video"
    )
    parser.add_argument(
        "--stride", type=int, default=25, help="Control samples per image set"
    )
    parser.add_argument(
        "--failure-video", action="store_true", help="Render failed episodes on replay"
    )
    parser.add_argument(
        "--replay", type=Path, help="Episode directory with metadata.json"
    )
    args = parser.parse_args()
    if args.episodes < 1 or args.stride < 1:
        parser.error("episodes and stride must be positive")
    root = args.output or Path("runs") / str(time.time_ns())
    if args.replay:
        print(
            json.dumps(
                replay(
                    args.replay,
                    Workcell.restore,
                    record_to=root if args.images else None,
                    stride=args.stride,
                ),
                indent=2,
            )
        )
        return 0
    specs = args.policy or ["vision"]
    if len(set(specs)) != len(specs):
        parser.error("Duplicate policy")
    if any(p not in ("vision", "fixture") and ":" not in p for p in specs):
        parser.error("Use vision, fixture or module:factory")
    report = {}
    for i, spec in enumerate(specs):
        results = []
        for seed in range(args.seed, args.seed + args.episodes):
            path = root / f"policy-{i}" / f"seed-{seed}"
            result = run_episode(args, spec, seed, path)
            results.append(result)
            print(
                f"{spec} {seed} {result['reason']} ({result['placed']}/{args.count}) {path}",
                flush=True,
            )
        report[spec] = dict(metrics=summary(results), results=results)
        (root / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(report[spec]["metrics"], indent=2))
    return 0 if all(v["metrics"]["task_rate"] == 1 for v in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
