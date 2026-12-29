"""Watch a scripted run or jog WC-01 from a terminal. On macOS use mjpython."""

import argparse
import copy
import json
import os
import select
import sys
import termios
import time
import tty
from contextlib import contextmanager, nullcontext

import mujoco as mj
import mujoco.viewer
import numpy as np

from motion import Arm
from workcell import DT, Workcell


HELP = """Type in the launching terminal. Mouse input only affects the display.
a/d  -/+X    s/w  -/+Y    f/e  -/+Z    (10 mm per press, tool pointing down)
1-6  select joint    j/k  -/+2 degrees    g/o  grip/open    [/]  -/+10 grip units
b    toggle belt    -/+  speed    The belt stops at each new photoeye detection.
i    show readings    r  reset    h  help"""
COMMON = "v  change camera    p  pause/resume    q  quit"
MOVES = {
    "a": (0, -1),
    "d": (0, 1),
    "s": (1, -1),
    "w": (1, 1),
    "f": (2, -1),
    "e": (2, 1),
}


@contextmanager
def terminal(demo):
    """Keep Ctrl+C active and restore the original terminal even on viewer errors."""
    if not sys.stdin.isatty():
        if not demo:
            raise ValueError(
                "Manual control needs a TTY. Try mjpython teleop.py --demo."
            )
        yield lambda: ""
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)

    def read():
        if not select.select([fd], [], [], 0)[0]:
            return ""
        keys = os.read(fd, 64)
        return keys.decode("ascii", errors="ignore") if keys else "q"

    try:
        tty.setcbreak(fd)
        yield read
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


class Jog:
    """Absolute setpoints, jog limits and beam detection for manual control."""

    def __init__(self, env):
        self.arm = Arm(env.model)
        self.joint = 0
        self.target = env.data.qpos[:6].copy()
        self.command = self.target.copy()
        self.grip = 0.0
        self.running = False
        self.blocked = False
        self.speed = env.speed

    def handle(self, key):
        if key in MOVES:
            # Use the last requested pose so several keystrokes add up accurately.
            self.arm.hold(self.target)
            xyz = self.arm.d.site("tcp").xpos.copy()
            axis, sign = MOVES[key]
            xyz[axis] += 0.01 * sign
            try:
                self.target = self.arm.ik(xyz, start=self.target)
            except ValueError as error:
                print(error)
        elif key in "123456":
            self.joint = int(key) - 1
            print("Jogging", self.arm.m.joint(self.joint).name)
        elif key in "jk":
            i = self.joint
            angle = self.target[i] + np.deg2rad(2 if key == "k" else -2)
            self.target[i] = np.clip(angle, *self.arm.limits[i])
        elif key in "go":
            self.grip = 148.0 if key == "g" else 0.0
        elif key in "[]":
            self.grip = np.clip(self.grip + (10 if key == "]" else -10), 0.0, 255.0)
        elif key == "b":
            self.running = not self.running
            print("Belt running" if self.running else "Belt stopped")
        elif key in "-+=":
            self.speed = np.clip(
                self.speed + (-0.01 if key == "-" else 0.01), 0.05, 0.30
            )
            print(f"Belt setting {self.speed:.2f} m/s")
        elif key == "h":
            print(HELP, COMMON, sep="\n")

    def action(self, obs):
        detected = 0 < obs["belt"][1] < 0.33
        if detected and not self.blocked and self.running:
            self.running = False
            print("Photoeye triggered. Belt stopped.")
        self.blocked = detected
        # Rate limit the synchronized move, including a return to the down pose.
        delta = self.target - self.command
        self.command += delta / max(1.0, np.max(np.abs(delta)) / (1.2 * DT))
        ctrl = np.clip(self.arm.hold(self.command), *self.arm.limits.T)
        return np.r_[ctrl, self.grip, self.speed if self.running else 0.0]


class ExitViewer(Exception):
    """The user quit, or the window closed during a demo."""


class Display:
    """Use an independent display model so passive GUI actions stay out of physics."""

    def __init__(self, env):
        self.env = env
        self.model = copy.copy(env.model)
        self.data = mj.MjData(self.model)
        self.cameras = ("global", "hero", "top", "wrist", "side", "free")
        self.index = 0
        self.paused = False
        self.copy_state()

    def copy_state(self):
        self.model.geom_rgba[:] = self.env.model.geom_rgba
        mj.mj_copyData(self.data, self.model, self.env.data)

    def camera(self):
        with self.viewer.lock():
            cam = self.viewer.cam
            name = self.cameras[self.index]
            if name == "free":
                mj.mjv_defaultFreeCamera(self.model, cam)
            else:
                cam.type = mj.mjtCamera.mjCAMERA_FIXED
                cam.fixedcamid = self.model.camera(name).id

    def frame(self, read, jog=None):
        """Wait through pauses without calling env.step or advancing a script."""
        while self.viewer.is_running():
            start = time.monotonic()
            for key in read():
                if key == "q":
                    raise ExitViewer
                if key == "p":
                    self.paused = not self.paused
                    print("Paused" if self.paused else "Resumed")
                elif key == "v":
                    self.index = (self.index + 1) % len(self.cameras)
                    self.camera()
                elif jog is not None:
                    if key == "r":
                        self.env.reset()
                        jog = Jog(self.env)
                        self.paused = False
                        print("Reset. Belt stopped.")
                    elif key == "i":
                        obs = self.env.observe()
                        for name in ("joints", "tcp", "gripper", "belt"):
                            print(name, np.round(obs[name], 4))
                    elif not self.env.done:
                        jog.handle(key)
            with self.viewer.lock():
                self.copy_state()
            self.viewer.sync()
            time.sleep(max(0.0, DT - (time.monotonic() - start)))
            if not self.paused and (jog is None or not self.env.done):
                return jog
        raise ExitViewer

    def launch(self, demo=False, vision=False):
        with (
            terminal(demo) as read,
            mujoco.viewer.launch_passive(
                self.model, self.data, show_left_ui=False, show_right_ui=False
            ) as self.viewer,
        ):
            self.camera()
            print(COMMON if demo else HELP + "\n" + COMMON, flush=True)
            if demo:
                from run import demo as play
                from recording import Cameras

                def on_step(action, obs, reward, terminated, truncated):
                    self.frame(read)

                with Cameras(self.env.model) if vision else nullcontext() as cameras:
                    result = play(self.env, on_step, cameras)
                print(json.dumps(result, indent=2, allow_nan=False))
                return
            jog = Jog(self.env)
            while True:
                jog = self.frame(read, jog)
                _, _, terminated, truncated, info = self.env.step(
                    jog.action(self.env.observe())
                )
                if terminated or truncated:
                    print(
                        f"Episode ended ({info['reason']}). Press r to reset or q to quit."
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo", action="store_true", help="watch the reference controller"
    )
    parser.add_argument(
        "--vision", action="store_true", help="watch RGB sorting with randomized stock"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        Display(Workcell(seed=args.seed, randomize=args.vision, timeout=600.0)).launch(
            args.demo or args.vision, args.vision
        )
    except (ExitViewer, KeyboardInterrupt):
        print("Viewer closed.")
