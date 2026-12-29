"""Render a 3x real-time review video directly from a recorded action sequence."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from recording import Cameras, replay
from workcell import Workcell


def render(path):
    replay(path, Workcell.restore)
    meta = json.loads((path / "metadata.json").read_text())
    env = Workcell.restore(meta["config"])
    with np.load(path / "trajectory.npz") as src:
        actions = src["action"]
    args = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-framerate",
        "30",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-n",
        str(path / "review.mp4"),
    ]
    with (
        Cameras(env.model, 1280, 720) as cam,
        subprocess.Popen(args, stdin=subprocess.PIPE) as pipe,
    ):
        for i, a in enumerate(actions):
            env.step(a)
            if i % 5:
                continue
            rgb = cam.rgb(env.data, "hero")
            pipe.stdin.write(rgb.tobytes())
            if i == 0:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        "1280x720",
                        "-i",
                        "-",
                        "-frames:v",
                        "1",
                        "-y",
                        str(path / "hero.png"),
                    ],
                    input=rgb.tobytes(),
                    check=True,
                )
    if pipe.returncode:
        raise subprocess.CalledProcessError(pipe.returncode, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    render(parser.parse_args().episode)
