"""Calibrated workcell images, aligned transitions and deterministic action replay."""

import hashlib
import json
import platform
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np


class Cameras:
    """One renderer per environment. Only rgb() is needed for visual inference."""

    names = ("global", "top", "wrist", "side")

    def __init__(self, model, width=320, height=240):
        self.model = model
        self.width, self.height = width, height
        self._snapshot = mujoco.MjData(model)
        self._options = mujoco.MjvOption()
        self._options.sitegroup[:] = 0
        self._options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        self._renderer = mujoco.Renderer(model, height=height, width=width)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._renderer.close()

    def _sync(self, data):
        # mj_step may leave the derived poses one integration step behind.
        mujoco.mj_copyData(self._snapshot, self.model, data)
        mujoco.mj_fwdPosition(self.model, self._snapshot)

    def rgb(self, data, name):
        self._sync(data)
        self._renderer.update_scene(self._snapshot, name, self._options)
        return self._renderer.render()

    def _calibration(self, name):
        i = self.model.camera(name).id
        if self.model.cam_projection[i] or self.model.cam_sensorsize[i].any():
            raise ValueError("Calibration requires a centered perspective fovy camera")
        focal = 0.5 * self.height / np.tan(np.deg2rad(self.model.cam_fovy[i]) / 2)
        K = np.array(
            [
                [focal, 0, (self.width - 1) / 2],
                [0, focal, (self.height - 1) / 2],
                [0, 0, 1],
            ]
        )
        pose = np.eye(4)
        pose[:3, :3] = self._snapshot.cam_xmat[i].reshape(3, 3) @ np.diag([1, -1, -1])
        pose[:3, 3] = self._snapshot.cam_xpos[i]
        return K, pose

    def capture(self, data):
        """Return synchronized RGB, optical-axis depth in metres and object labels."""
        self._sync(data)
        views = {}
        renderer = self._renderer
        for name in self.names:
            renderer.update_scene(self._snapshot, name, self._options)
            K, pose = self._calibration(name)
            rgb = renderer.render()
            try:
                renderer.enable_depth_rendering()
                depth = renderer.render()
                renderer.enable_segmentation_rendering()
                labels = renderer.render()
            finally:
                renderer.disable_segmentation_rendering()
                renderer.disable_depth_rendering()
            views[name] = dict(
                rgb=rgb, depth=depth, segmentation=labels, K=K, camera_to_world=pose
            )
        return views


def _model_hash(model):
    """Include compiled meshes, materials and the sampled initial model parameters."""
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=buffer)
    return hashlib.sha256(buffer).hexdigest()


def _source_hashes():
    root = Path(__file__).resolve().parent
    files = [
        *root.glob("*.py"),
        *root.glob("*.xml"),
        *root.glob("vendor/*/source.json"),
    ]
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
    }


def _verify_initial_model(metadata, env):
    """Match portable MJBs strictly. Validate the sources of path-bound v1 runs."""
    version = metadata["schema_version"]
    if version not in (1, 2):
        raise ValueError("Unknown recording schema")
    if _model_hash(env.model) == metadata["initial_mjb_sha256"]:
        return "compiled"
    if version != 1 or metadata["versions"]["mujoco"] != mujoco.__version__:
        raise ValueError("Replay model differs from the recorded initial model")

    # Old binaries contain absolute mesh paths. Require identical XML, asset
    # manifests, actual vendor files and all sampled physical parameters.
    root = Path(__file__).resolve().parent
    recorded = metadata["source_sha256"]
    sources = _source_hashes()
    for name in ("scene.xml", "vendor/robotiq_2f85/source.json",
                 "vendor/universal_robots_ur5e/source.json"):
        if sources.get(name) != recorded.get(name) or name not in sources:
            raise ValueError(f"Legacy replay dependency differs: {name}")
        if name.endswith("source.json"):
            manifest = root / name
            for rel, digest in json.loads(manifest.read_text())["sha256"].items():
                if hashlib.sha256((manifest.parent / rel).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Legacy replay asset differs: {rel}")
    for key in ("seed", "options", "parts", "order", "speed", "top_xyz", "light", "damping"):
        if env.config[key] != metadata["config"][key]:
            raise ValueError(f"Legacy reset differs: {key}")
    return "legacy_sources"


def _integration_state(env):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(env.model, spec))
    mujoco.mj_getState(env.model, env.data, state, spec)
    return state


def _observation(obs):
    if isinstance(obs, dict):
        return {f"obs.{name}": value for name, value in obs.items()}
    return {"obs.state": obs}


def _push(series, fields):
    for key, value in fields.items():
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError(f"Expected numeric array for {key}")
        series.setdefault(key, []).append(array.copy())


def _video(directory, steps, cameras, fps):
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{cameras.width}x{cameras.height}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(directory / "global.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for step in steps:
            with np.load(directory / "frames" / f"{step:06d}.npz") as view:
                proc.stdin.write(view["global.rgb"].tobytes())
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


class Recorder:
    """Start at reset. Action i takes observation i to observation i+1."""

    def __init__(self, env, directory, cameras=None, stride=10):
        self.env = env
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=True)
        if any(self.path.iterdir()):
            raise FileExistsError(f"Choose an empty recording directory: {self.path}")
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("Frame stride must be a positive number of steps")
        self.cameras = cameras
        self.stride = stride
        self.frames = []
        self.series = {}
        self.labels = {}
        self.config = dict(env.config)
        self.model_hash = _model_hash(env.model)
        self.source_hashes = _source_hashes()
        if cameras is not None:
            if cameras.model is not env.model:
                raise ValueError("Camera and environment must use the same model")
            (self.path / "frames").mkdir()
            (self.path / "labels").mkdir()
        self._observe(env.observe())
        self._frame(0)

    def _observe(self, obs):
        _push(self.series, {"time": self.env.data.time, **_observation(obs)})
        _push(
            self.labels,
            {
                **self.env.ground_truth(),
                "integration_state": _integration_state(self.env),
                "qpos": self.env.data.qpos,
                "qvel": self.env.data.qvel,
            },
        )

    def _frame(self, step):
        if self.cameras is None or (self.frames and self.frames[-1] == step):
            return
        views = self.cameras.capture(self.env.data)
        images, labels = {}, {}
        for name, view in views.items():
            for field, value in view.items():
                target = labels if field == "segmentation" else images
                target[f"{name}.{field}"] = value
        for subdir, data in (("frames", images), ("labels", labels)):
            np.savez_compressed(self.path / subdir / f"{step:06d}.npz", **data)
        self.frames.append(step)

    def append(self, action, obs, reward, terminated, truncated):
        _push(
            self.series,
            {
                "action": action,
                "ctrl": self.env.data.ctrl,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
            },
        )
        self._observe(obs)
        step = len(self.series["action"])
        if step % self.stride == 0:
            self._frame(step)

    def finish(self, result):
        steps = len(self.series.get("action", ()))
        if not steps:
            raise ValueError("Recording contains no transitions")
        self._frame(steps)
        np.savez_compressed(self.path / "trajectory.npz", **self.series)
        np.savez_compressed(self.path / "privileged.npz", **self.labels)
        dt = (self.series["time"][-1] - self.series["time"][0]) / steps
        metadata = {
            "schema_version": 2,
            "config": self.config,
            "result": result,
            "versions": {
                "mujoco": mujoco.__version__,
                "numpy": np.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
            "initial_mjb_sha256": self.model_hash,
            "source_sha256": self.source_hashes,
            "physics_dt_s": self.env.model.opt.timestep,
            "control_dt_s": float(dt),
            "steps": steps,
            "external_stop": not (
                self.series["terminated"][-1] or self.series["truncated"][-1]
            ),
            "alignment": "action[i] leads from observation[i] to observation[i+1]",
            "frame_steps": self.frames,
            "lerobot_mapping": {
                "action": "action",
                "observation.state": sorted(
                    k for k in self.series if k.startswith("obs.")
                ),
                "next.reward": "reward",
                "next.done": "terminated OR truncated OR final externally stopped step",
                "task": "config.instruction",
                "timestamp": "time - time[0]",
            },
        }
        if self.cameras is not None:
            metadata["cameras"] = {
                "names": self.cameras.names,
                "width": self.cameras.width,
                "height": self.cameras.height,
                "stride": self.stride,
                "calibration": "K uses integer pixel centers, camera_to_world uses right/down/forward axes",
                "depth": "float32 optical-axis distance in metres",
                "segmentation": "MuJoCo object ID and type, background [-1, -1]",
                "geom_names": [
                    self.env.model.geom(i).name for i in range(self.env.model.ngeom)
                ],
            }
            for name in self.cameras.names:
                metadata["lerobot_mapping"][f"observation.images.{name}"] = (
                    f"{name}.rgb"
                )
        (self.path / "metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if self.cameras is not None and shutil.which("ffmpeg"):
            _video(self.path, self.frames, self.cameras, 1 / (dt * self.stride))
            if not result.get("success", False):
                shutil.copyfile(self.path / "global.mp4", self.path / "failure.mp4")
        return metadata


def iter_lerobot_frames(directory):
    """Yield aligned feature dictionaries for a LeRobot writer, excluding labels."""
    path = Path(directory)
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if "cameras" in meta and meta["cameras"]["stride"] != 1:
        raise ValueError("Replay with stride=1 for one image per action")
    with np.load(path / "trajectory.npz") as src:
        trajectory = dict(src)
    state_keys = meta["lerobot_mapping"]["observation.state"]
    for i, action in enumerate(trajectory["action"]):
        state = np.concatenate([trajectory[key][i].ravel() for key in state_keys])
        external_stop = meta.get("external_stop", False) and i + 1 == meta["steps"]
        frame = {
            "task": meta["config"]["instruction"],
            "timestamp": float(trajectory["time"][i] - trajectory["time"][0]),
            "observation.state": state.astype(np.float32),
            "action": action.astype(np.float32),
            "next.reward": np.array([trajectory["reward"][i]], dtype=np.float32),
            "next.done": np.array(
                [
                    trajectory["terminated"][i]
                    or trajectory["truncated"][i]
                    or external_stop
                ]
            ),
        }
        if "cameras" in meta:
            with np.load(path / "frames" / f"{i:06d}.npz") as images:
                for camera in meta["cameras"]["names"]:
                    frame[f"observation.images.{camera}"] = images[f"{camera}.rgb"]
        yield frame


def replay(directory, make_env, atol=1e-9, *, record_to=None, stride=10):
    """Replay actions without injecting state. Optionally capture images on replay."""
    path = Path(directory)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    env = make_env(metadata["config"])
    model_check = _verify_initial_model(metadata, env)
    with np.load(path / "trajectory.npz") as src:
        trajectory = dict(src)
    with np.load(path / "privileged.npz") as src:
        expected = src["integration_state"]
    steps = metadata["steps"]
    if len(trajectory["action"]) != steps or len(expected) != steps + 1:
        raise ValueError("Incomplete trajectory")
    maximum = 0.0
    context = Cameras(env.model) if record_to is not None else nullcontext()
    with context as cameras:
        recorder = Recorder(env, record_to, cameras, stride) if cameras else None
        for i in range(steps + 1):
            if i == 0:
                obs = env.observe()
            else:
                action = trajectory["action"][i - 1]
                obs, reward, terminated, truncated, _ = env.step(action)
                for key, value in (
                    ("reward", reward),
                    ("terminated", terminated),
                    ("truncated", truncated),
                    ("ctrl", env.data.ctrl),
                ):
                    if not np.allclose(
                        value, trajectory[key][i - 1], rtol=0, atol=atol
                    ):
                        raise ValueError(f"Replay diverged at step {i} in {key}")
                if recorder:
                    recorder.append(action, obs, reward, terminated, truncated)
            state = _integration_state(env)
            if not np.allclose(state, expected[i], rtol=0, atol=atol):
                raise ValueError(f"Replay physics diverged at step {i}")
            maximum = max(maximum, float(np.max(np.abs(state - expected[i]))))
            for key, value in _observation(obs).items():
                if not np.allclose(value, trajectory[key][i], rtol=0, atol=atol):
                    raise ValueError(f"Replay diverged at step {i} in {key}")
        if recorder:
            recorder.finish(metadata["result"])
    return {"verified": True, "steps": steps, "max_state_error": maximum,
            "model_check": model_check}
