# WC-01 · Industrial sorting workcell

A UR5e with a Robotiq 2F-85 sorts three free parts into color-coded bins. A photoeye stops the belt. The vision controller finds a part in the top RGB image, commands a parallel grasp, checks both pad forces and transfers the part. The evaluator watches physical contact, lift, release and settling independently.

[![WC-01 with a red box, blue cylinder and yellow hexagonal blank](preview.png)](preview.mp4)

[Watch one full cycle at 3× speed](preview.mp4) · [Scene](scene.xml) · [Environment contract](training_contract.json) · [Measured results](verification.json)

## Start on macOS

Use Python 3.12 with MuJoCo 4.0.0 and NumPy 2.4.4. All meshes are bundled. FFmpeg on PATH enables MP4 output. Clone the repository and start in its root directory.

```sh
git clone https://github.com/coolbeevip/mujoco-industrial-workcell.git
cd mujoco-industrial-workcell
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mjpython teleop.py --vision --seed 104
```

After installation, double-click [open_workcell.command](open_workcell.command). The launcher checks the local virtual environment and PATH. A demo ends when the task completes. Use `v` in the launching terminal to change views, `p` to pause and `q` to quit.

| Entry point from this directory | Behavior |
| --- | --- |
| `mjpython teleop.py --vision` | Live RGB sorting with randomized stock |
| `mjpython teleop.py --demo` | Live fixture routine with nominal feed coordinates |
| `mjpython teleop.py` | Manual control through the same synchronous environment |
| `python run.py` | Evaluate the RGB baseline offscreen and record state and actions |
| `python run.py --policy fixture` | Run without a graphics context |
| `python -m unittest -v test_workcell` | Verify model hashes, physics, replay, failure handling and isolation |

The demos use MuJoCo's passive viewer with a separate display copy. The Python runtime owns the sensors, belt logic, episode boundaries and controls. To inspect the model with live Filament, use the Studio launcher below. Studio opens at the `ready` keyframe with the belt stopped. Its Run button advances physics only.

```sh
python tools/mujoco_viewer.py scene.xml --backend studio --key ready --camera hero --paused
```

### Manual controls

Keep the terminal focused. Press `b` to start the conveyor. It stops on a new photoeye detection. Try `v` for the top and wrist views, then `i` to inspect the tool, jaws and beam. Use `r` after a failed episode.

| Keys | Action |
| --- | --- |
| `a/d`, `s/w`, `f/e` | Jog X, Y, Z by 10 mm with the tool pointing down |
| `1` through `6`, then `j/k` | Select and jog a joint by 2° |
| `g/o`, `[` and `]` | Grip, open or change closure in increments of 10 |
| `b`, `-` and `+` | Toggle the belt and adjust speed |
| `p`, `v`, `i`, `r`, `h`, `q` | Pause, camera, readings, reset, help, quit |

## Run an experiment

Each reset queues three parts. Choose how many to process with `--count`. Set an explicit feed order or randomize it. The destination list gives the bins for red, blue and yellow in that order. Task text is generated in English from these settings.

```sh
python run.py --count 1 --order blue,red,yellow --destinations blue,yellow,red
python run.py --randomize --seed 100 --episodes 10 --speed .30 --policy vision --policy fixture --output runs/compare
python run.py --randomize --seed 42 --count 1 --probe
python run.py --count 1 --timeout 1 --failure-video
```

Use a new output directory for each batch. Without `--output`, a unique directory is created under `runs/`. The last command intentionally times out and returns a nonzero exit code. `--probe` offsets the first approach by 85 mm to test one retry. On missing bilateral contact the script opens, retracts, revisits the inspection pose and makes a second attempt. An empty camera image stops the controller.

The belt uses [MuJoCo surface velocity](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom) and contact friction. Range is 0.05–0.30 m/s plus stopped. With randomization, `--speed` is the upper bound. Each reset also samples feed spacing, lateral offset, yaw, coherent mass and inertia scaling, friction, color, light intensity, joint damping and top camera position. All sampled values are in the episode metadata.

### What counts as success

Both pads must hold the same part above 75 mm of lift for at least 120 ms. The part must reach the assigned bin while held, be released there, and rest on the bin floor for 300 ms within the position, orientation and velocity limits in the [contract](training_contract.json). Robot contact outside the intended pad interactions, a dropped part or a missed gate fails the episode. All requested parts must qualify together.

| Policy on seeds 100–109 | Tasks | Picked and placed | Mean XY error | Simulated seconds per placement |
| --- | --- | --- | --- | --- |
| Top RGB | 10/10 | 30/30 | 1.87 mm | 12.50 |
| Known feed order and nominal gate coordinates | 10/10 | 30/30 | 1.95 mm | 12.50 |

The two policies share the same motion planner. The vision baseline uses calibrated color masks and a known work surface. One color corresponds to one geometry. These runs cover a narrow distribution with a stopped belt. Throughput uses simulation time and excludes replenishment, recording and wall-clock inference cost.

`summary.json` reports picks per requested part, placements per pick, completed tasks per episode, elapsed seconds per placement, placements per simulated hour, mean XY and symmetry-adjusted yaw error, drops per pick, episodes with unexpected collisions, recovered retries and parts lost beyond the gate. Undefined ratios are null. Circular parts have no yaw target. External controllers must supply their own retry diagnostics.

The upstream Robotiq mount has two coincident geoms that both contribute to inferred inertia. The regression check preserves their combined 150.003 g and the mass of both silicone pads. Confirm the mount mass against a physical reference before recalibrating it.

## Collect and replay data

Schema 2 compiles the XML with relative virtual asset names so moving the project preserves the initial model digest. Replay reports `model_check=compiled` for an exact match. For schema 1 binaries with path-dependent digests, `legacy_sources` requires matching MuJoCo version, scene XML, vendor manifests and files, sampled reset parameters and a successful transition-by-transition replay. Keep the original checkout for recordings that use a different XML.

```sh
python run.py --images --stride 25 --output runs/sample
python run.py --replay runs/sample/policy-0/seed-0
python preview.py runs/sample/policy-0/seed-0
```

Replay applies recorded actions to a fresh model, checks every integration state, control, observation, reward and terminal flag, and raises on mismatch. It never injects recorded poses. Add `--images --output runs/rendered` to a replay command to capture frames later. The sample trajectory ran for 1,826 control steps. Its replay and all 20 comparison replays had zero maximum state difference on the tested macOS arm64 installation.

| File | Contents |
| --- | --- |
| `metadata.json` | Instruction, seed, configuration, hashes, software versions, frame indices and result |
| `trajectory.npz` | Observations at reset and after actions, raw controls, actions, rewards and terminal flags |
| `privileged.npz` | Ground truth poses, placement flags and integration states for evaluation |
| `frames/*.npz` | Global, top, wrist and side RGB, metric depth, K and camera-to-world transforms |
| `labels/*.npz` | Separate segmentation arrays with MuJoCo object IDs and types |
| `global.mp4`, `failure.mp4` | FFmpeg videos for image recordings and failed episodes |

The four cameras share a physics timestamp. Capture includes reset and the last frame. Stride 25 samples at 2 Hz. Stride 1 records every action at 50 Hz and can use substantial disk space. OpenGL reported limited depth precision on this Mac. Calibrate against known distances before relying on submillimetre depth measurements.

### Policy interface

`Workcell.reset(seed)` returns an observation and privileged reset metadata. Recreate cameras and planners after reset. `step(action)` returns observation, reward, terminated, truncated and info. One action covers ten 2 ms steps. The eight values are six absolute position servo commands in radians, gripper closure from 0 to 255 and belt speed in m/s. The reference planner uses scratch-data IK, gravity compensation and smooth trajectories. Only MuJoCo advances the live state.

Pass `--policy my_policy:create` to instantiate a callable once per episode from an importable Python module. A minimal stationary policy for testing the timeout path is shown below.

```python
import numpy as np

def create():
    def act(instruction, observation, images):
        return np.r_[observation["last_control"], 0.0]
    return act
```

The callback receives copied proprioception, sensor readings and RGB images keyed by camera name. Ground truth and segmentation stay on the recording and scoring side. This API separates inputs within one process. It does not sandbox untrusted Python. `recording.iter_lerobot_frames(directory)` yields aligned features for a future LeRobot writer. Image datasets require stride 1. Native LeRobot export and learned VLA inference remain untested.

## Model and scope

The 1.8 × 0.4 m belt and robot mount are 0.8 m above the floor. The top camera is 1.2 m above the belt. Three 300 × 200 × 120 mm bins receive a 90 g box, 112 g cylinder and 76 g hexagonal blank. The wrist sensor includes the tool load. Gripper width is estimated from pad geometry. Loads, friction and contact parameters are simulated.

[UR5e](vendor/universal_robots_ur5e/source.json) and [Robotiq 2F-85](vendor/robotiq_2f85/source.json) come from the same MuJoCo Menagerie revision. Keep the [arm license](vendor/universal_robots_ur5e/LICENSE) and [gripper license](vendor/robotiq_2f85/LICENSE) with the assets. [robot.py](robot.py) mounts the gripper at the wrist flange. [factory.py](factory.py) builds procedural MJCF scenery. The mesh fence, fixtures and cabinet use simplified static collision proxies. Decoration and roller motion are visual approximations. The photoeye triggers the normal stop. A physical end stop catches missed parts.

`python build.py` regenerates [scene.xml](scene.xml) from the local sources. After intentional model changes, refresh the contract, repeat validation and regenerate recorded evidence. Production-line replenishment, moving picks, defect recognition, safety certification and real-robot transfer are outside this first version.


## License

This standalone example grew out of [MuJoCo Skills](https://github.com/coolbeevip/mujoco-skills). The workcell code and viewer tools use the [MIT License](LICENSE). The bundled Menagerie models retain the licenses listed above.
