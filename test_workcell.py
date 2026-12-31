"""Headless regression checks on the real articulated scene and its control loop."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import mujoco as mj

from motion import PARK
from recording import Recorder, iter_lerobot_frames, replay
from run import demo, locate
from workcell import Workcell, PARTS, ROOT


class Foundation(unittest.TestCase):
    def test_assets(self):
        contract = json.loads((ROOT / "training_contract.json").read_text())["model"]
        verified = json.loads((ROOT / "verification.json").read_text())
        digest = hashlib.sha256((ROOT / "scene.xml").read_bytes()).hexdigest()
        self.assertEqual(digest, contract["sha256"])
        self.assertEqual(digest, verified["scene_sha256"])
        for name, source in contract["manifests"].items():
            self.assertEqual(
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), source["sha256"]
            )
        for folder in ("universal_robots_ur5e", "robotiq_2f85"):
            path = ROOT / "vendor" / folder
            for name, digest in json.loads((path / "source.json").read_text())[
                "sha256"
            ].items():
                self.assertEqual(
                    hashlib.sha256((path / name).read_bytes()).hexdigest(), digest
                )

    def test_portable_model_and_mount_inertia(self):
        from recording import _model_hash
        from workcell import load_model

        model = load_model(ROOT)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scene.xml").write_bytes((ROOT / "scene.xml").read_bytes())
            (root / "vendor").symlink_to(ROOT / "vendor", target_is_directory=True)
            self.assertEqual(_model_hash(load_model(root)), _model_hash(model))
        self.assertNotIn(str(ROOT).encode(), model.paths)
        # Preserve the upstream aggregate mass until a measured value is available.
        self.assertAlmostEqual(model.body("base_mount").mass[0], 0.15000285516)
        for side in ("left", "right"):
            self.assertGreater(model.body(side + "_silicone_pad").mass[0], 0)

    def test_replay_model_checks(self):
        env = Workcell(42, randomize=True, timeout=0.04)
        with tempfile.TemporaryDirectory() as directory:
            recorder = Recorder(env, directory)
            while not env.done:
                action = np.r_[env.data.ctrl, 0]
                obs, reward, done, truncated, info = env.step(action)
                recorder.append(action, obs, reward, done, truncated)
            recorder.finish(info)
            path = Path(directory) / "metadata.json"
            meta = json.loads(path.read_text())
            self.assertEqual(meta["schema_version"], 2)
            meta["initial_mjb_sha256"] = "0" * 64
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Replay model"):
                replay(directory, Workcell.restore)
            meta["schema_version"] = 1
            path.write_text(json.dumps(meta))
            self.assertEqual(replay(directory, Workcell.restore)["model_check"], "legacy_sources")
            meta["source_sha256"]["scene.xml"] = "0" * 64
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "dependency differs"):
                replay(directory, Workcell.restore)

    def test_initialization(self):
        env = Workcell()
        self.assertEqual(env.model.nu, 7)
        np.testing.assert_allclose(env.data.site("tcp").xpos, PARK, atol=1e-6)
        self.assertEqual(env.data.ncon, 0)
        self.assertEqual(env.model.body("base").jntnum[0], 0)
        for name in ("global", "top", "wrist", "side", "debug"):
            self.assertGreaterEqual(env.model.camera(name).id, 0)
        for part in PARTS:
            self.assertEqual(
                env.model.joint(part + "_free").type[0], mj.mjtJoint.mjJNT_FREE
            )
        for _ in range(30):
            env.step(np.r_[env.data.ctrl, 0])
        self.assertLess(env.penetration, 0.001)
        self.assertFalse(env.collisions)
        for name in PARTS:
            self.assertTrue(
                any(
                    set(c.geom) == {env.belt, env.model.geom(name + "_stock").id}
                    for c in env.data.contact
                )
            )

    def test_action_atomicity(self):
        env = Workcell()
        for a in ([0] * 7, [0] * 9, [np.nan] * 8, [np.inf] * 8):
            with self.assertRaises(ValueError):
                env.step(a)
        first = env.data.ctrl.copy()
        for i in range(8):
            for limit, offset in zip(env.bounds[i], (-0.01, 0.01)):
                a = np.r_[first, 0.0]
                a[i] = limit + offset
                with self.assertRaises(ValueError):
                    env.step(a)
        np.testing.assert_array_equal(first, env.data.ctrl)
        self.assertEqual(env.data.time, 0)
        self.assertEqual(env.observe()["belt"][0], 0)
        for i in range(6):
            env.reset()
            a = np.r_[first, 0.0]
            a[i] += 0.008
            for _ in range(5):
                env.step(a)
            self.assertGreater(env.data.qpos[i], env.model.key_qpos[0, i])
        env.reset()
        before = env.observe()
        for _ in range(25):
            env.step(np.r_[first[:6], 149.0, 0.0])
        self.assertLess(env.observe()["gripper"][0], 0.045)
        self.assertGreater(before["gripper"][0], 0.080)
        self.assertAlmostEqual(env.data.time, 0.5)
        self.assertNotIn("part_poses", env.observe())

    def test_reset_and_independence(self):
        a, b = Workcell(3, randomize=True), Workcell(3, randomize=True)
        original = b.data.qpos.copy()
        for seed in range(10):
            a.reset(seed)
            before = a.data.qpos.copy()
            for _ in range(20):
                a.step(np.r_[a.data.ctrl, a.speed])
            self.assertGreater(
                a.data.body(a.order[0]).xpos[0],
                before[a.model.joint(a.order[0] + "_free").qposadr[0]],
            )
            self.assertEqual(b.observe()["belt"][0], 0)
            np.testing.assert_array_equal(original, b.data.qpos)
        a.reset(3)
        self.assertEqual(a.config, b.config)
        np.testing.assert_array_equal(original, a.data.qpos)
        for _ in range(25):
            for e in (a, b):
                e.step(np.r_[e.data.ctrl, 0.15])
        np.testing.assert_array_equal(a.data.qpos, b.data.qpos)

    def test_no_op_and_missed_gate(self):
        env = Workcell(timeout=0.06)
        for _ in range(3):
            _, reward, t, tr, info = env.step(np.r_[env.data.ctrl, 0])
        self.assertEqual((reward, t, tr, info["reason"]), (0.0, False, True, "timeout"))
        with self.assertRaises(RuntimeError):
            env.step(np.r_[env.data.ctrl, 0])
        env = Workcell()
        while not env.done:
            _, reward, t, tr, info = env.step(np.r_[env.data.ctrl, 0.3])
        self.assertEqual(
            (reward, t, tr, info["reason"]), (-1.0, True, False, "missed_part")
        )

    def test_pick_carry_place_and_replay(self):
        env = Workcell()
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(env, tmp)
            report = demo(env, rec.append)
            self.assertTrue(report["success"], report)
            self.assertFalse(report["collisions"])
            for item in report["parts"]:
                self.assertGreater(item["dual_steps"], 100)
                self.assertGreater(item["max_lift_m"], 0.2)
                self.assertTrue(
                    item["transported"] and item["released"] and item["placed"]
                )
                self.assertLess(item["error_mm"], 10)
            rec.finish(report)
            self.assertEqual(replay(tmp, Workcell.restore)["max_state_error"], 0.0)
            frame = next(iter_lerobot_frames(tmp))
            self.assertEqual(frame["action"].shape, (8,))
            self.assertEqual(frame["observation.state"].shape, (42,))

    def test_recovery_and_rerouting(self):
        env = Workcell(count=1, destinations=["blue", "yellow", "red"])
        report = demo(env, probe=True)
        self.assertEqual(report["recovered"], 1, report)
        self.assertFalse(report["attempts"][0]["contact"])
        self.assertTrue(report["success"])
        self.assertEqual(report["parts"][0]["bin"], "blue")

    def test_empty_camera(self):
        with self.assertRaises(ValueError):
            locate(np.zeros((240, 320, 3)), (0.14, -0.35, 2), 65)

        class Blackout:
            def rgb(self, data, name):
                return np.zeros((240, 320, 3))

        env = Workcell()
        report = demo(env, cameras=Blackout())
        self.assertEqual(report["reason"], "detection_failed")
        self.assertTrue(env.done)
        self.assertFalse(report["success"])


if __name__ == "__main__":
    unittest.main()
