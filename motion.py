"""Cartesian planning on scratch data. Never write state into a running simulation."""

import mujoco as mj
import numpy as np

PARK = (0.38, -0.255, 1.126)
SEED_Q = np.array([1, -1, 1, -1, -1, 1]) * np.pi / 2


class Arm:
    def __init__(self, model):
        self.m = model
        self.d = mj.MjData(model)
        self.site = model.site("tcp").id
        self.limits = model.actuator_ctrlrange[:6]
        self.jac = np.empty((6, model.nv))

    def ik(self, xyz, start=SEED_Q, yaw=0.0):
        q = self.d.qpos[:6]
        q[:] = start
        c, s = np.cos(yaw), np.sin(yaw)
        desired = np.array([[-c, -s, 0], [-s, c, 0], [0, 0, -1]])
        for _ in range(60):
            mj.mj_kinematics(self.m, self.d)
            mj.mj_comPos(self.m, self.d)
            # The TCP is a rigid local site. Transform directly during IK.
            b = self.m.site_bodyid[self.site]
            rot = self.d.xmat[b].reshape(3, 3)
            pos = self.d.xpos[b] + rot @ self.m.site_pos[self.site]
            err = np.r_[
                np.subtract(xyz, pos), np.cross(rot.T, desired.T).sum(axis=0) * 0.5
            ]
            if np.linalg.norm(err) < 1e-6 and (rot * desired).sum() > 2.999:
                return q.copy()
            mj.mj_jac(self.m, self.d, self.jac[:3], self.jac[3:], pos, b)
            j = self.jac[:, :6]
            update = np.linalg.solve(j.T @ j + 0.00005 * np.eye(6), j.T @ err)
            q[:] = np.clip(
                q + update / max(1, np.max(abs(update)) / 0.25), *self.limits.T
            )
        raise ValueError(f"Unreachable TCP target {xyz} from {start}")

    def hold(self, q):
        self.d.qpos[:6] = q
        mj.mj_forward(self.m, self.d)
        return q + self.d.qfrc_bias[:6] / self.m.actuator_gainprm[:6, 0]
