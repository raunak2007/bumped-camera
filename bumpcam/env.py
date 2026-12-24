"""Franka cube-lift in MuJoCo with one external camera that can be bumped."""
from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).parent.parent / "assets/panda/lift_scene.xml"
IMG = 96
SUBSTEPS = 25          # 2 ms physics, so 20 Hz control
MAX_STEPS = 110
LIFT_HEIGHT = 0.12     # success: cube centre above this
TCP = np.array([0.0, 0.0, 0.1034])  # fingertip centre in the hand frame

# Nominal camera: in front of the arm, looking back at the workspace.
CAM_EYE = np.array([1.15, 0.45, 0.60])
CAM_TARGET = np.array([0.48, 0.0, 0.06])


def camera(yaw=0.0, pitch=0.0, shift=(0.0, 0.0, 0.0)):
    """Nominal camera turned in place by yaw/pitch degrees and moved by shift metres."""
    d = CAM_TARGET - CAM_EYE
    dist = np.linalg.norm(d)
    az = np.degrees(np.arctan2(d[1], d[0])) + yaw
    el = np.degrees(np.arcsin(d[2] / dist)) + pitch
    a, e = np.radians(az), np.radians(el)
    forward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = CAM_EYE + np.asarray(shift) + dist * forward
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    return cam


def bump(rng, degrees=0.0, metres=0.0):
    """Knock the camera by exactly `degrees` of turn and `metres` of travel, in random directions.

    Turning keeps the optical centre still, so the new image is a homography of the old one.
    Travel changes the viewpoint and creates parallax that no image warp can reproduce.
    """
    t = rng.uniform(0, 2 * np.pi)
    v = rng.normal(size=3)
    return camera(degrees * np.cos(t), degrees * np.sin(t), metres * v / np.linalg.norm(v))


class LiftEnv:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(SCENE))
        self.d = mujoco.MjData(self.m)
        self.hand = self.m.body("hand").id
        self.cube_q = self.m.joint("cube").qposadr[0]
        self.home = self.m.key("home").qpos[:9].copy()
        self._renderers = {}

    def reset(self, rng):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:9] = self.home
        self.d.ctrl[:7], self.d.ctrl[7] = self.home[:7], 255
        xy = rng.uniform([0.40, -0.15], [0.60, 0.15])
        yaw = rng.uniform(-np.pi / 6, np.pi / 6)
        self.d.qpos[self.cube_q:self.cube_q + 7] = [*xy, 0.022, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(self.m, self.d)
        self.down = self.d.xmat[self.hand].reshape(3, 3).copy()
        self.q_des = self.home[:7].copy()

    def tcp(self):
        return self.d.xpos[self.hand] + self.d.xmat[self.hand].reshape(3, 3) @ TCP

    def cube(self):
        return self.d.qpos[self.cube_q:self.cube_q + 3].copy()

    def proprio(self):
        return np.array([*self.tcp(), self.d.qpos[7] + self.d.qpos[8]], np.float32)

    def success(self):
        return bool(self.cube()[2] > LIFT_HEIGHT)

    def step(self, target, grip):
        """Move the fingertips toward `target` (metres); grip is 1 for open and 0 for closed."""
        target = np.clip(target, [0.25, -0.35, 0.012], [0.75, 0.35, 0.55])
        self.d.ctrl[7] = 255 * float(grip > 0.5)
        for i in range(SUBSTEPS):
            if i % 5 == 0:
                self.d.ctrl[:7] = self._ik(target)
            mujoco.mj_step(self.m, self.d)

    def _ik(self, target):
        """One damped least-squares step that also holds the hand pointing down."""
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        tcp = self.tcp()
        mujoco.mj_jac(self.m, self.d, jp, jr, tcp, self.hand)
        J = np.vstack([jp, jr])[:, :7]
        R = self.d.xmat[self.hand].reshape(3, 3)
        rot = 0.5 * sum(np.cross(R[:, k], self.down[:, k]) for k in range(3))
        err = np.concatenate([target - tcp, rot])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
        self.q_des = self.d.qpos[:7] + np.clip(dq, -0.15, 0.15)
        return self.q_des

    def render(self, cam, h=IMG, w=IMG):
        if (h, w) not in self._renderers:
            self._renderers[h, w] = mujoco.Renderer(self.m, h, w)
            self._renderers[h, w].scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r = self._renderers[h, w]
        r.update_scene(self.d, cam)
        return r.render()


class Expert:
    """Scripted pick with privileged cube state: hover, descend, close, lift."""
    SPEED = 0.025  # metres per control step

    def __init__(self):
        self.phase, self.wait = 0, 0

    def __call__(self, env):
        tcp, cube = env.tcp(), env.cube()
        if self.phase == 0:
            goal, grip = cube + [0, 0, 0.10], 1.0
            if np.linalg.norm(goal - tcp) < 0.015:
                self.phase = 1
        if self.phase == 1:
            goal, grip = np.array([cube[0], cube[1], 0.020]), 1.0
            if np.linalg.norm(goal - tcp) < 0.010:
                self.phase = 2
        if self.phase == 2:
            goal, grip = tcp, 0.0
            self.wait += 1
            if self.wait > 6:
                self.phase = 3
        if self.phase == 3:
            goal, grip = tcp + [0, 0, 0.04], 0.0
        delta = goal - tcp
        n = np.linalg.norm(delta)
        return tcp + delta * min(1.0, self.SPEED / max(n, 1e-9)), grip
