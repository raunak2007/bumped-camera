import numpy as np
import torch

from bumpcam.data import CHUNK, chunks
from bumpcam.env import MAX_STEPS, Expert, LiftEnv, bump, camera
from bumpcam.policy import Policy, to_float, warp


def scene():
    env = LiftEnv()
    env.reset(np.random.default_rng(3))
    return env


def test_expert_lifts_cube():
    env = LiftEnv()
    for s in range(5):
        env.reset(np.random.default_rng(s))
        ex = Expert()
        for _ in range(MAX_STEPS):
            env.step(*ex(env))
            if env.success():
                break
        assert env.success()


def test_bump_has_requested_size():
    c0 = camera()
    c = bump(np.random.default_rng(0), degrees=6)
    assert np.isclose(np.hypot(c.azimuth - c0.azimuth, c.elevation - c0.elevation), 6)


def err(env, cam, yaw, pitch):
    """Mean interior pixel error between a real bumped render and the warped nominal image."""
    el = np.radians(camera().elevation)
    im = to_float(torch.tensor(env.render(camera()).copy())[None])
    real = to_float(torch.tensor(env.render(cam).copy())[None])
    r = lambda a: torch.tensor([np.radians(a)], dtype=torch.float32)
    w = warp(im, r(yaw), r(pitch), el)
    return (w - real)[..., 20:76, 20:76].abs().mean().item(), (im - real)[..., 20:76, 20:76].abs().mean().item()


def test_warp_matches_real_rotation():
    env = scene()
    for yaw, pitch in [(5, 0), (0, 5), (-4, 3), (0, -6)]:
        warped, untouched = err(env, camera(yaw, pitch), yaw, pitch)
        assert warped < 0.35 * untouched, (yaw, pitch, warped, untouched)


def test_chunks_are_relative_and_padded():
    T = 5
    prop = np.zeros((T, 4), np.float32)
    prop[:, 0] = np.arange(T)
    act = np.ones((T, 4), np.float32) * 10
    c = chunks([[None, prop, None, act]])
    assert c.shape == (T, CHUNK, 4)
    assert np.allclose(c[2, :, 0], 8) and np.allclose(c[..., 3], 10)


def test_state_policy_ignores_image():
    p = Policy(use_state=True)
    a, b = torch.rand(2, 1, 3, 96, 96)
    x = torch.rand(1, 4), torch.rand(1, 3)
    assert torch.equal(p.act(a, *x), p.act(b, *x))
