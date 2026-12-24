"""Collect scripted demos once, then render the same demos from any camera setup."""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from .env import MAX_STEPS, Expert, LiftEnv, bump, camera

CACHE = Path(__file__).parent.parent / "cache"
CHUNK = 8
DEMO_SEED = 10_000   # evaluation uses seeds from 0, so the two never overlap


def collect(n, noise=0.008):
    """Expert labels stay clean while the executed action is noisy, so demos include recoveries."""
    env, demos, seed = LiftEnv(), [], DEMO_SEED
    while len(demos) < n:
        rng = np.random.default_rng(seed)
        seed += 1
        env.reset(rng)
        ex, qpos, prop, cube, act = Expert(), [], [], [], []
        for _ in range(MAX_STEPS):
            target, grip = ex(env)
            qpos.append(env.d.qpos.copy())
            prop.append(env.proprio())
            cube.append(env.cube())
            act.append([*target, grip])
            env.step(target + (rng.normal(0, noise, 3) if ex.phase < 2 else 0), grip)
            if env.success():
                break
        if env.success():
            demos.append([np.array(a, np.float32) for a in (qpos, prop, cube, act)])
    return demos


def chunks(demos):
    """Each label is the next CHUNK fingertip targets relative to the current fingertip position."""
    out = []
    for _, prop, _, act in demos:
        idx = np.minimum(np.arange(len(act))[:, None] + np.arange(CHUNK), len(act) - 1)
        c = act[idx].copy()
        c[..., :3] -= prop[:, None, :3]
        out.append(c)
    return np.concatenate(out)


def render(demos, setup):
    """setup: 'fixed' is the nominal camera; 'multi' gives every demo its own bumped camera."""
    env, frames = LiftEnv(), []
    for i, (qpos, *_) in enumerate(demos):
        rng = np.random.default_rng(50_000 + i)
        cam = bump(rng, rng.uniform(0, 12), rng.uniform(0, 0.20)) if setup == "multi" else camera()
        for q in qpos:
            env.d.qpos[:] = q
            mujoco.mj_forward(env.m, env.d)
            frames.append(env.render(cam))
    return np.stack(frames)


def load(n, setup):
    f = CACHE / f"{setup}_{n}.npz"
    if not f.exists():
        CACHE.mkdir(exist_ok=True)
        demos = collect(n)
        np.savez_compressed(
            f, img=render(demos, setup), act=chunks(demos),
            prop=np.concatenate([d[1] for d in demos]), cube=np.concatenate([d[2] for d in demos]))
    return dict(np.load(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("setup", choices=["fixed", "multi"])
    p.add_argument("--demos", type=int, default=150)
    a = p.parse_args()
    d = load(a.demos, a.setup)
    print(a.setup, {k: v.shape for k, v in d.items()})
