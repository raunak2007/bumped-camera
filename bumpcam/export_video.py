"""Export rollouts as MP4 clips plus labels.csv, the input for a video failure model.

The last column says when the camera was bumped. Half the clips have a bump part way through
and half never do, so a model can be trained to find the moment the camera moved.
"""
import argparse
import csv
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import torch

from .env import MAX_STEPS, LiftEnv, bump, camera
from .evaluate import EXECUTE, load_policy
from .policy import to_float


def clip(env, net, seed):
    rng = np.random.default_rng(700_000 + seed)
    env.reset(rng)
    bumped = bool(seed % 2)
    degrees, metres = (rng.uniform(3, 12), rng.uniform(0.03, 0.15)) if bumped else (0.0, 0.0)
    at = int(rng.integers(8, 40)) if bumped else -1
    before, after = camera(), bump(rng, degrees, metres)
    frames, step, done = [], 0, False
    while step < MAX_STEPS and not done:
        cam = after if bumped and step >= at else before
        img = to_float(torch.from_numpy(env.render(cam).copy())[None])
        base, prop = env.tcp().copy(), torch.from_numpy(env.proprio())[None]
        for a in net.act(img, prop, None)[0, :EXECUTE].numpy():
            env.step(base + a[:3], a[3])
            step += 1
            cam = after if bumped and step >= at else before
            frames.append(env.render(cam, 240, 320).copy())
            if env.success():
                done = True
                break
    seen = bumped and at < step
    return frames, dict(success=int(done), bumped=int(seen), degrees=round(degrees * seen, 2),
                        move_cm=round(100 * metres * seen, 2), bump_seconds=round(at / 20, 2) if seen else "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--clips", type=int, default=20)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("cache/clips"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    net, _ = load_policy(a.ckpt)
    env, rows = LiftEnv(), []
    for s in range(a.start, a.start + a.clips):
        frames, label = clip(env, net, s)
        iio.mimwrite(a.out / f"{s:05d}.mp4", frames, fps=20, macro_block_size=8)
        rows.append({"file": f"{s:05d}.mp4", **label})
    with open(a.out / f"labels_{a.start:05d}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} clips, {sum(r['bumped'] for r in rows)} bumped, {sum(r['success'] for r in rows)} succeeded")


if __name__ == "__main__":
    main()
