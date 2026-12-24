"""Roll out a checkpoint under camera bumps. Every policy sees the same cubes and the same bumps."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .env import MAX_STEPS, LiftEnv, bump
from .policy import Policy, to_float

RESULTS = Path(__file__).parent.parent / "results"
CONDITIONS = [("none", 0)] + [("turn_deg", v) for v in (2, 4, 7, 10)] + [("move_cm", v) for v in (3, 6, 10, 15)]
EXECUTE = 4  # actions run from each predicted chunk


def rollout(env, net, kind, size, episode, frames=None):
    env.reset(np.random.default_rng(episode))
    cam = bump(np.random.default_rng(90_000 + episode),
               degrees=size if kind == "turn_deg" else 0, metres=size / 100 if kind == "move_cm" else 0)
    step = 0
    while step < MAX_STEPS:
        img = None if net.use_state else to_float(torch.from_numpy(env.render(cam).copy())[None])
        base = env.tcp().copy()
        prop = torch.from_numpy(env.proprio())[None]
        cube = torch.tensor(env.cube(), dtype=torch.float32)[None]
        for a in net.act(img, prop, cube)[0, :EXECUTE].numpy():
            env.step(base + a[:3], a[3])
            step += 1
            if frames is not None and step % 2 == 0:
                frames.append(env.render(cam, 240, 320).copy())
            if env.success():
                return True
    return False


def load_policy(path):
    c = torch.load(path, map_location="cpu")
    net = Policy(c["method"] == "state", c["width"])
    net.load_state_dict(c["net"])
    return net.eval(), c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--only", help="evaluate one bump kind: none, turn_deg or move_cm")
    a = p.parse_args()
    torch.set_num_threads(2)
    net, c = load_policy(a.ckpt)
    env = LiftEnv()
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{Path(a.ckpt).stem}{'_' + a.only if a.only else ''}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "demos", "seed", "kind", "size", "episode", "success"])
        for kind, size in CONDITIONS:
            if a.only and kind != a.only:
                continue
            ok = [rollout(env, net, kind, size, e) for e in range(a.episodes)]
            w.writerows([c["method"], c["demos"], c["seed"], kind, size, e, int(s)] for e, s in enumerate(ok))
            f.flush()
            print(c["method"], kind, size, f"{np.mean(ok):.2f}", flush=True)


if __name__ == "__main__":
    main()
