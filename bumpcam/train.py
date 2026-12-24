"""Train one policy. Every method gets the same demos and the same number of gradient steps."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .data import load
from .env import camera
from .policy import Policy, to_float, warp

RUNS = Path(__file__).parent.parent / "runs"
METHODS = ["state", "fixed", "warp", "multi", "multiwarp"]


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def train(method, demos=150, steps=4000, batch=128, lr=5e-4, seed=0, width=32, max_warp=12.0, log=print):
    torch.manual_seed(seed)
    rng, dev = np.random.default_rng(seed), device()
    d = load(demos, "multi" if method.startswith("multi") else "fixed")
    img = torch.from_numpy(d["img"])
    prop, cube, act = (torch.from_numpy(d[k]).to(dev) for k in ("prop", "cube", "act"))
    net = Policy(method == "state", width).to(dev)
    net.fit_norm(prop, act)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    el, t0 = float(np.radians(camera().elevation)), time.time()
    for i in range(steps):
        j = torch.from_numpy(rng.integers(len(img), size=batch))
        x = None if method == "state" else to_float(img[j].to(dev))
        if method.endswith("warp"):
            r = np.radians(rng.uniform(0, max_warp, batch))
            t = rng.uniform(0, 2 * np.pi, batch)
            yaw, pitch = (torch.tensor(r * f(t), dtype=torch.float32, device=dev) for f in (np.cos, np.sin))
            x = warp(x, yaw, pitch, el)
        k = j.to(dev)
        loss = net.loss(x, prop[k], cube[k], act[k])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if i % 250 == 0 or i == steps - 1:
            log(f"{method} s{seed} step {i} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"{method}_d{demos}_s{seed}.pt"
    torch.save({"net": net.cpu().state_dict(), "method": method, "width": width,
                "demos": demos, "seed": seed, "steps": steps}, out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=METHODS)
    for name, val in [("demos", 150), ("steps", 4000), ("batch", 128), ("seed", 0), ("width", 32)]:
        p.add_argument(f"--{name}", type=int, default=val)
    print(train(**vars(p.parse_args())))
