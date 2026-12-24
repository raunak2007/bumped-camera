# Someone bumped the robot's camera

A camera-based robot policy can fail because its camera turned by two degrees. This project measures how fast that happens and which fix costs the least.

I train a simulated Franka arm to lift a cube from one 96 px camera. Then I turn or move the camera and count how often the arm still lifts the cube.

![The first four evaluation episodes with the camera turned 4 degrees](results/demo.gif)

These are the first four evaluation episodes. I did not pick them.

## Results

![Success rate against camera bump size](results/robustness.png)

- A 2° turn cuts the ordinary policy from 84/100 lifts to 28/100. A 7° turn leaves 1/100.
- Warping the training images recovers most of that with no new data. The same 150 demos then give 95/100 at 2° and 72/100 at 7°.
- The warp runs out when the camera travels far. It gets 46/100 at 10 cm and 21/100 at 15 cm.
- Recording each demo from a new camera pose fails alone (8/50 at 10 cm). Adding the warp to those same recordings gives 44/50.
- A control policy reads the true cube position instead of the image. It lifts the cube 50/50 times in every condition, so the failures come from vision.

[`results/summary.md`](results/summary.md) has every condition with 95% intervals.

## Why a warp works

When a camera turns in place its new image is a homography of the old one. Existing footage can therefore stand in for footage from a turned camera. `tests/test_core.py` compares the warp with real renders of the turned camera.

When a camera travels it sees the scene from a new viewpoint. Near and far objects shift by different amounts and no single homography reproduces that. I expected the warp to do nothing for travel. It helped a lot at 3 cm (90/100 against 27/100) and lost most of its value by 15 cm.

## Limits

- This is one task in simulation with one simple object and plain lighting. Nothing here ran on a real arm.
- The two fixed-camera methods have two training seeds. The other methods have one. The intervals cover episodes and do not cover differences between training runs.
- "New pose per demo" has only 150 poses to learn from. More demos may fix it without the warp and I have not tested that.
- The warp samples turns up to 12°, which covers the turns in the evaluation. The new poses go up to 12° and 20 cm.
- The policy is a small CNN trained from scratch. A pretrained encoder may behave differently.

## Related work

[VISTA](https://arxiv.org/abs/2409.03685) trains on views from a diffusion model. [GenSplat](https://arxiv.org/abs/2603.29192) uses Gaussian splatting for the same purpose. This project asks how far a plain homography gets before those tools become worth their cost.

## Run it

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
./run_pilot.sh state:0 fixed:0 warp:0 multi:0 multiwarp:0 fixed:1 warp:1
.venv/bin/python -m bumpcam.report
```

An M4 MacBook with 16 GB of memory ran all of it. Each image policy took 3 to 7 minutes to train. The code uses CUDA when a GPU is present.

`python -m bumpcam.export_video runs/warp_d150_s0.pt` writes rollouts as MP4 clips with a `labels.csv`. The labels give the outcome and the second when the camera moved.

The arm model in `assets/panda` comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) under its own Apache 2.0 license.
