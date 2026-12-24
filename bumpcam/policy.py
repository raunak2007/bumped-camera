"""Small action-chunking visuomotor policy and the rotation-warp augmentation."""
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CHUNK

FOVY = 45.0  # MuJoCo free-camera default


class Policy(nn.Module):
    """CNN with spatial softmax keypoints; use_state swaps the image for the true cube position."""

    def __init__(self, use_state=False, width=32, keypoints=48):
        super().__init__()
        self.use_state = use_state
        if not use_state:
            layers, c = [], 3
            for out, stride in [(width, 2), (width * 2, 2), (width * 2, 1), (width * 4, 2), (width * 4, 1)]:
                layers += [nn.Conv2d(c, out, 3, stride, 1), nn.GroupNorm(8, out), nn.ReLU()]
                c = out
            self.cnn = nn.Sequential(*layers, nn.Conv2d(c, keypoints, 1))
        feat = 3 if use_state else 2 * keypoints
        self.head = nn.Sequential(
            nn.Linear(feat + 4, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, CHUNK * 4))
        self.register_buffer("p_mean", torch.zeros(4))
        self.register_buffer("p_std", torch.ones(4))
        self.register_buffer("a_std", torch.ones(3))

    def fit_norm(self, prop, act):
        self.p_mean.copy_(prop.mean(0))
        self.p_std.copy_(prop.std(0) + 1e-6)
        self.a_std.copy_(act[..., :3].reshape(-1, 3).std(0) + 1e-6)

    def encode(self, img):
        h = self.cnn(img)
        b, k, H, W = h.shape
        p = h.flatten(2).softmax(-1).view(b, k, H, W)
        xs = torch.linspace(-1, 1, W, device=h.device)
        ys = torch.linspace(-1, 1, H, device=h.device)
        return torch.cat([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], 1)

    def forward(self, img, prop, cube):
        z = (cube - self.p_mean[:3]) / self.p_std[:3] if self.use_state else self.encode(img)
        out = self.head(torch.cat([z, (prop - self.p_mean) / self.p_std], 1))
        return out.view(-1, CHUNK, 4)

    def loss(self, img, prop, cube, act):
        out = self(img, prop, cube)
        move = F.smooth_l1_loss(out[..., :3], act[..., :3] / self.a_std)
        return move + 0.5 * F.binary_cross_entropy_with_logits(out[..., 3], act[..., 3])

    @torch.no_grad()
    def act(self, img, prop, cube):
        out = self(img, prop, cube)
        return torch.cat([out[..., :3] * self.a_std, out[..., 3:].sigmoid()], -1)


def to_float(img_u8):
    return img_u8.permute(0, 3, 1, 2).float() / 255 - 0.5


def rotation_homography(yaw, pitch, base_el):
    """Map pixels of the turned camera to pixels of the original one, in normalised coordinates.

    Yaw is about the world vertical axis, as in env.camera, so it needs the base elevation.
    """
    def frame(az, el):
        z, o = torch.zeros_like(az), torch.ones_like(az)
        f = torch.stack([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()], -1)
        r = torch.stack([az.sin(), -az.cos(), z], -1)
        u = torch.cross(r, f, dim=-1)
        return torch.stack([r, -u, f], -1)  # columns: image x, image y, depth
    el0 = torch.full_like(yaw, base_el)
    R = frame(torch.zeros_like(yaw), el0).transpose(1, 2) @ frame(yaw, el0 + pitch)
    t = float(np.tan(np.radians(FOVY / 2)))
    K = torch.diag(torch.tensor([1 / t, 1 / t, 1.0], device=yaw.device, dtype=yaw.dtype))
    return K @ R @ torch.linalg.inv(K.cpu()).to(yaw.device)


def warp(img, yaw, pitch, base_el):
    """Re-aim the camera in image space. Pixels that were never seen repeat the border."""
    b, _, H, W = img.shape
    ys = (torch.arange(H, device=img.device, dtype=img.dtype) * 2 + 1) / H - 1
    xs = (torch.arange(W, device=img.device, dtype=img.dtype) * 2 + 1) / W - 1
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    pts = torch.stack([gx, gy, torch.ones_like(gx)], -1).view(1, -1, 3)
    q = pts @ rotation_homography(yaw, pitch, base_el).transpose(1, 2)
    grid = (q[..., :2] / q[..., 2:]).view(b, H, W, 2)
    return F.grid_sample(img, grid, padding_mode="border", align_corners=False)
