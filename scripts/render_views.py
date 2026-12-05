"""Render a MICA/FLAME mesh from several viewpoints (no GPU / OpenGL needed).

MICA outputs a *canonical* FLAME mesh: neutral expression, neutral pose,
face looking along +Z, Y up, units in millimetres. This script rotates the
mesh around the vertical axis and draws it with a simple painter's-algorithm
renderer (back-face culling + Lambert shading) using matplotlib.

Usage:
    python scripts/render_views.py --mesh results/frontal/mesh.obj \
        --label "Input: frontal.jpg" --out results/screenshots/frontal
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.collections import PolyCollection

# yaw angles in degrees (rotation around the vertical Y axis)
DEFAULT_VIEWS = {"front_yaw0": 0, "three_quarter_yaw+45": 45, "side_yaw+90": 90,
                 "three_quarter_yaw-45": -45, "side_yaw-90": -90}


def rot_y(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_x(deg):
    a = np.deg2rad(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def draw(ax, verts, faces, yaw, pitch=0.0, colors=None, cmap=None, vmin=None, vmax=None):
    v = verts - verts.mean(0)
    v = v @ rot_y(yaw).T @ rot_x(pitch).T
    tri = v[faces]                                   # (F, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    visible = n[:, 2] > 0                            # camera looks along -Z
    order = np.argsort(tri[visible][:, :, 2].mean(1))  # far -> near
    idx = np.nonzero(visible)[0][order]

    light = np.array([0.3, 0.4, 1.0]); light /= np.linalg.norm(light)
    shade = np.clip(n[idx] @ light, 0, 1) * 0.75 + 0.25
    if colors is None:
        fc = np.stack([shade * 0.85, shade * 0.80, shade * 0.76, np.ones_like(shade)], 1)
    else:
        c = plt.get_cmap(cmap)((colors[faces[idx]].mean(1) - vmin) / (vmax - vmin + 1e-12))
        c[:, :3] *= shade[:, None]
        fc = c
    ax.add_collection(PolyCollection(tri[idx][:, :, :2], facecolors=fc, edgecolors=fc, linewidths=0.3))
    ax.set_xlim(v[:, 0].min() - 5, v[:, 0].max() + 5)
    ax.set_ylim(v[:, 1].min() - 5, v[:, 1].max() + 5)
    ax.set_aspect("equal")
    ax.axis("off")
    return v


def scale_bar(ax, v, length=50):
    x0, y0 = v[:, 0].min(), v[:, 1].min() - 2
    ax.plot([x0, x0 + length], [y0, y0], "k-", lw=2)
    ax.text(x0 + length / 2, y0 - 6, f"{length} model units (mm)", ha="center", va="top", fontsize=7)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", required=True)
    p.add_argument("--label", required=True, help="text shown on every image, e.g. 'Input: frontal.jpg'")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--pitch", type=float, default=0.0, help="tilt camera up/down (degrees)")
    a = p.parse_args()

    mesh = trimesh.load(a.mesh, process=False)
    verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    fig_all, axes = plt.subplots(1, len(DEFAULT_VIEWS), figsize=(3.2 * len(DEFAULT_VIEWS), 4.2))
    for ax_all, (name, yaw) in zip(axes, DEFAULT_VIEWS.items()):
        fig, ax = plt.subplots(figsize=(5, 6))
        v = draw(ax, verts, faces, yaw, a.pitch)
        scale_bar(ax, v)
        ax.set_title(f"{a.label}\nMICA reconstruction - view: {name} (yaw {yaw}°)", fontsize=9)
        fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        draw(ax_all, verts, faces, yaw, a.pitch)
        ax_all.set_title(f"{name} ({yaw}°)", fontsize=9)
    fig_all.suptitle(f"{a.label} - MICA canonical mesh (neutral pose & expression)", fontsize=11)
    fig_all.savefig(out / "all_views.png", dpi=150, bbox_inches="tight")
    print(f"Saved {len(DEFAULT_VIEWS) + 1} images to {out}")


if __name__ == "__main__":
    main()
