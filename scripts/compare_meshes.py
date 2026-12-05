"""Compare two MICA meshes (e.g. frontal-input vs profile-input).

Both meshes share the FLAME topology (5023 vertices, same vertex order) and
are in the same canonical pose, so vertex i in mesh A corresponds to vertex i
in mesh B. The per-vertex distance shows how much the *predicted identity
shape* changed between the two input photographs.

This is a consistency check between two predictions - NOT an accuracy
measurement against the real face.

Usage:
    python scripts/compare_meshes.py --a results/frontal/mesh.obj \
        --b results/profile/mesh.obj --out results/screenshots/comparison
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh

from render_views import draw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p.add_argument("--label_a", default="frontal.jpg"); p.add_argument("--label_b", default="profile.jpg")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    A = trimesh.load(a.a, process=False); B = trimesh.load(a.b, process=False)
    va, vb, faces = np.asarray(A.vertices), np.asarray(B.vertices), np.asarray(A.faces)
    assert va.shape == vb.shape, "meshes must share FLAME topology"
    d = np.linalg.norm(va - vb, axis=1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    vmax = max(np.percentile(d, 99), 1e-6)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6))
    for ax, yaw in zip(axes, [0, 45, 90]):
        draw(ax, va, faces, yaw, colors=d, cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(f"yaw {yaw}°", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, vmax))
    fig.colorbar(sm, ax=axes, fraction=0.025, label="vertex distance (model mm)")
    fig.suptitle(f"Shape difference: {a.label_a} result vs {a.label_b} result", fontsize=11)
    fig.savefig(out / "difference_heatmap.png", dpi=150, bbox_inches="tight")

    # overlaid side silhouettes
    fig, ax = plt.subplots(figsize=(5, 6))
    for v, col, lab in [(va, "tab:blue", a.label_a), (vb, "tab:red", a.label_b)]:
        vv = (v - va.mean(0)) @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).T  # yaw 90
        ax.scatter(vv[:, 0], vv[:, 1], s=0.3, c=col, alpha=0.4, label=lab)
    ax.set_aspect("equal"); ax.legend(markerscale=20); ax.set_title("Side view point overlay")
    fig.savefig(out / "side_overlay.png", dpi=150, bbox_inches="tight")

    stats = (f"mean={d.mean():.2f} median={np.median(d):.2f} p95={np.percentile(d, 95):.2f} "
             f"max={d.max():.2f} (model mm)")
    (out / "difference_stats.txt").write_text(stats + "\n")
    print(stats)


if __name__ == "__main__":
    main()
