"""Measure distances between MICA's 68 predicted landmarks (kpt68.npy, model mm).

These are distances on the *predicted* mesh. They can be compared between the
frontal- and profile-input results (consistency) or against tape/caliper
measurements of the real face (independent check). They are NOT verified
millimetre accuracy on their own.

Landmark indices follow the iBUG 68-point convention:
0/16 jaw sides at ear level, 4/12 lower jaw, 8 chin, 27 nose bridge (nasion),
30 nose tip, 31/35 nose wings, 33 subnasale, 36/45 outer eye corners,
39/42 inner eye corners, 48/54 mouth corners.
FLAME canonical axes: x = left/right, y = up, z = towards the viewer.

Usage:
    python scripts/measure_landmarks.py --results results --views frontal profile
"""
import argparse
from pathlib import Path

import numpy as np

MEASURES = {
    "outer eye corner distance (36-45)": ("d", 36, 45),
    "inner eye corner distance (39-42)": ("d", 39, 42),
    "face width at jaw/ear level (0-16)": ("d", 0, 16),
    "lower jaw width (4-12)": ("d", 4, 12),
    "nose length, nasion-subnasale (27-33)": ("d", 27, 33),
    "nose width, alae (31-35)": ("d", 31, 35),
    "nose tip depth in front of eye corners (30)": ("z", 30, None),
    "mouth width (48-54)": ("d", 48, 54),
    "lower face height, subnasale-chin (33-8)": ("d", 33, 8),
    "face height, nasion-chin (27-8)": ("d", 27, 8),
    "chin depth in front of eye corners (8)": ("z", 8, None),
}


def measure(k):
    eyes_z = k[[36, 39, 42, 45], 2].mean()
    out = {}
    for name, (kind, a, b) in MEASURES.items():
        out[name] = np.linalg.norm(k[a] - k[b]) if kind == "d" else k[a, 2] - eyes_z
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--views", nargs="+", default=["frontal", "profile"])
    a = p.parse_args()
    data = {}
    for v in a.views:
        f = Path(a.results, v, v, "kpt68.npy")
        if f.exists():
            data[v] = measure(np.load(f)[0])
    views = list(data)
    lines = ["| measurement (model mm) | " + " | ".join(f"{v}.jpg" for v in views)
             + (" | difference |" if len(views) == 2 else " |"),
             "|---|" + "---:|" * (len(views) + (1 if len(views) == 2 else 0))]
    for name in MEASURES:
        vals = [data[v][name] for v in views]
        row = f"| {name} | " + " | ".join(f"{x:.1f}" for x in vals)
        if len(views) == 2:
            row += f" | {vals[1] - vals[0]:+.1f}"
        lines.append(row + " |")
    if len(views) == 2:
        sa = np.load(Path(a.results, views[0], views[0], "identity.npy"))
        sb = np.load(Path(a.results, views[1], views[1], "identity.npy"))
        lines.append("")
        lines.append(f"Shape-code cosine similarity: {sa @ sb / np.linalg.norm(sa) / np.linalg.norm(sb):.3f} "
                     f"(norms: {np.linalg.norm(sa):.2f} / {np.linalg.norm(sb):.2f})")
    text = "\n".join(lines)
    Path(a.results, "measurements.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
