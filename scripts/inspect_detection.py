"""Show what MICA's face detector sees in each input photo.

MICA (demo.py) uses InsightFace RetinaFace ('antelopev2') to find the face and
5 keypoints (2 eye centres, nose tip, 2 mouth corners). Those 5 points are
used to warp the face into a 112x112 ArcFace crop - the only thing MICA's
identity network looks at. If the keypoints are wrong (e.g. a hidden eye in
a profile photo), the identity embedding - and therefore the shape - is wrong.

Run inside the MICA environment from the repository root:
    python scripts/inspect_detection.py --src input/frontal --out results/detection
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.utils import face_align

KP_NAMES = ["eye_1", "eye_2", "nose", "mouth_1", "mouth_2"]
COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True); p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    app = FaceAnalysis(name="antelopev2", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(224, 224))  # same settings as MICA's LandmarksDetector

    report = []
    for f in sorted(Path(a.src).glob("*.*")):
        img = cv2.imread(str(f))
        bboxes, kpss = app.det_model.detect(img, max_num=0, metric="default")
        if bboxes.shape[0] == 0:
            report.append(f"{f.name}: NO FACE DETECTED")
            cv2.imwrite(str(out / f"{f.stem}_no_detection.jpg"), img)
            continue
        vis = img.copy()
        t = max(2, img.shape[1] // 300)
        for b, k in zip(bboxes, kpss):
            x1, y1, x2, y2 = b[:4].astype(int)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), t)
            cv2.putText(vis, f"score {b[4]:.2f}", (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, t / 3, (255, 255, 255), t)
            for (x, y), c in zip(k.astype(int), COLORS):
                cv2.circle(vis, (x, y), t * 4, c, -1)
        cv2.imwrite(str(out / f"{f.stem}_detection.jpg"), vis)
        crop = face_align.norm_crop(img, landmark=kpss[0], image_size=224)
        cv2.imwrite(str(out / f"{f.stem}_aligned_crop.jpg"), crop)
        report.append(f"{f.name}: {len(bboxes)} face(s), score={bboxes[0, 4]:.3f}, "
                      + ", ".join(f"{n}=({x:.0f},{y:.0f})" for n, (x, y) in zip(KP_NAMES, kpss[0])))
    (out / "detection_report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
