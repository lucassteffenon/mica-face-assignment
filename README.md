# 3D Face Reconstruction from a Single Image – MICA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lucassteffenon/mica-face-assignment/blob/main/notebooks/MICA_colab.ipynb)

Practical assignment: run an existing single-image 3D face reconstruction method on my own
frontal and profile photographs, visualise the output and analyse what the method *observes*
versus what it *predicts*.

- **Method:** MICA – *Towards Metrical Reconstruction of Human Faces* (Zielonka, Bolkart, Thies, ECCV 2022)
- **Original repository:** https://github.com/Zielon/MICA (included as a git submodule in `MICA/`, pinned to commit `af22e7a5810d474bc28a1433db533723d6bd2b07`)
- **Run in:** Google Colab (`notebooks/MICA_colab.ipynb`)

## 1. Why MICA

MICA predicts the **identity shape** of a face as a FLAME head mesh, with an emphasis on *metric*
proportions (the mesh is output in millimetres). It does not try to reproduce expression, pose or
texture: the output is always a neutral-expression, neutral-pose head. That makes it a good fit for
this assignment's question – *which facial proportions are preserved?* – because pose and expression
are factored out and only the identity geometry is left to inspect.

How it works (inference):

```
photo ──RetinaFace──► face box + 5 keypoints ──warp──► 112×112 aligned crop
      ──ArcFace (face-recognition network)──► 512-D identity embedding
      ──MICA mapping network──► 300 FLAME shape coefficients
      ──FLAME model──► mesh: 5023 vertices, 9976 triangles (mm)
```

Important consequence: MICA never looks at the 3D geometry of the photo directly. It sees an
identity *embedding* learned for recognising people, and maps it to a plausible shape learned from
~2300 3D scans. Everything – including the nose depth in a frontal photo, the ears and the back
of the head – is a **prediction**.

## 2. Environment

| Item | Value |
|---|---|
| Platform | Google Colab, TODO GPU (see `results/environment.txt`) |
| OS | TODO |
| Python | 3.9 (separate micromamba env; Colab's default Python is too new for MICA's dependencies) |
| PyTorch | 1.13.0 (CUDA 11.7 build from PyPI; original `environment.yml` used 1.13.0 + CUDA 11.6) |
| NumPy | 1.23.4 |
| insightface / onnxruntime | 0.7 / 1.13.1 (CPU – detection only) |
| Other pins | see install cell in the notebook – all taken from `MICA/environment.yml` |

### External assets (not included in this repository)

These files have licences that do not allow redistribution. Obtain them as follows:

| Asset | Where | Put it in |
|---|---|---|
| FLAME 2020 model (`generic_model.pkl`) | register at https://flame.is.tue.mpg.de, accept the licence, download *FLAME 2020* | `MICA/data/FLAME2020/` |
| MICA pretrained weights `mica.tar` | Google Drive link in the MICA README (id `1bYsI_spptzyuFmfLYqYkcJA6GZWZViNt`). Often blocked by Drive quota for scripted downloads → download in the browser, upload to own Drive `MyDrive/MICA_assets/`, the notebook copies it from there | `MICA/data/pretrained/mica.tar` |
| InsightFace `antelopev2` | official release https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip (MICA's `install.sh` uses a Google Drive mirror) | `~/.insightface/models/antelopev2/*.onnx` |

The notebook downloads all three (FLAME asks for your own credentials).

## 3. How to reproduce

1. Open `notebooks/MICA_colab.ipynb` in Google Colab, select **Runtime → T4 GPU**.
2. Run all cells in order (`REPO_URL` already points to this repository):
   1. clone repo + MICA submodule
   2. create Python 3.9 env and install pinned dependencies
   3. download FLAME / MICA / antelopev2
   4. upload `frontal.jpg` and `profile.jpg`
   5. preprocessing → detection check → MICA → renders → comparison
   6. download `mica_results.zip`

Core commands (run from `MICA/` with the env's Python):

```bash
python ../scripts/prepare_images.py --src ../photos/original --dst ../photos/prepared --max_side 1600
python ../scripts/inspect_detection.py --src ../input/frontal --out ../results/detection/frontal
python demo.py -i ../input/frontal -o ../results/frontal -a ../results/arcface_frontal -m data/pretrained/mica.tar
python demo.py -i ../input/profile -o ../results/profile -a ../results/arcface_profile -m data/pretrained/mica.tar
python ../scripts/render_views.py --mesh ../results/frontal/frontal/mesh.obj --label "Input: frontal.jpg" --out ../results/screenshots/frontal
python ../scripts/render_views.py --mesh ../results/profile/profile/mesh.obj --label "Input: profile.jpg" --out ../results/screenshots/profile
python ../scripts/compare_meshes.py --a ../results/frontal/frontal/mesh.obj --b ../results/profile/profile/mesh.obj --out ../results/screenshots/comparison
```

### Repository layout

```
MICA/                     original project (git submodule, unmodified)
notebooks/MICA_colab.ipynb  full reproducible run
scripts/
  prepare_images.py       EXIF rotation, metadata removal, resize (originals untouched)
  inspect_detection.py    draws RetinaFace box + 5 keypoints, saves aligned crop
  render_views.py         renders a mesh from 5 yaw angles (matplotlib, no OpenGL)
  compare_meshes.py       per-vertex distance between frontal- and profile-input meshes
results/
  frontal/frontal/        mesh.obj, mesh.ply, identity.npy, kpt7.npy, kpt68.npy
  profile/profile/        same, if the profile run succeeded
  screenshots/            labelled renders
  environment.txt         exact versions/hardware of the run
logs/                     console output of every run
```

### Changes to the original project

- **No changes to MICA's source code.** `demo.py` is used as-is; only `-i/-o/-a/-m` arguments are passed.
- Environment: installed with pip in a Python 3.9 env instead of `conda env create -f environment.yml`
  (same package versions; PyTorch CUDA 11.7 build instead of 11.6). `chumpy` and `insightface` must be
  installed with `--no-build-isolation`, otherwise they are compiled against a newer NumPy and fail.
- Added scripts in `scripts/` (preprocessing, detection inspection, rendering, comparison) – MICA's demo only saves meshes, no images.

## 4. Input photographs

| | frontal.jpg | profile.jpg |
|---|---|---|
| Camera / device | TODO | TODO |
| Original resolution | TODO | TODO |
| Head rotation | ~0° | ~90° to the TODO (left/right) |
| Lighting / background | TODO | TODO |

Originals are submitted to ORTUS and are not published here.

**Preprocessing** (`scripts/prepare_images.py`): EXIF orientation applied, metadata removed, longest side
downscaled to 1600 px, saved as JPEG (quality 95). No manual cropping. MICA itself then detects the face and
aligns it to a 112×112 crop using 5 keypoints.

## 5. Results

### Frontal input (`frontal.jpg`)

Detection: TODO (score, keypoints – `results/detection/frontal/`)

![frontal views](results/screenshots/frontal/all_views.png)

### Profile input (`profile.jpg`)

Detection: TODO

TODO: either the renders, or the error message from `logs/mica_profile.log` + screenshot.

![profile views](results/screenshots/profile/all_views.png)

### Frontal vs profile

![difference](results/screenshots/comparison/difference_heatmap.png)

Difference statistics: TODO (`results/screenshots/comparison/difference_stats.txt`)

## 6. Analysis

TODO – write in your own words, answering:

1. **Preserved features.** Which proportions from the photo appear in the mesh (face width/height ratio,
   nose length/width, jaw width, chin shape, forehead)? Compare the front render with the frontal photo
   and the side render with the profile photo.
2. **Differences / defects** and their likely cause (pose, expression, lighting, image resolution,
   hair/beard/glasses occlusion). Note that MICA always outputs a neutral expression and no hair.
3. **Frontal vs profile input.** Did the profile photo fail or succeed? Look at the detection image:
   where were the hidden eye and mouth corner placed? ArcFace was trained mostly on near-frontal faces,
   so a 90° profile gives an unreliable identity embedding.
4. **Unseen regions.** In the frontal photo: nose depth, chin projection, ear shape, back of the head.
   In the profile photo: the far side of the face, face width. These come from the statistical shape model.
5. **Plausibility vs accuracy.** A smooth, realistic render does not prove correct dimensions; MICA reports
   millimetres, but without a reference these numbers are not verified.
6. **Proposed independent check.** TODO – e.g. measure 2–3 distances on the real face with a ruler/caliper
   (inter-pupillary distance, nose length, face width) and compare with the same landmarks on the mesh; or
   overlay the mesh's side silhouette (`side_yaw±90.png`) on a third, scaled profile photo taken with a
   ruler in frame.

## 7. Known errors and limitations

- TODO (e.g. profile detection result, Google Drive quota errors, ...)
- MICA outputs identity shape only: no expression, pose, texture or hair.
- `render_views.py` is a simple painter's-algorithm renderer (orthographic, flat shading).

## 8. Credits and AI assistance

- MICA © Max Planck Institute for Intelligent Systems – used under its licence for non-commercial research.
- FLAME model © MPI-IS. InsightFace models © InsightFace project.
- AI assistance: Claude (Anthropic) helped set up the Colab environment, write the helper scripts in
  `scripts/` and structure this README. TODO: describe what you checked/changed yourself.
