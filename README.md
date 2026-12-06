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
| Platform | Google Colab, NVIDIA Tesla T4 15 GB, driver 580.82.07 (see `results/environment.txt`) |
| OS | Ubuntu 24.04 LTS (Colab VM) |
| Python | 3.9 (separate micromamba env; Colab's default Python is too new for MICA's dependencies) |
| PyTorch | 1.13.0 (CUDA 11.7 build from PyPI; original `environment.yml` used 1.13.0 + CUDA 11.6) |
| NumPy | 1.23.4 |
| insightface / onnxruntime | 0.7 / 1.13.1 (CPU – detection only) |
| Other pins | see install cell in the notebook – all taken from `MICA/environment.yml` |

### External assets (not included in this repository)

These files have licences that do not allow redistribution. Obtain them as follows:

| Asset | Where | Put it in |
|---|---|---|
| FLAME 2020 model (`generic_model.pkl`) | register at https://flame.is.tue.mpg.de, accept the licence, download *FLAME 2020* | `MICA/data/FLAME2020/generic_model.pkl` (the zip has an inner `FLAME2020/` folder – move its files up one level) |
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
cd .. && python scripts/measure_landmarks.py --results results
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
  measure_landmarks.py    distances between the 68 predicted landmarks -> results/measurements.md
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

Both photographs were taken in the same session, in the same room, with the phone resting on a
support at approximately eye level and at a similar distance (~1–1.5 m).

| | frontal.jpg | profile.jpg |
|---|---|---|
| Camera / device | iPhone 17, front camera (20 mm equiv., f/1.9), phone on a support | same |
| Original resolution | 1737 × 3088 px (~5 MP) | 1737 × 3088 px (~5 MP) |
| Head rotation | ~0°, head upright, looking into the lens | ~90°, nose pointing to the image's left |
| Expression | neutral, mouth closed | neutral, mouth closed |
| Lighting / background | indoor warm ceiling light, plain beige wall | same |

Small deviations from the ideal setup: a light switch and a door frame are visible on the wall, the
overhead light casts a soft shadow under the nose, and the hairline/forehead is partly covered by hair.
A third photograph of the other side (`profile_extra.jpg`, not used as MICA input) was kept for the
independent check proposed in section 6.

Originals are submitted to ORTUS and are not published here.

**Preprocessing** (`scripts/prepare_images.py`, log in `logs_prepare.txt`): EXIF orientation applied,
metadata removed, longest side downscaled from 3088 px to 1600 px (→ 900 × 1600), saved as JPEG (quality 95).
No manual cropping. MICA then detects the face itself and aligns it to a 112 × 112 crop using 5 keypoints.

## 5. Results

### Detection (RetinaFace, 5 keypoints)

| | frontal.jpg | profile.jpg |
|---|---|---|
| Faces found | 1 | 1 |
| Detection score | 0.855 | 0.749 |
| Eye keypoints | (390, 833) and (524, 828) – both eyes, 134 px apart | (320, 699) and (328, 708) – **collapsed onto the one visible eye** |
| Mouth-corner keypoints | (407, 994) and (505, 989) | (303, 865) and (310, 870) – **collapsed** |

The detection images and aligned crops (`results/detection/`) are kept locally only, because they show the
author's face; they are git-ignored.

### Frontal input (`frontal.jpg`) – successful

![frontal views](results/screenshots/frontal/all_views_frontal.png)

Individual views: `results/screenshots/frontal/*.png`. Mesh: `results/frontal/frontal/mesh.obj` / `.ply`.

### Profile input (`profile.jpg`) – ran without error, result unreliable

MICA did **not** fail on the profile photo: the face was detected and a mesh was produced
(`logs/mica_profile.log`). However, the identity input was degenerate (see detection table), so this mesh
is a valid FLAME head but not a trustworthy reconstruction of the photographed person. It is shown here
as the profile result, not as a confirmation of the frontal one.

![profile views](results/screenshots/profile/all_views_profile.png)

### Frontal vs profile result

Both meshes share the FLAME topology, so vertices can be compared one-to-one
(`scripts/compare_meshes.py`):

![difference](results/screenshots/comparison/difference_heatmap.png)

Per-vertex distance: mean 3.27, median 3.01, 95th percentile 5.05, max 7.32 model mm.

Landmark measurements on the predicted meshes (`scripts/measure_landmarks.py` → `results/measurements.md`):

| measurement (model mm) | frontal.jpg | profile.jpg | difference |
|---|---:|---:|---:|
| outer eye corner distance (36-45) | 88.1 | 92.9 | +4.8 |
| inner eye corner distance (39-42) | 33.4 | 37.5 | +4.1 |
| face width at jaw/ear level (0-16) | 146.5 | 153.0 | +6.5 |
| lower jaw width (4-12) | 118.2 | 125.7 | +7.5 |
| nose length, nasion-subnasale (27-33) | 55.0 | 52.1 | -2.9 |
| nose width, alae (31-35) | 22.6 | 24.4 | +1.9 |
| nose tip depth in front of eye corners (30) | 47.1 | 48.2 | +1.2 |
| mouth width (48-54) | 46.5 | 47.6 | +1.1 |
| lower face height, subnasale-chin (33-8) | 72.2 | 70.2 | -2.0 |
| face height, nasion-chin (27-8) | 125.0 | 119.4 | -5.6 |
| chin depth in front of eye corners (8) | 17.7 | 17.6 | -0.0 |

Cosine similarity of the two 300-D shape codes: **0.653**.

## 6. Analysis

**What MICA observes vs. what it predicts.** MICA never measures depth in the photo. It only sees a
112 × 112 aligned crop, turns it into an ArcFace identity embedding and maps that embedding to FLAME shape
coefficients learned from 3D scans. Everything in the mesh is therefore a *prediction conditioned on how the
face looks*, and the output is always a neutral-expression, neutral-pose head without hair or texture.

**Preserved features (frontal input).** <!-- check against your photo and adjust --> The front view
reproduces the overall proportions visible in the photograph: a relatively wide face and jaw, a straight,
fairly long nose and a rounded chin. The ratio of face height (nasion–chin, 125 mm) to jaw width
(146 mm) is in the range expected for the face in the photo. Fine details visible in the photo – exact
eyelid shape, lip shape, skin and hair – are not represented, because FLAME's identity space is smooth and
MICA does not model texture or hair.

**Differences and their likely causes.**
- *Pose of the input:* the profile input changes the predicted shape substantially (jaw +7.5 mm wider,
  face 5.6 mm shorter), although it is the same person photographed minutes apart. The cause is the
  detection step: in the profile photo the hidden eye and mouth corner are placed on top of the visible
  ones, so the 5-point alignment produces a sideways crop that ArcFace (trained mostly on near-frontal
  faces) cannot interpret reliably.
- *Expression:* both photos are neutral, so expression is not a major factor; any slight tension of the lips
  is discarded anyway, because MICA predicts identity only.
- *Image quality / lighting:* warm overhead light and a soft shadow under the nose reduce contrast in the
  mid-face, but detection scores (0.86 frontal) show the face was found reliably.
- *Occlusion:* hair covers the forehead, temples and the top of the head; these regions show the largest
  differences between the two results (top of head and neck in the heat map), i.e. they are determined by the
  statistical model rather than by the image.

**Frontal vs. profile input.** Neither input failed technically. The frontal input is the reliable result.
The profile input produced a plausible-looking but different head: the two shape codes have a cosine
similarity of only 0.65, and the mesh is wider and shorter. Interestingly, nose and chin projection – the
features a profile shows best – are almost identical in both results (differences ≤ 1.2 mm). This does
not mean they are correct: it shows that MICA does not use the visible side contour of the profile photo
as geometric evidence; it again predicts them from the identity embedding.

**Why the two results differ.** Comparison with FLAME's average head (all shape coefficients = 0):

| measurement (model mm) | frontal.jpg | profile.jpg | average head | real face (ruler) |
|---|---:|---:|---:|---:|
| outer eye corner distance | 88.1 | 92.9 | 91.5 | 95 ± 3 |
| lower jaw width | 118.2 | 125.7 | 117.6 | – |
| nose length | 55.0 | 52.1 | 50.1 | 63 ± 3 |
| face height, nasion–chin | 125.0 | 119.4 | 117.5 | 130 ± 3 |

- **Profile result ≈ average face.** It is closer to the average head (2.2 mm vs 3.7 mm mean vertex
  distance). The profile crop gave the network little identity information, so it predicted a generic face.
- **Frontal result moves towards the real face,** but only partly: nose and face height are longer than
  average, as measured with the ruler, but still too short.
- **Exception – width:** the profile result is 6–8 mm wider. Hypothesis: the sideways crop shows cheek and
  ear, which the network reads as a broad face.

**Regions not visible in the input.**
- *Frontal photo:* nose depth and chin projection (only seen head-on), the shape of the ears from the side,
  the back and top of the skull (hair), the neck.
- *Profile photo:* the far side of the face, the face width and the left–right symmetry, the second eye.
- In both: everything under the hair. All of these come from FLAME's learned shape statistics.

**Visual plausibility vs. geometric accuracy.** Both meshes look like believable human heads and rotate
smoothly, and MICA reports them in millimetres. That is plausibility, not accuracy: the scale and
proportions come from a network trained on other people's scans and have not been checked against my face.
The fact that two photos of the same person give jaw widths 7.5 mm apart is itself evidence that the
millimetre values should not be reported as accurate.

**Proposed independent check.** Measure the same landmark distances on the real face with a ruler or
caliper and compare them with the table above, e.g. outer eye-corner distance (36–45), nose length
(27–33) and nasion–chin height (27–8). A second, geometric check: take `profile_extra.jpg` (the other side,
never seen by MICA), photographed with a ruler in the plane of the face for scale, and overlay it with the
side render `side_yaw-90.png` of the frontal-input mesh scaled to the same millimetres; the nose, lip and
chin contour should coincide if the predicted depth profile is right.

**Independent check performed (ruler).** I measured three of the landmark distances on my own face with a
ruler (3 repetitions each, averaged; estimated uncertainty ±3 mm because the face is curved and the
landmarks are soft-tissue points that are hard to locate exactly):

| measurement | real face (ruler) | frontal-input mesh | error | profile-input mesh | error |
|---|---:|---:|---:|---:|---:|
| outer eye corner distance (36-45) | 95 ± 3 mm | 88.1 mm | −6.9 mm (−7 %) | 92.9 mm | −2.1 mm |
| nose length, nasion–subnasale (27-33) | 63 ± 3 mm | 55.0 mm | −8.0 mm (−13 %) | 52.1 mm | −10.9 mm |
| face height, nasion–chin (27-8) | 130 ± 3 mm | 125.0 mm | −5.0 mm (−4 %) | 119.4 mm | −10.6 mm |

Interpretation:
- For the frontal input, all three predicted distances are **smaller** than the ruler values, by 5–8 mm
  (4–13 %), i.e. larger than the ±3 mm measurement uncertainty. The mesh therefore has a plausible
  overall size but does **not** reproduce my face to millimetre accuracy; the error is systematic
  (always too small), with the nose being the worst.
- The profile-input mesh happens to be closer for the eye distance but further off for nose length and
  face height; it is not better overall, which matches the conclusion that the profile result is unreliable.
- Part of the difference may come from the measurement itself: a straight ruler over a curved face, and
  landmark definitions that do not exactly match the mesh's landmark positions (e.g. where exactly the
  nasion or the lowest chin point is). A calibrated method – a caliper, or a photograph with a ruler in the
  plane of the face, or a 3D scan – would reduce this uncertainty.

## 7. Known errors and limitations

Problems encountered while reproducing the run (all fixed in the notebook):
- **Google Drive quota** for `mica.tar` ("Too many users have viewed or downloaded this file recently") –
  gdown cannot download it; workaround: download in the browser and copy from own Google Drive.
  The single-host distribution of the weights is a reproducibility risk of the original project.
- **FLAME zip layout:** `FLAME2020.zip` contains an inner `FLAME2020/` folder, so `generic_model.pkl` ended
  up one level too deep and MICA crashed with `FileNotFoundError ... generic_model.pkl`; fixed by moving the
  files up.
- **No GPU:** the first run was on a CPU runtime and failed with
  `RuntimeError: Found no NVIDIA driver on your system` – MICA's `demo.py` requires CUDA; fixed by selecting a T4 runtime.
- **Dependency versions:** Colab's default Python 3.12 / NumPy 2 cannot run MICA's pinned dependencies
  (`chumpy`, `np.Inf`); solved with a separate Python 3.9 env. `chumpy` and `insightface` need
  `--no-build-isolation`.
- **File naming:** the profile photo was first uploaded as `perfil.jpg`; the notebook expects `profile.jpg`.

Limitations of the method and of this work:
- MICA outputs identity shape only: no expression, pose, texture, hair or eyes' gaze.
- A strict 90° profile is outside the conditions MICA's face detector/ArcFace are designed for; the profile
  result should not be used as a reconstruction.
- Only two photographs and no ground-truth scan; accuracy was only checked with a ruler (±3 mm).
- The front camera is wide-angle (20 mm equivalent). At ~1–1.5 m the perspective distortion is small,
  but a longer focal length (rear camera with 2× zoom) from further away would give a more orthographic
  view of the face and is preferable for shape estimation.
- `render_views.py` is a simple orthographic renderer with flat shading.

## 8. Credits and AI assistance

- MICA © Max Planck Institute for Intelligent Systems – used under its licence for non-commercial research.
- FLAME model © MPI-IS. InsightFace models © InsightFace project.
- AI assistance: Claude (Anthropic) helped set up the Colab environment, write the helper scripts in
  `scripts/`, debug the asset-download problems and draft this README.
- My own work: I took and selected the photographs (and retook the frontal one after reviewing the
  first attempt), ran the pipeline in Google Colab, solved the errors that came up together with the AI
  assistant (GPU runtime, Google Drive quota, FLAME folder layout, file naming), measured my face with a
  ruler for the independent check, and reviewed the analysis against my photographs and results.
