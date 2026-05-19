# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

Single-notebook Kaggle competition entry: **The 3LC Cotton Weed Detection Challenge**. All code lives in `3lc-cwdc-notebook-code.ipynb`. The notebook trains YOLOv8n on a 3-class object detection dataset (carpetweed, morningglory, palmer_amaranth) and produces `submission.csv` for Kaggle.

Reference notebook: https://www.kaggle.com/code/noorchauhan/cotton-weed-detection-challenge-starter-notebook

## Execution Environment

The notebook is **designed to run on Kaggle**, not locally. Hard-coded paths:

- Dataset input: `/kaggle/input/the-3lc-cotton-weed-detection-challenge/cotton_weed_competition_dataset`
- Working dir: `/kaggle/working`
- 3LC tables persist at: `/root/.local/share/3LC/projects/kaggle_cotton_weed_detection/datasets/`

If running outside Kaggle, paths in cells 6, 7, 13, 22, 27 must be rewritten. There is no `requirements.txt`, no `setup.py`, no test suite — only the notebook.

## Pipeline (Cell Order Matters)

1. **Install + login** (cells 1-2): `pip install 3lc`, `3lc login <API_KEY>`. The API key in cell 2 is the user's personal 3LC key — do not regenerate or rotate it without asking.
2. **Build dataset YAML** (cell 6): writes `/kaggle/working/dataset_fixed.yaml` with 3 class names. `nc=3` and class IDs `{0: carpetweed, 1: morningglory, 2: palmer_amaranth}` are fixed by competition.
3. **Register 3LC tables** (cell 13): creates `cotton_weed_competition_dataset-train1` and `-val1` under project `kaggle_cotton_weed_detection`. Idempotent via `tlc.Table.from_names(...)` try/except — safe to re-run.
4. **Install training deps** (cell 15): `ultralytics`, CUDA-12.1 torch, `3lc-ultralytics`, `pacmap`. Cell 12 pins `numpy==1.26.4` + `pyarrow==10.0.1` to satisfy `tlc-ultralytics` (numpy 2.x breaks it). If the install fails, the cell header says "RESTART AND RUN UP TO SELECTED CELL" — follow that, do not skip.
5. **Load tables + train** (cell 16): `tlc.Table.from_names(...).latest()` loads the latest edited version from the 3LC Dashboard. `YOLO("yolov8n.pt")` then `model.train(tables=tables, ...)`. Outputs go to `runs/detect/{RUN_NAME}/weights/best.pt`.
6. **Predict on test** (cell 22): `model.predict(source=TEST_DIR, save_txt=True, save_conf=True, conf=0, imgsz=640)`. `conf=0` keeps all boxes (300 per image) — this is intentional for the mAP metric. Saves YOLO-format labels in `predictions/labels/`.
7. **Build submission** (cell 27): converts YOLO `class xc yc w h conf` → Kaggle `class conf xc yc w h` (confidence position changes from last to second), writes `submission.csv`. Images with no detections get `"no box"`.

## Competition Constraints (Do Not Violate)

- **Model**: YOLOv8n only. No swapping to v8s/v8m/v11/etc.
- **Image size**: `imgsz=640`. Fixed.
- **Allowed to tune**: hyperparameters (lr, batch, epochs, warmup, optimizer), augmentation (mosaic, mixup, hsv_*, degrees, translate, scale, fliplr, copy_paste), confidence threshold, and data-quality edits in the 3LC Dashboard. See cell 29 for the host's allowed-knobs list.
- **Kaggle limit**: 3 submissions per day, pick up to 2 for final judging.

## 3LC Workflow

The whole point of using 3LC is **iterative data-centric improvement**:

1. Train baseline → upload run to `https://dashboard.3lc.ai/`.
2. Inspect false negatives, false positives, class confusion, poor localization in the Dashboard.
3. Edit labels/filter rows in the Dashboard. This creates a new table revision.
4. Re-run cell 16 — `.latest()` automatically picks up the edited revision. **Skip cell 13** on re-train (the comment in the cell says so).
5. Change `RUN_NAME` in cell 16 each iteration (e.g. `"v2_fixed_labels"`) so the Dashboard keeps runs separate.

To pin a specific table revision instead of the latest, swap to Option 2 in cell 16 (`tlc.Table.from_url(URL)`).

## Submission Format Pitfall

YOLO label files store `class xc yc w h conf` (confidence last). Kaggle expects `class conf xc yc w h` (confidence second). Cell 27 reorders explicitly:
```python
class_id = parts[0]; conf = parts[5]; xc, yc, w, h = parts[1:5]
```
If you regenerate cell 27, preserve this reorder. `"no box"` is the required sentinel for images with zero detections.

## Output Artifacts

- `runs/detect/{RUN_NAME}/weights/best.pt` — final model for inference (use this, not `last.pt`).
- `predictions/labels/*.txt` — YOLO-format test predictions, one file per image.
- `submission.csv` — Kaggle upload, two columns `image_id,prediction_string`.
- `/kaggle/working/output.zip` and `/kaggle/working/predictions.zip` (cells 17, 28) — for downloading off Kaggle.
