# The 3LC Cotton Weed Detection Challenge

Kaggle competition solution for detecting three weed species in cotton field imagery using **YOLOv8n** and the **3LC** data-centric AI platform.

All code lives in a single Jupyter notebook: [`3lc-cwdc-notebook-code.ipynb`](./3lc-cwdc-notebook-code.ipynb).

## Task

Object detection on 3 classes:

| ID | Class |
|----|-------|
| 0  | carpetweed |
| 1  | morningglory |
| 2  | palmer_amaranth |

Dataset split: **542** train / **133** val / **170** test images.

## Pipeline

1. **Environment setup** — install `3lc`, log in with API key.
2. **Dataset config** — generate a YOLO `dataset.yaml` pointing at the Kaggle input dir.
3. **3LC registration** — wrap the YOLO dataset into versioned 3LC Tables (`tlc.Table.from_yolo`).
4. **Train** — `YOLOv8n` via `tlc-ultralytics` with 3LC run tracking (`Settings(image_embeddings_dim=2)`).
5. **Predict** — run inference on the test set at `imgsz=640`, `conf=0` (all boxes kept).
6. **Convert to submission** — reorder YOLO `class xc yc w h conf` into Kaggle `class conf xc yc w h` and write `submission.csv`.
7. **Iterate via 3LC Dashboard** — fix labels, drop bad samples, re-train on the latest table revision.

## How to Run

This notebook is **built for Kaggle**. Paths are hard-coded under `/kaggle/input/` and `/kaggle/working/`.

### On Kaggle
1. Open the notebook in a Kaggle Editor session with GPU enabled (Tesla T4 is sufficient).
2. Attach the competition dataset `the-3lc-cotton-weed-detection-challenge`.
3. Replace the 3LC API key in cell 2 with your own (`!3lc login <YOUR_KEY>`).
4. Run cells top-to-bottom. On the **first run only**, execute cell 13 (3LC table registration). On every subsequent re-train, skip cell 13.
5. Download `submission.csv` and upload it to the competition.

### Locally (advanced)
You must rewrite the paths in cells **6, 7, 13, 22, 27** to point at your local dataset, and install:

```bash
pip install 3lc numpy==1.26.4 pyarrow==10.0.1 tlc-ultralytics ultralytics pacmap
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Competition Rules — Allowed Knobs

- Model is **fixed** to YOLOv8n.
- Input size is **fixed** to `640`.
- You **may** tune: learning rate, batch size, epochs, optimizer (`SGD`/`Adam`/`AdamW`), warmup, augmentation (`mosaic`, `mixup`, `copy_paste`, `hsv_*`, `degrees`, `translate`, `scale`, `fliplr`), confidence threshold, and **data quality** (via the 3LC Dashboard).
- 3 submissions/day on Kaggle; 2 picks for final judging.

## 3LC Iterative Improvement

The interesting part of this repo. The workflow:

```
train baseline ──► open run in https://dashboard.3lc.ai/
                          │
                          ▼
              inspect FN / FP / class confusion
                          │
                          ▼
              fix labels & filter rows in Dashboard
                          │  (creates new table revision)
                          ▼
              re-run training cell — `.latest()` picks
                          │   up the edited revision
                          ▼
              compare runs in Dashboard, repeat
```

Change `RUN_NAME` in cell 16 each iteration (e.g. `v2_fixed_labels`) so runs stay separate.

## Submission Format

Two columns: `image_id,prediction_string`.

Each `prediction_string` is space-separated boxes in the order `class conf x_center y_center width height` (normalized YOLO coords, **confidence in position 2 — not last**). Images with no detections use the literal string `no box`.

Example:

```
20190613_6062W_CM_29,1 0.935422 0.48673 0.481017 0.359838 0.734136 ...
```

## Output Artifacts

| Path | Contents |
|------|----------|
| `runs/detect/{RUN_NAME}/weights/best.pt` | trained model — **use this for inference** |
| `runs/detect/{RUN_NAME}/weights/last.pt` | last-epoch checkpoint |
| `runs/detect/{RUN_NAME}/results.csv` + `*.png` | training curves, confusion matrices |
| `predictions/labels/*.txt` | per-image YOLO predictions on the test set |
| `submission.csv` | Kaggle upload file |
| `/kaggle/working/output.zip`, `/kaggle/working/predictions.zip` | bundles to download off Kaggle |

## Repository Layout

```
.
├── 3lc-cwdc-notebook-code.ipynb   # entire pipeline (30 cells)
├── CLAUDE.md                      # guidance for Claude Code sessions
└── README.md                      # this file
```

## References

- Starter notebook: https://www.kaggle.com/code/noorchauhan/cotton-weed-detection-challenge-starter-notebook
- 3LC docs: https://docs.3lc.ai/
- 3LC Dashboard: https://dashboard.3lc.ai/
- Ultralytics YOLOv8: https://docs.ultralytics.com/
