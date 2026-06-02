# Hoang YOLO — Fruit Freshness Classifier

YOLO26-cls model trained on 9-class fruit freshness dataset (3 fruits × 3 states).

## Classes

| | Fresh | Unripe | Rotten |
|---|---|---|---|
| Apples | freshapples | unripeapples | rottenapples |
| Banana | freshbanana | unripebanana | rottenbanana |
| Oranges | freshoranges | unripeoranges | rottenoranges |

## Repo content

| | Description |
|---|---|
| `*.py` | Training, evaluation, dataset cleaning scripts |
| `*.pt` | Trained model weights (LFS) |
| `report.md` + `report_assets/` | Training report, metrics, confusion matrix |
| `manifest*.csv` | Dataset manifests |
| `handover/` | Final handover artifacts |

## Tài liệu vấn đáp

Xem [`VAN_DAP.md`](VAN_DAP.md) — tài liệu lý thuyết + Q&A phản biện
chuẩn bị vấn đáp YOLO classification.

## Dataset

Dataset folders (`dataset/`, `dataset_clean/`, `dataset_clean2/`) **NOT included**
— too large for GitHub LFS free tier. Shared separately:

- Google Drive: <add link here>
- Size: ~6 GB total, ~15k images
- Layout: `dataset_clean2/{train,val,test}/<class>/<image>`

To reproduce training, download dataset and place under repo root with original folder names.

## Quick start

```bash
# Install
pip install ultralytics

# Train
yolo classify train data=dataset_clean2 model=yolo26l-cls.pt epochs=50 imgsz=224

# Predict
yolo classify predict model=yolo26l-cls.pt source=path/to/image.jpg
```

## Files of interest

- `build_group_split_v2.py` — group-aware train/val/test split (no leakage)
- `check_leakage.py` — verify split integrity
- `eval_report.py` — per-class metrics + confusion matrix
- `make_evidence_images.py` — sample prediction grid for report

## License

For academic use only.
