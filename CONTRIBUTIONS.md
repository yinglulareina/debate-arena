# Contributions Log

One line per piece of work: date, name, what was done.

| Date | Who | What |
|---|---|---|
| 2026-12-04 | Yongxuan Li | RAGTruth data preparation and shared token alignment for the detector (`scripts/prepare_ragtruth.py`, `detector/align.py`, D26) |
| 2026-12-05 | Yongxuan Li | Detector training and evaluation scripts and Colab notebook; trained run 1 (ModernBERT-base) on a T4 (`scripts/train_detector.py`, `eval_ragtruth.py`, `notebooks/train_detector.ipynb`) |
| 2026-12-05 | Yongxuan Li | Threshold tuning on validation data (`scripts/tune_threshold.py`, threshold 0.2 for run 1) |
| 2026-12-05 | Yongxuan Li | Labeling tool with lexical and semantic hints (`scripts/label_tool.py`, D27); labeled the 170 in-domain sentences as second annotator |
| 2026-12-05 | Yongxuan Li | Trained detector wrapper following docs/INTERFACE.md (`detector/detector.py`), passes the contract tests |
| 2026-12-05 | Yongxuan Li | Joined vs separate evidence comparison on simulated app input (`scripts/compare_evidence_modes.py`, D28) |
| 2026-12-05 | Yongxuan Li | Run 2 with app-like augmented training data (`scripts/augment_ragtruth.py`, `notebooks/train_detector_run2.ipynb`, D29); in-domain evaluation of run 1 and run 2 |
| 2026-12-05 | Yongxuan Li | Published run 2 on the Hugging Face Hub (public): `Yongxuan-Gloria/debate-arena-detector`; `detector.py` falls back to it when `weights/` is missing |
