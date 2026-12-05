"""Chạy hệ thống trên bộ 62 ảnh có nhãn và in κ so với nhãn đa số của 3 người chấm (không cần giao diện).

    python app/batch.py                 # bảng kiểm hiện tại (app/checklist.yaml)
    python app/batch.py --no-filter     # tắt bước lọc chai nằm trên bình chữa cháy (để so sánh)
"""
import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.config import load_checklist, load_zones  # noqa: E402
from core.detector import Detector  # noqa: E402
from core.evaluation import detect_dataset, majority_labels, metrics, predict_dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--no-filter", action="store_true", help="tắt bước lọc chai nằm trên bình chữa cháy")
args = ap.parse_args()

cfg = load_checklist()
if args.no_filter:
    cfg = copy.deepcopy(cfg)
    cfg["detector"]["suppress_on_extinguisher"]["enabled"] = False

zones = load_zones()
cache = detect_dataset(cfg, Detector(cfg["detector"]),
                       progress=lambda f, n: print(f"\r  phát hiện {f:.0%} {n}   ", end=""))
print()
pred = predict_dataset(cfg, cache, zones)
print(metrics(pred, majority_labels()).to_string(index=False))
