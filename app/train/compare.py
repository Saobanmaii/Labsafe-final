"""BƯỚC 4 — So sánh các phiên bản LabSafe-6 trên 62 ảnh đánh giá (nhãn đa số của 3 người chấm).

Mỗi mô hình được thay vào bảng kiểm hiện tại (app/checklist.yaml), chạy nhận diện + bộ luật trên 62 ảnh,
rồi tính Cohen's κ, F1 từng tiêu chí và số lần khớp người chấm. Thêm một dòng tắt bước lọc chai trên bình.

    python app/train/compare.py --models models/labsafe6_v2.pt models/labsafe6_v3.pt
Kết quả: outputs/compare_labsafe6.csv
"""
import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))

import pandas as pd  # noqa: E402

from core.config import load_checklist, load_zones  # noqa: E402
from core.detector import Detector  # noqa: E402
from core.evaluation import detect_dataset, majority_labels, metrics, predict_dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["models/labsafe6_v3.pt"])
args = ap.parse_args()

base = load_checklist()
zones, gold = load_zones(), majority_labels()
CRIT = ["C1", "C2", "C3", "C4"]


def run(tag, cfg):
    cache = detect_dataset(cfg, Detector(cfg["detector"]))
    pred = predict_dataset(cfg, cache, zones)
    m = metrics(pred, gold)
    agree = sum(int(pred.loc[i, k]) == int(gold.loc[i, k]) for i in pred.index for k in CRIT if pd.notna(pred.loc[i, k]))
    print(f"== {tag}: khớp {agree}/248")
    print(m[["Tiêu chí", "Khớp", "κ", "F1 (vi phạm)"]].to_string(index=False))
    return m.assign(**{"Cấu hình": tag, "Khớp / 248": agree})


rows = []
for model in args.models:
    cfg = copy.deepcopy(base)
    cfg["detector"]["custom_model"] = model
    cfg["detector"]["custom_enabled"] = True
    rows.append(run(Path(model).stem, cfg))
cfg = copy.deepcopy(base)
cfg["detector"]["suppress_on_extinguisher"]["enabled"] = False
rows.append(run("bảng kiểm hiện tại, tắt lọc chai trên bình", cfg))

out = ROOT / "outputs" / "compare_labsafe6.csv"
pd.concat(rows).to_csv(out, index=False, encoding="utf-8-sig")
print("\nĐã lưu", out)
