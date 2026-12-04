"""BƯỚC 1c — Đưa ảnh nhóm tự chụp (đã gán nhãn trên Roboflow) vào dạng dùng được để train.

Roboflow thường thu ảnh về 512x512 (kéo méo) khi xuất -> bình, chai ở xa chỉ còn vài điểm ảnh.
Nhãn YOLO lưu theo tỉ lệ 0..1 nên ghép lại được với ẢNH GỐC độ phân giải cao (kéo méo không đổi toạ độ tỉ lệ).

Script này:
  1. đọc file zip (hoặc thư mục) Roboflow xuất dạng YOLOv8,
  2. tìm ảnh gốc tương ứng trong --originals theo tên file (Roboflow đổi "a (1).jpg" thành "a-1-_jpg.rf.<mã>.jpg"),
  3. xoay theo EXIF, thu cạnh dài về --max-side, đổi số lớp sang 6 lớp LabSafe (classes.py),
  4. tách tập kiểm tra theo CỤM ảnh chụp liền nhau (cách nhau < --gap giây) để ảnh gần trùng
     không nằm cả ở train lẫn val -> đo đúng mức mô hình nhận được cảnh MỚI.

    python app/train/prepare_team.py --export datasets/roboflow_export.zip --originals datasets/team_raw
Kết quả: datasets/team_labeled/phong_lab/{images,labels}/{train,val} + data.yaml (6 lớp LabSafe)
  -> build_dataset.py tự nhận thư mục này; ảnh trong val luôn ở tập kiểm định.
"""
import argparse
import hashlib
import re
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import yaml
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classes import CLASSES, DATA_ROOT  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def key(s: str) -> str:
    return re.sub(r"[^0-9a-z]+", "-", s.lower()).strip("-")


def shot_time(stem: str):
    m = re.search(r"(\d{8})_(\d{6})", stem)
    return datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S") if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="file zip hoặc thư mục Roboflow (YOLOv8)")
    ap.add_argument("--originals", required=True, help="thư mục chứa ảnh gốc (tìm đệ quy)")
    ap.add_argument("--out", default=str(DATA_ROOT / "team_labeled" / "phong_lab"))
    ap.add_argument("--max-side", type=int, default=1920)
    ap.add_argument("--val", type=float, default=0.2, help="tỷ lệ ảnh để kiểm tra")
    ap.add_argument("--gap", type=float, default=20, help="ảnh chụp cách nhau < gap giây coi là cùng cụm")
    args = ap.parse_args()

    src = Path(args.export)
    tmp = None
    if src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="rf_"))
        zipfile.ZipFile(src).extractall(tmp)
        src = tmp
    names = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    remap = {}
    for k, n in enumerate(names):
        n2 = str(n).strip().lower().replace(" ", "_")
        if n2 not in CLASSES:
            sys.exit(f"Lớp '{n}' không thuộc {CLASSES}. Sửa tên lớp trên Roboflow rồi xuất lại.")
        remap[k] = CLASSES.index(n2)

    originals = {}
    for p in Path(args.originals).rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            originals.setdefault(key(p.stem), []).append(p)

    pairs, missing = [], []
    for img in sorted(src.rglob("*")):
        if img.suffix.lower() not in IMG_EXTS or "images" not in img.parts:
            continue
        stem = re.sub(r"_(jpe?g|png)\.rf\..*$", "", img.stem, flags=re.I)
        cand = originals.get(key(stem), [])
        if len(cand) != 1:
            missing.append((img.name, len(cand)))
            continue
        lb = Path(*[("labels" if x == "images" else x) for x in img.parts]).with_suffix(".txt")
        lines = []
        for l in (lb.read_text().split("\n") if lb.exists() else []):
            p = l.split()
            if len(p) == 5:
                lines.append(" ".join([str(remap[int(p[0])])] + p[1:]))
        pairs.append((cand[0], lines))
    if missing:
        print(f"[!] {len(missing)} ảnh không tìm được ảnh gốc duy nhất (bỏ qua):", missing[:10])

    # ---- cụm ảnh chụp liền nhau -> chia train/val theo cụm
    pairs.sort(key=lambda t: (shot_time(t[0].stem) or datetime.min, t[0].name))
    groups, last = [], None
    for orig, lines in pairs:
        t = shot_time(orig.stem)
        if not groups or t is None or last is None or (t - last).total_seconds() >= args.gap:
            groups.append([])
        groups[-1].append((orig, lines))
        last = t
    order = sorted(groups, key=lambda g: hashlib.md5(g[0][0].name.encode()).hexdigest())
    n_val, val_ids = 0, set()
    for g in order:
        if n_val >= args.val * len(pairs):
            break
        val_ids.add(id(g))
        n_val += len(g)

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    counts = {"train": [0, {}], "val": [0, {}]}
    for g in groups:
        split = "val" if id(g) in val_ids else "train"
        for orig, lines in g:
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            im = ImageOps.exif_transpose(Image.open(orig)).convert("RGB")
            im.thumbnail((args.max_side, args.max_side), Image.LANCZOS)
            name = key(orig.stem)
            im.save(out / "images" / split / f"{name}.jpg", quality=92)
            (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            counts[split][0] += 1
            for l in lines:
                c = CLASSES[int(l.split()[0])]
                counts[split][1][c] = counts[split][1].get(c, 0) + 1
    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out).replace("\\", "/"), "train": "images/train", "val": "images/val",
         "names": dict(enumerate(CLASSES))}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"Đã ghi {out}  ({len(groups)} cụm ảnh)")
    for s, (n, c) in counts.items():
        print(f"  {s:5s} {n:3d} ảnh  hộp: {c}")


if __name__ == "__main__":
    main()
