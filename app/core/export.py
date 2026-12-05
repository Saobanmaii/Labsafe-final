"""Xuất nhật ký sự kiện ra Excel cho người đọc: tiêu đề, cột tiếng Việt, ảnh bằng chứng thu nhỏ, tô màu tình trạng."""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from PIL import Image

RED, GREY = "C0161D", "D9D9D9"
STATUS_FILL = {"Chưa xử lý": "FCE4D6", "Đã xử lý": "E2EFDA", "Báo nhầm": "EDEDED"}
SEV_FONT = {"Cao": "C0161D", "Trung bình": "C65911", "Thấp": "595959"}
THIN = Border(*(Side(style="thin", color=GREY),) * 4)


def _thumb(path: Path, width: int = 230, height: int = 170) -> io.BytesIO | None:
    if not path.exists():
        return None
    im = Image.open(path).convert("RGB")
    im.thumbnail((width, height))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    buf.seek(0)
    return buf


def to_excel(table: pd.DataFrame, images: list[Path | None], summary: pd.DataFrame, filters: str) -> bytes:
    """table: bảng đã đặt tên cột tiếng Việt; images: ảnh bằng chứng theo từng dòng; summary: bảng tổng hợp."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Nhật ký vi phạm"
    ncol = len(table.columns) + 1  # +1 cột ảnh
    ws.append(["NHẬT KÝ VI PHẠM AN TOÀN PHÒNG THÍ NGHIỆM (LabSafe)"])
    ws.append([f"Xuất lúc {datetime.now():%H:%M ngày %d/%m/%Y} · {len(table)} sự kiện · Bộ lọc: {filters}"])
    ws.append([])
    ws.append(list(table.columns) + ["Ảnh bằng chứng (đã làm mờ người)"])
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncol)
    ws["A1"].font = Font(size=15, bold=True, color=RED)
    ws["A2"].font = Font(italic=True, color="595959")
    for cell in ws[4]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=RED)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN
    ws.row_dimensions[4].height = 32

    widths = {"STT": 5, "Ngày": 11, "Giờ": 9, "Camera": 9, "Vi phạm": 24, "Mức độ": 11, "Vùng": 18,
              "Nguồn": 18, "Trong video": 13, "Kéo dài": 9, "Hệ thống thấy": 46, "Việc cần làm": 38,
              "Tình trạng": 12, "Ghi chú người trực": 26, "Mã sự kiện": 9}
    cols = list(table.columns)
    for j, name in enumerate(cols, 1):
        ws.column_dimensions[get_column_letter(j)].width = widths.get(name, 14)
    img_col = get_column_letter(ncol)
    ws.column_dimensions[img_col].width = 35

    for i, (row, img) in enumerate(zip(table.itertuples(index=False), images), start=5):
        for j, val in enumerate(row, 1):
            cell = ws.cell(i, j, None if pd.isna(val) else val)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = THIN
        ws.cell(i, ncol).border = THIN
        rec = dict(zip(cols, row))
        if "Tình trạng" in cols:
            ws.cell(i, cols.index("Tình trạng") + 1).fill = PatternFill("solid", fgColor=STATUS_FILL.get(rec["Tình trạng"], "FFFFFF"))
        if "Mức độ" in cols:
            ws.cell(i, cols.index("Mức độ") + 1).font = Font(bold=True, color=SEV_FONT.get(rec["Mức độ"], "000000"))
        buf = _thumb(img) if img is not None else None
        if buf is not None:
            xi = XLImage(buf)
            ws.add_image(xi, f"{img_col}{i}")
            ws.row_dimensions[i].height = xi.height * 0.75 + 6
        else:
            ws.row_dimensions[i].height = 60
    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:{get_column_letter(len(cols))}{4 + len(table)}"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "4:4"

    s = wb.create_sheet("Tổng hợp")
    s.append(["TỔNG HỢP THEO TIÊU CHÍ"])
    s["A1"].font = Font(size=13, bold=True, color=RED)
    s.append([])
    s.append(list(summary.columns))
    for cell in s[3]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=RED)
        cell.border = THIN
    for r in summary.itertuples(index=False):
        s.append(list(r))
        for cell in s[s.max_row]:
            cell.border = THIN
    for j, _ in enumerate(summary.columns, 1):
        s.column_dimensions[get_column_letter(j)].width = 34 if j == 1 else 14

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
