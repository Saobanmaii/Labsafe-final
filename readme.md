# LabSafe — Giám sát an toàn phòng thí nghiệm bằng thị giác máy tính

Hệ thống nhận ảnh hoặc video từ camera phòng thí nghiệm, tự phát hiện vi phạm theo một **bảng kiểm an toàn** và ghi lại thành sự kiện có ảnh bằng chứng. Ứng dụng web viết bằng Streamlit, chạy được trên laptop có GPU 2 GB.

**Tác giả:** Trần Tuấn Kiệt(leader), Lê Quốc Dũng, Lành Diệu Hương

![Phân tích một ảnh: khung đỏ là vật gây vi phạm, vùng màu là vùng camera do người dùng vẽ](docs/images/analyze.jpg)

## Bài toán

Bảng kiểm gồm 4 tiêu chí, kiểm tra trên từng ảnh hoặc khung hình:

| Mã | Tiêu chí | Cách hệ thống quyết định |
|----|----------|--------------------------|
| C1 | Vật cản lối đi | Vật cản chiếm ≥ 5% diện tích vùng «Lối đi» |
| C2 | Đồ cá nhân trên bàn thí nghiệm | Có ≥ 3 đồ cá nhân (điện thoại, laptop, sách, áo khoác, ví…) trong vùng «Mặt bàn» |
| C3 | Bình chữa cháy bị che chắn | Phần bình nhìn thấy được trong vùng bình bị vật khác che ≥ 1/3 |
| C4 | Đồ ăn, đồ uống | Có đồ ăn/uống trong phòng (bỏ qua chai bị nhận nhầm trên bình chữa cháy) |

Điểm khó: cùng một vật nhưng đúng hay sai tuỳ **vị trí** (cái ghế ở bàn thì bình thường, ở lối đi thì vi phạm). Vì vậy hệ thống tách làm hai tầng: mô hình phát hiện vật, rồi **luật hình học trên vùng camera** quyết định có vi phạm hay không. Luật nằm trong file YAML, thêm tiêu chí mới không cần sửa code.

## Kết quả chính

Đánh giá trên **62 ảnh chụp thực tế** tại các phòng thí nghiệm. Mỗi ảnh được 3 người chấm độc lập, lấy nhãn theo đa số. Độ đồng thuận giữa người chấm (Fleiss κ) là C1 0,89 · C2 0,69 · C3 0,98 · C4 0,96.

| Cấu hình | C1 κ | C2 κ | C3 κ | C4 κ | Đúng / 248 |
|----------|-----:|-----:|-----:|-----:|-----------:|
| LabSafe-6 v2 (chỉ học ảnh trên mạng) | 0,74 | 0,58 | 0,94 | 0,83 | 227 |
| LabSafe-6 v3 (thêm ảnh tự chụp), chưa lọc chai trên bình | 0,74 | 0,66 | 0,94 | 0,78 | 226 |
| **LabSafe-6 v3 + lọc chai trên bình (mặc định)** | **0,74** | **0,66** | **0,94** | **0,90** | **230 (93%)** |
| Chỉ Gemini | 0,44 | 0,88 | 0,78 | 0,97 | — |
| Kết hợp: luật cho C1, C3 + Gemini cho C2, C4 | 0,74 | 0,88 | 0,94 | 0,97 | — |

- Tốc độ phát hiện khoảng **90 ms/ảnh** trên GPU NVIDIA MX350 (2 GB), 3 mô hình chạy cùng lúc. Video khoảng 250 ms/khung.
- Lệnh `python app/batch.py` chạy lại toàn bộ đánh giá trên 62 ảnh từ dòng lệnh.

<p align="center"><img src="docs/images/kappa.png" width="640" alt="Hệ số κ của từng phương pháp theo tiêu chí"></p>

## Kiến trúc

```mermaid
flowchart LR
    A[Ảnh / video / webcam] --> B[YOLO11s COCO<br/>80 lớp đồ vật]
    A --> C[YOLO-World<br/>lớp từ vựng mở: thùng carton]
    A --> D[LabSafe-6<br/>YOLO11n tự huấn luyện:<br/>bình chữa cháy, áo khoác,<br/>mũ, ví, đồ uống, đồ ăn]
    B & C & D --> E[Hậu xử lý<br/>gộp hộp, lọc chai trên bình]
    Z[Vùng camera<br/>vẽ tay hoặc SegFormer đề xuất] --> F
    Y[Bảng kiểm YAML] --> F
    E --> F[Bộ luật hình học<br/>theo vùng]
    F --> G[Kết quả 4 tiêu chí<br/>+ điểm an toàn]
    G --> H[Lọc theo thời gian<br/>cho video]
    H --> I[(Nhật ký sự kiện<br/>SQLite + ảnh bằng chứng)]
    I -.-> T[Telegram - tuỳ chọn]
    A -.-> V[Gemini - tuỳ chọn<br/>chấm C2, C4]
    V -.-> G
```

**Ba kiểu luật** đủ để biểu diễn cả 4 tiêu chí:

| Kiểu luật | Ý nghĩa | Dùng cho |
|-----------|---------|----------|
| `zone_occupancy` | Tỉ lệ diện tích vùng bị vật chiếm ≥ ngưỡng | C1 |
| `count_in_zone` | Số vật có tâm nằm trong vùng ≥ ngưỡng | C2, C4 |
| `zone_visibility` | Đối tượng cần nhìn thấy (bình) phải hiện ≥ 50% vùng, và phần bị che < ngưỡng | C3 |

Phép tính trên đa giác dùng Shapely. Toạ độ vùng chuẩn hoá về 0–1 nên không phụ thuộc độ phân giải camera.

## Tính năng

| Trang | Chức năng |
|-------|-----------|
| Tổng quan | Thống kê sự kiện, sơ đồ hệ thống, bảng kiểm đang áp dụng |
| Phân tích ảnh | Chấm một ảnh theo 3 chế độ: YOLO + luật, Gemini, hoặc kết hợp. Mỗi vi phạm có ảnh cắt vùng bằng chứng |
| Video & camera | Giám sát video hoặc webcam. Bộ lọc theo thời gian chỉ mở sự kiện khi vi phạm kéo dài đủ lâu, tránh báo động nhấp nháy |
| Nhật ký sự kiện | Hàng chờ việc cần xử lý (ảnh, câu mô tả, việc cần làm), dòng thời gian từng video, đánh dấu đã xử lý / báo nhầm, tải Excel có ảnh hoặc CSV |
| Bảng kiểm | Sửa tiêu chí, ngưỡng, lớp đồ vật, bật/tắt từng mô hình ngay trên giao diện |
| Vùng camera | Vẽ vùng bằng chuột, hoặc để SegFormer-B5 tự đề xuất vùng sàn/bàn rồi chỉnh lại |
| Đánh giá mô hình | Chạy lại đánh giá trên 62 ảnh: κ, F1, TP/FP/FN/TN từng tiêu chí, biểu đồ huấn luyện mô hình |

<p align="center"><img src="docs/images/video_demo.gif" width="860" alt="Giám sát video: trạng thái 4 tiêu chí và sự kiện cập nhật theo thời gian"></p>

| Bảng kiểm | Vùng camera |
|:---:|:---:|
| ![Bảng kiểm](docs/images/checklist.jpg) | ![Vùng camera](docs/images/zones.jpg) |
| **Nhật ký sự kiện** | **Đánh giá mô hình** |
| ![Nhật ký sự kiện](docs/images/events.jpg) | ![Đánh giá](docs/images/evaluation.jpg) |

## Mô hình LabSafe-6: dữ liệu quan trọng hơn mô hình

COCO không có lớp bình chữa cháy, áo khoác, mũ, ví. Thử gõ các lớp này cho YOLO-World thì nhận nhầm nhiều (C1 tụt 0,74 → 0,64). Vì vậy tôi tự huấn luyện **LabSafe-6** (YOLO11n, 6 lớp) để bổ sung.

1. **Lần 1, chỉ dùng dữ liệu công khai** (Open Images, LVIS, Fire-ART). mAP@0,5 trên tập kiểm định công khai đạt 0,44 nhưng **κ trên 62 ảnh phòng lab không đổi**. Ảnh trên mạng chủ yếu là áo đang mặc, đồ chụp cận. Còn trong phòng lab, áo vắt trên ghế, chai nước đặt xa camera.
2. **Lần 2, thêm ảnh tự chụp:** chụp và gán nhãn 104 ảnh tại phòng thí nghiệm thật (83 ảnh huấn luyện, 21 ảnh kiểm định), loại ảnh trùng với tập đánh giá 62 ảnh. Trên 21 ảnh phòng lab, mAP@0,5 tăng **0,48 → 0,97** (áo khoác 0,17 → 0,93, đồ uống 0,41 → 0,99). Trên 62 ảnh đánh giá, so với v2: C2 tăng 0,58 → 0,66, C4 tăng 0,83 → 0,90.

![LabSafe-6 trên ảnh phòng thí nghiệm](docs/images/labsafe6_lab.jpg)

**Vùng vẽ tay phụ thuộc cách mô hình khoanh vật.** Trên video quay ở một góc camera mới, C3 báo vi phạm suốt cả đoạn dù bình không bị che. Nguyên nhân: bình đặt trong kệ đỏ, vùng bình được vẽ bao cả kệ, còn LabSafe-6 khoanh khít thân bình, nên phần bình nhìn thấy < 50% vùng. Cách sửa là vẽ lại vùng sát thân bình, không phải huấn luyện lại.

<p align="center"><img src="docs/images/zone_fix.png" width="420" alt="Vùng bình vẽ ban đầu và vùng vẽ lại"></p>

## Cài đặt và chạy

Cần Python 3.10 trở lên. Đã thử trên Windows 11, Python 3.12.

```bash
git clone https://github.com/Saobanmaii/Labsafe-final.git
cd Labsafe-final
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirement.txt  # có GPU NVIDIA: cài torch bản CUDA trước
streamlit run app/main.py        # hoặc bấm đúp run_demo.bat
```

Mở http://localhost:8501. Lần chạy đầu, Ultralytics tự tải `yolo11s.pt` và `yolov8s-worldv2.pt`. Mô hình LabSafe-6 tự huấn luyện có sẵn trong `models/`.

**Gemini (tuỳ chọn).** Tạo file `.env` ở thư mục gốc:

```
GEMINI_API_KEY=...
# tuỳ chọn, gửi cảnh báo qua Telegram
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
```

Không có key thì chế độ YOLO + luật vẫn chạy đầy đủ.

**Đánh giá từ dòng lệnh:**

```bash
python app/batch.py              # cấu hình mặc định của ứng dụng
python app/batch.py --no-filter  # tắt bước lọc chai trên bình để so sánh
```

**Huấn luyện lại LabSafe-6.** Dữ liệu huấn luyện không đưa lên repo. Các script trong `app/train/` đọc dữ liệu từ thư mục `datasets/`, hoặc thư mục đặt bằng biến môi trường `LABSAFE_DATA`:

```bash
python app/train/prepare_public.py   # lấy ảnh Open Images
python app/train/prepare_lvis.py     # lấy ảnh LVIS
python app/train/prepare_team.py     # ảnh tự chụp, gán nhãn bằng Roboflow
python app/train/build_dataset.py    # gộp, đổi tên lớp, loại ảnh trùng tập đánh giá
python app/train/train.py
python app/train/compare.py --models models/labsafe6_v3.pt   # so sánh κ trên 62 ảnh
```

## Cấu trúc thư mục

```
app/
  main.py                 điểm vào Streamlit
  checklist.default.yaml  bảng kiểm: tiêu chí, ngưỡng, lớp, mô hình
  core/
    detector.py           chạy và gộp kết quả 3 mô hình YOLO
    rules_engine.py       3 kiểu luật hình học trên vùng
    pipeline.py           ảnh → phát hiện → luật → kết quả
    events.py             lọc theo thời gian, SQLite, Telegram
    vlm.py                gọi Gemini, chế độ kết hợp
    segment.py            SegFormer đề xuất vùng
    evaluation.py         chấm 62 ảnh, tính κ và F1
  pages/                  7 trang giao diện
  train/                  chuẩn bị dữ liệu và huấn luyện LabSafe-6
  batch.py                đánh giá 62 ảnh từ dòng lệnh
data/
  images/                 62 ảnh đánh giá
  labels/rater*.csv       nhãn của 3 người chấm
  zones.json              vùng đã vẽ cho từng camera
models/                   LabSafe-6 (YOLO11n tự huấn luyện)
outputs/                  bảng kết quả, chỉ số huấn luyện
runs/labsafe6/v3_phonglab/ đường PR, ma trận nhầm lẫn, quá trình huấn luyện LabSafe-6
```

## Hạn chế

- Tập đánh giá nhỏ (62 ảnh, 6 góc chụp trong cùng một toà nhà). Khoảng tin cậy của C2 còn rộng.
- C2 là tiêu chí yếu nhất khi chỉ dùng luật (κ 0,66). Đồ cá nhân nhỏ, hay bị che, và chính người chấm cũng ít đồng thuận nhất ở tiêu chí này (κ 0,69). Gemini làm tốt hơn (0,88) nhưng cần mạng và API key.
- Mỗi camera phải có vùng vẽ sẵn. SegFormer chỉ đề xuất, người dùng vẫn cần chỉnh lại.
- Video chạy khoảng 4 khung/giây trên GPU 2 GB, đủ cho giám sát nhưng chưa thời gian thực.

## Công nghệ

Python · Ultralytics YOLO11 / YOLO-World · PyTorch · Shapely · OpenCV · Hugging Face Transformers (SegFormer) · Google Gemini API · Streamlit · SQLite · scikit-learn
