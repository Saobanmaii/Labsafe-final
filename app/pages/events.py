"""Nhật ký sự kiện, viết cho người trực phòng thí nghiệm: việc nào cần xử lý, ở đâu, lúc nào, làm gì."""
import re

import altair as alt
import pandas as pd
import streamlit as st

import ui
from core.config import ROOT

c = ui.cfg()
ui.sidebar_status(c)
store = ui.store()

ui.header("Nhật ký sự kiện", "Việc cần xử lý, kèm ảnh bằng chứng đã làm mờ người")

# Tên vật bằng tiếng Việt (mô hình trả tên tiếng Anh)
VI = {"cardboard box": "thùng các-tông", "fire extinguisher": "bình chữa cháy", "cell phone": "điện thoại",
      "wine glass": "ly", "hot dog": "xúc xích", "chair": "ghế", "backpack": "balo", "suitcase": "vali",
      "handbag": "túi xách", "bench": "ghế dài", "laptop": "laptop", "book": "sách vở", "jacket": "áo khoác",
      "hat": "mũ", "wallet": "ví", "cup": "cốc", "bottle": "chai nước", "bowl": "bát", "banana": "chuối",
      "apple": "táo", "sandwich": "bánh mì", "orange": "cam", "pizza": "pizza", "donut": "bánh rán",
      "cake": "bánh ngọt", "broccoli": "rau", "carrot": "cà rốt", "drink": "đồ uống", "food": "đồ ăn",
      "umbrella": "ô", "tie": "cà vạt"}
_VI_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, VI), key=len, reverse=True)) + r")\b")
TODO = {"C1": "Dọn ghế, balo, thùng ra khỏi lối đi.",
        "C2": "Nhắc sinh viên cất đồ cá nhân vào tủ, chỉ để dụng cụ thí nghiệm trên bàn.",
        "C3": "Dọn vật chắn trước bình chữa cháy; nếu bình không còn ở vị trí thì báo phụ trách phòng.",
        "C4": "Nhắc mang đồ ăn, đồ uống ra khỏi phòng."}
SEV = {"cao": ("red", "Mức cao"), "trung_binh": ("orange", "Mức trung bình"), "thap": ("gray", "Mức thấp")}
STATE = {0: ":orange-badge[Chưa xử lý]", 1: ":green-badge[Đã xử lý]", 2: ":gray-badge[Báo nhầm]"}
ENGINE = {"rules": "luật hình học", "vlm": "Gemini"}


def vi(text: str) -> str:
    return _VI_RE.sub(lambda m: VI[m.group(1)], str(text or ""))


def mmss(t) -> str:
    return "" if pd.isna(t) else f"{int(t) // 60}:{int(t) % 60:02d}"


def when(r) -> str:
    """Câu mô tả thời điểm, dễ đọc với người không làm kỹ thuật."""
    if r["source"] == "video" and pd.notna(r["video_t0"]):
        end = f" → {mmss(r['video_t1'])} (kéo dài {int(r['video_t1'] - r['video_t0'])} giây)" if pd.notna(r["video_t1"]) else " (đang diễn ra)"
        return f"Video {r['source_name']}, phút {mmss(r['video_t0'])}{end}"
    src = {"image": "Ảnh tải lên", "webcam": "Webcam", "stream": "Camera trực tiếp"}.get(r["source"], r["source"])
    return f"{src} lúc {r['started_at']:%H:%M:%S ngày %d/%m}"


df = store.df()
if df.empty:
    st.info("Chưa có sự kiện. Chạy «Video & camera» hoặc bấm «Ghi vi phạm vào nhật ký» ở trang «Phân tích ảnh».")
    st.stop()
df["ack"] = df["ack"].fillna(0).astype(int)
df["ten"] = df["criterion"] + " · " + df["criterion_name"]
NAMES = [f"{x['id']} · {x['name']}" for x in c["criteria"]]
CSCALE = alt.Scale(domain=NAMES, range=["#d62728", "#ff7f0e", "#7b3fbf", "#1f77b4", "#2ca02c", "#8c564b"][:len(NAMES)])

# ---------------------------------------------------------------- bộ lọc (gọn, một hàng)
f1, f2, f3, f4 = st.columns([2, 3, 2, 2], vertical_alignment="bottom")
stt = f1.selectbox("Trạng thái", ["Chưa xử lý", "Tất cả", "Đã xử lý", "Báo nhầm"])
crits = f2.multiselect("Tiêu chí", sorted(df["ten"].unique()), placeholder="Tất cả tiêu chí")
cams = f3.multiselect("Camera", sorted(df["camera"].dropna().unique()), placeholder="Tất cả camera")
only_last = f4.toggle("Bỏ lần chạy cũ", value=True,
                      help="Chạy lại cùng một video sẽ ghi lại các vi phạm cũ. Bật để chỉ xem lần chạy gần nhất của mỗi video.")
base = df[df["latest_run"] | (df["source"] != "video")] if only_last else df
if crits:
    base = base[base["ten"].isin(crits)]
if cams:
    base = base[base["camera"].isin(cams)]
v = base[base["ack"] == {"Chưa xử lý": 0, "Đã xử lý": 1, "Báo nhầm": 2}[stt]] if stt != "Tất cả" else base

# ---------------------------------------------------------------- tóm tắt bằng lời
todo = base[base["ack"] == 0]
if todo.empty:
    st.success(f"Không còn vi phạm nào cần xử lý ({len(base)} sự kiện đã được xem).")
else:
    top = todo.groupby(["criterion_name", "camera"]).size().sort_values(ascending=False)
    (cn, cam), k = top.index[0], int(top.iloc[0])
    n_high = int((todo["severity"] == "cao").sum())
    most = f" Gặp nhiều nhất: **{cn}** ở camera **{cam}** ({k} lần)." if k > 1 else ""
    st.warning(f"**Còn {len(todo)} vi phạm chưa xử lý**, trong đó {n_high} vi phạm mức cao.{most}")

tiles = st.columns(len(c["criteria"]))
for t, cr in zip(tiles, c["criteria"]):
    sub = base[base["criterion"] == cr["id"]]
    n_todo = int((sub["ack"] == 0).sum())
    col = "#c0161d" if n_todo else "#1f7a3a"
    t.html(f"""<div style="border:1px solid #e3e5ea;border-radius:12px;padding:.7rem .85rem;background:#fff;height:100%">
<div style="font-size:.8rem;opacity:.7">{cr['id']}</div>
<div style="font-weight:600;line-height:1.25;min-height:2.5em">{cr['name']}</div>
<div style="font-size:1.9rem;font-weight:700;color:{col};line-height:1.2">{n_todo}</div>
<div style="font-size:.8rem;opacity:.7">chưa xử lý · {len(sub)} lần ghi nhận</div></div>""")

# ---------------------------------------------------------------- xuất báo cáo cho người đọc
STT_NAME = {0: "Chưa xử lý", 1: "Đã xử lý", 2: "Báo nhầm"}


def readable(d: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Bảng xuất ra cho người đọc: cột tiếng Việt, câu dễ hiểu, xếp theo thời gian."""
    d = d.sort_values("started_at")
    dur = d["duration_s"].where(d["duration_s"] > 0)
    return pd.DataFrame({
        "STT": range(1, len(d) + 1),
        "Ngày": d["started_at"].dt.strftime("%d/%m/%Y"),
        "Giờ": d["started_at"].dt.strftime("%H:%M:%S"),
        "Camera": d["camera"],
        "Vi phạm": d["criterion"] + ". " + d["criterion_name"],
        "Mức độ": d["severity"].map(lambda k: c["severity"].get(k, {}).get("name", k)),
        "Vùng": d["zone"],
        "Nguồn": [r["source_name"] if r["source"] == "video" else
                  {"image": "Ảnh tải lên", "webcam": "Webcam", "stream": "Camera trực tiếp"}.get(r["source"], r["source"])
                  for _, r in d.iterrows()],
        "Trong video": [f"{mmss(a)} → {mmss(b)}" if pd.notna(a) else "" for a, b in zip(d["video_t0"], d["video_t1"])],
        "Kéo dài": dur.map(lambda s: "" if pd.isna(s) else f"{s:.0f} giây"),
        "Hệ thống thấy": d["explanation"].map(vi),
        "Việc cần làm": d["criterion"].map(lambda k: TODO.get(k, "Kiểm tra lại hiện trường.")),
        "Tình trạng": d["ack"].map(STT_NAME),
        "Ghi chú người trực": d["note"].fillna(""),
        "Mã sự kiện": d["id"],
    }), [ROOT / str(p) if p else None for p in d["image_path"]]


@st.cache_data(show_spinner="Đang tạo file Excel...")
def excel_bytes(table: pd.DataFrame, images: tuple, summary: pd.DataFrame, filters: str) -> bytes:
    from core.export import to_excel
    return to_excel(table, list(images), summary, filters)


filters = ", ".join(x for x in [stt if stt != "Tất cả" else "mọi trạng thái",
                                 "tiêu chí " + "; ".join(crits) if crits else "",
                                 "camera " + ", ".join(cams) if cams else "",
                                 "bỏ lần chạy cũ" if only_last else ""] if x)
if len(v):
    tbl, imgs = readable(v)
    summ = (v.assign(t=v["ack"].map(STT_NAME)).pivot_table(index="ten", columns="t", values="id", aggfunc="count", fill_value=0)
            .reindex(columns=list(STT_NAME.values()), fill_value=0))
    summ["Tổng"] = summ.sum(axis=1)
    summ = summ.reset_index().rename(columns={"ten": "Tiêu chí"})
    x1, x2, _ = st.columns([2, 2, 3], vertical_alignment="center")
    x1.download_button(f"⬇️ Tải Excel ({len(v)} sự kiện, có ảnh)", excel_bytes(tbl, tuple(imgs), summ, filters),
                       f"nhat_ky_vi_pham_{pd.Timestamp.now():%Y%m%d_%H%M}.xlsx", type="primary", width="stretch",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       help="Mở bằng Excel: có tiêu đề, tô màu tình trạng, ảnh bằng chứng thu nhỏ, sheet tổng hợp")
    x2.download_button("⬇️ Tải CSV", tbl.to_csv(index=False).encode("utf-8-sig"),
                       f"nhat_ky_vi_pham_{pd.Timestamp.now():%Y%m%d_%H%M}.csv", "text/csv", width="stretch",
                       help="Cùng nội dung bảng Excel nhưng không có ảnh, dùng để nhập vào phần mềm khác")

tab_q, tab_t, tab_s, tab_raw = st.tabs(["Việc cần xử lý", "Dòng thời gian video", "Thống kê", "Bảng đầy đủ (kỹ thuật)"])

# ---------------------------------------------------------------- 1. hàng chờ dạng thẻ
with tab_q:
    if v.empty:
        st.info("Không có sự kiện nào khớp bộ lọc.")
    n_show = st.session_state.setdefault("ev_n_show", 6)
    for _, r in v.head(n_show).iterrows():
        eid = int(r["id"])
        color, sev = SEV.get(r["severity"], ("gray", r["severity"]))
        with st.container(border=True):
            a, b = st.columns([2, 3], vertical_alignment="center")
            p = ROOT / str(r["image_path"])
            if p.exists():
                a.image(str(p), width="stretch")
            else:
                a.caption("(không còn ảnh bằng chứng)")
            with b:
                st.subheader(r["criterion_name"], anchor=False)
                st.markdown(f":{color}-badge[{sev}] {STATE.get(r['ack'], '')} :blue-badge[Camera {r['camera']}] "
                            f":gray-badge[Vùng: {r['zone']}]")
                st.markdown(f"🕒 {when(r)}")
                st.markdown(f"**Hệ thống thấy:** {vi(r['explanation'])}")
                st.markdown(f"**Việc cần làm:** {TODO.get(r['criterion'], 'Kiểm tra lại hiện trường.')}")
                if r["note"]:
                    st.markdown(f"**Ghi chú của người trực:** {r['note']}")
                if r["ack"] == 0:
                    note = st.text_input("Ghi chú", key=f"note_{eid}", label_visibility="collapsed",
                                         placeholder="Ghi chú (không bắt buộc), vd: đã nhắc bạn dọn balo")
                    x1, x2, _ = st.columns([1, 1, 1])
                    if x1.button("✔ Đã xử lý", key=f"ok_{eid}", type="primary", width="stretch"):
                        store.ack([eid], note, 1)
                        st.rerun()
                    if x2.button("✖ Báo nhầm", key=f"fp_{eid}", width="stretch",
                                 help="Xem ảnh thấy không có vi phạm: đánh dấu để nhóm cải thiện mô hình"):
                        store.ack([eid], note or "Báo nhầm", 2)
                        st.rerun()
                elif st.button("↺ Mở lại", key=f"re_{eid}"):
                    store.ack([eid], "", 0)
                    st.rerun()
                st.caption(f"Mã sự kiện #{eid} · chấm bằng {ENGINE.get(r['engine'], r['engine'])}")
    m1, m2 = st.columns(2)
    if len(v) > n_show and m1.button(f"Xem thêm ({len(v) - n_show} sự kiện nữa)"):
        st.session_state["ev_n_show"] = n_show + 6
        st.rerun()
    pending = v[v["ack"] == 0]
    if len(pending) > 1:
        with m2.popover(f"✔ Đánh dấu đã xử lý cả {len(pending)} sự kiện đang lọc"):
            st.write("Dùng khi đã dọn xong toàn bộ phòng.")
            if st.button("Xác nhận", type="primary"):
                store.ack([int(i) for i in pending["id"]], "Đã dọn toàn bộ", 1)
                st.rerun()

# ---------------------------------------------------------------- 2. dòng thời gian từng video
with tab_t:
    vids = base[(base["source"] == "video") & base["video_t0"].notna()]
    if vids.empty:
        st.info("Chưa có sự kiện từ video. Chạy một video ở trang «Video & camera».")
    else:
        names = vids["source_name"].value_counts().index.tolist()
        name = st.selectbox("Chọn video", names)
        tv = vids[vids["source_name"] == name].copy()
        tv["t1"] = tv["video_t1"].fillna(tv["video_t0"] + 1)
        tv["Bắt đầu"], tv["Kết thúc"] = tv["video_t0"].map(mmss), tv["t1"].map(mmss)
        tv["Thời lượng"] = (tv["t1"] - tv["video_t0"]).round().astype(int).astype(str) + " giây"
        tv["Tình trạng"] = tv["ack"].map({0: "Chưa xử lý", 1: "Đã xử lý", 2: "Báo nhầm"})
        st.caption("Mỗi thanh là một lần vi phạm, từ lúc hệ thống xác nhận đến lúc hết. Trục ngang là thời gian trong video.")
        chart = alt.Chart(tv).mark_bar(height=22, cornerRadius=3).encode(
            x=alt.X("video_t0:Q", title="Thời gian trong video (phút:giây)",
                    axis=alt.Axis(labelExpr="floor(datum.value/60) + ':' + (datum.value%60 < 10 ? '0' : '') + floor(datum.value%60)")),
            x2="t1:Q",
            y=alt.Y("ten:N", title=None, axis=alt.Axis(labelLimit=320), sort=[f"{x['id']} · {x['name']}" for x in c["criteria"]]),
            color=alt.Color("ten:N", scale=CSCALE, legend=None),
            opacity=alt.condition("datum.ack == 2", alt.value(0.35), alt.value(1)),
            tooltip=[alt.Tooltip("ten:N", title="Tiêu chí"), "Bắt đầu", "Kết thúc", "Thời lượng", "Tình trạng"])
        st.altair_chart(chart.properties(height=60 + 45 * tv["ten"].nunique()), width="stretch")

        st.markdown("**Diễn biến theo thứ tự thời gian**")
        tv = tv.sort_values("video_t0")
        for i in range(0, len(tv), 4):
            cols = st.columns(4)
            for col, (_, r) in zip(cols, tv.iloc[i:i + 4].iterrows()):
                p = ROOT / str(r["image_path"])
                if p.exists():
                    col.image(str(p), width="stretch")
                col.markdown(f"**{r['Bắt đầu']} → {r['Kết thúc']}** · {r['criterion_name']}  \n{STATE.get(r['ack'], '')}")

# ---------------------------------------------------------------- 3. thống kê
with tab_s:
    g1, g2 = st.columns(2)
    with g1:
        ui.section("Số lần theo tiêu chí")
        cnt = base.groupby("ten").size().reset_index(name="Số lần")
        st.altair_chart(alt.Chart(cnt).mark_bar().encode(
            x="Số lần:Q", y=alt.Y("ten:N", title=None, axis=alt.Axis(labelLimit=320), sort="-x"), color=alt.Color("ten:N", scale=CSCALE, legend=None),
            tooltip=["ten", "Số lần"]), width="stretch")
    with g2:
        ui.section("Số lần theo camera")
        cc = base.groupby(["camera", "ten"]).size().reset_index(name="Số lần")
        st.altair_chart(alt.Chart(cc).mark_bar().encode(
            x="Số lần:Q", y=alt.Y("camera:N", title="Camera"), color=alt.Color("ten:N", scale=CSCALE, title="Tiêu chí"),
            tooltip=["camera", "ten", "Số lần"]), width="stretch")
    dur = base["duration_s"].dropna()
    s1, s2, s3 = st.columns(3)
    s1.metric("Thời gian vi phạm trung bình (video)", f"{dur[dur > 0].mean():.0f} giây" if (dur > 0).any() else "—")
    s2.metric("Đã xử lý", int((base["ack"] == 1).sum()))
    s3.metric("Báo nhầm", int((base["ack"] == 2).sum()),
              help="Số sự kiện người trực đánh dấu là báo nhầm, dùng để đo độ chính xác khi chạy thật")

# ---------------------------------------------------------------- 4. bảng đầy đủ cho kỹ thuật
with tab_raw:
    st.caption("Toàn bộ trường lưu trong SQLite (`app_data/events.db`), tôn trọng bộ lọc ở trên.")
    show = v[["id", "started_at", "camera", "criterion", "criterion_name", "severity", "zone", "engine",
              "source_name", "video_t0", "video_t1", "run", "ack", "explanation", "note"]].copy()
    show["explanation"] = show["explanation"].map(vi)
    show["ack"] = show["ack"].map({0: "Chưa xử lý", 1: "Đã xử lý", 2: "Báo nhầm"})
    st.dataframe(show, hide_index=True, width="stretch", height=360, column_config={
        "id": st.column_config.NumberColumn("ID", width="small"),
        "started_at": st.column_config.DatetimeColumn("Ghi lúc", format="DD/MM HH:mm:ss"),
        "camera": "Camera", "criterion": "Mã", "criterion_name": "Tiêu chí", "severity": "Mức độ", "zone": "Vùng",
        "engine": "Bộ chấm", "source_name": "Tệp / luồng",
        "video_t0": st.column_config.NumberColumn("Từ giây", format="%.0f"),
        "video_t1": st.column_config.NumberColumn("Đến giây", format="%.0f"),
        "run": st.column_config.NumberColumn("Lần chạy", width="small"),
        "ack": "Tình trạng", "explanation": "Lý do", "note": "Ghi chú"})
    e1, _, e3 = st.columns(3)
    e1.download_button("⬇️ CSV thô (kỹ thuật)", show.to_csv(index=False).encode("utf-8-sig"),
                       "nhat_ky_su_kien_tho.csv", "text/csv")
    with e3.popover("🗑️ Xoá toàn bộ nhật ký"):
        st.write("Xoá mọi sự kiện và ảnh bằng chứng. Không hoàn tác được.")
        if st.button("Xoá hết", type="primary"):
            store.delete_all()
            st.rerun()
