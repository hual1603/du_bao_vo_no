# -*- coding: utf-8 -*-
"""
Script tự động sinh báo cáo Word (.docx) phần việc của Thành viên 3 (Đề 2 - Học máy nâng cao 004295):
  - Chương 3: Kỹ nghệ đặc trưng, Fisher/IV, chọn lọc 3 họ và hiện tượng Hughes (B6.1, B6.2, B6.4, B6.5).
  - Chương 6: Yêu cầu riêng R1 (WoE/IV & Thẻ điểm), R3 (Chính sách chi phí), R4.a (Top 5 rủi ro).
"""

import json
import sys
from pathlib import Path

import docx
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs_tv3"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
DOCX_OUT = ROOT / "Bao_Cao_ThanhVien3_De2.docx"


def set_cell_margins(cell, top=60, bottom=60, left=80, right=80):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_shading(cell, color_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color_hex)
    tcPr.append(shd)


def add_styled_table(doc, headers, rows, col_widths=None, font_size=9.5):
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        if col_widths:
            cell.width = Cm(col_widths[j])
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(cell, "0F2B5C")
        set_cell_margins(cell, 55, 55, 65, 65)

    for i, row_data in enumerate(rows, start=1):
        row = table.rows[i]
        for j, val in enumerate(row_data):
            cell = row.cells[j]
            if col_widths:
                cell.width = Cm(col_widths[j])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            set_cell_margins(cell, 45, 45, 65, 65)
            if i % 2 == 1:
                set_cell_shading(cell, "F9FAFB")
    return table


def add_heading_custom(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.name = "Times New Roman"
        r.font.color.rgb = RGBColor(0x0F, 0x2B, 0x5C)
        r.font.size = Pt(14 if level == 1 else 13)
    return h


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r.font.italic = True
    p.paragraph_format.space_after = Pt(8)


def build_report():
    with open(OUT_DIR / "tv3_summary.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    rank_orig = pd.read_csv(TAB_DIR / "b61_orig_fisher_iv.csv")
    rank_all = pd.read_csv(TAB_DIR / "b62_all_fisher_iv.csv")
    align_df = pd.read_csv(TAB_DIR / "b62_payment_alignment.csv")
    sel_df = pd.read_csv(TAB_DIR / "b64_feature_selection_3_families.csv")
    hughes_df = pd.read_csv(TAB_DIR / "b65_hughes_comparison.csv")
    iv_sc_df = pd.read_csv(TAB_DIR / "r1_scorecard_variables_iv.csv")
    sc_detail_df = pd.read_csv(TAB_DIR / "r1_woe_scorecard_table.csv")
    demo3_df = pd.read_csv(TAB_DIR / "r1_demo_3_customers_test.csv")
    cost_df = pd.read_csv(TAB_DIR / "r3_cost_policy_test_comparison.csv")
    top5_df = pd.read_csv(TAB_DIR / "r4a_top5_high_risk_summary.csv")
    r4a_mlp_df = pd.read_csv(TAB_DIR / "r4a_scorecard_vs_mlp_top5.csv")
    b7_df = pd.read_csv(TAB_DIR / "b7_hand_calc_6_samples.csv")

    doc = docx.Document()
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(3.0)
        sec.right_margin = Cm(2.0)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(13)
    style.paragraph_format.line_spacing = 1.3
    style.paragraph_format.space_after = Pt(4)

    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_top.add_run("PHẦN BÁO CÁO CHUYÊN ĐỀ — THÀNH VIÊN 3\n")
    r.bold = True
    r.font.size = Pt(15)
    r.font.color.rgb = RGBColor(0x0F, 0x2B, 0x5C)
    r2 = p_top.add_run(f"Đề 2: Dự báo vỡ nợ và chấm điểm tín dụng khách hàng thẻ (SEED = {meta['seed']})")
    r2.bold = True
    r2.font.size = Pt(12)

    # =========================================================================
    # CHƯƠNG 3
    # =========================================================================
    add_heading_custom(doc, "CHƯƠNG 3. XÂY DỰNG, CHỌN LỌC ĐẶC TRƯNG VÀ HIỆN TƯỢNG HUGHES", level=1)

    add_heading_custom(doc, "3.1. Phân tích thang đo, tiêu chí Fisher và IV cho đặc trưng gốc (Khối B6.1)", level=2)
    doc.add_paragraph(
        "Toàn bộ phép tính tiêu chí Fisher và Information Value (IV) chỉ được thực hiện trên tập huấn luyện "
        f"(N = {meta['n_train']:,} mẫu) để bảo đảm nguyên tắc không rò rỉ dữ liệu. Bảng 3.1 tổng hợp 10 biến gốc đứng đầu theo chỉ số IV:"
    )

    top_orig_rows = [
        [r["Đặc trưng"], r["Thang đo"], f"{r['Fisher Score']:.4f}", f"{r['IV']:.4f}", r["Sức mạnh dự báo (theo IV)"]]
        for _, r in rank_orig.head(10).iterrows()
    ]
    add_styled_table(
        doc,
        ["Đặc trưng", "Thang đo", "Fisher", "IV", "Đánh giá"],
        top_orig_rows,
        col_widths=[3.0, 4.5, 2.2, 2.2, 4.1],
    )
    add_caption(doc, "Bảng 3.1: Xếp hạng Top 10 đặc trưng gốc theo tiêu chí Fisher và IV trên tập Train")

    doc.add_paragraph(
        "Nhận xét nghiệp vụ: (1) PAY_0 (tình trạng trả nợ tháng gần nhất) có sức mạnh dự báo vượt trội (IV = 0,8734; Fisher = 0,2249), "
        "vì hành vi chậm trả gần nhất phản ánh trực tiếp áp lực thanh khoản tức thời của chủ thẻ; "
        "(2) Nhóm PAY_2..PAY_6 cũng giữ mức IV rất cao (> 0,30), phản ánh tính dai dẳng của nợ quá hạn; "
        "(3) LIMIT_BAL (IV = 0,1504) và PAY_AMT1 (IV = 0,1625) đạt mức trung bình, trong khi các biến nhân khẩu học như SEX, MARRIAGE, AGE "
        "có IV < 0,03 (rất yếu), cho thấy lịch sử trả nợ quan trọng hơn nhiều so với thông tin nhân khẩu học."
    )

    add_heading_custom(doc, "3.2. Xây dựng đặc trưng nghiệp vụ mới và kiểm chứng thanh toán (Khối B6.2)", level=2)
    doc.add_paragraph(
        f"Nhóm xây dựng {meta['n_new_features']} đặc trưng mới hoàn toàn từ thông tin từng khách hàng (không rò rỉ tương lai): "
        "UTIL_1 (BILL_AMT1 / LIMIT_BAL), UTIL_AVG_6M (trung bình tỉ lệ sử dụng hạn mức 6 tháng), "
        "PAY_RATIO_1..5 & PAY_RATIO_AVG (tỉ lệ thanh toán PAY_AMTk / max(BILL_AMT_{k+1}, 0)), "
        "TOTAL_DELAY_MONTHS (số tháng chậm trả), MAX_DELAY_MONTHS (mức chậm lớn nhất), "
        "RECENT_CONSEC_DELAY (số tháng chậm trả liên tiếp gần nhất), DEBT_TREND_6M (hệ số góc xu hướng dư nợ 6 tháng), "
        "và PAY_TO_LIMIT_AVG."
    )

    align_rows = [
        [r["Cặp thanh toán"], f"{r['Tương quan với BILL_AMT{k+1} (tháng trước)']:.4f}", f"{r['Tương quan với BILL_AMT{k} (cùng tháng)']:.4f}", r["Kết luận"]]
        for _, r in align_df.iterrows()
    ]
    add_styled_table(
        doc,
        ["Biến thanh toán", "Corr với BILL_{k+1}", "Corr với BILL_k", "Kết luận kiểm chứng"],
        align_rows,
        col_widths=[3.2, 3.5, 3.5, 5.8],
    )
    add_caption(doc, "Bảng 3.2: Kiểm chứng giả định PAY_AMTk thanh toán cho sao kê BILL_AMT_{k+1}")

    new_only = rank_all[rank_all["Nhóm"] == "Đặc trưng mới"].head(8)
    new_rows = [
        [r["Đặc trưng"], f"{r['Fisher Score']:.4f}", f"{r['IV']:.4f}", r["Sức mạnh dự báo (theo IV)"]]
        for _, r in new_only.iterrows()
    ]
    add_styled_table(
        doc,
        ["Đặc trưng mới", "Fisher Score", "IV", "Sức mạnh dự báo"],
        new_rows,
        col_widths=[4.8, 3.2, 3.0, 5.0],
    )
    add_caption(doc, "Bảng 3.3: Chỉ số Fisher và IV của các đặc trưng nghiệp vụ mới tiêu biểu")

    if (FIG_DIR / "fig_tv3_01_fisher_iv_top15.png").exists():
        doc.add_picture(str(FIG_DIR / "fig_tv3_01_fisher_iv_top15.png"), width=Inches(5.8))
        add_caption(doc, "Hình 3.1: Top 15 đặc trưng có Information Value (IV) cao nhất trên tập Train")

    add_heading_custom(doc, "3.3. Chọn đặc trưng theo 3 họ và Đánh giá hiện tượng Hughes (Khối B6.4, B6.5)", level=2)
    sel_rows = [[r["Họ chọn đặc trưng"], r["Số lượng"], r["Danh sách đặc trưng giữ lại"]] for _, r in sel_df.iterrows()]
    add_styled_table(doc, ["Họ chọn đặc trưng", "Số biến", "Các đặc trưng được giữ lại"], sel_rows, col_widths=[4.2, 1.8, 10.0], font_size=9.0)
    add_caption(doc, "Bảng 3.4: Kết quả chọn đặc trưng theo 3 họ (Lọc, Nhúng, Bọc) trên tập Train")

    hughes_rows = [
        [r["Tập đặc trưng"], r["Số chiều (sau One-hot)"], f"{r['ROC-AUC (Val) Trung bình']:.4f}", f"{r['Độ lệch chuẩn (5 seeds)']:.5f}", f"{r['Gini']:.4f}"]
        for _, r in hughes_df.iterrows()
    ]
    add_styled_table(
        doc,
        ["Tập đặc trưng", "Số chiều", "ROC-AUC (Val)", "Std (5 seeds)", "Gini"],
        hughes_rows,
        col_widths=[5.6, 2.4, 2.8, 2.8, 2.4],
    )
    add_caption(doc, "Bảng 3.5: So sánh hiệu năng Hồi quy Logistic (GD tự viết) trên các tập đặc trưng (Khối B6.5)")

    doc.add_paragraph(
        "Nhận xét về hiện tượng Hughes: Khi bổ sung các đặc trưng nghiệp vụ mới (từ 26 lên 39 chiều), ROC-AUC trên tập Validation tăng mạnh "
        "từ 0,7164 lên 0,7468 (+0,0304). Khi rút gọn còn 12 đặc trưng có IV cao nhất, mô hình vẫn giữ được ROC-AUC = 0,7399 "
        "(giảm nhẹ 0,0069 so với 39 chiều nhưng giảm 69% số chiều và giảm phương sai giữa các lần chạy), chứng minh chọn đặc trưng giúp mô hình gọn nhẹ mà không rơi vào suy giảm hiệu năng do chiều cao."
    )

    # =========================================================================
    # CHƯƠNG 6: R1, R3, R4.a
    # =========================================================================
    add_heading_custom(doc, "CHƯƠNG 6. THẺ ĐIỂM TÍN DỤNG (R1), CHÍNH SÁCH CHI PHÍ (R3) VÀ GIẢI THÍCH (R4.a)", level=1)

    add_heading_custom(doc, "6.1. WoE/IV và Thẻ điểm tín dụng Scorecard (Yêu cầu R1)", level=2)
    doc.add_paragraph(
        f"Nhóm phân nhóm 10 biến (gồm cả biến gốc và biến tự xây dựng) chỉ học ngưỡng và WoE trên tập Train, "
        f"huấn luyện Hồi quy Logistic bằng mini-batch GD tự cài đặt (optim_linear.py). Quy đổi điểm theo chuẩn PDO = 20, "
        f"600 điểm tại odds 50:1 cho Factor = {meta['scorecard_factor']:.4f}, Offset = {meta['scorecard_offset']:.4f}, "
        f"Base Score = {meta['scorecard_base_score']:.4f}. "
        f"Mô hình đạt Val AUC = {meta['woe_val_auc']:.4f} và Test AUC = {meta['woe_test_auc']:.4f} (Brier = {meta['woe_test_brier']:.4f}). "
        f"Sai khác tối đa giữa tổng điểm thành phần và điểm trực tiếp từ mô hình trên tập Test là {meta['max_component_vs_model_diff']:.2e}."
    )

    iv_rows = [[r["feature"], r["So_nhom"], f"{r['IV']:.4f}", f"{r['Trong_so_w']:.4f}"] for _, r in iv_sc_df.iterrows()]
    add_styled_table(doc, ["Biến trong Scorecard", "Số nhóm", "IV", "Trọng số w_j"], iv_rows, col_widths=[5.5, 2.5, 4.0, 4.0])
    add_caption(doc, "Bảng 6.1: Tóm tắt Information Value và trọng số Logistic trên 10 biến của Thẻ điểm")

    # Bảng điểm thành phần chi tiết từng nhóm (Top 6 biến IV cao nhất để gọn trang báo cáo; đủ 10 biến ở CSV)
    top6_vars = iv_sc_df["feature"].head(6).tolist()
    sc_sub = sc_detail_df[sc_detail_df["feature"].isin(top6_vars)]
    sc_detail_rows = [
        [
            r["feature"],
            r["bin"],
            int(r["count"]),
            f"{r['bad_rate']*100:.2f}%",
            f"{r['woe']:+.4f}",
            f"{r['points_var_only']:+.2f}",
        ]
        for _, r in sc_sub.iterrows()
    ]
    add_styled_table(
        doc,
        ["Biến", "Nhóm (Bin)", "Số mẫu", "Tỉ lệ xấu", "WoE", "Điểm thành phần"],
        sc_detail_rows,
        col_widths=[3.2, 4.4, 1.8, 2.2, 2.2, 2.2],
        font_size=8.5,
    )
    add_caption(doc, "Bảng 6.1b: Bảng WoE và điểm thành phần chi tiết của 6 biến trụ cột (Base Score = 523,34; đủ 10 biến ở r1_woe_scorecard_table.csv)")

    if (FIG_DIR / "fig_tv3_02_woe_monotonicity.png").exists():
        doc.add_picture(str(FIG_DIR / "fig_tv3_02_woe_monotonicity.png"), width=Inches(5.8))
        add_caption(doc, "Hình 6.1: Kiểm chứng tính đơn điệu WoE của các biến chủ đạo trên tập Train")

    # Bảng chấm minh họa 3 khách hàng Test
    demo_rows = [
        [r["Phân loại minh họa"], r["Chỉ số mẫu (Test)"], r["Nhãn thực tế"], f"{r['PD dự báo']:.4f}", f"{r['Base Score']:.2f}", f"{r['Tổng điểm thành phần']:.2f}", f"{r['Điểm mô hình']:.2f}"]
        for _, r in demo3_df.iterrows()
    ]
    add_styled_table(
        doc,
        ["Trường hợp", "Mẫu Test", "Nhãn", "PD dự báo", "Base Score", "Tổng thành phần", "Điểm mô hình"],
        demo_rows,
        col_widths=[3.2, 2.0, 1.4, 2.2, 2.2, 2.5, 2.5],
    )
    add_caption(doc, "Bảng 6.2: Chấm điểm minh họa 3 khách hàng thuộc tập kiểm tra (khớp tuyệt đối giữa thành phần và mô hình)")

    add_heading_custom(doc, "6.2. Chính sách can thiệp theo chi phí (Yêu cầu R3)", level=2)
    doc.add_paragraph(
        "Với chi phí bỏ sót khách hàng vỡ nợ C_FN = 5 và chi phí can thiệp nhầm khách hàng tốt C_FP = 1, "
        "ngưỡng lý thuyết tối ưu khi xác suất hiệu chỉnh tốt là tau* = C_FP / (C_FP + C_FN) = 1/6 ≈ 0,1667. "
        "Nhóm quét tìm ngưỡng tối ưu thực nghiệm trên tập Validation và đối chiếu chi phí trên tập Test:"
    )

    cost_rows = [
        [
            r["Mô hình"],
            r["Chiến lược ngưỡng"],
            f"{r['Ngưỡng tau']:.4f}",
            r["FP (Can thiệp nhầm)"],
            r["FN (Vỡ nợ bỏ sót)"],
            r["Tổng chi phí (Test)"],
            f"{r['Tỉ lệ can thiệp (%)']:.2f}%",
            f"{r['Tỉ lệ vỡ nợ bỏ sót (%)']:.2f}%",
        ]
        for _, r in cost_df.iterrows()
    ]
    add_styled_table(
        doc,
        ["Mô hình", "Chiến lược", "tau", "FP", "FN", "Tổng CP", "Can thiệp", "Bỏ sót"],
        cost_rows,
        col_widths=[3.0, 3.8, 1.5, 1.4, 1.4, 1.7, 1.6, 1.6],
        font_size=8.5,
    )
    add_caption(doc, "Bảng 6.3: So sánh chi phí can thiệp trên tập Test giữa ngưỡng lý thuyết tau*=1/6 và ngưỡng tối ưu Val")

    if (FIG_DIR / "fig_tv3_03_cost_strategy_curve.png").exists():
        doc.add_picture(str(FIG_DIR / "fig_tv3_03_cost_strategy_curve.png"), width=Inches(5.8))
        add_caption(doc, "Hình 6.2: Đường chiến lược (Tỉ lệ can thiệp – Tỉ lệ bỏ sót) và đường chi phí theo ngưỡng tau")

    add_heading_custom(doc, "6.3. Giải thích Top 5 khách hàng rủi ro cao nhất: Thẻ điểm vs MLP (Yêu cầu R4.a)", level=2)
    top5_rows = [
        [r["Hạng rủi ro"], r["Chỉ số mẫu (Test)"], r["Nhãn thực tế"], f"{r['Điểm Scorecard']:.2f}", f"{r['PD dự báo']:.4f}", r["Lý do 1 (kéo tụt nhiều nhất)"], r["Lý do 2"], r["Lý do 3"]]
        for _, r in top5_df.iterrows()
    ]
    add_styled_table(
        doc,
        ["Hạng", "Mẫu", "Nhãn", "Điểm", "PD", "Lý do 1", "Lý do 2", "Lý do 3"],
        top5_rows,
        col_widths=[1.0, 1.2, 1.0, 1.5, 1.4, 3.5, 3.3, 3.1],
        font_size=8.0,
    )
    add_caption(doc, "Bảng 6.4: Top 5 khách hàng rủi ro cao nhất tập Test và 3 lý do hàng đầu kéo tụt điểm Scorecard")

    mlp_cmp_rows = [
        [
            r["Hạng"],
            r["Mẫu Test"],
            f"{r['PD Scorecard']:.4f}",
            f"{r['PD MLP']:.4f}",
            r["Top 3 lý do từ Thẻ điểm (Scorecard)"],
            r["Top 3 đặc trưng từ MLP (grad × input)"],
        ]
        for _, r in r4a_mlp_df.iterrows()
    ]
    add_styled_table(
        doc,
        ["Hạng", "Mẫu", "PD SC", "PD MLP", "Top 3 lý do từ Thẻ điểm", "Top 3 đặc trưng từ MLP (grad × input)"],
        mlp_cmp_rows,
        col_widths=[1.0, 1.3, 1.6, 1.6, 5.2, 5.3],
        font_size=8.0,
    )
    add_caption(doc, "Bảng 6.5: Đối chiếu giải thích Top 5 khách hàng rủi ro cao nhất giữa Thẻ điểm (Scorecard) và MLP")

    doc.add_paragraph(
        "Nhận xét đối chiếu R4.a: Cả Thẻ điểm (Scorecard) và Mạng nơ-ron (MLP theo gradient × đầu vào) đều đồng thuận rằng "
        "nhóm đặc trưng lịch sử chậm trả (PAY_0, TOTAL_DELAY_MONTHS, MAX_DELAY_MONTHS / PAY_x) là nguyên nhân hàng đầu "
        "đẩy xác suất vỡ nợ của Top 5 khách hàng lên mức rất cao. Thẻ điểm cho lời giải thích tường minh theo từng ngưỡng nghiệp vụ, "
        "còn MLP bổ sung thêm ảnh hưởng tương tác phi tuyến của các biến dư nợ/thanh toán."
    )

    # Phụ lục hỗ trợ B7
    add_heading_custom(doc, "PHỤ LỤC HỖ TRỢ KHỐI B7: BỘ 6 MẪU TÍNH TAY (2 ĐẶC TRƯNG FISHER LỚN NHẤT)", level=1)
    doc.add_paragraph(
        f"Theo quy tắc chọn mẫu Khối B7 (SEED = {meta['seed']}), 2 đặc trưng gốc có tiêu chí Fisher lớn nhất trên tập Train "
        "được chuẩn hóa z-score và chọn 6 mẫu xen kẽ (+, -, +, -, +, -) để phục vụ tính tay đối chiếu B7.1–B7.3:"
    )
    b7_headers = list(b7_df.columns)
    b7_rows = [[r[c] for c in b7_headers] for _, r in b7_df.iterrows()]
    add_styled_table(doc, b7_headers, b7_rows, font_size=8.5)
    add_caption(doc, "Bảng A.1: Bộ 6 mẫu tính tay chuẩn hóa z-score phục vụ đối chiếu Khối B7")

    try:
        doc.save(DOCX_OUT)
        print(f"[+] Đã xuất báo cáo Thành viên 3 thành công: {DOCX_OUT.name}")
    except PermissionError:
        alt_out = ROOT / "Bao_Cao_ThanhVien3_De2_Full.docx"
        doc.save(alt_out)
        print(f"[!] File {DOCX_OUT.name} đang mở trong Word -> đã lưu bản mới vào: {alt_out.name}")


if __name__ == "__main__":
    build_report()
