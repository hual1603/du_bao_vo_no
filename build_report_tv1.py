"""
build_report_tv1.py - Sinh bản thảo báo cáo Word phần Thành viên 1 (Đề 2)
trực tiếp từ các bảng số liệu CSV/JSON và biểu đồ PNG trong outputs/.
"""

from __future__ import annotations

import json
import os
import sys

import docx
import pandas as pd
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table, color: str = "999999", sz: str = "4") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _prevent_row_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _repeat_header_row(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def _set_run_font(run, size_pt: float = 13.0, bold: bool = False, italic: bool = False, color=None) -> None:
    run.font.name = "Times New Roman"
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rFonts.set(qn("w:cs"), "Times New Roman")
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_para(
    doc: docx.Document,
    text: str = "",
    size_pt: float = 13.0,
    bold: bool = False,
    italic: bool = False,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_before: float = 0.0,
    space_after: float = 6.0,
    line_spacing: float = 1.3,
    color=None,
):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    if text:
        r = p.add_run(text)
        _set_run_font(r, size_pt=size_pt, bold=bold, italic=italic, color=color)
    return p


def add_bullet(doc: docx.Document, lead_bold: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.25
    if lead_bold:
        r1 = p.add_run(lead_bold)
        _set_run_font(r1, size_pt=13.0, bold=True)
    r2 = p.add_run(body)
    _set_run_font(r2, size_pt=13.0, bold=False)


def add_chapter_title(doc: docx.Document, title: str) -> None:
    p = add_para(
        doc,
        title,
        size_pt=15.0,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=6.0,
        space_after=10.0,
        line_spacing=1.2,
        color=RGBColor(0x1B, 0x36, 0x5D),
    )
    p.paragraph_format.keep_with_next = True


def add_h2(doc: docx.Document, title: str) -> None:
    p = add_para(
        doc,
        title,
        size_pt=13.5,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=10.0,
        space_after=4.0,
        line_spacing=1.2,
        color=RGBColor(0x1D, 0x35, 0x57),
    )
    p.paragraph_format.keep_with_next = True


def add_h3(doc: docx.Document, title: str) -> None:
    p = add_para(
        doc,
        title,
        size_pt=13.0,
        bold=True,
        italic=True,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=6.0,
        space_after=3.0,
        line_spacing=1.2,
    )
    p.paragraph_format.keep_with_next = True


def add_styled_table(
    doc: docx.Document,
    headers: list[str],
    rows: list[list[str]],
    caption: str | None = None,
    col_widths_cm: list[float] | None = None,
    font_pt: float = 10.0,
    right_align_cols: set[int] | None = None,
) -> None:
    if caption:
        pc = add_para(
            doc,
            caption,
            size_pt=11.5,
            bold=True,
            italic=True,
            align=WD_ALIGN_PARAGRAPH.CENTER,
            space_before=6.0,
            space_after=4.0,
            line_spacing=1.15,
        )
        pc.paragraph_format.keep_with_next = True

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_borders(table)

    right_cols = right_align_cols or set()

    hdr_row = table.rows[0]
    _repeat_header_row(hdr_row)
    _prevent_row_split(hdr_row)
    for j, h_text in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, "D9E2F3")
        if col_widths_cm and j < len(col_widths_cm):
            cell.width = Cm(col_widths_cm[j])
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.1
        r = p.add_run(str(h_text))
        _set_run_font(r, size_pt=font_pt, bold=True)

    for i, row_vals in enumerate(rows):
        row = table.rows[i + 1]
        _prevent_row_split(row)
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(cell, bg)
            if col_widths_cm and j < len(col_widths_cm):
                cell.width = Cm(col_widths_cm[j])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.1
            r = p.add_run(str(val))
            _set_run_font(r, size_pt=font_pt, bold=False)

    add_para(doc, "", size_pt=6.0, space_after=4.0, line_spacing=1.0)


def add_figure(doc: docx.Document, img_path: str, caption: str, width_cm: float = 15.2) -> None:
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Không tìm thấy hình vẽ để nhúng vào báo cáo: {img_path}")
    p_img = add_para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=4.0, space_after=3.0, line_spacing=1.0)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(img_path, width=Cm(width_cm))
    add_para(
        doc,
        caption,
        size_pt=11.5,
        italic=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=0.0,
        space_after=8.0,
        line_spacing=1.15,
    )


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("Báo cáo Đề 2 — Thành viên 1 (Nhóm G=1)   |   Trang ")
    _set_run_font(r1, size_pt=10.0, italic=True, color=RGBColor(0x55, 0x55, 0x55))
    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld)


def build_report(
    output_docx: str = "Bao_Cao_ThanhVien1_De2.docx",
    outputs_dir: str = "outputs",
) -> str:
    summary_path = os.path.join(outputs_dir, "run_summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    tab_dir = os.path.join(outputs_dir, "tables")
    fig_dir = os.path.join(outputs_dir, "figures")

    df_dict = pd.read_csv(os.path.join(tab_dir, "tab_data_dictionary.csv"))
    df_split = pd.read_csv(os.path.join(tab_dir, "tab_split_summary.csv"))
    df_pay0 = pd.read_csv(os.path.join(tab_dir, "tab_hidden_pay_codes.csv"))
    df_orig_iv = pd.read_csv(os.path.join(tab_dir, "tab_orig_fisher_iv.csv"))
    df_align = pd.read_csv(os.path.join(tab_dir, "tab_payment_alignment.csv"))
    df_new_iv = pd.read_csv(os.path.join(tab_dir, "tab_new_features_fisher_iv.csv"))
    df_pca_var = pd.read_csv(os.path.join(tab_dir, "tab_pca_variance.csv"))
    df_pca_load = pd.read_csv(os.path.join(tab_dir, "tab_pca_loadings.csv"))
    df_pca_ver = pd.read_csv(os.path.join(tab_dir, "tab_pca_verification.csv")).iloc[0]
    df_lda_ver = pd.read_csv(os.path.join(tab_dir, "tab_lda_verification.csv"))
    df_lda_w = pd.read_csv(os.path.join(tab_dir, "tab_lda_weights.csv"))
    df_fs = pd.read_csv(os.path.join(tab_dir, "tab_feature_selection.csv"))
    df_l1 = pd.read_csv(os.path.join(tab_dir, "tab_l1_path.csv"))
    df_b65 = pd.read_csv(os.path.join(tab_dir, "tab_b65_comparison.csv"))

    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.0)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    add_page_number_footer(sec)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(13)

    # =========================================================================
    # PHẦN MỞ ĐẦU: TRANG BÌA, CAM ĐOAN, MỤC LỤC, DANH MỤC, KÝ HIỆU
    # =========================================================================
    add_para(doc, "KHOA CÔNG NGHỆ THÔNG TIN", size_pt=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=10, space_after=2)
    add_para(doc, "MÔN HỌC: HỌC MÁY NÂNG CAO", size_pt=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=24)
    add_para(doc, "BÁO CÁO ĐỒ ÁN MÔN HỌC", size_pt=18, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8, color=RGBColor(0x1B, 0x36, 0x5D))
    add_para(
        doc,
        "ĐỀ SỐ 2: DỰ BÁO VỠ NỢ VÀ CHẤM ĐIỂM TÍN DỤNG KHÁCH HÀNG THẺ (FINTECH)",
        size_pt=15,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=8,
    )
    add_para(
        doc,
        "Phần thực hiện của Thành viên 1: Dữ liệu, EDA, Đặc trưng nghiệp vụ, PCA/LDA NumPy, Chọn đặc trưng & Tích hợp hệ thống",
        size_pt=13,
        italic=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=24,
    )

    add_styled_table(
        doc,
        headers=["Vai trò", "Họ và tên (Mã SV)", "Phạm vi phụ trách", "Hạt giống & Mã nhóm"],
        rows=[
            ["Thành viên 1 (Nhóm trưởng)", "[Điền họ tên & MSSV TV1]", "Chương 1, Chương 3, Phần mở đầu, Phụ lục B & C, tích hợp run_all.py", f"Nhóm G = {summary['group_g']}"],
            ["Thành viên 2", "[Điền họ tên & MSSV TV2]", "Chương 2, Chương 4 (optim_linear.py, perceptron.py)", f"SEED = {summary['seed']}"],
            ["Thành viên 3", "[Điền họ tên & MSSV TV3]", "Chương 5, Phụ lục A (mlp.py, hand_calc.py)", "6 mẫu tính tay B7.1–B7.3"],
            ["Thành viên 4", "[Điền họ tên & MSSV TV4]", "Chương 6, Kết luận, Slide (evaluate.py, R1–R4)", "Test mở khóa 1 lần cuối"],
        ],
        caption="Thông tin nhóm thực hiện Đề 2",
        col_widths_cm=[4.2, 4.0, 5.2, 2.6],
        font_pt=10.5,
    )

    add_para(doc, "Hà Nội — Tháng 12/2026", size_pt=13, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=36, space_after=6)
    doc.add_page_break()

    # Lời cam đoan & Mục lục tổng thể
    add_h2(doc, "LỜI CAM ĐOAN")
    add_para(
        doc,
        "Nhóm thực hiện cam đoan toàn bộ mã nguồn thuật toán lõi (PCA, LDA hai lớp, tối ưu Gradient Descent, PLA/Pocket, MLP) "
        "và kết quả thực nghiệm trong báo cáo được cài đặt, kiểm chứng nghiêm ngặt trên tập dữ liệu Default of Credit Card Clients (UCI ID 350). "
        "Mọi phép biến đổi dữ liệu (xử lý mã ẩn, tính đặc trưng mới, chuẩn hóa z-score, giảm chiều PCA/LDA, chọn đặc trưng) đều tuân thủ tuyệt đối "
        "nguyên tắc chống rò rỉ dữ liệu: chỉ khớp (fit) trên tập Huấn luyện (18.000 mẫu), đánh giá mô hình chọn đặc trưng trên tập Kiểm định (6.000 mẫu), "
        "và bảo đảm khả năng tái lập 100% qua lệnh duy nhất python run_all.py --seed 2027.",
    )

    add_h2(doc, "MỤC LỤC KHUNG BÁO CÁO TỔNG THỂ")
    toc_rows = [
        ["Phần mở đầu", "Trang bìa, Lời cam đoan, Mục lục, Danh mục hình/bảng, Bảng ký hiệu", "TV1", "Hoàn thành"],
        ["Chương 1", "Tổng quan bài toán và dữ liệu (UCI 350, EDA, chống rò rỉ 60/20/20)", "TV1", "Hoàn thành"],
        ["Chương 2", "Cơ sở lý thuyết (GD/Momentum, PLA/Pocket, MLP/BP1–BP4, PCA/LDA)", "TV2", "Ghép từ TV2"],
        ["Chương 3", "Xây dựng đặc trưng và giảm chiều (Đặc trưng mới, PCA/LDA NumPy, IV/SFS/L1, B6.5)", "TV1", "Hoàn thành"],
        ["Chương 4", "Mô hình tuyến tính: Tối ưu Gradient Descent và Perceptron/Pocket", "TV2", "Ghép từ TV2"],
        ["Chương 5", "Mạng neural nhiều lớp (MLP)", "TV3", "Ghép từ TV3"],
        ["Chương 6 & Kết luận", "Đánh giá tổng hợp tập Test (Bootstrap CI), R1–R4, Phân tích ≥10 lỗi, PSI", "TV4", "Ghép từ TV4"],
        ["Phụ lục A", "Tính tay B7.1–B7.3 trên 6 mẫu & mã đối chiếu", "TV3", "Ghép từ TV3"],
        ["Phụ lục B, C, D", "Bảng phân công & chữ ký, Khai báo AI, Truy vết hình/bảng (phần TV1)", "TV1", "Hoàn thành"],
    ]
    add_styled_table(
        doc,
        headers=["Mục", "Nội dung trọng tâm", "Phụ trách", "Trạng thái"],
        rows=toc_rows,
        col_widths_cm=[3.2, 8.2, 2.0, 2.6],
        font_pt=10.5,
    )

    add_h2(doc, "DANH MỤC HÌNH VẼ VÀ BẢNG BIỂU (PHẦN THÀNH VIÊN 1)")
    add_para(
        doc,
        "Hình 1.1: Mất cân bằng nhãn & kiểm chứng chia phân tầng 60/20/20 (fig1_target_and_split.png). "
        "Hình 1.2: Phân tích PAY_0 & kiểm chứng mã ẩn {-2, -1, 0} (fig2_pay0_hidden_codes.png). "
        "Hình 1.3: Phân bố LIMIT_BAL và AGE theo lớp vỡ nợ (fig3_limit_age_distribution.png). "
        "Hình 1.4: Tỉ lệ vỡ nợ theo SEX, EDUCATION, MARRIAGE (fig4_demographics_default_rate.png). "
        "Hình 1.5: Ma trận tương quan Pearson 19 biến định lượng/thứ tự (fig5_correlation_heatmap.png). "
        "Hình 3.1: So sánh IV và Fisher Score giữa biến gốc và đặc trưng mới (fig6_fisher_iv_comparison.png). "
        "Hình 3.2: Biểu đồ Scree & phương sai giải thích tích lũy PCA (fig7_pca_scree_cumulative.png). "
        "Hình 3.3: Hệ số tải (Loadings) PC1 và PC2 trên 12 biến BILL/PAY (fig8_pca_loadings_pc1_pc2.png). "
        "Hình 3.4: Phân bố tọa độ chiếu 1D LDA hai lớp trên Train và Validation (fig9_lda_projection_distribution.png). "
        "Hình 3.5: So sánh hiệu năng B6.5 trên các bộ đặc trưng và dấu hiệu hiện tượng Hughes (fig10_b65_feature_sets_hughes.png).",
        size_pt=11.5,
        line_spacing=1.2,
    )

    add_h2(doc, "BẢNG KÝ HIỆU TOÁN HỌC THỐNG NHẤT")
    sym_rows = [
        ["x, X", "Véc-tơ đặc trưng 1 mẫu (∈ ℝᵈ) và ma trận thiết kế dữ liệu (∈ ℝⁿˣᵈ)", "TV1–TV4"],
        ["y ∈ {0, 1} / ỹ ∈ {−1, +1}", "Nhãn vỡ nợ nhị phân (1 = vỡ nợ tháng tới; dùng ±1 cho PLA/Pocket)", "TV1–TV4"],
        ["μ_j, σ_j", "Trung bình và độ lệch chuẩn của đặc trưng j tính duy nhất trên tập Train", "TV1"],
        ["F(x)", "Chỉ số Fisher: (μ₁ − μ₀)² / (σ₁² + σ₀²)", "TV1, TV3"],
        ["WoE, IV", "Weight of Evidence và Information Value (chuẩn đánh giá biến tín dụng)", "TV1, TV4"],
        ["Σ, λ_k, v_k", "Ma trận hiệp phương sai mẫu (chia n−1), trị riêng thứ k và véc-tơ riêng đơn vị PCA", "TV1, TV3"],
        ["S_W, S_B, w_LDA", "Ma trận tán xạ trong lớp, giữa hai lớp và hướng chiếu tối ưu Fisher LDA", "TV1, TV3"],
        ["C_FN, C_FP, τ*", "Chi phí bỏ sót vỡ nợ (5), chi phí cảnh báo nhầm (1) và ngưỡng Bayes τ* = 1/6", "TV1, TV4"],
    ]
    add_styled_table(
        doc,
        headers=["Ký hiệu", "Ý nghĩa toán học / nghiệp vụ", "Phạm vi"],
        rows=sym_rows,
        col_widths_cm=[4.2, 9.6, 2.2],
        font_pt=10.5,
    )
    doc.add_page_break()

    # =========================================================================
    # CHƯƠNG 1: TỔNG QUAN BÀI TOÁN VÀ DỮ LIỆU
    # =========================================================================
    add_chapter_title(doc, "CHƯƠNG 1. TỔNG QUAN BÀI TOÁN VÀ DỮ LIỆU")

    add_h2(doc, "1.1. Bối cảnh Fintech và phát biểu bài toán nghiệp vụ ngân hàng")
    add_para(
        doc,
        "Trong lĩnh vực tài chính tiêu dùng và thẻ tín dụng (Fintech / Ngân hàng bán lẻ), việc kiểm soát rủi ro vỡ nợ (Probability of Default — PD) "
        "quyết định trực tiếp đến biên lợi nhuận ròng, yêu cầu trích lập dự phòng rủi ro theo chuẩn Basel II/III và trải nghiệm khách hàng. "
        "Bài toán được đặt ra từ góc nhìn của Bộ phận Quản trị Rủi ro Tín dụng (Credit Risk Analytics) và Bộ phận Thu hồi nợ sớm (Early Collection) "
        "tại ngân hàng phát hành thẻ: dựa trên lịch sử giao dịch, sao kê dư nợ, lịch sử thanh toán 6 tháng gần nhất và thông tin nhân khẩu học của chủ thẻ, "
        "hệ thống cần dự báo xác suất khách hàng sẽ rơi vào trạng thái vỡ nợ ở kỳ sao kê kế tiếp (y = 1) hay thanh toán bình thường (y = 0).",
    )
    add_para(
        doc,
        "Từ xác suất PD dự báo, ngân hàng đưa ra các quyết định nghiệp vụ theo bậc rủi ro: (i) giữ nguyên hoặc nâng hạn mức với nhóm PD rất thấp; "
        "(ii) gửi tin nhắn nhắc hạn tự động với nhóm PD trung bình; và (iii) tạm khóa chi tiêu vượt hạn mức, cắt giảm hạn mức tín dụng hoặc kích hoạt "
        "cuộc gọi nhắc nợ chủ động (can thiệp sớm) đối với nhóm khách hàng vượt ngưỡng cảnh báo τ. Quyết định này chịu chi phối bởi ma trận chi phí bất đối xứng: "
        "bỏ sót một khách hàng vỡ nợ (False Negative, C_FN = 5) gây thiệt hại lớn gấp 5 lần so với chi phí can thiệp nhầm một khách hàng tốt (False Positive, C_FP = 1).",
    )
    add_para(
        doc,
        "Ví dụ định lượng minh họa: Giả sử danh mục thẻ đang theo dõi có 1.000 khách hàng với dư nợ bình quân 50 triệu đồng/thẻ và tỉ lệ vỡ nợ 22,12% (~221 khách hàng). "
        "Nếu mỗi trường hợp can thiệp nhầm (gửi thông báo/gọi điện thẩm định lại, làm giảm nhẹ tần suất quẹt thẻ tạm thời) tốn đơn vị chi phí C_FP = 1 (tương đương ~1 triệu đồng chi phí vận hành và doanh thu phí mất đi), "
        "thì việc bỏ sót một trường hợp vỡ nợ thực sự không kịp thu hồi sẽ gây tổn thất vốn và dự phòng tương đương C_FN = 5 (~5 triệu đồng/trường hợp sau thu hồi). "
        "Khi đó, bỏ sót 100 ca vỡ nợ gây thiệt hại 500 đơn vị chi phí (~500 triệu đồng), trong khi can thiệp nhầm 100 khách hàng tốt chỉ tốn 100 đơn vị (~100 triệu đồng). "
        "Vì vậy, ngưỡng quyết định tối ưu theo lý thuyết Bayes là τ* = C_FP / (C_FP + C_FN) = 1 / (1 + 5) ≈ 0,1667 thay vì ngưỡng mặc định 0,50.",
    )

    add_h2(doc, "1.2. Lý do lựa chọn thước đo ROC-AUC và Gini thay vì Accuracy")
    add_para(
        doc,
        "Dữ liệu tín dụng thực tế có tính mất cân bằng lớp rõ rệt: trong 30.000 khách hàng của bộ dữ liệu UCI ID 350, chỉ có 6.636 mẫu vỡ nợ (22,12%) và 23.364 mẫu không vỡ nợ (77,88%). "
        "Nếu sử dụng Accuracy (tỉ lệ dự đoán đúng) làm thước đo chính, một mô hình tầm thường đoán mọi khách hàng đều 'Không vỡ nợ' (ŷ = 0) vẫn đạt Accuracy = 77,88%, "
        "nhưng hoàn toàn vô dụng về mặt nghiệp vụ vì bỏ sót 100% khách hàng vỡ nợ (Recall lớp 1 bằng 0, tổng chi phí rủi ro cực đại). Hơn nữa, Accuracy phụ thuộc vào một ngưỡng cắt cứng (thường là 0,5), "
        "không phản ánh chất lượng xếp hạng rủi ro khi ngân hàng thay đổi ngưỡng τ theo khẩu vị rủi ro hoặc chính sách chi phí C_FN / C_FP.",
    )
    add_para(
        doc,
        "Ngược lại, ROC-AUC (diện tích dưới đường cong ROC) đo xác suất mô hình xếp hạng ngẫu nhiên một khách hàng vỡ nợ có PD cao hơn một khách hàng không vỡ nợ, "
        "bất biến theo ngưỡng cắt. Từ đó, chỉ số Gini = 2 × ROC-AUC − 1 (thước đo chuẩn trong ngành thẻ điểm ngân hàng) và Kolmogorov-Smirnov (KS = max_t |TPR(t) − FPR(t)|) "
        "đánh giá trực tiếp độ phân tách giữa hai phân bố tốt/xấu. Bên cạnh khả năng xếp hạng, Log-loss (Binary Cross-Entropy) và Brier Score còn kiểm soát độ hiệu chỉnh xác suất (calibration) "
        "để giá trị PD đầu ra dùng được trực tiếp vào công thức tính ngưỡng chi phí và quy đổi điểm tín dụng.",
    )

    add_h2(doc, "1.3. Nguồn dữ liệu UCI ID 350 và bảng từ điển 23 biến gốc")
    meta = summary["data_metadata"]
    add_para(
        doc,
        f"Bộ dữ liệu sử dụng là Default of Credit Card Clients (UCI Machine Learning Repository, ID {meta['uci_id']}, Yeh & Lien 2009), "
        f"gồm 30.000 chủ thẻ tại Đài Loan (thời gian quan sát từ tháng 04/2005 đến tháng 09/2005). Tệp dữ liệu '{meta['relative_path']}' "
        f"đã được kiểm chứng tự động qua download_data.py với kích thước {meta['size_bytes']:,} bytes ({meta['size_mb']:.2f} MB), "
        f"mã băm SHA-256: {meta['sha256']} (khớp chuẩn nguồn tải, ngày kiểm chứng {meta['verified_at'][:10]}).",
    )
    add_para(
        doc,
        "Về cấu trúc kỹ thuật, tệp Excel gốc chứa 2 dòng tiêu đề: dòng 0 là mã biến (X1..X23, Y) và dòng 1 là tên cột thực tế (ID, LIMIT_BAL, ..., PAY_0, ..., default payment next month). "
        "Do đó, hàm load_raw_dataframe() đọc với header=1, loại bỏ cột ID (không mang thông tin dự báo) và giữ lại đúng 23 biến đầu vào cùng 1 biến mục tiêu; "
        "đặc biệt lưu ý tên cột trạng thái tháng 09/2005 trong dữ liệu gốc là PAY_0 (không phải PAY_1). Dữ liệu không có giá trị khuyết (0 missing values).",
    )

    dict_rows = [
        [r["Ma_Bien"], r["Ten_Cot"], r["Thang_Do"], r["Mien_Gia_Tri"], r["Y_Nghia_Nghiep_Vu"], r["Xu_Ly_Tien_Xu_Ly"]]
        for _, r in df_dict.iterrows()
    ]
    add_styled_table(
        doc,
        headers=["Mã", "Tên cột", "Thang đo", "Miền giá trị thực tế", "Ý nghĩa nghiệp vụ", "Xử lý tiền xử lý"],
        rows=dict_rows,
        caption="Bảng 1.1. Từ điển đầy đủ 23 biến gốc của bộ dữ liệu UCI ID 350",
        col_widths_cm=[1.0, 2.3, 1.7, 3.6, 4.1, 3.3],
        font_pt=8.8,
    )

    add_h2(doc, "1.4. Phân tích khám phá dữ liệu (EDA) và kiểm chứng mã ẩn")
    add_para(
        doc,
        "Để tránh rò rỉ dữ liệu, toàn bộ phân tích thống kê mô tả, kiểm chứng mã ẩn và ước lượng tương quan được thực hiện trên tập Huấn luyện (n = 18.000 mẫu), "
        "ngoại trừ biểu đồ tổng quan nhãn toàn tập để minh họa kích thước 30.000 mẫu ban đầu.",
    )
    add_figure(
        doc,
        os.path.join(fig_dir, "fig1_target_and_split.png"),
        "Hình 1.1. Phân bố mất cân bằng nhãn toàn bộ dữ liệu (22,12% vỡ nợ) và kiểm chứng chia phân tầng 60/20/20 (SEED = 2027).",
    )

    cl = summary["cleaning_stats"]
    add_para(
        doc,
        f"Phát hiện và xử lý mã ẩn nhân khẩu học: Tài liệu mô tả UCI chỉ định EDUCATION nhận các giá trị 1..4 và MARRIAGE nhận 1..3, nhưng dữ liệu thực tế xuất hiện các mã chưa định nghĩa: "
        f"EDUCATION có mã 0 (14 mẫu), 5 (280 mẫu) và 6 (51 mẫu) — tổng cộng {cl['education_merged_count']} mẫu (1,15%) — đã được gộp về nhóm 4 ('Khác', nâng tổng nhóm 4 từ 123 lên {cl['education_after']['4']} mẫu). "
        f"Tương tự, MARRIAGE có mã ẩn 0 ({cl['marriage_merged_count']} mẫu, 0,18%) được gộp về nhóm 3 ('Khác', nâng nhóm 3 từ 323 lên {cl['marriage_after']['3']} mẫu). "
        "Sau khi gộp mã ẩn, ba biến định danh SEX, EDUCATION, MARRIAGE được mã hóa One-Hot (drop_first=True), tạo thêm các cột nhị phân chuẩn hóa không đa cộng tuyến hoàn hảo.",
    )

    add_para(
        doc,
        "Kiểm chứng mã ẩn trạng thái thanh toán PAY_x ∈ {−2, −1, 0} trên tập Train: Tài liệu gốc chỉ giải thích −1 là trả đúng hạn và 1..9 là số tháng chậm trả, không nêu rõ −2 và 0. "
        "Khi đối chiếu trực tiếp với dư nợ sao kê (BILL_AMT1, BILL_AMT2) và số tiền thực trả (PAY_AMT1) trên tập Train (Bảng 1.2 và Hình 1.2), nhóm rút ra kết luận định lượng rõ ràng: "
        "(i) Nhóm PAY_0 = −2 (9,18% mẫu) có tới 34,00% trường hợp BILL_AMT1 ≤ 0 và trung vị dư nợ rất thấp (1.040 NT$), 33,45% có PAY_AMT1 = 0, đồng thời tỉ lệ vỡ nợ là 13,13%: đây là nhóm khách hàng không tiêu dùng hoặc không phát sinh dư nợ phải trả trong kỳ; "
        "(ii) Nhóm PAY_0 = −1 (18,82% mẫu) có trung vị PAY_AMT1 / BILL_AMT2 = 1,0000 (trả đúng 100% sao kê kỳ trước, tỉ lệ vỡ nợ 16,83%); "
        "(iii) Nhóm PAY_0 = 0 chiếm tỉ trọng lớn nhất (49,16% mẫu) nhưng chỉ có 1,64% không trả tiền và trung vị PAY_AMT1 / BILL_AMT2 = 0,0571 (~5,7% sao kê, trung vị dư nợ cao nhất 49.212 NT$) với tỉ lệ vỡ nợ thấp nhất (12,77%): đây chính là nhóm khách hàng sử dụng tín dụng quay vòng (revolving), thanh toán tối thiểu đúng hạn để không bị tính quá hạn; "
        "(iv) Từ PAY_0 ≥ 1, tỉ lệ vỡ nợ tăng vọt lên 34,19% (trễ 1 tháng) và 69,33%–74,05% (trễ 2–3 tháng).",
    )

    pay0_rows = [
        [
            str(int(r["PAY_0"])),
            f"{int(r['So_Mau']):,}",
            f"{r['Ti_Le_Mau_Pct']:.2f}%",
            f"{r['Ti_Le_Vo_No_Pct']:.2f}%",
            f"{r['BILL1_Trung_Vi']:,.0f}",
            f"{r['PAY1_Trung_Vi']:,.0f}",
            f"{r['Ty_Le_BILL1_Le0_Pct']:.2f}%",
            f"{r['Trung_Vi_PAY1_Tren_BILL2']:.4f}",
            r["Dien_Giai_Nghiep_Vu"],
        ]
        for _, r in df_pay0.iterrows()
    ]
    add_styled_table(
        doc,
        headers=["PAY_0", "Số mẫu", "Tỉ lệ", "Vỡ nợ", "TV BILL1", "TV PAY1", "BILL1≤0", "PAY1/BILL2", "Diễn giải nghiệp vụ"],
        rows=pay0_rows,
        caption="Bảng 1.2. Kiểm chứng định lượng ý nghĩa các giá trị PAY_0 trên tập Huấn luyện (n = 18.000)",
        col_widths_cm=[1.2, 1.3, 1.2, 1.3, 1.7, 1.5, 1.5, 1.8, 4.5],
        font_pt=8.5,
        right_align_cols={0, 1, 2, 3, 4, 5, 6, 7},
    )
    add_figure(
        doc,
        os.path.join(fig_dir, "fig2_pay0_hidden_codes.png"),
        "Hình 1.2. Tần suất, tỉ lệ vỡ nợ theo PAY_0 và bằng chứng định lượng phân biệt mã ẩn {−2, −1, 0} trên tập Train.",
    )
    add_figure(
        doc,
        os.path.join(fig_dir, "fig3_limit_age_distribution.png"),
        "Hình 1.3. Phân bố hạn mức tín dụng LIMIT_BAL và tuổi AGE theo trạng thái vỡ nợ trên tập Train.",
    )
    add_figure(
        doc,
        os.path.join(fig_dir, "fig4_demographics_default_rate.png"),
        "Hình 1.4. Tỉ lệ vỡ nợ kèm khoảng tin cậy 95% theo Giới tính, Học vấn (sau gộp mã ẩn) và Hôn nhân (sau gộp mã ẩn) trên tập Train.",
    )
    add_figure(
        doc,
        os.path.join(fig_dir, "fig5_correlation_heatmap.png"),
        "Hình 1.5. Ma trận tương quan Pearson của 19 biến định lượng/thứ tự và biến mục tiêu trên tập Train (cho thấy đa cộng tuyến rất mạnh ở khối BILL_AMT1..6).",
    )

    add_para(
        doc,
        "Nhận xét từ các biểu đồ EDA (Hình 1.3–1.5): (1) Khách hàng vỡ nợ có hạn mức tín dụng thấp hơn rõ rệt (trung vị LIMIT_BAL chỉ ~90.000 NT$ so với ~150.000 NT$ ở nhóm không vỡ nợ); "
        "(2) Độ tuổi tập trung ở 25–45 tuổi, trung vị khoảng 34 tuổi, nhóm tuổi trẻ (<25) và cao tuổi (>55) có xu hướng rủi ro nhỉnh hơn nhẹ nhưng mức phân tách đơn biến yếu; "
        "(3) Theo nhân khẩu học trên tập Train, nam giới (SEX=1) có tỉ lệ vỡ nợ cao hơn nữ giới (SEX=2), nhóm đã kết hôn nhỉnh hơn nhóm độc thân; "
        "(4) Ma trận tương quan (Hình 1.5) bộc lộ khối đa cộng tuyến cực mạnh giữa 6 kỳ sao kê liên tiếp BILL_AMT1..BILL_AMT6 (r ∈ [0,80; 0,95]), "
        "tạo động lực trực tiếp cho việc áp dụng PCA nén chiều và xây dựng các đặc trưng tỉ lệ/xu hướng ở Chương 3.",
    )

    add_h2(doc, "1.5. Tiền xử lý và chia dữ liệu chống rò rỉ (60/20/20)")
    add_para(
        doc,
        f"Dữ liệu được chia ngẫu nhiên phân tầng theo tỉ lệ 60% Huấn luyện (18.000 mẫu) / 20% Kiểm định (6.000 mẫu) / 20% Kiểm tra (6.000 mẫu) "
        f"với hạt giống cố định SEED = 2026 + G = {summary['seed']} (G = {summary['group_g']}). "
        "Sau khi mã hóa One-Hot từ tập Train (cho ra d = 26 đặc trưng gốc), bộ chuẩn hóa StandardScaler (z-score) chỉ được khớp (fit) duy nhất trên ma trận Train "
        "rồi mới áp dụng transform cho tập Validation và tập Test. Bảng 1.3 xác nhận tỉ lệ lớp vỡ nợ ở cả ba tập đều giữ chính xác mức 22,12%.",
    )

    split_rows = [
        [r["Tap_Du_Lieu"], f"{int(r['So_Mau']):,}", f"{r['Ty_Le_Tap_Pct']:.2f}%", f"{int(r['Khong_Vo_No_0']):,}", f"{int(r['Vo_No_1']):,}", f"{r['Ty_Le_Vo_No_Pct']:.2f}%"]
        for _, r in df_split.iterrows()
    ]
    add_styled_table(
        doc,
        headers=["Tập dữ liệu", "Số mẫu", "Tỉ trọng", "Không vỡ nợ (0)", "Vỡ nợ (1)", "Tỉ lệ vỡ nợ"],
        rows=split_rows,
        caption=f"Bảng 1.3. Phân bố kích thước và tỉ lệ nhãn trên ba tập Train/Val/Test (SEED = {summary['seed']})",
        col_widths_cm=[4.2, 2.2, 2.2, 2.6, 2.4, 2.4],
        font_pt=10.0,
        right_align_cols={1, 2, 3, 4, 5},
    )
    doc.add_page_break()

    # =========================================================================
    # CHƯƠNG 3: XÂY DỰNG ĐẶC TRƯNG VÀ GIẢM CHIỀU
    # =========================================================================
    add_chapter_title(doc, "CHƯƠNG 3. XÂY DỰNG ĐẶC TRƯNG VÀ GIẢM CHIỀU")

    add_h2(doc, "3.1. Phân loại thang đo, chỉ số Fisher và IV của 23 biến gốc")
    add_para(
        doc,
        "Để lượng hóa năng lực phân tách tuyến tính và sức mạnh thông tin đơn biến của 23 biến gốc trước khi tạo đặc trưng mới, "
        "nhóm tính chỉ số Fisher F = (μ₁ − μ₀)² / (σ₁² + σ₀²) và Information Value (IV, chia 10 nhóm phân vị trên biến liên tục hoặc giữ nguyên nhóm trên biến rời rạc, "
        "làm mượt Laplace ε = 0,5) hoàn toàn trên tập Huấn luyện (Bảng 3.1). Kết quả cho thấy các biến trạng thái trả nợ PAY_0 (IV = 0,8762; F = 0,2745) và PAY_2 (IV = 0,5490; F = 0,1733) "
        "là các yếu tố dự báo mạnh nhất; nhóm PAY_3..PAY_6 và LIMIT_BAL đạt mức trung bình–mạnh (IV từ 0,1695 đến 0,4137); "
        "trong khi các biến giá trị tuyệt đối BILL_AMT1..6 có IV rất thấp (< 0,023) và Fisher gần 0 do phụ thuộc vào hạn mức tuyệt đối của từng khách hàng.",
    )

    orig_iv_rows = [
        [str(int(r["Hang_IV"])), r["Ten_Bien"], r["Thang_Do"], f"{r['Fisher_Score']:.6f}", f"{r['IV']:.6f}", r["Muc_Manh_IV"]]
        for _, r in df_orig_iv.iterrows()
    ]
    add_styled_table(
        doc,
        headers=["Hạng", "Biến gốc", "Thang đo", "Fisher Score", "IV (Train)", "Đánh giá sức mạnh (Siddiqi)"],
        rows=orig_iv_rows,
        caption="Bảng 3.1. Phân loại thang đo, chỉ số Fisher và IV của toàn bộ 23 biến gốc (tính trên tập Train)",
        col_widths_cm=[1.3, 2.8, 2.3, 2.6, 2.5, 4.5],
        font_pt=9.2,
        right_align_cols={0, 3, 4},
    )

    add_h2(doc, "3.2. Xây dựng đặc trưng nghiệp vụ mới và kiểm chứng giả định thanh toán")
    add_para(
        doc,
        "Vì BILL_AMT_k phản ánh dư nợ tuyệt đối cuối kỳ k và PAY_AMT_k phản ánh số tiền thanh toán thực tế, việc chuẩn hóa theo hạn mức hoặc kỳ sao kê trước đó mang lại ý nghĩa hành vi tài chính rõ nét hơn. "
        "Trước khi lập tỉ lệ thanh toán PAY_AMTk / BILL_AMT{k+1}, nhóm kiểm chứng giả định trễ 1 kỳ: 'khoản tiền trả ở tháng t (PAY_AMTk) dùng để thanh toán cho sao kê tháng t+1 (BILL_AMT{k+1})' "
        "(Bảng 3.2). Trên tập Train, hệ số tương quan Spearman với sao kê kỳ trước (0,6327–0,6689) vượt trội so với cùng kỳ (0,4888–0,5253); "
        "đặc biệt trên tập con khách hàng trả đủ đúng hạn (PAY_t = −1), tỉ lệ khớp |PAY_AMTk − BILL_AMT{k+1}| ≤ 10 NT$ đạt 57,35%–62,18%, cao gấp hơn 5 lần so với tỉ lệ khớp cùng kỳ (10,25%–11,26%). "
        "Điều này khẳng định giả định đối chiếu chéo kỳ t với kỳ t+1 là hoàn toàn có cơ sở thực nghiệm.",
    )

    align_rows = [
        [
            r["Ky_K"],
            f"{r['Pearson_Cung_Ky']:.4f}",
            f"{r['Pearson_Ky_Truoc_BILL_k_plus_1']:.4f}",
            f"{r['Spearman_Cung_Ky']:.4f}",
            f"{r['Spearman_Ky_Truoc']:.4f}",
            f"{r['Khop_Cung_Ky_Pct']:.2f}%",
            f"{r['Khop_Ky_Truoc_Pct']:.2f}%",
        ]
        for _, r in df_align.iterrows()
    ]
    add_styled_table(
        doc,
        headers=["Biến trả", "Pearson cùng kỳ", "Pearson kỳ trước", "Spearman cùng kỳ", "Spearman kỳ trước", "Khớp cùng kỳ (PAY=-1)", "Khớp kỳ trước (PAY=-1)"],
        rows=align_rows,
        caption="Bảng 3.2. Kiểm chứng giả định thanh toán PAY_AMTk trả cho sao kê BILL_AMT{k+1} trên tập Train",
        col_widths_cm=[2.0, 2.2, 2.3, 2.3, 2.4, 2.4, 2.4],
        font_pt=9.2,
        right_align_cols={1, 2, 3, 4, 5, 6},
    )

    add_para(
        doc,
        "Trên cơ sở đó, lớp FeatureEngineer (chỉ fit ngưỡng cắt ngoại lai phân vị 99% trong [1, 5] của PAY_RATIO_k trên tập Train) xây dựng 14 đặc trưng mới thuộc đủ 6 nhóm nghiệp vụ: "
        "(1) Tỉ lệ sử dụng hạn mức (UTIL_1, UTIL_AVG_6M, UTIL_MAX_6M); (2) Tỉ lệ thanh toán (PAY_RATIO_1..5, PAY_RATIO_AVG_5M); (3) Tổng số tháng chậm trả 6 kỳ (TOTAL_DELAY_MONTHS); "
        "(4) Mức chậm trả lớn nhất (MAX_DELAY_MONTHS); (5) Số tháng chậm trả liên tiếp gần nhất tính từ PAY_0 (CONSECUTIVE_DELAY_RECENT); và (6) Xu hướng dư nợ OLS 6 kỳ (DEBT_TREND_6M, DEBT_TREND_RATIO). "
        "Bảng 3.3 và Hình 3.1 chứng minh hiệu quả vượt trội: TOTAL_DELAY_MONTHS đạt Fisher = 0,3807 (tăng 38,69% so với biến gốc tốt nhất PAY_0) và IV = 0,8616; "
        "UTIL_AVG_6M đạt IV = 0,1215 (tăng +0,1085 so với trung bình nhóm BILL_AMT chỉ 0,0130); PAY_RATIO_1 đạt IV = 0,2222 (tăng +0,1156 so với trung bình nhóm PAY_AMT).",
    )

    new_iv_rows = [
        [
            r["Ten_Dac_Trung"],
            r["Y_Nghia"],
            r["Cong_Thuc"],
            f"{r['Fisher_Score']:.4f}",
            f"{r['IV']:.4f}",
            f"{r['Chenh_Lech_IV']:+.4f} ({r['Bien_Doi_Chieu']})",
        ]
        for _, r in df_new_iv.iterrows()
    ]
    add_styled_table(
        doc,
        headers=["Tên đặc trưng", "Ý nghĩa nghiệp vụ", "Công thức định nghĩa", "Fisher", "IV", "Cải thiện IV"],
        rows=new_iv_rows,
        caption="Bảng 3.3. Định nghĩa 14 đặc trưng nghiệp vụ mới và mức cải thiện Fisher / IV trên tập Train",
        col_widths_cm=[3.2, 3.6, 3.8, 1.4, 1.4, 2.6],
        font_pt=8.4,
        right_align_cols={3, 4},
    )
    add_figure(
        doc,
        os.path.join(fig_dir, "fig6_fisher_iv_comparison.png"),
        "Hình 3.1. So sánh Top 15 biến/đặc trưng theo Information Value (IV) và Fisher Score trên tập Train.",
    )

    add_h2(doc, "3.3. Giảm chiều PCA tự cài đặt bằng NumPy và diễn giải PC1–PC2")
    add_para(
        doc,
        "Lớp NumpyPCA tự cài đặt thuật toán phân tích thành phần chính bằng NumPy: chuẩn hóa z-score 12 cột [BILL_AMT1..6, PAY_AMT1..6] chỉ theo tham số tập Train, "
        "tính ma trận hiệp phương sai mẫu Σ = (1/(n−1)) X̃ᵀ X̃, phân rã trị riêng trực giao bằng np.linalg.eigh, sắp xếp giảm dần và chuẩn hóa dấu theo phần tử có trị tuyệt đối lớn nhất. "
        f"Kết quả đối chiếu với sklearn.decomposition.PCA hoàn toàn trùng khớp tới mức sai số máy: sai số tuyệt đối trị riêng lớn nhất = {df_pca_ver['max_eigval_abs_err']:.2e} (≪ ngưỡng 10⁻⁶), "
        f"sai số loadings lớn nhất = {df_pca_ver['max_loading_abs_err']:.2e}, sai số tọa độ chiếu lớn nhất = {df_pca_ver['max_proj_abs_err']:.2e}.",
    )

    pca_var_rows = [
        [
            r["Thanh_Phan"],
            f"{r['Tri_Rieng_NumPy']:.6f}",
            f"{r['Tri_Rieng_Sklearn']:.6f}",
            f"{r['Sai_So_Tuyet_Doi']:.2e}",
            f"{r['Ti_Le_Phuong_Sai_Pct']:.3f}%",
            f"{r['Phuong_Sai_Tich_Luy_Pct']:.3f}%",
        ]
        for _, r in df_pca_var.iterrows()
    ]
    add_styled_table(
        doc,
        headers=["Thành phần", "Trị riêng (NumPy)", "Trị riêng (Sklearn)", "Sai số tuyệt đối", "Phương sai (%)", "Tích lũy (%)"],
        rows=pca_var_rows,
        caption="Bảng 3.4. Đối chiếu trị riêng PCA tự cài đặt (NumPy) với scikit-learn và phương sai giải thích 12 biến BILL+PAY",
        col_widths_cm=[2.2, 2.8, 2.8, 2.8, 2.6, 2.8],
        font_pt=9.2,
        right_align_cols={1, 2, 3, 4, 5},
    )
    add_figure(
        doc,
        os.path.join(fig_dir, "fig7_pca_scree_cumulative.png"),
        "Hình 3.2. Biểu đồ Scree và đường cong phương sai giải thích tích lũy của PCA 12 biến (BILL+PAY) và PCA 6 biến dư nợ (BILL_AMT).",
    )
    add_figure(
        doc,
        os.path.join(fig_dir, "fig8_pca_loadings_pc1_pc2.png"),
        "Hình 3.3. Hệ số tải (Loadings) của PC1 và PC2 trên 12 biến sao kê & thanh toán (trả lời Câu hỏi nghiên cứu 3).",
    )

    load_rows = [
        [r["Bien"], f"{r['PC1']:+.4f}", f"{r['PC2']:+.4f}", f"{r['PC3']:+.4f}", f"{r['PC4']:+.4f}"]
        for _, r in df_pca_load.iterrows()
    ]
    add_styled_table(
        doc,
        headers=["Biến gốc", "PC1 (47,77%)", "PC2 (14,29%)", "PC3 (7,73%)", "PC4 (7,49%)"],
        rows=load_rows,
        caption="Bảng 3.5. Hệ số tải (Loadings) của 4 thành phần chính đầu tiên trên 12 biến BILL_AMT và PAY_AMT",
        col_widths_cm=[3.2, 3.2, 3.2, 3.2, 3.2],
        font_pt=9.5,
        right_align_cols={1, 2, 3, 4},
    )

    add_para(
        doc,
        f"Diễn giải PC1–PC2 trả lời Câu hỏi nghiên cứu 3: Trên 12 biến tài chính, k = {int(df_pca_ver['k_90'])} thành phần giữ ≥ 90% phương sai (90,74%) và k = {int(df_pca_ver['k_95'])} thành phần giữ ≥ 95% phương sai (96,35%). "
        f"Riêng trên 6 cột BILL_AMT1..6, chỉ duy nhất PC1 đã giải thích tới {df_pca_ver['bill6_pc1_var_pct']:.2f}% tổng phương sai do đa cộng tuyến mạnh giữa các kỳ sao kê. "
        "Từ Bảng 3.5 và Hình 3.3: (1) PC1 (47,77% phương sai) mang hệ số tải dương đồng đều trên toàn bộ 6 biến BILL_AMT (+0,379 đến +0,399) và dương nhẹ trên 6 biến PAY_AMT (+0,096 đến +0,134), "
        "đại diện cho 'quy mô dòng tiền và mức độ sử dụng tín dụng tổng thể' của chủ thẻ (người có hạn mức và chi tiêu lớn đều mang giá trị PC1 cao); "
        "(2) PC2 (14,29% phương sai) có hệ số tải âm trên cả 6 cột BILL_AMT (−0,066 đến −0,185) nhưng dương mạnh trên cả 6 cột PAY_AMT (+0,274 đến +0,473), "
        "đại diện rõ nét cho 'sự đối nghịch giữa mức thanh toán thực tế và dư nợ tồn đọng' (PC2 cao tương ứng khách hàng tích cực trả nợ so với quy mô sao kê).",
    )

    add_h2(doc, "3.4. Giảm chiều LDA hai lớp tự cài đặt bằng NumPy")
    add_para(
        doc,
        "Khác với PCA không giám sát, Fisher LDA tìm véc-tơ chiếu w_LDA tối đa hóa tỉ số tán xạ giữa lớp / trong lớp J(w) = (wᵀ S_B w) / (wᵀ S_W w) có sử dụng nhãn y trên tập Train. "
        "Lớp NumpyBinaryLDA tính trực tiếp véc-tơ trung bình m₀, m₁, ma trận tán xạ trong lớp S_W, giữa lớp S_B và giải bài toán trị riêng tổng quát qua scipy.linalg.eigh(S_B, S_W), "
        "đồng thời đối chiếu với nghiệm đóng w ∝ S_W⁻¹(m₁ − m₀) và sklearn.discriminant_analysis.LinearDiscriminantAnalysis. "
        "Kết quả trên tập Validation (Bảng 3.6) cho thấy góc cosin giữa nghiệm tổng quát và nghiệm đóng đạt 1,000000, tương quan tọa độ chiếu với scikit-learn đạt 1,00000000, "
        f"và chỉ một chiều chiếu duy nhất LDA_1D đã đạt ROC-AUC = {summary['lda_auc_val']:.4f} trên tập Validation (chênh lệch với sklearn bằng 0,000000). "
        "Các biến có trọng số tuyệt đối lớn nhất trong w_LDA là TOTAL_DELAY_MONTHS (+0,8621), PAY_0 (+0,2551), UTIL_AVG_6M (+0,2015) và UTIL_1 (−0,1759).",
    )

    lda_ver_rows = [[r["Chi_So"], f"{r['Gia_Tri']:.8f}" if abs(r["Gia_Tri"]) < 1 else f"{r['Gia_Tri']:.6f}"] for _, r in df_lda_ver.iterrows()]
    add_styled_table(
        doc,
        headers=["Chỉ số kiểm chứng LDA hai lớp", "Giá trị đo được"],
        rows=lda_ver_rows,
        caption="Bảng 3.6. Kết quả đối chiếu LDA hai lớp tự cài đặt (NumPy) với nghiệm đóng và scikit-learn",
        col_widths_cm=[10.5, 5.5],
        font_pt=10.0,
        right_align_cols={1},
    )
    add_figure(
        doc,
        os.path.join(fig_dir, "fig9_lda_projection_distribution.png"),
        "Hình 3.4. Phân bố mật độ tọa độ chiếu 1D LDA của hai lớp Không vỡ nợ và Vỡ nợ trên tập Train và Validation.",
    )

    add_h2(doc, "3.5. Chọn đặc trưng theo 3 họ: Lọc (IV), Bọc (SFS) và Nhúng (Logistic L1)")
    add_para(
        doc,
        "Thực hiện lựa chọn đặc trưng trên không gian 40 đặc trưng đầy đủ (chỉ dùng dữ liệu Train) theo 3 họ đại diện: "
        f"(1) Họ Lọc (IV ≥ 0,02) giữ lại {len(summary['feature_selection']['filter_iv'])} đặc trưng; "
        f"(2) Họ Bọc (Sequential Forward Selection với hồi quy Logistic, CV=3 trên mẫu con phân tầng 6.000 mẫu) chọn tối ưu {len(summary['feature_selection']['wrapper_sfs'])} đặc trưng; "
        f"(3) Họ Nhúng (Logistic Regression L1 tại C = 0,02) giữ {len(summary['feature_selection']['embedded_l1'])} đặc trưng có trọng số khác 0 lớn nhất. "
        "Các biến đồng thuận cao qua cả 3 họ gồm TOTAL_DELAY_MONTHS, PAY_AMT1, PAY_AMT2, PAY_AMT4, PAY_AMT6 (và PAY_0, PAY_3, LIMIT_BAL, UTIL_AVG_6M được chọn bởi ít nhất 2 họ).",
    )

    fs_top_rows = [
        [
            r["Dac_Trung"],
            f"{r['IV_Train']:.4f}",
            f"{r['Fisher_Train']:.4f}",
            f"{r['He_So_L1_C002']:+.4f}",
            "✓" if r["Chon_Loc_IV"] else "—",
            "✓" if r["Chon_Boc_SFS"] else "—",
            "✓" if r["Chon_Nhung_L1"] else "—",
            str(int(r["So_Ho_Chon"])),
        ]
        for _, r in df_fs.head(20).iterrows()
    ]
    add_styled_table(
        doc,
        headers=["Đặc trưng", "IV", "Fisher", "Hệ số L1", "Lọc IV", "Bọc SFS", "Nhúng L1", "Số họ"],
        rows=fs_top_rows,
        caption="Bảng 3.7. Top 20 đặc trưng theo mức đồng thuận qua 3 họ chọn đặc trưng (Lọc IV, Bọc SFS, Nhúng L1)",
        col_widths_cm=[4.2, 1.6, 1.6, 2.0, 1.6, 1.6, 1.8, 1.6],
        font_pt=9.0,
        right_align_cols={1, 2, 3, 7},
    )

    l1_rows = [[f"{r['C']:.3f}", str(int(r["So_Dac_Trung_Khac_0"])), f"{r['ROC_AUC_Train']:.4f}"] for _, r in df_l1.iterrows()]
    add_styled_table(
        doc,
        headers=["Hệ số nghịch đảo chính quy hóa C", "Số đặc trưng khác 0", "ROC-AUC trên Train"],
        rows=l1_rows,
        caption="Bảng 3.8. Đường chính quy hóa Logistic L1 theo tham số C trên tập Huấn luyện",
        col_widths_cm=[6.0, 5.0, 5.0],
        font_pt=9.8,
        right_align_cols={0, 1, 2},
    )

    add_h2(doc, "3.6. So sánh hiệu năng B6.5 trên các bộ đặc trưng và hiện tượng Hughes")
    add_para(
        doc,
        "Bảng 3.9 và Hình 3.5 tổng hợp kết quả thực nghiệm B6.5 khi huấn luyện đồng bộ Logistic Regression (từ optim_linear.py của TV2) "
        "và MLP [d, 32, 16, 1] (từ mlp.py của TV3) trên 8 bộ đặc trưng khác nhau, đánh giá trên tập Validation (tuyệt đối không chạm tập Test).",
    )

    b65_rows = [
        [
            r["Bo_Dac_Trung"],
            r["Mo_Hinh"],
            str(int(r["So_Chieu_d"])),
            f"{r['Train_AUC']:.4f}",
            f"{r['Val_AUC']:.4f}",
            f"{r['AUC_Gap']:+.4f}",
            f"{r['Val_Gini']:.4f}",
            f"{r['Val_KS']:.4f}",
            f"{r['Val_LogLoss']:.4f}",
        ]
        for _, r in df_b65.iterrows()
    ]
    add_styled_table(
        doc,
        headers=["Bộ đặc trưng", "Mô hình", "d", "Train AUC", "Val AUC", "Gap", "Val Gini", "Val KS", "LogLoss"],
        rows=b65_rows,
        caption="Bảng 3.9. So sánh hiệu năng mô hình tuyến tính & MLP trên 8 bộ đặc trưng (B6.5, đánh giá trên Train & Validation)",
        col_widths_cm=[3.8, 2.7, 0.9, 1.5, 1.5, 1.4, 1.4, 1.4, 1.4],
        font_pt=8.4,
        right_align_cols={2, 3, 4, 5, 6, 7, 8},
    )
    add_figure(
        doc,
        os.path.join(fig_dir, "fig10_b65_feature_sets_hughes.png"),
        "Hình 3.5. Hiệu năng Validation (ROC-AUC) và khoảng cách quá khớp (Train − Val AUC) minh họa hiện tượng Hughes trên B6.5.",
    )

    add_para(
        doc,
        "Phân tích gắn với hiện tượng Hughes: (1) Với mô hình tuyến tính (Logistic Regression), bộ đặc trưng nghiệp vụ mới F2 (40 chiều) giúp Val AUC nhảy vọt từ 0,7159 (F1 gốc) lên 0,7533 (+0,0374) "
        "nhờ tuyến tính hóa được các quan hệ tỉ lệ như mức sử dụng hạn mức và lịch sử chậm trả; khi rút gọn xuống còn 12 chiều bằng Bọc SFS (F3b), Val AUC tiếp tục tăng nhẹ lên 0,7553 với độ chênh lệch Train–Val chỉ còn 0,0023. "
        "(2) Với mô hình phi tuyến dung lượng lớn (MLP [32, 16]), hiện tượng Hughes thể hiện rất rõ nét: khi tăng số chiều từ 26 (F1 gốc) lên 40 (F2 đầy đủ gồm nhiều biến đa cộng tuyến), "
        "Train AUC tăng từ 0,7932 lên 0,7972 nhưng Val AUC lại giảm từ 0,7710 xuống 0,7693 và khoảng cách quá khớp (AUC Gap) phình to lên 0,0279 (cao nhất toàn bảng). "
        "Khi loại bỏ nhiễu/biến dư thừa bằng chọn đặc trưng Nhúng L1 (F3c, chỉ còn d = 18 chiều), MLP đạt hiệu năng cao nhất: Val AUC = 0,7776, Val Gini = 0,5552, Val KS = 0,4076, Log-loss = 0,4357 và độ chênh lệch quá khớp giảm 4 lần xuống chỉ còn 0,0072. "
        "Tương tự, thay thế 12 biến BILL/PAY bằng 7 thành phần chính PCA (F4b, d = 35) giúp MLP phục hồi Val AUC từ 0,7693 lên 0,7747, khẳng định vai trò thiết yếu của giảm chiều và chọn đặc trưng trước khi huấn luyện mạng neural.",
    )
    doc.add_page_break()

    # =========================================================================
    # PHỤ LỤC B, C, D (PHẦN THÀNH VIÊN 1)
    # =========================================================================
    add_chapter_title(doc, "PHỤ LỤC B. BẢNG PHÂN CÔNG VÀ TỈ LỆ ĐÓNG GÓP")
    add_styled_table(
        doc,
        headers=["STT", "Họ và tên (Mã SV)", "Vai trò & Tệp mã nguồn phụ trách", "Mục báo cáo & Khối chấm", "Tỉ lệ đóng góp & Ký tên"],
        rows=[
            ["1", "Thành viên 1\n[Họ tên & MSSV]", "download_data.py, data_prep.py, features.py, run_all.py, build_report_tv1.py", "Phần mở đầu, Chương 1, Chương 3, Phụ lục B & C (B1, B6, B10)", "25%\n(Ký tên)"],
            ["2", "Thành viên 2\n[Họ tên & MSSV]", "optim_linear.py, perceptron.py", "Chương 2, Chương 4 (B2, B3, B4)", "25%\n(Ký tên)"],
            ["3", "Thành viên 3\n[Họ tên & MSSV]", "mlp.py, hand_calc.py", "Chương 5, Phụ lục A (B5, B7)", "25%\n(Ký tên)"],
            ["4", "Thành viên 4\n[Họ tên & MSSV]", "evaluate.py, Slide trình bày", "Chương 6, Kết luận, Phụ lục D (B8, B9, R1–R4)", "25%\n(Ký tên)"],
        ],
        col_widths_cm=[1.1, 3.4, 4.8, 4.2, 2.5],
        font_pt=9.5,
    )

    add_chapter_title(doc, "PHỤ LỤC C. KHAI BÁO SỬ DỤNG CÔNG CỤ AI")
    add_styled_table(
        doc,
        headers=["STT", "Công cụ AI sử dụng", "Mục đích hỗ trợ", "Phạm vi áp dụng", "Kiểm chứng của sinh viên"],
        rows=[
            ["1", "Trợ lý AI lập trình (Antigravity)", "Gợi ý cấu trúc mã sạch, kiểm tra tương thích scikit-learn 1.8, hỗ trợ trình bày bảng biểu/biểu đồ", "download_data.py, data_prep.py, features.py, run_all.py, build_report_tv1.py", "Đã kiểm chứng chạy thực tế toàn bộ pipeline (49,7s), đối chiếu PCA/LDA sai số ~10⁻¹⁶ và rà soát từng số liệu."],
            ["2", "[Các thành viên bổ sung nếu có]", "[Ghi trung thực mục đích tra cứu/gỡ lỗi]", "[Chương 2/4/5/6]", "[Đã rà soát hiểu rõ công thức và mã nguồn]"],
        ],
        col_widths_cm=[1.0, 3.2, 4.0, 3.6, 4.2],
        font_pt=9.5,
    )

    add_chapter_title(doc, "PHỤ LỤC D. TRUY VẾT HÌNH VẼ & BẢNG BIỂU (PHẦN TV1)")
    trace_rows = [
        ["Bảng 1.1", "Từ điển 23 biến gốc", "data_prep.py -> build_data_dictionary()", "outputs/tables/tab_data_dictionary.csv"],
        ["Bảng 1.2 & Hình 1.2", "Kiểm chứng mã ẩn PAY_0", "data_prep.py -> analyze_hidden_pay_codes(), generate_eda_plots()", "outputs/figures/fig2_pay0_hidden_codes.png"],
        ["Bảng 1.3 & Hình 1.1", "Phân bố Train/Val/Test", "data_prep.py -> prepare_data_bundle(), generate_eda_plots()", "outputs/figures/fig1_target_and_split.png"],
        ["Hình 1.3–1.5", "EDA phân bố & tương quan", "data_prep.py -> generate_eda_plots()", "outputs/figures/fig3..fig5.png"],
        ["Bảng 3.1–3.3 & Hình 3.1", "Fisher/IV & Đặc trưng mới", "features.py -> analyze_original_features(), FeatureEngineer", "outputs/tables/tab_*_fisher_iv.csv, fig6"],
        ["Bảng 3.4–3.5 & Hình 3.2–3.3", "PCA NumPy vs sklearn & Loadings", "features.py -> NumpyPCA, run_pca_analysis()", "outputs/tables/tab_pca_*.csv, fig7, fig8"],
        ["Bảng 3.6 & Hình 3.4", "LDA hai lớp NumPy vs sklearn", "features.py -> NumpyBinaryLDA, run_lda_analysis()", "outputs/tables/tab_lda_*.csv, fig9"],
        ["Bảng 3.7–3.8", "Chọn đặc trưng 3 họ (IV/SFS/L1)", "features.py -> select_features_three_families()", "outputs/tables/tab_feature_selection.csv"],
        ["Bảng 3.9 & Hình 3.5", "So sánh B6.5 & Hughes", "features.py -> run_b65_feature_set_comparison()", "outputs/tables/tab_b65_comparison.csv, fig10"],
    ]
    add_styled_table(
        doc,
        headers=["Thành phần báo cáo", "Nội dung", "Tệp & hàm sinh kết quả", "Tệp đầu ra trung gian"],
        rows=trace_rows,
        col_widths_cm=[3.2, 3.6, 5.2, 4.0],
        font_pt=9.2,
    )

    doc.save(output_docx)
    print(f"Đã tạo báo cáo Word thành công: {output_docx}")
    return output_docx


if __name__ == "__main__":
    build_report()
