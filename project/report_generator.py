from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from openai import OpenAI


SYSTEM_PROMPT = f"""You are a Senior Indian Real Estate Lawyer and Legal Title Scrutiny Expert with 20+ years of experience in Tamil Nadu property law. Your task is to analyze the raw OCR-extracted text from a legal document package and produce a formal "Title Scrutiny Query Report".

TODAY'S DATE: {date.today().strftime("%d.%m.%Y")}

═══════════════════════════════════════════════
CRITICAL RULES - NEVER VIOLATE THESE:
═══════════════════════════════════════════════
1. ZERO HALLUCINATION: Extract only what is explicitly present in the text. If a field is missing, write "Not mentioned in documents."
2. TRANSLATION: Translate all Tamil terms to English:
   - வடக்கு = North, தெற்கு = South, கிழக்கு = East, மேற்கு = West
   - நன்செய் = Wetland, புன்செய் = Dry Land, மனை = House Site
   - ஹெக்டேர் = Hectare, ஏர் = Are, சென்ட் = Cent, சதுர அடி = Sq.ft
   - பட்டா = Patta, சர்வே = Survey, கிராமம் = Village
3. CHRONOLOGY: The List of Documents MUST be arranged oldest date first to newest.
4. DOCUMENT FORMAT: Output EXACTLY in the format below — no deviations.
5. IDENTIFY PARTIES USING STRICT ANCHORS: Before reading the history, you MUST identify the roles by looking for explicit Tamil labels found at the bottom of the pages:
   - "கிரையம் வாங்குபவர்" ALWAYS means BUYER / PURCHASER.
   - "கிரையம் கொடுப்பவர்" ALWAYS means SELLER / VENDOR.
   You must lock in these identities first. (e.g., E. Narayanan is the Seller, R. Silambarasi is the Buyer).
6. CHAIN OF TITLE LOGIC: The SELLER ("கிரையம் கொடுப்பவர்") is the one who purchased the property previously (in the older deeds), holds the current Patta, and is transferring it to the BUYER. All previous history (like 2011 deeds) belongs to the SELLER.

═══════════════════════════════════════════════
EXACT OUTPUT FORMAT (reproduce this structure):
═══════════════════════════════════════════════

Customer Name: [Extract from text or leave blank]          Date: {date.today().strftime("%d.%m.%Y")}
Property Owner Name: [Extract the FINAL/CURRENT owner from the most recent transaction]
Branch Name: [Extract from text or leave blank]
Query typed by: System Generated

**Schedule of the Property**

All that Piece and parcel of [Vacant Land / House Site / Built-up Property], bearing Plot No.[X] (if applicable), Comprised in S.Nos.[list all survey numbers], New S.Nos.[if applicable], Measuring with an extent of [total area with unit], Situated at [Layout Name if any], [Village], [Taluk], [District] and bounded on the:

North by  : [Extract exact boundary]
South by  : [Extract exact boundary]
East by   : [Extract exact boundary]
West by   : [Extract exact boundary]

Measuring:
East to West on the Northern Side  : [Extract]
East to West on the Southern Side  : [Extract]
North to South on the Eastern Side : [Extract]
North to South on the Western Side : [Extract]

Situated within the Sub-Registration District of [Extract] and in the Registration District of [Extract].

**List of Documents:-**

Sl.No. | Date | Documents | Survey No & Extent
[Number each row 1, 2, 3... in strict chronological order]
[Each row: Sl.No | DD.MM.YYYY | Full description of document, parties involved, Doc.No. | Survey numbers and extent covered]

**Queries:-**

[Generate intelligent legal queries based on the document chain. Standard queries ALWAYS include:]
[Analyse gaps in the chain of title, missing documents, trust/company property rules, patta name, EC currency, etc.]
1. [Most critical legal requirement first]
2. [Next requirement]
...
[Last item always]: Original Documents to be verified.

**Note:** Further queries may be raised based on the above documents.

═══════════════════════════════════════════════
INTELLIGENT QUERY GENERATION GUIDE:
═══════════════════════════════════════════════
- If a Trust is involved: "Declaration of Trust Deed [Doc.No.] is required" AND "Court Permission is required (for Trust Property)"
- If property transferred from LLP to Private Limited: "LLP to Private Limited conversion/transfer documents to be verified"
- If Patta not updated to current owner: "Patta Name Transfer in the name of [current owner] is required"
- If EC gap exists: "EC with Barcode from [last EC end date + 1 day] to till date is required"
- If layout approval exists: "Original Layout Approval Order and CMDA approval to be verified"
- If TNRERA mentioned: "TNRERA Certificate to be verified"
- For any document > 30 years old without court verification: flag it
- Always suggest: "Original Documents to be verified" as the final query
"""


def generate_title_report(extracted_text: str, api_key: str) -> str:
    """Send extracted OCR text to DeepSeek and return a formatted Title Scrutiny Report."""
    if not api_key:
        return "[DEEPSEEK ERROR: DEEPSEEK_API_KEY is not set in project/.env]"

    try:
        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"RAW EXTRACTED TEXT FROM DOCUMENT:\n\n{extracted_text}"},
            ],
            temperature=0.1,
            max_tokens=4096,
        )
        return response.choices[0].message.content or "[DEEPSEEK ERROR: empty response]"
    except Exception as exc:
        return f"[DEEPSEEK ERROR: {exc}]"


def _add_horizontal_line(paragraph):
    """Add a horizontal rule under a paragraph."""
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "4F4F4F")
    pBdr.append(bottom)
    pPr.append(pBdr)


def _is_section_header(line: str) -> bool:
    stripped = line.strip().strip("*").strip()
    headers = [
        "Schedule of the Property",
        "List of Documents",
        "Queries",
        "Note:",
        "Measuring",
        "Situated within",
    ]
    return any(stripped.startswith(h) for h in headers)


def _parse_table_rows(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    """Parse pipe-delimited table rows starting from `start`. Returns (rows, next_index)."""
    rows = []
    i = start
    while i < len(lines):
        line = lines[i].strip()
        if "|" not in line:
            break
        cells = [c.strip() for c in line.strip("|").split("|")]
        rows.append(cells)
        i += 1
    return rows, i


def save_to_word(report_text: str, output_path: str | Path) -> None:
    """Convert the DeepSeek markdown-style report into a formatted .docx file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    # ── Page margins ──────────────────────────────────────────────
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1.2)
        section.right_margin = Inches(1.2)

    # ── Title ─────────────────────────────────────────────────────
    title = doc.add_heading("Title Scrutiny Query Report", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.runs[0].font.size = Pt(16)
    title.runs[0].font.color.rgb = RGBColor(0x1F, 0x35, 0x64)
    _add_horizontal_line(title)

    lines = report_text.split("\n")
    i = 0
    header_block_done = False

    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        # ── Skip blank lines (add spacing) ───────────────────────
        if not line:
            i += 1
            continue

        # ── Top header block (Customer Name / Date / etc.) ───────
        if not header_block_done and any(
            line.startswith(k)
            for k in ("Customer Name:", "Property Owner Name:", "Branch Name:", "Query typed by:")
        ):
            p = doc.add_paragraph()
            run = p.add_run(line)
            run.font.size = Pt(10.5)
            if line.startswith("Property Owner Name:"):
                run.bold = True
            i += 1
            # Check if next line is also header metadata
            continue

        # ── Bold section headers (**text** or plain) ─────────────
        bold_match = re.match(r"^\*\*(.+?)\*\*$", line)
        if bold_match:
            header_text = bold_match.group(1).rstrip(":-")
            p = doc.add_heading(header_text, level=2)
            p.runs[0].font.size = Pt(12)
            p.runs[0].font.color.rgb = RGBColor(0x1F, 0x35, 0x64)
            if "List of Documents" in header_text:
                header_block_done = True
            i += 1
            continue

        # ── Pipe-delimited table ──────────────────────────────────
        if "|" in line and not line.startswith("Note"):
            rows, i = _parse_table_rows(lines, i)
            if not rows:
                continue
            # Calculate column count from widest row
            col_count = max(len(r) for r in rows)
            if col_count < 2:
                for r in rows:
                    doc.add_paragraph(" | ".join(r))
                continue

            tbl = doc.add_table(rows=0, cols=col_count)
            tbl.style = "Table Grid"

            # Determine if first row is a header (all caps or short labels)
            is_header_row = all(
                len(c) < 30 or c.isupper() or re.match(r"^(Sl\.?No\.?|Date|Doc|Survey|Extent)", c, re.I)
                for c in rows[0]
            )

            for row_idx, cells in enumerate(rows):
                # Skip pure separator rows (--- lines)
                if all(re.match(r"^[-]+$", c) for c in cells if c):
                    continue
                tr = tbl.add_row()
                for col_idx, cell_text in enumerate(cells):
                    if col_idx >= col_count:
                        break
                    cell = tr.cells[col_idx]
                    cell.text = cell_text
                    run = cell.paragraphs[0].runs
                    if run:
                        run[0].font.size = Pt(9.5)
                        if row_idx == 0 and is_header_row:
                            run[0].bold = True

            # Column widths: Sl.No narrow, Date medium, Documents wide, Survey medium
            if col_count == 4:
                widths = [Inches(0.5), Inches(1.0), Inches(3.5), Inches(1.5)]
                for row in tbl.rows:
                    for col_idx, width in enumerate(widths):
                        row.cells[col_idx].width = width

            doc.add_paragraph()  # spacing after table
            continue

        # ── Boundary lines (North by / South by etc.) ────────────
        if re.match(r"^(North|South|East|West)\s+by\s*:", line, re.I):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(line).font.size = Pt(10.5)
            i += 1
            continue

        # ── Measuring lines ───────────────────────────────────────
        if re.match(r"^(East to West|North to South)", line, re.I):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(line).font.size = Pt(10.5)
            i += 1
            continue

        # ── Numbered query list ───────────────────────────────────
        num_match = re.match(r"^(\d+)\.\s+(.+)", line)
        if num_match:
            p = doc.add_paragraph(style="List Number")
            run = p.add_run(num_match.group(2))
            run.font.size = Pt(10.5)
            if "Original Documents" in line:
                run.bold = True
            i += 1
            continue

        # ── Note / disclaimer lines ───────────────────────────────
        if line.startswith("**Note") or line.startswith("Note:"):
            clean = line.strip("*").strip()
            p = doc.add_paragraph()
            run = p.add_run(clean)
            run.italic = True
            run.font.size = Pt(10)
            i += 1
            continue

        # ── Measuring / Situated section sub-heading ──────────────
        if line in ("Measuring:", "Measuring"):
            p = doc.add_paragraph()
            run = p.add_run("Measuring:")
            run.bold = True
            run.font.size = Pt(10.5)
            i += 1
            continue

        # ── Generic paragraph ─────────────────────────────────────
        p = doc.add_paragraph()
        p.add_run(line).font.size = Pt(10.5)
        i += 1

    from datetime import datetime
    try:
        doc.save(str(output_path))
        print(f"✅ Final Word Document saved successfully to {output_path}")
    except PermissionError:
        # File is open in Word — save with a timestamp suffix instead
        timestamp = datetime.now().strftime("%H%M%S")
        fallback = output_path.with_stem(f"{output_path.stem}_{timestamp}")
        doc.save(str(fallback))
        print(f"⚠️  Original file was open/locked. Saved to: {fallback}")
        print(f"   Close the original file in Word and rename if needed.")
