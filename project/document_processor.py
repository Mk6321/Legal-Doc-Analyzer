from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

# Load project/.env BEFORE importing anything that reads env vars.
load_dotenv(Path(__file__).resolve().parent / ".env")

import cv2
from PIL import Image

from config import AppConfig, log_info, log_success, log_warning
from google_ocr import GoogleDocumentAIOCR
from report_generator import generate_title_report, save_to_word
from triage import has_table


DOC_AI_TIMEOUT_SECONDS = 60

try:
    from pdf2image import convert_from_path
    _PDF2IMAGE_AVAILABLE = True
except ImportError:
    convert_from_path = None
    _PDF2IMAGE_AVAILABLE = False

try:
    from google import genai
    from google.genai import types as genai_types
    _GENAI_AVAILABLE = True
except ImportError:
    genai = None
    genai_types = None
    _GENAI_AVAILABLE = False


GEMINI_MODEL = "gemini-2.5-pro"

GEMINI_PROMPT = """You are a STRICT, pixel-perfect Indian Legal Document Parser. You are acting as a DUMB OCR engine. You are absolutely forbidden from using outside knowledge, guessing, or filling in standard Patta templates.

CRITICAL ANTI-HALLUCINATION RULES:

READ THE EXACT PIXELS: Look closely at the table headers. Do NOT assume it says "Acre-Cent" (ஏக். - சென்ட்). If the document says "Hectare - Are" (ஹெக் - ஏர்), you MUST write "ஹெக் - ஏர்".

DO NOT SWAP COLUMNS: Read left to right. If "புன்செய்" comes before "நன்செய்", output it exactly in that order. Do not invent index numbers like "1." if they are not in the table header.

SPATIAL AWARENESS FOR NAMES: Look at the top of the document. Look to the FAR RIGHT. You will see the name "ராமசந்திரன்" (Husband), then a wide space, then "மனைவி" (Wife), then a wide space, then "தேவி" (Devi). You MUST extract "தேவி" as the owner.

EXACT OCR: Pay attention to numbers and letters. The subdivision is "29B", do not read it as "298".

TABLE FORMAT: Output the exact table as pure HTML using <table>, <tr>, <td>, <th>, colspan, and rowspan. Do NOT use Markdown.

OUTPUT SCHEMA:
{
  "document_metadata_key_values": [{"key": "...", "value": "..."}],
  "main_entities_or_names": ["..."],
  "extracted_tables": [{"table_description": "...", "html_table": "..."}],
  "paragraphs_and_printed_notes": ["..."],
  "handwritten_or_stamped_text": ["..."]
}
"""


SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

DEFAULT_INPUT_PATH = r"D:\ocr_demo\input_docs\Sale Deed 2.pdf"


def _strip_json_fence(text: str) -> str:
    fence = re.match(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", text, re.DOTALL | re.IGNORECASE)
    return fence.group(1) if fence else text.strip()


def _format_gemini_payload(payload: dict) -> str:
    sections: list[str] = []

    metadata = payload.get("document_metadata_key_values") or []
    if metadata:
        sections.append("== DOCUMENT METADATA ==")
        for item in metadata:
            key = str(item.get("key", "")).strip()
            value = str(item.get("value", "")).strip()
            sections.append(f"- {key}: {value}")

    names = payload.get("main_entities_or_names") or []
    if names:
        sections.append("\n== MAIN ENTITIES / NAMES ==")
        for name in names:
            sections.append(f"- {name}")

    tables = payload.get("extracted_tables") or []
    if tables:
        sections.append("\n== EXTRACTED TABLES ==")
        for idx, table in enumerate(tables, start=1):
            description = str(table.get("table_description", "")).strip()
            html_table = str(table.get("html_table", "")).strip()
            sections.append(f"\n-- Table {idx}: {description or '(no description)'} --")
            sections.append(html_table)

    paragraphs = payload.get("paragraphs_and_printed_notes") or []
    if paragraphs:
        sections.append("\n== PARAGRAPHS & PRINTED NOTES ==")
        for paragraph in paragraphs:
            sections.append(f"- {paragraph}")

    handwritten = payload.get("handwritten_or_stamped_text") or []
    if handwritten:
        sections.append("\n== HANDWRITTEN / STAMPED TEXT ==")
        for item in handwritten:
            sections.append(f"- {item}")

    return "\n".join(sections).strip() or "[Gemini returned an empty payload]"


def extract_table_with_gemini(image_path: str | Path, api_key: str) -> str:
    """Run Gemini 2.5 Pro on a page image and return a formatted text block."""
    if not _GENAI_AVAILABLE:
        return "[GEMINI ERROR: google-genai SDK is not installed. pip install google-genai]"
    if not api_key:
        return "[GEMINI ERROR: GEMINI_API_KEY environment variable is not set]"

    try:
        image = Image.open(image_path)
        client = genai.Client(api_key=api_key)
        config = genai_types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
        )
    except Exception as exc:
        return f"[GEMINI ERROR (setup): {exc}]"

    max_retries = 3
    base_delay = 2  # seconds
    response = None
    last_error: str = ""

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[GEMINI_PROMPT, image],
                config=config,
            )
            break
        except Exception as exc:
            error_str = str(exc)
            last_error = error_str
            transient = "503" in error_str or "429" in error_str or "UNAVAILABLE" in error_str
            if not transient:
                return f"\n[GEMINI ERROR: {error_str}]\n"
            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                print(
                    f"  [WARNING] Gemini API overloaded (503/429). Retrying in {delay} seconds "
                    f"(Attempt {attempt + 1}/{max_retries})..."
                )
                time.sleep(delay)
            else:
                print("  [ERROR] Max retries reached for Gemini API.")
                return f"\n[GEMINI EXTRACTION FAILED AFTER {max_retries} RETRIES: {error_str}]\n"

    if response is None:
        return f"\n[GEMINI EXTRACTION FAILED AFTER {max_retries} RETRIES: {last_error}]\n"

    raw_text = (response.text or "").strip()
    if not raw_text:
        return "[GEMINI ERROR: empty response from model]"

    cleaned = _strip_json_fence(raw_text)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return f"[GEMINI JSON PARSE ERROR: {exc}]\nRaw output:\n{raw_text}"

    return _format_gemini_payload(payload)


def _rasterize_pdf(pdf_path: Path, work_dir: Path, dpi: int, poppler_path: str | None) -> list[Path]:
    if not _PDF2IMAGE_AVAILABLE:
        raise RuntimeError(
            "pdf2image is not installed. Install it (and Poppler) to process PDFs, "
            "or pass an image file instead."
        )
    log_info(f"Rasterizing PDF at {dpi} DPI...")
    pages = convert_from_path(str(pdf_path), dpi=dpi, poppler_path=poppler_path)
    image_paths: list[Path] = []
    for index, page in enumerate(pages, start=1):
        page_path = work_dir / f"page_{index:03d}.png"
        page.save(page_path, "PNG")
        image_paths.append(page_path)
    log_success(f"PDF rasterized into {len(image_paths)} page image(s)")
    return image_paths


def _ocr_text_page(ocr_engine: GoogleDocumentAIOCR, image_path: Path) -> str:
    from google.cloud import documentai

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Unable to read page image: {image_path}")
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError(f"Unable to encode page image: {image_path}")

    raw_document = documentai.RawDocument(content=encoded.tobytes(), mime_type="image/png")
    request = documentai.ProcessRequest(name=ocr_engine.processor_name, raw_document=raw_document)
    result = ocr_engine.client.process_document(request=request, timeout=DOC_AI_TIMEOUT_SECONDS)
    return (result.document.text or "").strip()


def process_full_document(
    file_path: str | Path,
    config: AppConfig | None = None,
) -> Path:
    """Triage each page in a document and emit a single combined text file.

    The output filename is derived from the input filename:
        ``<base_name>_output.txt`` inside the project's ``output/`` dir.

    Pages with detected table grids go through the LLM extractor placeholder;
    plain-text pages are sent to Google Document AI. All temporary page
    rasterizations live inside a TemporaryDirectory and are cleaned up
    automatically when this function returns.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input not found: {file_path}")

    config = config or AppConfig()
    config.ensure_directories()
    ocr_engine = GoogleDocumentAIOCR(config)

    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        log_warning("GEMINI_API_KEY is not set; table pages will be marked with an error.")

    deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
    if not deepseek_api_key:
        log_warning("DEEPSEEK_API_KEY is not set; Title Scrutiny Report will not be generated.")

    base_name = file_path.stem
    output_txt_path = config.output_dir / f"{base_name}_output.txt"
    output_txt_path.parent.mkdir(parents=True, exist_ok=True)

    suffix = file_path.suffix.lower()
    with tempfile.TemporaryDirectory(prefix="triage_pages_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)

        if suffix == ".pdf":
            page_images = _rasterize_pdf(file_path, tmp_dir, config.dpi, config.poppler_path)
        elif suffix in SUPPORTED_IMAGE_SUFFIXES:
            page_images = [file_path]
        else:
            raise ValueError(f"Unsupported input type: {suffix}")

        all_page_texts: list[str] = []

        with output_txt_path.open("w", encoding="utf-8") as out:
            for page_index, page_path in enumerate(page_images, start=1):
                log_info(f"Triage page {page_index}/{len(page_images)}: {page_path.name}")
                if has_table(page_path):
                    log_info(f"Page {page_index}: TABLE DETECTED -> Gemini 2.5 Pro")
                    out.write(f"\n--- [PAGE {page_index}: TABLE DETECTED - SENT TO LLM] ---\n")
                    gemini_text = extract_table_with_gemini(page_path, gemini_api_key)
                    out.write(gemini_text)
                    out.write("\n")
                    all_page_texts.append(gemini_text)
                else:
                    log_info(f"Page {page_index}: PLAIN TEXT -> Document AI")
                    out.write(f"\n--- [PAGE {page_index}: PLAIN TEXT - SENT TO DOC AI] ---\n")
                    try:
                        text = _ocr_text_page(ocr_engine, page_path)
                    except Exception as exc:
                        log_warning(f"Document AI failed on page {page_index}: {exc}")
                        text = f"[DOC AI ERROR: {exc}]"
                    out.write(text)
                    out.write("\n")
                    all_page_texts.append(text)

    print(f"\n🎉 Processing complete. Final text saved to: {output_txt_path}")
    log_success(f"Combined text written to {output_txt_path}")

    if deepseek_api_key and all_page_texts:
        combined_text = "\n\n".join(all_page_texts)
        log_info("Sending extracted text to DeepSeek for Title Scrutiny Report...")
        final_report = generate_title_report(combined_text, deepseek_api_key)
        word_path = config.output_dir / f"{base_name}_Title_Scrutiny_Report.docx"
        save_to_word(final_report, word_path)
    else:
        log_warning("Skipping Title Scrutiny Report (DEEPSEEK_API_KEY not set or no text extracted).")

    return output_txt_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Triage-route a document into a combined text file.")
    parser.add_argument("input_path", nargs="?", default=DEFAULT_INPUT_PATH, help="Path to a PDF or image file.")
    args = parser.parse_args()

    process_full_document(args.input_path)
