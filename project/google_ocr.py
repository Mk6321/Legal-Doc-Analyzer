from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from google.api_core.client_options import ClientOptions
from google.cloud import documentai
from google.oauth2 import service_account

from config import AppConfig, log_info, log_success
from utils import CellBox, OCRCellResult, TableDetectionResult


class GoogleDocumentAIOCR:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.client = self._build_client()
        self.processor_name = self.client.processor_path(
            config.project_id,
            config.location,
            config.processor_id,
        )

    def _build_client(self) -> documentai.DocumentProcessorServiceClient:
        options = ClientOptions(api_endpoint=f"{self.config.location}-documentai.googleapis.com")
        if self.config.service_account_path:
            credentials = service_account.Credentials.from_service_account_file(self.config.service_account_path)
            return documentai.DocumentProcessorServiceClient(client_options=options, credentials=credentials)
        return documentai.DocumentProcessorServiceClient(client_options=options)

    def _estimate_confidence(self, document: documentai.Document) -> float:
        confidences: list[float] = []
        for page in document.pages:
            confidences.extend(token.layout.confidence for token in page.tokens if token.layout.confidence)
            confidences.extend(paragraph.layout.confidence for paragraph in page.paragraphs if paragraph.layout.confidence)
        return round(sum(confidences) / len(confidences), 4) if confidences else 0.0

    def _ocr_image_bytes(self, image_bytes: bytes) -> tuple[str, float]:
        raw_document = documentai.RawDocument(content=image_bytes, mime_type="image/png")
        request = documentai.ProcessRequest(name=self.processor_name, raw_document=raw_document)
        result = self.client.process_document(request=request)
        return (result.document.text or "").strip(), self._estimate_confidence(result.document)

    def ocr_cell(
        self,
        page_image: np.ndarray,
        table: TableDetectionResult,
        cell: CellBox,
        destination_dir: Path,
    ) -> OCRCellResult:
        x1, y1, x2, y2 = cell.bbox
        crop = page_image[y1:y2, x1:x2]
        destination_dir.mkdir(parents=True, exist_ok=True)
        filename = f"page_{table.page_index + 1}_table_{table.table_index}_r{cell.row_index + 1}_c{cell.col_index + 1}.png"
        cell_path = destination_dir / filename

        log_info(f"Cropping cell R{cell.row_index + 1}C{cell.col_index + 1}")
        cv2.imwrite(str(cell_path), crop)

        log_info("Sending cell to Google Document AI OCR")
        success, encoded = cv2.imencode(".png", crop)
        if not success:
            raise RuntimeError(f"Failed to encode cell image for {cell_path}")
        text, confidence = self._ocr_image_bytes(encoded.tobytes())
        log_success(
            f"OCR completed for R{cell.row_index + 1}C{cell.col_index + 1} "
            f"(confidence: {confidence:.4f})"
        )

        return OCRCellResult(
            row_index=cell.row_index,
            col_index=cell.col_index,
            bbox=cell.bbox,
            text=text,
            confidence=confidence,
            cell_image_path=str(cell_path),
            row_span=cell.row_span,
            col_span=cell.col_span,
            foreground_ratio=cell.foreground_ratio,
        )
