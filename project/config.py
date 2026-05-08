from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    print(
        "[WARNING] python-dotenv is not installed; project/.env will be ignored. "
        "Run: pip install python-dotenv"
    )


def log_info(message: str) -> None:
    print(f"[INFO] {message}")


def log_success(message: str) -> None:
    print(f"[SUCCESS] {message}")


def log_warning(message: str) -> None:
    print(f"[WARNING] {message}")


def log_error(message: str) -> None:
    print(f"[ERROR] {message}")


@dataclass
class AppConfig:
    project_id: str = os.getenv("GOOGLE_DOC_AI_PROJECT_ID", "YOUR_GCP_PROJECT_ID")
    location: str = os.getenv("GOOGLE_DOC_AI_LOCATION", "us")
    processor_id: str = os.getenv("GOOGLE_DOC_AI_PROCESSOR_ID", "YOUR_DOC_AI_PROCESSOR_ID")
    service_account_path: Optional[str] = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    poppler_path: Optional[str] = os.getenv("POPPLER_PATH")
    paddle_lang: str = os.getenv("PADDLEOCR_LANG", "ta")
    paddle_use_layout: bool = True
    paddle_use_table: bool = True
    paddle_use_ocr: bool = False
    paddle_show_log: bool = False

    dpi: int = 300
    adaptive_block_size: int = 31
    adaptive_c: int = 15
    deskew: bool = True
    min_cell_width: int = 24
    min_cell_height: int = 18
    cell_padding: int = 3
    max_ocr_workers: int = 1

    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    debug_dir: Path = field(init=False)
    cropped_cells_dir: Path = field(init=False)
    output_dir: Path = field(init=False)
    paddlex_cache_dir: Path = field(init=False)
    hf_home_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.debug_dir = self.base_dir / "debug"
        self.cropped_cells_dir = self.base_dir / "cropped_cells"
        self.output_dir = self.base_dir / "output"
        self.paddlex_cache_dir = self.base_dir / ".paddlex_cache"
        self.hf_home_dir = self.base_dir / ".hf_home"

    def ensure_directories(self) -> None:
        for directory in (
            self.debug_dir,
            self.cropped_cells_dir,
            self.output_dir,
            self.paddlex_cache_dir,
            self.hf_home_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
