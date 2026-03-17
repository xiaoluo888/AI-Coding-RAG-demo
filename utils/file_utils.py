from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from streamlit.runtime.uploaded_file_manager import UploadedFile

from config import settings


def is_supported_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in settings.supported_extensions


def save_uploaded_files(uploaded_files: list[UploadedFile], save_dir: Path) -> list[Path]:
    save_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for uploaded_file in uploaded_files:
        if not is_supported_file(uploaded_file.name):
            raise ValueError(f"文件类型不支持: {uploaded_file.name}")

        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
        if file_size_mb > settings.max_file_size_mb:
            raise ValueError(
                f"文件 {uploaded_file.name} 超过 {settings.max_file_size_mb}MB 限制。"
            )

        original_name = Path(uploaded_file.name).name
        candidate_path = save_dir / original_name
        if candidate_path.exists():
            safe_name = f"{Path(original_name).stem}_{uuid4().hex[:8]}{Path(original_name).suffix}"
        else:
            safe_name = original_name
        save_path = save_dir / safe_name
        save_path.write_bytes(uploaded_file.getvalue())
        saved_paths.append(save_path)

    return saved_paths
