"""Phase 1 tests for structured logging setup."""

from __future__ import annotations

import json
from pathlib import Path

from rag.logging_utils import get_logger, setup_logging


def test_json_logging_writes_valid_json_line(tmp_path: Path) -> None:
    log_path = tmp_path / "rag_test.log"
    setup_logging(level="INFO", log_file=log_path, json_format=True)

    logger = get_logger("test_module")
    logger.info("phase 1 smoke log")

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["level"] == "INFO"
    assert record["logger"] == "rag.test_module"
    assert record["message"] == "phase 1 smoke log"
    assert "timestamp" in record
