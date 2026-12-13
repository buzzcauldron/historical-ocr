"""PERO print backend: line mapping and engine-path resolution, no model load."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from historical_ocr.ocr.pero import layout_from_pero_page, resolve_engine_dir


class _Line:
    def __init__(self, text: str, polygon: np.ndarray, conf: float | None) -> None:
        self.transcription = text
        self.polygon = polygon
        self.transcription_confidence = conf
        self.baseline = None
        self.heights = None


class _Region:
    def __init__(self, lines: list[_Line]) -> None:
        self.lines = lines


class _Page:
    def __init__(self, regions: list[_Region]) -> None:
        self.regions = regions


def test_layout_from_pero_page_skips_blank_lines() -> None:
    page = _Page(
        [
            _Region(
                [
                    _Line("THE DELAWARE GAZETTE.", np.array([[10, 20], [200, 20], [200, 40], [10, 40]]), 0.9),
                    _Line("   ", np.array([[10, 50], [80, 50], [80, 70], [10, 70]]), 0.2),
                ]
            ),
            _Region(
                [
                    _Line("VOL. I.]", np.array([[10, 80], [90, 82], [90, 100], [10, 98]]), None),
                ]
            ),
        ]
    )
    result = layout_from_pero_page(page, page_width=300, page_height=400)
    assert result.full_text == "THE DELAWARE GAZETTE.\nVOL. I.]"
    assert len(result.lines) == 2
    assert result.lines[0].conf == pytest.approx(90.0)
    assert result.lines[0].left == 10
    assert result.lines[0].width == 190
    assert result.lines[1].conf == -1.0
    assert result.lines[1].section_id == 1


def test_resolve_engine_dir_requires_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HISTORICAL_OCR_PERO_ENGINE", raising=False)
    monkeypatch.setattr("historical_ocr.ocr.pero._DEFAULT_ENGINE", tmp_path / "absent-engine")
    missing = tmp_path / "nope"
    missing.mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_engine_dir(missing)

    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "config.ini").write_text("[PAGE_PARSER]\n", encoding="utf-8")
    (engine / "ocr_engine.json").write_text("{}", encoding="utf-8")
    assert resolve_engine_dir(engine) == engine.resolve()
