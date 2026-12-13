"""Optional PERO OCR backend for degraded print and newspaper microfilm.

pero-ocr is not a core dependency. It needs Python 3.11–3.13 (TorchScript) and
a downloaded engine directory (``config.ini`` plus layout and OCR weights).
When this interpreter cannot import ``pero_ocr``, recognition is handed to
``HISTORICAL_OCR_PERO_PYTHON`` (or the local trial venv) so a 3.15 shell can
still call the engine.

The public engine this was scored with is the 2022 European-print model
specialized on Czech newspaper microfilm.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from historical_ocr.lib.layout_ocr import LayoutOcrResult, OcrLine

_SRC_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_ENGINE = (
    Path.home()
    / "jobs_scratch/pero-trial/engine_zip/pero_eu_cz_print_newspapers_2022-09-26"
)
_DEFAULT_PYTHON = Path.home() / "jobs_scratch/pero-trial/venv/bin/python"

_PARSER_LOCK = threading.Lock()
_PARSERS: dict[tuple[str, bool], Any] = {}
_WORKER_LOCK = threading.Lock()
_WORKER: subprocess.Popen[str] | None = None
_WORKER_KEY: tuple[str, str] | None = None


def resolve_engine_dir(explicit: Path | str | None = None) -> Path:
    """Engine directory containing ``config.ini`` and the TorchScript weights."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get("HISTORICAL_OCR_PERO_ENGINE", "").strip()
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(_DEFAULT_ENGINE)
    seen: set[Path] = set()
    for cand in candidates:
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / "config.ini").is_file() and (resolved / "ocr_engine.json").is_file():
            return resolved
    looked = ", ".join(str(c) for c in candidates) or "(none)"
    raise FileNotFoundError(
        "PERO engine directory not found (need config.ini and ocr_engine.json). "
        f"Set HISTORICAL_OCR_PERO_ENGINE. Looked in: {looked}"
    )


def resolve_pero_python(explicit: Path | str | None = None) -> Path | None:
    """Interpreter that can import pero-ocr, if this one cannot."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get("HISTORICAL_OCR_PERO_PYTHON", "").strip()
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(_DEFAULT_PYTHON)
    for cand in candidates:
        path = cand.expanduser()
        # Keep a venv symlink. resolve() would point at the base interpreter
        # and drop the virtualenv that has pero-ocr installed.
        if path.is_file() and os.access(path, os.X_OK):
            return path.absolute()
    return None


def pero_importable() -> bool:
    try:
        import pero_ocr  # noqa: F401
        from pero_ocr.core.layout import PageLayout  # noqa: F401
        from pero_ocr.document_ocr.page_parser import PageParser  # noqa: F401
    except Exception:
        return False
    return True


def _use_cpu(requested: bool | None) -> bool:
    if requested is not None:
        return requested
    try:
        import torch
    except Exception:
        return True
    return not bool(torch.cuda.is_available())


def _config_path(engine_dir: Path, use_cpu: bool) -> Path:
    cpu_cfg = engine_dir / "config_cpu.ini"
    gpu_cfg = engine_dir / "config.ini"
    if use_cpu and cpu_cfg.is_file():
        return cpu_cfg
    if gpu_cfg.is_file():
        return gpu_cfg
    raise FileNotFoundError(f"no PERO config.ini in {engine_dir}")


def _get_parser(engine_dir: Path, use_cpu: bool) -> Any:
    import configparser

    from pero_ocr.document_ocr.page_parser import PageParser

    key = (str(engine_dir), use_cpu)
    parser = _PARSERS.get(key)
    if parser is not None:
        return parser
    config_path = _config_path(engine_dir, use_cpu)
    config = configparser.ConfigParser()
    config.read(config_path)
    parser = PageParser(config, config_path=str(engine_dir))
    _PARSERS[key] = parser
    return parser


def _line_box(line: Any) -> tuple[int, int, int, int]:
    poly = getattr(line, "polygon", None)
    if poly is not None and len(poly):
        arr = np.asarray(poly, dtype=float)
        xs, ys = arr[:, 0], arr[:, 1]
    else:
        baseline = np.asarray(getattr(line, "baseline", []), dtype=float)
        if baseline.size == 0:
            return 0, 0, 1, 1
        heights = getattr(line, "heights", None) or (0.0, 0.0)
        xs = baseline[:, 0]
        ys = np.concatenate(
            [baseline[:, 1] - float(heights[0]), baseline[:, 1] + float(heights[1])]
        )
    left = int(np.floor(xs.min()))
    top = int(np.floor(ys.min()))
    width = max(1, int(np.ceil(xs.max()) - left))
    height = max(1, int(np.ceil(ys.max()) - top))
    return left, top, width, height


def _confidence(line: Any) -> float:
    raw = getattr(line, "transcription_confidence", None)
    if raw is None:
        return -1.0
    score = float(raw)
    if score <= 1.0:
        score *= 100.0
    return score


def layout_from_pero_page(page_layout: Any, *, page_width: int, page_height: int) -> LayoutOcrResult:
    """Map a PERO ``PageLayout`` into the print-pipeline line result."""
    lines: list[OcrLine] = []
    texts: list[str] = []
    n = 0
    for region_index, region in enumerate(getattr(page_layout, "regions", []) or []):
        for line in getattr(region, "lines", []) or []:
            text = (getattr(line, "transcription", None) or "").strip()
            if not text:
                continue
            left, top, width, height = _line_box(line)
            lines.append(
                OcrLine(
                    line_num=n,
                    text=text,
                    left=left,
                    top=top,
                    width=width,
                    height=height,
                    conf=_confidence(line),
                    section_id=region_index,
                )
            )
            texts.append(text)
            n += 1
    return LayoutOcrResult(
        lines=lines,
        page_width=page_width,
        page_height=page_height,
        full_text="\n".join(texts),
    )


def _read_bgr(image: Path) -> np.ndarray:
    rgb = np.asarray(Image.open(image).convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def recognize_image(
    image: Path,
    *,
    engine_dir: Path,
    use_cpu: bool | None = None,
) -> LayoutOcrResult:
    """Run the PERO page parser in this process. Caller must be able to import it."""
    from pero_ocr.core.layout import PageLayout

    image = image.expanduser().resolve()
    engine_dir = engine_dir.expanduser().resolve()
    cpu = _use_cpu(use_cpu)
    bgr = _read_bgr(image)
    with _PARSER_LOCK:
        parser = _get_parser(engine_dir, cpu)
        page = PageLayout(id=image.name, page_size=(int(bgr.shape[0]), int(bgr.shape[1])))
        page = parser.process_page(bgr, page)
    return layout_from_pero_page(
        page,
        page_width=int(bgr.shape[1]),
        page_height=int(bgr.shape[0]),
    )


def _stop_worker() -> None:
    global _WORKER, _WORKER_KEY
    proc = _WORKER
    _WORKER = None
    _WORKER_KEY = None
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


atexit.register(_stop_worker)


def _ensure_worker(python: Path, engine_dir: Path) -> subprocess.Popen[str]:
    global _WORKER, _WORKER_KEY
    key = (str(python), str(engine_dir))
    if _WORKER is not None and _WORKER.poll() is None and _WORKER_KEY == key:
        return _WORKER
    _stop_worker()
    env = os.environ.copy()
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(_SRC_ROOT) if not prev else f"{_SRC_ROOT}{os.pathsep}{prev}"
    proc = subprocess.Popen(
        [str(python), "-m", "historical_ocr.ocr.pero", "--serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        env=env,
    )
    _WORKER = proc
    _WORKER_KEY = key
    return proc


def _recognize_via_worker(
    image: Path,
    *,
    python: Path,
    engine_dir: Path,
    use_cpu: bool | None,
) -> LayoutOcrResult:
    request = {
        "image": str(image.resolve()),
        "engine": str(engine_dir),
        "use_cpu": use_cpu,
    }
    with _WORKER_LOCK:
        proc = _ensure_worker(python, engine_dir)
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(request) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            _stop_worker()
            raise RuntimeError("PERO worker exited before returning a page.")
    payload = json.loads(line)
    if not payload.get("ok"):
        raise RuntimeError(str(payload.get("error") or "PERO worker failed"))
    return LayoutOcrResult.from_json(json.dumps(payload["layout"]))


def run_pero_backend(
    image: Path,
    *,
    settings: Any = None,
    log_fn: Callable[[str], None] | None = None,
) -> LayoutOcrResult:
    """Recognize one page. Uses this process, or a long-lived helper interpreter."""
    engine_explicit = getattr(settings, "pero_engine_dir", None) if settings is not None else None
    python_explicit = getattr(settings, "pero_python", None) if settings is not None else None
    use_cpu = getattr(settings, "pero_use_cpu", None) if settings is not None else None
    engine_dir = resolve_engine_dir(engine_explicit)

    if pero_importable():
        cpu = _use_cpu(use_cpu)
        if log_fn:
            log_fn(f"pero: {image.name} engine={engine_dir.name} device={'cpu' if cpu else 'cuda'}")
        return recognize_image(image, engine_dir=engine_dir, use_cpu=cpu)

    python = resolve_pero_python(python_explicit)
    if python is None:
        raise RuntimeError(
            "pero-ocr is not importable here "
            f"(Python {sys.version.split()[0]}). Install it on Python 3.11–3.13 "
            "or set HISTORICAL_OCR_PERO_PYTHON to that interpreter."
        )
    if log_fn:
        log_fn(f"pero: {image.name} via {python} engine={engine_dir.name}")
    return _recognize_via_worker(
        image,
        python=python,
        engine_dir=engine_dir,
        use_cpu=use_cpu,
    )


def _serve() -> None:
    """One JSON request per stdin line; one JSON result per stdout line."""
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        reply = sys.stdout
        try:
            # PERO prints layout timings on stdout. Keep that off the JSON stream.
            sys.stdout = sys.stderr
            req = json.loads(raw)
            result = recognize_image(
                Path(req["image"]),
                engine_dir=resolve_engine_dir(req.get("engine")),
                use_cpu=req.get("use_cpu"),
            )
            body = {"ok": True, "layout": json.loads(result.to_json())}
        except Exception as exc:
            body = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            sys.stdout = reply
        reply.write(json.dumps(body) + "\n")
        reply.flush()


if __name__ == "__main__":
    if "--serve" in sys.argv:
        _serve()
    else:
        raise SystemExit("usage: python -m historical_ocr.ocr.pero --serve")
