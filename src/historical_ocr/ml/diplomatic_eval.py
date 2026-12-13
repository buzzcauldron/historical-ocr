"""Diplomatic scores for print OCR.

Character error rate against Library of Congress OCR casefolds the text and
folds long s into s, so a faithful reading and a normalized one can trade
places. This module scores a human diplomatic span instead:

* recovery error keeps case, punctuation, and long s (U+017F)
* an entity card is exact string match
* a proposal may not replace a PERO line unless its tokens match that line,
  or a person has accepted the replacement

The human slice is not training material. ``record_is_firewalled`` is the
check the training builders call.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

try:
    import Levenshtein
except ImportError:  # optional accelerator; the scan stays exact without it
    Levenshtein = None  # type: ignore[assignment]

# Edit-operation tie breaks differ by a few characters between this module's
# alignment and python-Levenshtein. Windows inside this band are re-scored
# with the local aligner, which is what the reported recovery uses.
_ALIGN_MARGIN = 16

LONG_S = "\u017f"
ILLEGIBLE = "[illegible]"
FIREWALL = "human_diplomatic_not_for_training"

_WS = re.compile(r"[ \t]+")
_TOKEN = re.compile(r"\S+")


def record_is_firewalled(rec: dict[str, Any] | None) -> bool:
    """True when a manifest row must not enter a training corpus."""
    if not rec:
        return False
    if rec.get("firewall"):
        return True
    if str(rec.get("split") or "") == "diplomatic":
        return True
    text = str(rec.get("text") or "")
    return "diplomatic" in Path(text).parts


def diplomatic_normalize(text: str) -> str:
    """NFC, drop soft hyphens, collapse horizontal space, keep case and long s.

    NFKC is the wrong form here: it compatibility-folds U+017F to ``s``.
    """
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\u00ad", "")
    lines = [_WS.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(diplomatic_normalize(text).replace("\n", " "))


def _align_ops(ref: str, hyp: str) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein backtrace. Ops are eq, sub, ins, del."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)
    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] and ref[i - 1] == hyp[j - 1]:
            ops.append(("eq", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def _trim_edge_insertions(
    ops: list[tuple[str, str | None, str | None]],
) -> list[tuple[str, str | None, str | None]]:
    """Drop hypothesis text outside the checked span."""
    start = 0
    while start < len(ops) and ops[start][0] == "ins":
        start += 1
    end = len(ops)
    while end > start and ops[end - 1][0] == "ins":
        end -= 1
    return ops[start:end]


def span_errors(ref: str, hyp: str) -> dict[str, Any]:
    """Recovery error of ``ref`` inside ``hyp``.

    Insertions before the first reference character and after the last one
    are outside a partial diplomatic span and are not counted. Insertions
    between matched reference characters are.
    """
    ref_n = diplomatic_normalize(ref).replace("\n", " ")
    hyp_n = diplomatic_normalize(hyp).replace("\n", " ")
    if not ref_n:
        return {
            "recovery_cer": 0.0 if not hyp_n else 1.0,
            "ref_chars": 0,
            "substitutions": 0,
            "deletions": 0,
            "inner_insertions": 0,
            "long_s_ref": 0,
            "long_s_kept": 0,
            "long_s_agreement": None,
        }
    ops = _trim_edge_insertions(_align_ops(ref_n, hyp_n))
    subs = dels = ins = 0
    long_ref = long_kept = 0
    for kind, rc, hc in ops:
        if kind == "sub":
            subs += 1
        elif kind == "del":
            dels += 1
        elif kind == "ins":
            ins += 1
        if rc == LONG_S:
            long_ref += 1
            if hc == LONG_S:
                long_kept += 1
    return {
        "recovery_cer": (subs + dels) / len(ref_n),
        "ref_chars": len(ref_n),
        "substitutions": subs,
        "deletions": dels,
        "inner_insertions": ins,
        "long_s_ref": long_ref,
        "long_s_kept": long_kept,
        "long_s_agreement": (long_kept / long_ref) if long_ref else None,
    }


def _windows(hyp: str, n_lines: int) -> list[str]:
    lines = diplomatic_normalize(hyp).splitlines() or [""]
    widths = {max(1, n_lines + delta) for delta in (-1, 0, 1, 2)}
    found: list[str] = []
    for width in widths:
        if width > len(lines):
            found.append("\n".join(lines))
            continue
        for i in range(0, len(lines) - width + 1):
            found.append("\n".join(lines[i : i + width]))
    # A checked line often sits inside one hypothesis line.
    found.extend(lines)
    return found


def _ops_from_levenshtein(
    ref: str, hyp: str
) -> list[tuple[str, str | None, str | None]]:
    """Same op list as ``_align_ops`` when the C aligner is installed."""
    raw = Levenshtein.editops(ref, hyp)
    out: list[tuple[str, str | None, str | None]] = []
    i = j = 0
    for op, si, dj in raw:
        while i < si and j < dj:
            out.append(("eq", ref[i], hyp[j]))
            i += 1
            j += 1
        if op == "replace":
            out.append(("sub", ref[i], hyp[j]))
            i += 1
            j += 1
        elif op == "delete":
            out.append(("del", ref[i], None))
            i += 1
        else:
            out.append(("ins", None, hyp[j]))
            j += 1
    while i < len(ref) and j < len(hyp):
        out.append(("eq", ref[i], hyp[j]))
        i += 1
        j += 1
    while i < len(ref):
        out.append(("del", ref[i], None))
        i += 1
    while j < len(hyp):
        out.append(("ins", None, hyp[j]))
        j += 1
    return out


def _recovery_key(ref_flat: str, hyp_flat: str) -> tuple[int, int]:
    """``(substitutions + deletions, inner insertions)`` after edge trim."""
    if Levenshtein is not None:
        ops = _ops_from_levenshtein(ref_flat, hyp_flat)
    else:
        ops = _align_ops(ref_flat, hyp_flat)
    subs = dels = ins = 0
    for kind, _, _ in _trim_edge_insertions(ops):
        if kind == "sub":
            subs += 1
        elif kind == "del":
            dels += 1
        elif kind == "ins":
            ins += 1
    return subs + dels, ins


def _window_flats(hyp: str, n_lines: int) -> list[str]:
    seen: set[str] = set()
    flats: list[str] = []
    for chunk in _windows(hyp, n_lines):
        flat = diplomatic_normalize(chunk).replace("\n", " ")
        if flat in seen:
            continue
        seen.add(flat)
        flats.append(flat)
    return flats


def best_span(ref: str, hyp: str) -> dict[str, Any]:
    """Place the diplomatic span on the hypothesis and score that place.

    Every line window is considered. A character-error bound drops windows
    that cannot win, and the survivors are scored with the same alignment
    the recovery rate reports.
    """
    ref_n = diplomatic_normalize(ref)
    if not ref_n:
        err = span_errors(ref, hyp)
        err["window"] = ""
        return err
    ref_flat = ref_n.replace("\n", " ")
    flats = _window_flats(hyp, len(ref_n.splitlines()))
    if Levenshtein is None:
        band = flats
    else:
        ranked = sorted((_recovery_key(ref_flat, flat), flat) for flat in flats)
        limit = ranked[0][0][0] + _ALIGN_MARGIN
        band = [flat for key, flat in ranked if key[0] <= limit]
    best: dict[str, Any] | None = None
    for flat in band:
        scored = span_errors(ref_n, flat)
        if best is None or (scored["recovery_cer"], scored["inner_insertions"]) < (
            best["recovery_cer"],
            best["inner_insertions"],
        ):
            scored["window"] = flat
            best = scored
    assert best is not None
    return best


def illegible_fills(ref: str, hyp_window: str) -> int:
    """Hypothesis words standing where the reference says ``[illegible]``."""
    ref_toks = tokens(ref)
    hyp_toks = tokens(hyp_window)
    if not ref_toks:
        return 0
    if ref_toks == [ILLEGIBLE]:
        return sum(1 for tok in hyp_toks if tok != ILLEGIBLE)
    fills = 0
    for kind, rc, hc in _trim_edge_insertions(_token_ops(ref_toks, hyp_toks)):
        if rc == ILLEGIBLE and kind == "sub" and hc != ILLEGIBLE:
            fills += 1
    return fills


def _token_ops(
    ref_toks: list[str], hyp_toks: list[str]
) -> list[tuple[str, str | None, str | None]]:
    n, m = len(ref_toks), len(hyp_toks)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_toks[i - 1] == hyp_toks[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and dp[i][j] == dp[i - 1][j - 1]
            and ref_toks[i - 1] == hyp_toks[j - 1]
        ):
            ops.append(("eq", ref_toks[i - 1], hyp_toks[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", ref_toks[i - 1], hyp_toks[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", ref_toks[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp_toks[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def entity_report(hyp: str, entities: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact match of each card string. Case and long s are significant."""
    flat = diplomatic_normalize(hyp).replace("\n", " ")
    flat = _WS.sub(" ", flat)
    rows = []
    hits = 0
    for ent in entities:
        target = _WS.sub(" ", diplomatic_normalize(ent.get("text") or "")).replace("\n", " ")
        found = bool(target) and target in flat
        hits += int(found)
        rows.append(
            {
                "id": ent.get("id"),
                "kind": ent.get("kind"),
                "text": target,
                "found": found,
            }
        )
    return {
        "scored": len(rows),
        "hits": hits,
        "exact": (hits / len(rows)) if rows else None,
        "entities": rows,
    }


def ground_proposal(
    pero_lines: list[str],
    proposal_lines: list[str] | None = None,
    *,
    human_accept: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Keep PERO as the diplomatic string.

    A proposal line replaces a PERO line only when a person accepted that
    line index. An automatic proposal is recorded and discarded when its
    tokens are not exactly the tokens of some PERO line.
    """
    accepted = human_accept or {}
    pero_token_lines = {tuple(tokens(line)) for line in pero_lines if tokens(line)}
    out: list[str] = []
    replaced: list[int] = []
    for i, line in enumerate(pero_lines):
        if i in accepted:
            out.append(accepted[i])
            replaced.append(i)
        else:
            out.append(line)
    pero_tokens = {tok for line in pero_token_lines for tok in line}
    rejected: list[str] = []
    unsupported: list[str] = []
    for line in proposal_lines or []:
        tok = tuple(tokens(line))
        if tok and tok not in pero_token_lines:
            rejected.append(diplomatic_normalize(line))
        for piece in tok:
            if piece not in pero_tokens:
                unsupported.append(piece)
    return {
        "lines": out,
        "text": "\n".join(out),
        "human_replaced": replaced,
        "rejected_proposal_lines": rejected,
        "rejected_count": len(rejected),
        "unsupported_tokens": unsupported,
        "unsupported_token_count": len(unsupported),
    }


def score_hypothesis(page: dict[str, Any], hypothesis: str) -> dict[str, Any]:
    ref = "\n".join(page.get("lines") or [])
    span = best_span(ref, hypothesis)
    window = str(span.pop("window", ""))
    fills = illegible_fills(ref, window)
    entities = entity_report(hypothesis, list(page.get("entities") or []))
    return {
        "record_id": page.get("record_id"),
        "recovery_cer": round(span["recovery_cer"], 6),
        "ref_chars": span["ref_chars"],
        "substitutions": span["substitutions"],
        "deletions": span["deletions"],
        "inner_insertions": span["inner_insertions"],
        "long_s_ref": span["long_s_ref"],
        "long_s_kept": span["long_s_kept"],
        "long_s_agreement": span["long_s_agreement"],
        "illegible_fills": fills,
        "entity_hits": entities["hits"],
        "entity_scored": entities["scored"],
        "entity_exact": entities["exact"],
        "entities": entities["entities"],
    }


def load_slice(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("firewall") != FIREWALL:
        raise ValueError(f"{path} is not a diplomatic firewall slice")
    pages = data.get("pages") or []
    if not isinstance(pages, list) or not pages:
        raise ValueError(f"{path} has no pages")
    return pages


def score_directory(
    slice_path: Path,
    predictions: dict[str, Path],
) -> dict[str, Any]:
    """Score named prediction directories against the diplomatic slice.

    ``predictions`` maps an engine name to a directory of ``<record_id>.txt``.
    """
    pages = load_slice(slice_path)
    try:
        slice_label = str(slice_path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        slice_label = str(slice_path)
    engines: dict[str, Any] = {}
    for name, directory in predictions.items():
        directory = directory.expanduser().resolve()
        rows = []
        for page in pages:
            rid = str(page["record_id"])
            pred = directory / f"{rid}.txt"
            if not pred.is_file():
                rows.append({"record_id": rid, "error": f"missing {pred.name}"})
                continue
            rows.append(score_hypothesis(page, pred.read_text(encoding="utf-8")))
        scored = [row for row in rows if "recovery_cer" in row]
        engines[name] = {
            "pages": rows,
            "scored": len(scored),
            "mean_recovery_cer": _mean(scored, "recovery_cer"),
            "entity_hits": sum(int(r.get("entity_hits") or 0) for r in scored),
            "entity_scored": sum(int(r.get("entity_scored") or 0) for r in scored),
            "illegible_fills": sum(int(r.get("illegible_fills") or 0) for r in scored),
            "long_s_ref": sum(int(r.get("long_s_ref") or 0) for r in scored),
            "long_s_kept": sum(int(r.get("long_s_kept") or 0) for r in scored),
        }
        ref_n = engines[name]["long_s_ref"]
        engines[name]["long_s_agreement"] = (
            engines[name]["long_s_kept"] / ref_n if ref_n else None
        )
    return {
        "firewall": FIREWALL,
        "slice": slice_label,
        "reference": "human diplomatic span; not Library of Congress OCR; not for training",
        "engines": engines,
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    if not rows:
        return None
    return round(sum(float(r[key]) for r in rows) / len(rows), 6)
