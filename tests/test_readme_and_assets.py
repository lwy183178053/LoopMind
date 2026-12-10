from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable, List, Tuple
import xml.etree.ElementTree as ET

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SVGS: Tuple[str, ...] = (
    "assets/loopmind_banner.svg",
    "assets/loopmind_architecture.svg",
    "assets/loopmind_mgah_thinking.svg",
    "assets/loopmind_pipeline.svg",
    "assets/loopmind_vram_params.svg",
)

ALLOWED_XML_NAMESPACE_URIS = {
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/1999/xlink",
    "http://www.w3.org/XML/1998/namespace",
}

_STALE_PAPER_PATH_RE = re.compile(r"(?<![A-Za-z0-9_-])paper[/\\]", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|FIXME)\b", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_HTML_TARGET_RE = re.compile(
    r"""<(?:img\b[^>]*\bsrc|a\b[^>]*\bhref)\s*=\s*(?:"([^"]+)"|'([^']+)')""",
    re.IGNORECASE,
)
_CSS_URL_RE = re.compile(r"url\(\s*['\"]?([^)'\"\s]+)['\"]?\s*\)", re.IGNORECASE)


def _iter_non_fenced_lines(text: str) -> Iterable[Tuple[int, str]]:
    in_fence = False
    for line_no, line in enumerate(text.splitlines(), start=1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            yield line_no, line


def _normalize_target(raw_target: str) -> str:
    cleaned = raw_target.strip()
    if cleaned.startswith("<") and cleaned.endswith(">"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return ""
    return cleaned.split()[0]


def _is_external_or_anchor(target: str) -> bool:
    lower = target.lower()
    return lower.startswith(("http://", "https://", "mailto:", "data:", "#"))


# ---------------------------------------------------------------------------
# 1. SVG Asset Integrity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel_svg", EXPECTED_SVGS)
def test_svg_asset_integrity_and_sanitizer_safety(rel_svg: str) -> None:
    svg_path = _REPO_ROOT / rel_svg
    assert svg_path.is_file(), f"Missing expected SVG asset: {rel_svg}"

    raw_text = svg_path.read_text(encoding="utf-8")
    assert raw_text.strip(), f"SVG asset is empty: {rel_svg}"

    # Zero placeholder tokens
    placeholder_hits = _PLACEHOLDER_RE.findall(raw_text)
    assert not placeholder_hits, f"Found placeholder tokens {placeholder_hits} in {rel_svg}"

    # Must parse cleanly as well-formed XML
    root = ET.fromstring(raw_text)
    root_local_tag = root.tag.rsplit("}", 1)[-1].lower()
    assert root_local_tag == "svg", f"{rel_svg}: expected root <svg>, got <{root.tag}>"

    # Must declare explicit viewBox, width, and height
    view_box = (root.attrib.get("viewBox") or "").strip()
    width_attr = (root.attrib.get("width") or "").strip()
    height_attr = (root.attrib.get("height") or "").strip()
    assert view_box, f"{rel_svg}: missing explicit viewBox"
    assert width_attr, f"{rel_svg}: missing explicit width"
    assert height_attr, f"{rel_svg}: missing explicit height"

    vb_parts = re.split(r"[\s,]+", view_box)
    assert len(vb_parts) == 4, f"{rel_svg}: invalid viewBox {view_box!r}"
    vb_nums = [float(p) for p in vb_parts]
    assert vb_nums[2] > 0 and vb_nums[3] > 0, f"{rel_svg}: non-positive viewBox dimensions {vb_nums}"

    w_match = re.match(r"^\d+(?:\.\d+)?", width_attr)
    h_match = re.match(r"^\d+(?:\.\d+)?", height_attr)
    assert w_match and float(w_match.group(0)) > 0, f"{rel_svg}: invalid width {width_attr!r}"
    assert h_match and float(h_match.group(0)) > 0, f"{rel_svg}: invalid height {height_attr!r}"

    # Zero <script> or <foreignObject> elements and zero external resource URLs
    forbidden_tags = {"script", "foreignobject"}
    for elem in root.iter():
        local_tag = elem.tag.rsplit("}", 1)[-1].lower()
        assert local_tag not in forbidden_tags, f"{rel_svg}: forbidden element <{local_tag}>"

        for attr_name, attr_val in elem.attrib.items():
            local_attr = attr_name.rsplit("}", 1)[-1].lower()
            val_stripped = attr_val.strip()
            val_lower = val_stripped.lower()
            if local_attr in {"href", "src"}:
                if val_lower.startswith(("http://", "https://")):
                    assert val_stripped in ALLOWED_XML_NAMESPACE_URIS, (
                        f"{rel_svg}: forbidden external URL in {attr_name}={attr_val!r}"
                    )
            for css_ref in _CSS_URL_RE.findall(attr_val):
                if css_ref.lower().startswith(("http://", "https://")):
                    assert css_ref in ALLOWED_XML_NAMESPACE_URIS, (
                        f"{rel_svg}: forbidden external CSS url({css_ref!r}) in {attr_name}"
                    )

        if local_tag == "style" and elem.text:
            style_lower = elem.text.lower()
            assert not ("@import" in style_lower and ("http://" in style_lower or "https://" in style_lower)), (
                f"{rel_svg}: forbidden external @import in <style>"
            )

    for css_ref in _CSS_URL_RE.findall(raw_text):
        if css_ref.lower().startswith(("http://", "https://")):
            assert css_ref in ALLOWED_XML_NAMESPACE_URIS, (
                f"{rel_svg}: forbidden external CSS url({css_ref!r})"
            )


# ---------------------------------------------------------------------------
# 2. README.md Asset & Link Integrity
# ---------------------------------------------------------------------------


def test_readme_embeds_all_expected_svgs_and_resolves_local_links() -> None:
    readme_path = _REPO_ROOT / "README.md"
    assert readme_path.is_file(), "Missing README.md"
    readme_text = readme_path.read_text(encoding="utf-8")

    embedded_targets: List[str] = []
    broken_targets: List[Tuple[int, str]] = []

    for line_no, line in _iter_non_fenced_lines(readme_text):
        for match in _MD_LINK_RE.finditer(line):
            target = _normalize_target(match.group(1))
            if not target:
                continue
            embedded_targets.append(target)
            if _is_external_or_anchor(target):
                continue
            rel_file = target.split("#", 1)[0]
            if not rel_file:
                continue
            resolved = (readme_path.parent / rel_file).resolve()
            if not resolved.exists():
                broken_targets.append((line_no, target))

        for match in _HTML_TARGET_RE.finditer(line):
            raw = match.group(1) or match.group(2) or ""
            target = _normalize_target(raw)
            if not target:
                continue
            embedded_targets.append(target)
            if _is_external_or_anchor(target):
                continue
            rel_file = target.split("#", 1)[0]
            if not rel_file:
                continue
            resolved = (readme_path.parent / rel_file).resolve()
            if not resolved.exists():
                broken_targets.append((line_no, target))

    assert not broken_targets, f"Broken local links/images in README.md: {broken_targets}"

    normalized_local_targets = {
        t.split("#", 1)[0].lstrip("./").replace("\\", "/")
        for t in embedded_targets
        if not _is_external_or_anchor(t)
    }
    missing_svgs = [svg for svg in EXPECTED_SVGS if svg not in normalized_local_targets]
    assert not missing_svgs, f"README.md does not embed expected SVGs: {missing_svgs}"


# ---------------------------------------------------------------------------
# 3. Zero Stale paper/ Directory References
# ---------------------------------------------------------------------------


def test_zero_stale_paper_directory_references() -> None:
    assert not (_REPO_ROOT / "paper").exists(), "Deleted paper/ directory should not exist"

    checked_files: List[Path] = [
        _REPO_ROOT / "README.md",
        _REPO_ROOT / "pyproject.toml",
        _REPO_ROOT / "启动LoopMind.bat",
    ]
    checked_files.extend(sorted((_REPO_ROOT / "doc").glob("*.md")))
    checked_files.extend(sorted((_REPO_ROOT / "scripts").glob("*.md")))
    checked_files.extend(sorted((_REPO_ROOT / "scripts").glob("*.py")))
    checked_files.extend(sorted((_REPO_ROOT / "configs").glob("*.yaml")))

    stale_hits: List[Tuple[str, int, str]] = []
    for path in checked_files:
        assert path.is_file(), f"Missing tracked file: {path}"
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if _STALE_PAPER_PATH_RE.search(line):
                stale_hits.append((path.relative_to(_REPO_ROOT).as_posix(), line_no, line.strip()))

    assert not stale_hits, f"Found stale paper/ path references: {stale_hits}"

    # Verify unrelated false positives remain intact and unflagged by the path regex
    synth_text = (_REPO_ROOT / "scripts" / "synthesize_specialty_data.py").read_text(encoding="utf-8")
    assert "SHIT_PAPER_TOPICS" in synth_text
    assert not _STALE_PAPER_PATH_RE.search(synth_text)

    seeds_text = (_REPO_ROOT / "src" / "myllm" / "data" / "specialty_seeds.py").read_text(encoding="utf-8")
    assert "--paper:" in seeds_text
    assert not _STALE_PAPER_PATH_RE.search(seeds_text)


# ---------------------------------------------------------------------------
# 4. Authenticity & Hygiene Guards
# ---------------------------------------------------------------------------


def test_readme_authenticity_zero_secrets_and_unmodified_visualizer() -> None:
    readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")

    # 1) Zero leaked HuggingFace / API / GitHub token literals
    hf_tokens = [t for t in re.findall(r"hf_[A-Za-z0-9]{10,}", readme_text) if set(t[3:]) != {"x"}]
    assert not hf_tokens, f"Found HF token literal in README.md: {hf_tokens}"

    api_tokens = (
        re.findall(r"sk-[A-Za-z0-9_-]{20,}", readme_text)
        + re.findall(r"ghp_[A-Za-z0-9]{20,}", readme_text)
        + re.findall(r"github_pat_[A-Za-z0-9_]{20,}", readme_text)
        + re.findall(r"AIza[0-9A-Za-z_-]{35}", readme_text)
    )
    assert not api_tokens, f"Found API/GitHub token literal in README.md: {api_tokens}"

    pw_matches = [
        val
        for val in re.findall(
            r"(?i)(?:password|passwd|secret_key|admin_token)\s*[:=]\s*[\"']([^\"']{4,})[\"']",
            readme_text,
        )
        if set(val.lower()) != {"x"}
        and not val.lower().startswith(("your", "<", "change", "placeholder"))
    ]
    assert not pw_matches, f"Found hardcoded secret literal in README.md: {pw_matches}"

    # 2) Zero fabricated V1 benchmark score tables claiming evaluated results
    benchmark_re = re.compile(
        r"\b(?:C-Eval|CMMLU|MMLU|GSM8K|HumanEval|MBPP|MATH-500|IFEval|GPQA|HellaSwag|ARC-C|BBH)\b",
        re.IGNORECASE,
    )
    score_cell_re = re.compile(r"^\d{1,3}(?:\.\d+)?%?$")

    fabricated_rows: List[Tuple[int, str]] = []
    for line_no, line in _iter_non_fenced_lines(readme_text):
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        if not benchmark_re.search(stripped):
            continue
        cells = [c.strip().strip("*` ") for c in stripped.strip("|").split("|")]
        if any(score_cell_re.match(cell) for cell in cells):
            fabricated_rows.append((line_no, stripped))

    assert not fabricated_rows, (
        "README.md must not contain fabricated V1 benchmark score tables: "
        f"{fabricated_rows}"
    )

    # 3) Untracked web/loopmind_visualizer.html remains intact if present and is not claimed deleted
    visualizer_path = _REPO_ROOT / "web" / "loopmind_visualizer.html"
    assert visualizer_path.is_file(), "Untracked web/loopmind_visualizer.html must not be deleted"
    assert "loopmind_visualizer.html" not in readme_text, (
        "README.md should not reference untracked web/loopmind_visualizer.html"
    )


# ---------------------------------------------------------------------------
# 5. SVG Layout Regression Guards (Gate 2 Visual Fixes)
# ---------------------------------------------------------------------------


def _parse_translate(transform: str | None) -> Tuple[float, float]:
    if not transform:
        return 0.0, 0.0
    m = re.search(r"translate\(\s*([+-]?\d+(?:\.\d+)?)\s*(?:,\s*|\s+)([+-]?\d+(?:\.\d+)?)\s*\)", transform)
    if not m:
        return 0.0, 0.0
    return float(m.group(1)), float(m.group(2))


def test_svg_layout_regression_guards() -> None:
    # 1) loopmind_mgah_thinking.svg: Phase B text stacked inside left card (x <= 100) and telemetry card fits viewBox height
    mgah_root = ET.fromstring((_REPO_ROOT / "assets" / "loopmind_mgah_thinking.svg").read_text(encoding="utf-8"))
    mgah_vb_h = float(re.split(r"[\s,]+", mgah_root.attrib["viewBox"].strip())[3])

    phase_b_texts = [
        el for el in mgah_root.iter() if el.tag.rsplit("}", 1)[-1].lower() == "text" and "Phase B" in (el.text or "") and "-0.366" in (el.text or "")
    ]
    assert len(phase_b_texts) == 1, f"Expected single Phase B telemetry text, found {len(phase_b_texts)}"
    phase_b_x = float(phase_b_texts[0].attrib["x"])
    assert phase_b_x <= 100.0, f"Phase B telemetry text overflowed rightwards: x={phase_b_x}"

    telemetry_groups = [
        g
        for g in mgah_root.iter()
        if g.tag.rsplit("}", 1)[-1].lower() == "g"
        and any("mgah_exit_corr" in (c.text or "") for c in g.iter())
    ]
    assert telemetry_groups, "Missing MGAH telemetry group"
    tg = telemetry_groups[0]
    tx, ty = _parse_translate(tg.attrib.get("transform"))
    enclosing_rects = [
        r for r in tg if r.tag.rsplit("}", 1)[-1].lower() == "rect" and float(r.attrib.get("width", 0)) >= 1000
    ]
    assert enclosing_rects, "Missing enclosing telemetry card rect"
    card_bottom = ty + float(enclosing_rects[0].attrib.get("y", 0)) + float(enclosing_rects[0].attrib["height"])
    assert card_bottom <= mgah_vb_h, f"Telemetry card bottom {card_bottom} exceeds viewBox height {mgah_vb_h}"

    # 2) loopmind_vram_params.svg: ~5.6 GB annotation avoids over-long '12 GB 内余量' and stays clear of 12 GB Cap line
    vram_root = ET.fromstring((_REPO_ROOT / "assets" / "loopmind_vram_params.svg").read_text(encoding="utf-8"))
    cap_lines = [
        el
        for el in vram_root.iter()
        if el.tag.rsplit("}", 1)[-1].lower() == "line"
        and float(el.attrib.get("x1", -1)) == float(el.attrib.get("x2", -2))
        and float(el.attrib.get("x1", -1)) >= 400
    ]
    assert cap_lines, "Missing 12 GB Cap reference line"
    cap_x = float(cap_lines[0].attrib["x1"])

    annot_56 = [
        el for el in vram_root.iter() if el.tag.rsplit("}", 1)[-1].lower() == "text" and "~5.6 GB" in (el.text or "")
    ]
    assert len(annot_56) == 1, f"Expected single ~5.6 GB annotation text, found {len(annot_56)}"
    annot_text = annot_56[0].text or ""
    assert "12 GB 内余量" not in annot_text, f"Over-long label regression in ~5.6 GB annotation: {annot_text!r}"
    annot_x = float(annot_56[0].attrib["x"])
    # Conservative max width (~170px for '~5.6 GB (余量 > 6.4 GB)' at 12px) must stay well left of cap_x
    assert annot_x + 170.0 < cap_x, f"~5.6 GB annotation at x={annot_x} too close to 12 GB Cap line x={cap_x}"

    # 3) loopmind_pipeline.svg: STAGE 3 & STAGE 4 badge pill rects must have width >= 184
    pipe_root = ET.fromstring((_REPO_ROOT / "assets" / "loopmind_pipeline.svg").read_text(encoding="utf-8"))
    for stage_label in ("STAGE 3 · FULL GRPO/RLVR", "STAGE 4 · FULL DPO/SimPO"):
        matching_groups = [
            g
            for g in pipe_root.iter()
            if g.tag.rsplit("}", 1)[-1].lower() == "g"
            and any(stage_label in (c.text or "") for c in g if c.tag.rsplit("}", 1)[-1].lower() == "text")
        ]
        assert len(matching_groups) == 1, f"Expected group for {stage_label}"
        pill_rects = [
            r
            for r in matching_groups[0]
            if r.tag.rsplit("}", 1)[-1].lower() == "rect" and float(r.attrib.get("height", 999)) <= 32
        ]
        assert pill_rects, f"Missing badge pill rect for {stage_label}"
        pill_w = float(pill_rects[0].attrib["width"])
        assert pill_w >= 184.0, f"{stage_label} pill width {pill_w} < 184"

    # 4) loopmind_banner.svg: Pill 2 ('2:8:2 × 3 Loops (28L Eq.)') rect width >= 230
    banner_root = ET.fromstring((_REPO_ROOT / "assets" / "loopmind_banner.svg").read_text(encoding="utf-8"))
    pill2_groups = [
        g
        for g in banner_root.iter()
        if g.tag.rsplit("}", 1)[-1].lower() == "g"
        and any("2:8:2" in (c.text or "") and "28L Eq." in (c.text or "") for c in g if c.tag.rsplit("}", 1)[-1].lower() == "text")
    ]
    assert len(pill2_groups) == 1, "Expected Pill 2 group in loopmind_banner.svg"
    pill2_rects = [r for r in pill2_groups[0] if r.tag.rsplit("}", 1)[-1].lower() == "rect"]
    assert pill2_rects, "Missing rect in Pill 2 group"
    pill2_w = float(pill2_rects[0].attrib["width"])
    assert pill2_w >= 230.0, f"Banner Pill 2 width {pill2_w} < 230"

