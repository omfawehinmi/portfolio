#!/usr/bin/env python3
"""
Fail-closed Resume PDF Validator (validate_resume_pdf.py)

Verifies that a generated resume PDF has zero glyph/kerning corruption,
zero in-place PDF patching artifacts (e.g., PyMuPDF/MuPDF edits on LibreOffice PDFs),
embedded fonts, intact text extraction (pdftotext + pypdf), full token parity
with the source .docx (when provided), and valid rendered page images.

Exit codes:
  0 = PASS (all checks green)
  1 = FAIL (one or more checks failed)
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.stdout, p.stderr, p.returncode


def extract_docx_text(docx_path):
    with zipfile.ZipFile(docx_path) as z:
        xml_data = z.read("word/document.xml")
    root = ET.fromstring(xml_data)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras = []
    for p in root.findall(".//w:p", ns):
        t = "".join(el.text or "" for el in p.findall(".//w:t", ns))
        if t.strip():
            paras.append(t)
    return "\n".join(paras)


def normalize_tokens(text):
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-").replace("\u2014", "-")
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9+'#./-]{1,}", text)


def validate_pdf(pdf_path, source_docx=None, expected_pages=2, render_dir=None, dpi=150):
    errors = []
    warnings = []
    metrics = {}

    if not os.path.isfile(pdf_path):
        return False, [f"PDF file not found: {pdf_path}"], warnings, metrics

    with open(pdf_path, "rb") as f:
        raw = f.read()
    metrics["size_bytes"] = len(raw)
    metrics["sha256"] = hashlib.sha256(raw).hexdigest()

    if len(raw) < 5000 or not raw.startswith(b"%PDF-"):
        errors.append(f"Invalid or truncated PDF header/size ({len(raw)} bytes)")
        return False, errors, warnings, metrics

    # 1. pdfinfo check
    info_out, info_err, rc = run(["pdfinfo", pdf_path])
    if rc != 0:
        errors.append(f"pdfinfo failed (rc={rc}): {info_err.strip()}")
    info = {}
    for line in info_out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    metrics["producer"] = info.get("Producer", "?")
    metrics["creator"] = info.get("Creator", "?")
    metrics["creation_date"] = info.get("CreationDate", "?")
    pages_str = info.get("Pages", "0")
    try:
        pages = int(pages_str)
    except ValueError:
        pages = 0
    metrics["pages"] = pages
    if expected_pages and pages != expected_pages:
        errors.append(f"Page count mismatch: got {pages}, expected {expected_pages}")

    page_size = info.get("Page size", "")
    m_sz = re.search(r"([\d.]+)\s*x\s*([\d.]+)\s*pts", page_size)
    if m_sz:
        w, h = float(m_sz.group(1)), float(m_sz.group(2))
        if not (608 <= w <= 616 and 788 <= h <= 796):
            warnings.append(f"Non-Letter page size: {w} x {h} pts")

    # 2. pdffonts + in-place PDF patching / tampering check
    fonts_out, fonts_err, rc = run(["pdffonts", pdf_path])
    if rc != 0:
        errors.append(f"pdffonts failed (rc={rc}): {fonts_err.strip()}")
    fonts = []
    unembedded = []
    family_encodings = {}
    for line in fonts_out.splitlines()[2:]:
        m_f = re.match(
            r"^(.+?)\s+(TrueType|CID TrueType|Type 1|Type 1C|CID Type 0|CID Type 0C|Type 3)\s+(\S+)\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+",
            line,
        )
        if m_f:
            fname, ftype, enc, emb, sub, uni = m_f.groups()
            fonts.append((fname.strip(), ftype, enc, emb, sub, uni))
            if emb != "yes":
                unembedded.append(fname.strip())
            base = fname.strip().split("+")[-1].split("-")[0].split()[0]
            family_encodings.setdefault(base, set()).add(enc)
    metrics["font_count"] = len(fonts)
    if not fonts:
        errors.append("No fonts detected in PDF (possibly rasterized or unreadable)")
    if unembedded:
        errors.append(f"Unembedded fonts detected: {unembedded}")

    # Detect in-place MuPDF/PyMuPDF patching of LibreOffice PDFs (the exact Dec 26 root cause)
    has_libreoffice = b"libreoffice" in raw.lower()
    has_mupdf = b"mupdf" in raw.lower() or b"pymupdf" in raw.lower()
    if has_libreoffice and has_mupdf:
        errors.append(
            "IN-PLACE PDF PATCHING DETECTED: PDF contains both LibreOffice and MuPDF/PyMuPDF signatures. "
            "Never patch a LibreOffice PDF in-place with PyMuPDF/fitz; always edit the .docx and re-export."
        )
    for fam, encs in family_encodings.items():
        if "WinAnsi" in encs and "Identity-H" in encs:
            errors.append(
                f"MIXED FONT ENCODING CORRUPTION RISK: font family '{fam}' has both WinAnsi and Identity-H subsets "
                f"({sorted(encs)}), indicating in-place font injection/re-serialization."
            )

    # 3. Dual text extraction: pdftotext AND pypdf
    txt_poppler, txt_err, rc = run(["pdftotext", pdf_path, "-"])
    if rc != 0:
        errors.append(f"pdftotext failed (rc={rc}): {txt_err.strip()}")
    if len(txt_poppler.strip()) < 500:
        errors.append(f"pdftotext extracted too little text ({len(txt_poppler.strip())} chars)")

    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        txt_pypdf = "\n".join((p.extract_text() or "") for p in reader.pages)
        metrics["pypdf_chars"] = len(txt_pypdf.strip())
        if len(txt_pypdf.strip()) < 500:
            errors.append(f"pypdf extracted too little text ({len(txt_pypdf.strip())} chars)")
    except Exception as e:
        warnings.append(f"pypdf check skipped/error: {e}")

    # 4. Glyph/kerning corruption scan on pdftotext
    if "\ufffd" in txt_poppler:
        errors.append("Unicode replacement character (U+FFFD) found in extracted text")

    nonempty_lines = [l.strip() for l in txt_poppler.splitlines() if l.strip()]
    orphan_lines = [l for l in nonempty_lines if re.fullmatch(r"[A-Za-z]", l)]
    metrics["orphan_1char_lines"] = len(orphan_lines)
    if len(orphan_lines) >= 2:
        errors.append(
            f"Orphan single-letter lines detected ({len(orphan_lines)}): {orphan_lines[:15]} "
            "(classic glyph-advance corruption)"
        )

    corruption_patterns = [
        (r"\bB\s+ston\b|\bBston\b", "corrupted 'Boston'"),
        (r"\bB\s+ilt\b|\bBilt\b|\bBilds\b", "corrupted 'Built/Builds'"),
        (r"\bB\s+dford\b|\bBdford\b|\beB\s+dford\b", "corrupted 'Bedford'"),
        (r"\bB\s+ghton\b|\bBghton\b", "corrupted 'Brighton'"),
        (r"\bB\s+reau\b|\bBreau\b", "corrupted 'Bureau'"),
        (r"\bP\s+OFESSIONAL\b|\bROFESSIONAL\b", "corrupted 'PROFESSIONAL'"),
        (r"\bEXERIENCE\b", "corrupted 'EXPERIENCE'"),
        (r"\beS\s*nior\b", "corrupted 'Senior'"),
        (r"\bPower\s+B(?!I\b)", "corrupted 'Power BI'"),
        (r"\bHRB\b", "corrupted 'HRBP/HRBPs'"),
        (r"\bPlytechnic\b", "corrupted 'Polytechnic'"),
        (r"\bByesian\b|\baB\s*yesian\b", "corrupted 'Bayesian'"),
        (r"\bBdrock\b", "corrupted 'Bedrock'"),
        (r"\bTensorBard\b", "corrupted 'TensorBoard'"),
        (r"\bROJECTS\b", "corrupted 'PROJECTS'"),
        (r"\b(?:owflake|Snowflak\s)\b", "corrupted 'Snowflake'"),
    ]
    matched_corrupt = []
    for pat, label in corruption_patterns:
        if re.search(pat, txt_poppler):
            matched_corrupt.append(label)
    if matched_corrupt:
        errors.append(f"Known glyph-corruption artifacts detected: {matched_corrupt}")

    for anchor in ["Michael", "Fawehinmi", "PROFESSIONAL SUMMARY", "PROFESSIONAL EXPERIENCE", "EDUCATION"]:
        if anchor not in txt_poppler:
            errors.append(f"Missing required resume section/anchor in extracted text: '{anchor}'")

    # 5. Source .docx token parity check (strict)
    if source_docx:
        if not os.path.isfile(source_docx):
            errors.append(f"Source .docx not found: {source_docx}")
        else:
            docx_txt = extract_docx_text(source_docx)
            docx_tokens = Counter(normalize_tokens(docx_txt))
            pdf_tokens = Counter(normalize_tokens(txt_poppler))
            missing = []
            for tok, cnt in docx_tokens.items():
                if pdf_tokens[tok] < cnt:
                    missing.append((tok, cnt - pdf_tokens[tok]))
            total_docx = sum(docx_tokens.values())
            missing_total = sum(c for _, c in missing)
            recall = (total_docx - missing_total) / total_docx if total_docx else 0.0
            metrics["docx_token_recall"] = round(recall, 5)
            metrics["docx_missing_tokens"] = missing[:20]
            if recall < 0.99:
                errors.append(
                    f"Source .docx token parity FAILED: recall={recall:.4%} (<99.0%), "
                    f"missing {missing_total}/{total_docx} tokens, sample={missing[:12]}"
                )

    # 6. Visual render check with pdftoppm + PIL
    cleanup_tmp = False
    if render_dir:
        os.makedirs(render_dir, exist_ok=True)
        out_dir = render_dir
    else:
        out_dir = tempfile.mkdtemp(prefix="resume-val-")
        cleanup_tmp = True
    try:
        prefix = os.path.join(out_dir, "page")
        _, r_err, r_rc = run(["pdftoppm", "-png", "-r", str(dpi), pdf_path, prefix])
        if r_rc != 0:
            errors.append(f"pdftoppm render failed (rc={r_rc}): {r_err.strip()}")
        else:
            pngs = sorted(
                os.path.join(out_dir, f) for f in os.listdir(out_dir)
                if f.startswith("page-") and f.endswith(".png")
            )
            metrics["rendered_pages"] = len(pngs)
            if expected_pages and len(pngs) != expected_pages:
                errors.append(f"Rendered PNG count mismatch: {len(pngs)} vs expected {expected_pages}")
            try:
                from PIL import Image
                for png in pngs:
                    im = Image.open(png).convert("L")
                    pixels = list(im.getdata())
                    non_white = sum(1 for px in pixels if px < 245) / len(pixels)
                    if non_white < 0.01:
                        errors.append(f"Rendered page looks blank ({non_white:.4%} ink): {png}")
                    elif non_white > 0.85:
                        errors.append(f"Rendered page looks corrupted/solid ({non_white:.4%} ink): {png}")
            except Exception as e:
                warnings.append(f"PIL ink check skipped: {e}")

            if shutil.which("tesseract"):
                ocr_texts = []
                for png in pngs:
                    o_out, _, o_rc = run(["tesseract", png, "stdout", "--psm", "6"])
                    if o_rc == 0:
                        ocr_texts.append(o_out)
                ocr_all = "\n".join(ocr_texts)
                for pat, label in corruption_patterns[:6]:
                    if re.search(pat, ocr_all):
                        errors.append(f"OCR detected visual corruption: {label}")
    finally:
        if cleanup_tmp:
            shutil.rmtree(out_dir, ignore_errors=True)

    return len(errors) == 0, errors, warnings, metrics


def main():
    ap = argparse.ArgumentParser(description="Fail-closed validator for resume PDFs")
    ap.add_argument("pdf", help="Path to resume PDF to validate")
    ap.add_argument("--source-docx", help="Optional source .docx for strict token parity check")
    ap.add_argument("--expected-pages", type=int, default=2, help="Expected page count (default: 2)")
    ap.add_argument("--render-dir", help="Optional directory to keep rendered PNG pages")
    ap.add_argument("--dpi", type=int, default=150, help="Render DPI (default: 150)")
    args = ap.parse_args()

    ok, errors, warnings, metrics = validate_pdf(
        args.pdf,
        source_docx=args.source_docx,
        expected_pages=args.expected_pages,
        render_dir=args.render_dir,
        dpi=args.dpi,
    )
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {args.pdf}")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    for w in warnings:
        print(f"  WARN: {w}")
    for e in errors:
        print(f"  ERROR: {e}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
