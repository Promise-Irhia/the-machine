"""Reading and creating documents and images. All paths are inside the workspace folder.

Reading : .pdf .docx .xlsx/.xlsm .csv .txt .md .json .py ... (text comes back for the AI to use)
Creating: .docx .pdf .xlsx .csv .md .txt  (from simple markdown-style text, or rows for spreadsheets)
Images  : sized down and encoded for the model to look at; generated images are saved as PNG.
The libraries (pypdf, python-docx, openpyxl, reportlab, pillow) are imported only when needed.
"""
from __future__ import annotations

import base64
import csv
import io
import re
from pathlib import Path

MAX_CHARS = 20000
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".webp": "image/webp", ".gif": "image/gif"}
TEXT_TYPES = {".txt", ".md", ".csv", ".json", ".py", ".html", ".xml", ".log", ".tsv", ".yaml", ".yml", ".ini"}


class MissingLibrary(RuntimeError):
    pass


def _need(module: str, package: str):
    try:
        return __import__(module, fromlist=["*"])
    except ImportError as exc:
        raise MissingLibrary(f"{package} is not installed. Run:  pip install -r requirements.txt") from exc


# ----------------------------------------------------------------------------- reading
def parse_pages(spec: str, total: int) -> list[int]:
    """'1-3,7' -> [0, 1, 2, 6] (zero-based, clipped to the document)."""
    if not spec or not str(spec).strip():
        return list(range(total))
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        try:
            lo, hi = int(a), int(b or a)
        except ValueError:
            raise ValueError(f"bad page range {spec!r}; use something like 1-3,7")
        out += [n - 1 for n in range(lo, hi + 1) if 1 <= n <= total]
    return out


def _read_pdf(path: Path, pages: str) -> tuple[str, dict]:
    pypdf = _need("pypdf", "pypdf")
    reader = pypdf.PdfReader(str(path))
    total = len(reader.pages)
    chunks = []
    for i in parse_pages(pages, total):
        chunks.append(f"--- page {i + 1} ---\n{(reader.pages[i].extract_text() or '').strip()}")
    text = "\n\n".join(chunks)
    info = {"pages_in_file": total}
    if not re.sub(r"--- page \d+ ---|\s", "", text):
        info["note"] = ("No text layer: this looks like a scanned PDF. Ask the user for screenshots or photos "
                        "of the pages and use look_at_image instead.")
    return text, info


def _read_docx(path: Path) -> tuple[str, dict]:
    docx = _need("docx", "python-docx")
    doc = docx.Document(str(path))
    lines = []
    for p in doc.paragraphs:
        if p.text.strip():
            style = (p.style.name or "") if p.style is not None else ""
            lines.append(("# " if style.startswith("Heading") else "") + p.text)
    for t, table in enumerate(doc.tables, 1):
        lines.append(f"\n[table {t}]")
        for row in table.rows:
            lines.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(lines), {}


def _read_xlsx(path: Path) -> tuple[str, dict]:
    openpyxl = _need("openpyxl", "openpyxl")
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    lines, sheets = [], []
    for ws in wb.worksheets:
        sheets.append(ws.title)
        lines.append(f"--- sheet: {ws.title} ---")
        for n, row in enumerate(ws.iter_rows(values_only=True)):
            if n >= 500:
                lines.append("... (more rows not shown)")
                break
            lines.append("\t".join("" if v is None else str(v) for v in row).rstrip())
    wb.close()
    return "\n".join(lines), {"sheets": sheets}


def read_document(path: Path, pages: str = "", start: int = 0) -> dict:
    ext = path.suffix.lower()
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} not found in the workspace")
    if ext == ".pdf":
        text, info = _read_pdf(path, pages)
    elif ext == ".docx":
        text, info = _read_docx(path)
    elif ext in (".xlsx", ".xlsm"):
        text, info = _read_xlsx(path)
    elif ext in IMAGE_TYPES:
        raise ValueError("that is an image; use look_at_image")
    elif ext in TEXT_TYPES or ext == "":
        text, info = path.read_text(encoding="utf-8", errors="replace"), {}
    elif ext in (".doc", ".xls", ".ppt", ".pptx"):
        raise ValueError(f"{ext} files are not supported; save it as .docx/.xlsx/.pdf first")
    else:
        raise ValueError(f"cannot read {ext} files")
    start = max(0, int(start or 0))
    piece = text[start:start + MAX_CHARS]
    out = {"path": path.name, "content": piece, "chars_total": len(text), **info}
    if start + MAX_CHARS < len(text):
        out["truncated"] = True
        out["next_start"] = start + MAX_CHARS
    return out


# ----------------------------------------------------------------------------- creating
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")


def parse_blocks(content: str) -> list[tuple]:
    """Markdown-ish text -> [('h', level, text) | ('p', text) | ('b', text) | ('n', text) | ('t', rows)]."""
    blocks: list[tuple] = []
    para: list[str] = []
    table: list[list[str]] = []

    def flush_para():
        if para:
            blocks.append(("p", " ".join(para)))
            para.clear()

    def flush_table():
        if table:
            blocks.append(("t", [r[:] for r in table]))
            table.clear()

    for raw in content.splitlines():
        line = raw.rstrip()
        if _TABLE_ROW.match(line):
            flush_para()
            if not re.fullmatch(r"[\s|:\-]+", line):          # skip the |---|---| separator row
                table.append([c.strip() for c in line.strip().strip("|").split("|")])
            continue
        flush_table()
        if not line.strip():
            flush_para()
        elif re.match(r"^#{1,3}\s", line):
            flush_para()
            level = len(line) - len(line.lstrip("#"))
            blocks.append(("h", level, line.lstrip("#").strip()))
        elif re.match(r"^\s*[-*•]\s+", line):
            flush_para()
            blocks.append(("b", re.sub(r"^\s*[-*•]\s+", "", line)))
        elif re.match(r"^\s*\d+[.)]\s+", line):
            flush_para()
            blocks.append(("n", re.sub(r"^\s*\d+[.)]\s+", "", line)))
        else:
            para.append(line.strip())
    flush_para()
    flush_table()
    return blocks


def _plain(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), text).replace("`", "")


def _write_docx(path: Path, content: str, title: str) -> None:
    docx = _need("docx", "python-docx")
    doc = docx.Document()
    if title:
        doc.add_heading(title, 0)
    for b in parse_blocks(content):
        if b[0] == "h":
            doc.add_heading(_plain(b[2]), min(b[1], 3))
        elif b[0] == "p":
            _docx_runs(doc.add_paragraph(), b[1])
        elif b[0] == "b":
            _docx_runs(doc.add_paragraph(style="List Bullet"), b[1])
        elif b[0] == "n":
            _docx_runs(doc.add_paragraph(style="List Number"), b[1])
        elif b[0] == "t":
            rows = b[1]
            cols = max(len(r) for r in rows)
            t = doc.add_table(rows=len(rows), cols=cols)
            t.style = "Table Grid"
            for i, r in enumerate(rows):
                for j in range(cols):
                    cell = t.cell(i, j)
                    cell.text = _plain(r[j]) if j < len(r) else ""
                    if i == 0:
                        for run in cell.paragraphs[0].runs:
                            run.bold = True
    doc.save(str(path))


def _docx_runs(paragraph, text: str) -> None:
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text.replace("`", ""))):
        if part:
            paragraph.add_run(part).bold = bool(i % 2)


def _write_pdf(path: Path, content: str, title: str) -> None:
    _need("reportlab", "reportlab")
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()

    def inline(t: str) -> str:
        t = escape(t.replace("`", ""))
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)

    story = []
    if title:
        story += [Paragraph(inline(title), styles["Title"]), Spacer(1, 8)]
    pending: list[tuple[str, str]] = []

    def flush_list():
        if pending:
            kind = pending[0][0]
            story.append(ListFlowable([ListItem(Paragraph(inline(t), styles["BodyText"])) for _, t in pending],
                                      bulletType="bullet" if kind == "b" else "1", leftIndent=18))
            story.append(Spacer(1, 6))
            pending.clear()

    for b in parse_blocks(content):
        if b[0] in ("b", "n"):
            if pending and pending[0][0] != b[0]:
                flush_list()
            pending.append((b[0], b[1]))
            continue
        flush_list()
        if b[0] == "h":
            story += [Paragraph(inline(b[2]), styles[f"Heading{min(b[1], 3)}"]), Spacer(1, 4)]
        elif b[0] == "p":
            story += [Paragraph(inline(b[1]), styles["BodyText"]), Spacer(1, 6)]
        elif b[0] == "t":
            cols = max(len(r) for r in b[1])
            data = [[Paragraph(inline(r[j]) if j < len(r) else "", styles["BodyText"]) for j in range(cols)]
                    for r in b[1]]
            t = Table(data, repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story += [t, Spacer(1, 8)]
    flush_list()
    if not story:
        story = [Paragraph(" ", styles["BodyText"])]
    SimpleDocTemplate(str(path), pagesize=A4, title=title or path.stem).build(story)


def _coerce(v):
    if isinstance(v, str):
        s = v.strip()
        if re.fullmatch(r"-?\d+", s):
            return int(s)
        if re.fullmatch(r"-?\d*\.\d+", s):
            return float(s)
    return v


def _write_xlsx(path: Path, rows: list, content: str, title: str) -> None:
    openpyxl = _need("openpyxl", "openpyxl")
    from openpyxl.styles import Font
    if not rows:
        rows = list(csv.reader(io.StringIO(content)))
    if not rows:
        raise ValueError("give rows (a list of rows) or CSV text for a spreadsheet")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = (title or "Sheet1")[:31]
    for r in rows:
        ws.append([_coerce(c) for c in r])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "A2"
    for col in ws.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 60)
    wb.save(str(path))


def write_document(path: Path, content: str = "", rows: list | None = None, title: str = "") -> dict:
    ext = path.suffix.lower()
    if ext not in (".docx", ".pdf", ".xlsx", ".csv", ".md", ".txt"):
        raise ValueError("choose a name ending in .docx, .pdf, .xlsx, .csv, .md or .txt")
    if len(content) > 200000:
        raise ValueError("content too large")
    path.parent.mkdir(parents=True, exist_ok=True)
    if ext == ".docx":
        _write_docx(path, content, title)
    elif ext == ".pdf":
        _write_pdf(path, content, title)
    elif ext == ".xlsx":
        _write_xlsx(path, rows or [], content, title)
    elif ext == ".csv" and rows:
        with path.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
    else:
        path.write_text(content, encoding="utf-8")
    return {"created": path.name, "bytes": path.stat().st_size}


# ----------------------------------------------------------------------------- images
def load_image(path: Path, max_side: int = 1600, max_bytes: int = 4_500_000) -> dict:
    """Return {'media_type', 'data'(base64)} for an image file, shrunk when it is large."""
    ext = path.suffix.lower()
    if ext not in IMAGE_TYPES:
        raise ValueError("not an image file (use .png, .jpg, .jpeg, .webp or .gif)")
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} not found in the workspace")
    raw = path.read_bytes()
    media = IMAGE_TYPES[ext]
    try:
        from PIL import Image
    except ImportError:
        if len(raw) > max_bytes:
            raise MissingLibrary("This image is large and pillow is not installed. Run:  pip install -r requirements.txt")
        return {"media_type": media, "data": base64.b64encode(raw).decode()}
    img = Image.open(io.BytesIO(raw))
    if max(img.size) > max_side or len(raw) > max_bytes:
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        if img.mode in ("RGBA", "LA", "P"):
            img.convert("RGBA").save(buf, "PNG")
            media = "image/png"
        else:
            img.convert("RGB").save(buf, "JPEG", quality=88)
            media = "image/jpeg"
        raw = buf.getvalue()
    return {"media_type": media, "data": base64.b64encode(raw).decode()}


def safe_name(name: str, default: str = "image") -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(name or default).stem).strip("-.") or default
    return stem[:60]


def image_from_pil(img, max_side: int = 1920) -> dict:
    """Encode an in-memory PIL image (for example a screenshot) for the model, shrinking it if large."""
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return {"media_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}
