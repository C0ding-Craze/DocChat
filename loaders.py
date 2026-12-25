"""Turn almost any file (or web page) into text segments, then into chunks.

Pure-Python parsers are used wherever possible so installs stay painless.
Images, audio and scanned PDFs are read with Gemini's multimodal input.
"""
import csv
import io
import ipaddress
import json
import os
import posixpath
import re
import socket
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from urllib.parse import unquote, urljoin, urlparse

from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1100
CHUNK_OVERLAP = 150
MAX_INLINE_BYTES = 18 * 1024 * 1024
MAX_WEB_BYTES = 8 * 1024 * 1024
MAX_UNZIPPED_BYTES = 200 * 1024 * 1024
MAX_CSV_ROWS = 200_000
MAX_XLSX_ROWS = 100_000   # per sheet


class LoadError(Exception):
    """A file could not be read; the message is safe to show to the user."""


@dataclass
class Segment:
    text: str
    page: int | None = None
    section: str | None = None


@dataclass
class Loaded:
    kind: str
    segments: list = field(default_factory=list)
    title: str | None = None
    note: str | None = None


IMAGE_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
              ".webp": "image/webp", ".gif": "image/gif"}
AUDIO_MIME = {".mp3": "audio/mp3", ".wav": "audio/wav", ".aac": "audio/aac",
              ".ogg": "audio/ogg", ".flac": "audio/flac", ".aiff": "audio/aiff"}
CODE_EXT = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".h", ".hpp", ".cs",
            ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".sql", ".sh", ".bat", ".ps1",
            ".r", ".m", ".scala", ".lua", ".css", ".scss", ".vue", ".svelte"}
TEXT_EXT = {".txt", ".rst", ".log", ".tex", ".ini", ".cfg", ".conf", ".toml", ".yaml",
            ".yml", ".xml", ".env", ".srt", ".vtt"}

OCR_PDF_PROMPT = (
    "Transcribe ALL text in this PDF faithfully, in reading order. Start each page with "
    "a line exactly like `=== PAGE 1 ===`. Keep tables as Markdown tables and headings "
    "as Markdown headings. For figures or charts, add a short description in [brackets], "
    "including key numbers. Output only the transcription.")
OCR_IMAGE_PROMPT = (
    "First transcribe all visible text verbatim (keep tables as Markdown tables). Then, "
    "under the heading 'Description:', describe the image in detail; for charts or "
    "diagrams include the key values, labels and relationships. Output only this.")
AUDIO_PROMPT = ("Transcribe this audio faithfully. Mark different speakers as 'Speaker 1:', "
                "'Speaker 2:' when you can tell them apart. Output only the transcript.")


# ----------------------------------------------------------------- helpers
def kind_of(name):
    ext = os.path.splitext(name.lower())[1]
    if ext == ".pdf":
        return "pdf"
    if ext in (".docx", ".odt"):
        return "word"
    if ext == ".pptx":
        return "slides"
    if ext in (".xlsx", ".csv", ".tsv"):
        return "sheet"
    if ext in (".html", ".htm"):
        return "web"
    if ext == ".epub":
        return "ebook"
    if ext in IMAGE_MIME:
        return "image"
    if ext in AUDIO_MIME:
        return "audio"
    if ext in CODE_EXT or ext == ".json":
        return "code"
    return "text"


def decode_text(data):
    """UTF-8 (with/without BOM) first, then Windows-1252, then latin-1 (never fails)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):   # UTF-16, e.g. Excel's "Unicode text"
        return data.decode("utf-16", errors="replace")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


_HEAD = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def split_markdown(text):
    """Split on Markdown headings, tracking the heading path as `section`."""
    segs, stack, buf, section, in_fence = [], [], [], None, False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            segs.append(Segment(body, section=section))
        buf.clear()

    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        m = None if in_fence else _HEAD.match(line)
        if m:
            flush()
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            section = " > ".join(t for _, t in stack)
        buf.append(line)
    flush()
    return segs


def table_segments(title, rows, rows_per_seg=12):
    """Turn table rows into 'column: value' records so they stay searchable."""
    rows = [r for r in rows if any(c is not None and str(c).strip() for c in r)]
    if len(rows) < 1:
        return []
    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    body = rows[1:]
    if not body:
        return [Segment(f"Table: {title}\n" + " | ".join(header), section=title)]
    cols = ", ".join(h for h in header if h)
    segs = []
    for i in range(0, len(body), rows_per_seg):
        part = body[i:i + rows_per_seg]
        lines = []
        for r in part:
            cells = []
            for j, v in enumerate(r):
                if v is None or not str(v).strip():
                    continue
                name = header[j] if j < len(header) and header[j] else f"col{j + 1}"
                cells.append(f"{name}: {str(v).strip()}")
            if cells:
                lines.append("; ".join(cells))
        if lines:
            segs.append(Segment(f"Table: {title}\nColumns: {cols}\n" + "\n".join(lines),
                                section=f"{title} rows {i + 1}-{i + len(part)}"))
    return segs


def _check_zip(z):
    if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED_BYTES:
        raise LoadError("The file expands to more than 200 MB.")


# ------------------------------------------------------------- format loaders
def _load_pdf(data, gemini):
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and reader.decrypt("") == 0:
            raise LoadError("This PDF is password-protected.")
        pages = [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]
    except LoadError:
        raise
    except Exception as e:  # noqa: BLE001
        raise LoadError(f"Could not read this PDF: {e}") from e
    if not pages:
        raise LoadError("This PDF has no pages.")
    if sum(len(t) for _, t in pages) / len(pages) >= 40:
        blank = sum(1 for _, t in pages if not t)
        # shortcut: pages without a text layer in an otherwise text PDF are skipped, not OCR'd;
        # run the whole file through OCR (export it as images) if those pages matter.
        note = f"{blank} page{'s' if blank != 1 else ''} without text skipped" if blank else None
        return Loaded("pdf", [Segment(t, page=n) for n, t in pages if t], note=note)

    # Scanned / image-only PDF: let Gemini read it.
    if gemini is None:
        raise LoadError("This PDF has no text layer (scanned). Add your API key so it can be read with OCR.")
    if len(data) > MAX_INLINE_BYTES:
        raise LoadError("This scanned PDF is over 18 MB, too large for OCR here.")
    text = gemini.transcribe(data, "application/pdf", OCR_PDF_PROMPT)
    parts = re.split(r"^=== PAGE (\d+) ===\s*$", text, flags=re.M)
    segs = [Segment(parts[i + 1].strip(), page=int(parts[i])) for i in range(1, len(parts) - 1, 2)
            if parts[i + 1].strip()]
    if not segs and text.strip():
        segs = [Segment(text.strip())]
    return Loaded("pdf", segs, note="Scanned PDF read with Gemini OCR")


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_para(p):
    out = []
    for el in p.iter():
        if el.tag == _W + "t" and el.text:
            out.append(el.text)
        elif el.tag == _W + "tab":
            out.append("\t")
        elif el.tag == _W + "br":
            out.append("\n")
    return "".join(out).strip()


def _load_docx(data):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            _check_zip(z)
            root = ET.fromstring(z.read("word/document.xml"))
    except Exception as e:  # noqa: BLE001
        raise LoadError(f"Could not read this Word file: {e}") from e
    body = root.find(_W + "body")
    lines = []

    def blocks(parent):
        for child in parent:
            if child.tag == _W + "sdt":   # content controls wrap real paragraphs
                content = child.find(_W + "sdtContent")
                yield from blocks(content if content is not None else [])
            else:
                yield child
    # shortcut: headers, footers and footnotes are not read; add word/footnotes.xml if needed.
    for child in blocks(body if body is not None else []):
        if child.tag == _W + "p":
            text = _docx_para(child)
            if not text:
                continue
            style = child.find(f"{_W}pPr/{_W}pStyle")
            val = style.get(_W + "val", "") if style is not None else ""
            outline = child.find(f"{_W}pPr/{_W}outlineLvl")   # set on headings in any UI language
            if val.lower().startswith(("heading", "title")):
                digits = re.findall(r"\d+", val)
                lines.append("#" * min(int(digits[0]) if digits else 1, 6) + " " + text)
            elif outline is not None and outline.get(_W + "val", "").isdigit():
                lines.append("#" * min(int(outline.get(_W + "val")) + 1, 6) + " " + text)
            else:
                lines.append(text)
        elif child.tag == _W + "tbl":
            for tr in child.iter(_W + "tr"):
                cells = [" ".join(_docx_para(p) for p in tc.iter(_W + "p")).strip()
                         for tc in tr.findall(_W + "tc")]
                if any(cells):
                    lines.append(" | ".join(cells))
    return Loaded("word", split_markdown("\n\n".join(lines)))


def _odt_text(el, ns):
    if el.tag == ns + "tab":
        return "\t"
    if el.tag == ns + "line-break":
        return "\n"
    if el.tag == ns + "s":
        return " " * int(el.get(ns + "c", "1"))
    return (el.text or "") + "".join(_odt_text(c, ns) + (c.tail or "") for c in el)


def _load_odt(data):
    ns = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            _check_zip(z)
            root = ET.fromstring(z.read("content.xml"))
    except Exception as e:  # noqa: BLE001
        raise LoadError(f"Could not read this OpenDocument file: {e}") from e
    lines = []
    for el in root.iter():
        if el.tag in (ns + "p", ns + "h"):
            text = _odt_text(el, ns).strip()
            if text:
                if el.tag == ns + "h":
                    text = "#" * int(el.get(ns + "outline-level", "1")) + " " + text
                lines.append(text)
    return Loaded("word", split_markdown("\n\n".join(lines)))


def _load_pptx(data):
    a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

    def paragraphs(xml):
        root = ET.fromstring(xml)
        out = []
        for p in root.iter(a + "p"):
            t = "".join(x.text or "" for x in p.iter(a + "t")).strip()
            if t:
                out.append(t)
        return out
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            _check_zip(z)
            names = set(z.namelist())

            def rels(part):
                """{relationship id: (type, target part)} for one part of the package."""
                folder, file = posixpath.split(part)
                path = posixpath.join(folder, "_rels", file + ".rels")
                if path not in names:
                    return {}
                return {r.get("Id"): (r.get("Type", ""), posixpath.normpath(
                            posixpath.join(folder, r.get("Target"))).lstrip("/"))
                        for r in ET.fromstring(z.read(path))}

            main = "ppt/presentation.xml"
            links = rels(main)
            rid = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
            p = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
            segs = []
            # presentation order and each slide's own notes; file name numbers mean neither
            for page, entry in enumerate(ET.fromstring(z.read(main)).iter(p + "sldId"), 1):
                slide = links[entry.get(rid)][1]
                lines = paragraphs(z.read(slide))
                for kind, target in rels(slide).values():
                    if kind.endswith("/notesSlide"):
                        nl = paragraphs(z.read(target))
                        if nl:
                            lines += ["Speaker notes:"] + nl
                if lines:
                    segs.append(Segment("\n".join(lines), page=page, section=lines[0][:80]))
    except Exception as e:  # noqa: BLE001
        raise LoadError(f"Could not read this PowerPoint file: {e}") from e
    return Loaded("slides", segs)


def _load_xlsx(data):
    from openpyxl import load_workbook
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            _check_zip(z)
        wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        source = load_workbook(io.BytesIO(data), read_only=True, data_only=False)
        segs, unsaved, cut = [], 0, []
        for ws, fs in zip(wb.worksheets, source.worksheets):
            rows = []
            for i, (row, raw) in enumerate(zip(ws.iter_rows(values_only=True),
                                               fs.iter_rows(values_only=True))):
                if i >= MAX_XLSX_ROWS:
                    cut.append(ws.title)
                    break
                cells = list(row)
                for j, (value, formula) in enumerate(zip(row, raw)):
                    if value is None and isinstance(formula, str) and formula.startswith("="):
                        cells[j], unsaved = formula, unsaved + 1
                rows.append(cells)
            segs += table_segments(ws.title, rows)
    except Exception as e:  # noqa: BLE001
        raise LoadError(f"Could not read this Excel file: {e}") from e
    notes = [f"{unsaved} formulas had no saved result and are kept as formulas"] if unsaved else []
    if cut:
        notes.append(f"only the first {MAX_XLSX_ROWS:,} rows were read from {', '.join(cut)}")
    note = "; ".join(notes) or None
    return Loaded("sheet", segs, note=note)


def _load_csv(name, data):
    text = decode_text(data)
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
        dialect.doublequote = True   # the sample may not show "" even when later rows use it
    except csv.Error:
        dialect = csv.excel_tab if name.lower().endswith(".tsv") else csv.excel
    rows, note = [], None
    for i, row in enumerate(csv.reader(io.StringIO(text), dialect)):
        if i >= MAX_CSV_ROWS:
            note = f"only the first {MAX_CSV_ROWS:,} rows were read"
            break
        rows.append(row)
    return Loaded("sheet", table_segments(os.path.splitext(os.path.basename(name))[0], rows), note=note)


def html_to_segments(html, base_title=None):
    from bs4 import BeautifulSoup, NavigableString
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.string or "").strip() if soup.title and soup.title.string else base_title
    # Only form widgets go: some CMS/ASP.NET pages wrap the whole page in one <form>.
    for t in soup(["title", "script", "style", "noscript", "svg", "nav", "footer", "aside", "iframe",
                   "input", "select", "button", "textarea"]):
        t.decompose()
    articles = soup.find_all("article")   # several means a listing: reading one would drop the rest
    main = soup.find("main") or (articles[0] if len(articles) == 1 else None) or soup.body or soup
    for h in main.find_all(re.compile(r"^h[1-6]$")):
        level = int(h.name[1])
        h.replace_with(NavigableString(f"\n\n{'#' * level} {h.get_text(' ', strip=True)}\n\n"))
    for cell in main.find_all(["td", "th"]):
        cell.insert_after(" | ")
    for tag in main.find_all(["p", "li", "div", "br", "tr", "section", "blockquote", "pre",
                              "table", "ul", "ol", "dt", "dd", "caption", "figcaption"]):
        tag.insert_after("\n")
    text = main.get_text("")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" \| (?=\n|$)", "", text)   # no dangling separator at the end of a row
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text).strip()
    if title and text:   # a title alone is not readable content
        text = f"# {title}\n\n{text}"
    return title, split_markdown(text)


def _epub_files(z):
    """Chapters in reading (spine) order; natural file-name order if the index is unusable."""
    try:
        opf = next(e.get("full-path") for e in ET.fromstring(z.read("META-INF/container.xml")).iter()
                   if e.tag.endswith("}rootfile"))
        root = ET.fromstring(z.read(opf))
        items = {e.get("id"): e.get("href") for e in root.iter() if e.tag.endswith("}item")}
        files = [posixpath.normpath(posixpath.join(posixpath.dirname(opf), unquote(items[e.get("idref")])))
                 for e in root.iter() if e.tag.endswith("}itemref")]
        if files and set(files) <= set(z.namelist()):
            return files
    except (KeyError, StopIteration, ET.ParseError):
        pass
    return sorted((n for n in z.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))),
                  key=lambda n: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", n)])


def _load_epub(data):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            _check_zip(z)
            files = _epub_files(z)
            segs, title = [], None
            for i, n in enumerate(files, 1):
                t, s = html_to_segments(z.read(n))
                title = title or t
                for seg in s:
                    seg.page = i
                segs += s
    except Exception as e:  # noqa: BLE001
        raise LoadError(f"Could not read this EPUB: {e}") from e
    return Loaded("ebook", segs, title=title)


def _transcribe(kind, data, mime, prompt, gemini):
    if gemini is None:
        raise LoadError(f"Reading {kind} files needs your Gemini API key.")
    if len(data) > MAX_INLINE_BYTES:
        raise LoadError(f"This {kind} file is over 18 MB, which is too large to process here.")
    text = gemini.transcribe(data, mime, prompt).strip()
    if not text:
        raise LoadError(f"Gemini returned nothing for this {kind} file.")
    return Loaded(kind, [Segment(text)], note=f"{kind.title()} read with Gemini")


def load_bytes(name, data, gemini=None):
    """Load a file's bytes. `gemini` is only used for images, audio and scanned PDFs."""
    ext = os.path.splitext(name.lower())[1]
    if not data:
        raise LoadError("The file is empty.")
    if ext == ".pdf":
        return _load_pdf(data, gemini)
    if ext == ".docx":
        return _load_docx(data)
    if ext == ".odt":
        return _load_odt(data)
    if ext == ".pptx":
        return _load_pptx(data)
    if ext == ".xlsx":
        return _load_xlsx(data)
    if ext in (".csv", ".tsv"):
        return _load_csv(name, data)
    if ext in (".html", ".htm"):
        title, segs = html_to_segments(data)
        return Loaded("web", segs, title=title)
    if ext == ".epub":
        return _load_epub(data)
    if ext in IMAGE_MIME:
        return _transcribe("image", data, IMAGE_MIME[ext], OCR_IMAGE_PROMPT, gemini)
    if ext in AUDIO_MIME:
        return _transcribe("audio", data, AUDIO_MIME[ext], AUDIO_PROMPT, gemini)
    if ext in (".md", ".markdown"):
        return Loaded("text", split_markdown(decode_text(data)))
    if ext == ".json":
        text = decode_text(data)
        try:
            text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except ValueError:
            pass
        return Loaded("code", [Segment(text)])
    if ext in TEXT_EXT or ext in CODE_EXT or b"\x00" not in data[:4096]\
            or data.startswith((b"\xff\xfe", b"\xfe\xff")):
        # Unknown extension: accept it if it looks like text rather than binary.
        text = decode_text(data)
        return Loaded(kind_of(name), [Segment(text)])
    raise LoadError(f"Unsupported file type: {ext or 'no extension'}")


# --------------------------------------------------------------------- web
def _check_public(host):
    # shortcut: resolves the host before connecting, so a DNS-rebinding attacker could still
    # slip through; pin the resolved IP in the connection if this ever faces untrusted users.
    if os.getenv("RAG_ALLOW_PRIVATE_URLS") == "1":
        return
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as e:
        raise LoadError(f"Could not resolve {host}.") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        # is_global also rejects shared space (100.64.0.0/10), which is_private does not
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            raise LoadError("For safety, URLs pointing at private/local addresses are blocked "
                            "(set RAG_ALLOW_PRIVATE_URLS=1 to allow).")


def fetch_url(url):
    import httpx
    headers = {"User-Agent": "Mozilla/5.0 (compatible; DocChat/1.0)"}
    with httpx.Client(timeout=20, follow_redirects=False, headers=headers) as client:
        for _ in range(6):
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise LoadError("Only http(s) URLs are supported.")
            _check_public(parsed.hostname)
            try:
                with client.stream("GET", url) as r:
                    if r.is_redirect and r.headers.get("location"):
                        url = urljoin(url, r.headers["location"])
                        continue
                    if r.status_code >= 400:
                        raise LoadError(f"The server answered {r.status_code} for this URL.")
                    buf = bytearray()
                    for part in r.iter_bytes():
                        buf += part
                        if len(buf) > MAX_WEB_BYTES:
                            raise LoadError("That page is larger than 8 MB.")
                    return url, r.headers.get("content-type", "").lower(), bytes(buf)
            except httpx.HTTPError as e:
                raise LoadError(f"Could not fetch the page: {e}") from e
    raise LoadError("Too many redirects.")


def load_url(url, gemini=None):
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    final, ctype, data = fetch_url(url)
    path = urlparse(final).path.lower()
    if "pdf" in ctype or path.endswith(".pdf"):
        loaded = _load_pdf(data, gemini)
        loaded.kind = "web"
        loaded.title = os.path.basename(path) or final
        return final, loaded
    mime = ctype.split(";")[0].strip()
    # exact match: Office types also contain "xml" but are zip files
    markup = mime in ("", "text/html", "text/xml", "application/xml") or mime.endswith("+xml")
    if not (markup or mime.startswith("text/")):
        raise LoadError(f"Unsupported content type: {mime}. Download the file and upload it instead.")
    if markup:
        title, segs = html_to_segments(data, base_title=final)
    else:
        title, segs = final, [Segment(decode_text(data))]
    if not segs:
        raise LoadError("No readable text was found on that page (it may need JavaScript).")
    return final, Loaded("web", segs, title=title)


# ---------------------------------------------------------------- chunking
def chunk_segments(segments, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""])
    out = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        # A long table segment is split; every piece must still say which columns it holds.
        head = "\n".join(text.splitlines()[:2]) if text.startswith("Table: ") else ""
        for n, piece in enumerate(splitter.split_text(text)):
            piece = piece.strip()
            if piece:
                if head and n and not piece.startswith("Table: "):
                    piece = head + "\n" + piece
                out.append({"text": piece, "page": seg.page, "section": seg.section})
    return out
