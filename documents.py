import base64
import io
import re
from pathlib import Path

from fpdf import FPDF
from PIL import Image, ImageEnhance, ImageOps
from pypdf import PdfReader

from database import Notice, new_id


def inspect_file(name, data, rx=False):
    if not data or len(data) > 8_000_000:
        raise Notice("Choose a non-empty file up to 8 MB.")
    try:
        if name.lower().endswith(".pdf") and not rx:
            pdf = PdfReader(io.BytesIO(data))
            if pdf.is_encrypted or len(pdf.pages) > 40:
                raise Notice("Choose an unlocked PDF of up to 40 pages.")
            text = "\n".join(
                (page.extract_text() or "")[:12000] for page in pdf.pages
            ).strip()
            return text[:24000], None
        with Image.open(io.BytesIO(data)) as img:
            if (
                img.format not in ("JPEG", "PNG", "WEBP")
                or img.width * img.height > 18000000
            ):
                raise Notice("Use a JPG, PNG or WebP image up to 18 megapixels.")
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((2048, 2048))
            if rx:
                img = ImageEnhance.Sharpness(ImageOps.autocontrast(img)).enhance(1.35)
            output = io.BytesIO()
            img.save(output, "JPEG", quality=90)
            return "", output.getvalue()
    except Notice:
        raise
    except Exception:
        raise Notice("This file could not be read. Try another copy.") from None


def record(name, data, text, summary, stamp, kind):
    entry = dict(
        id=new_id(),
        name=name[:120],
        size_bytes=len(data),
        raw_text=text[:24000],
        summary=summary[:10000],
        file_type=Path(name).suffix.lower()[1:],
        record_type=kind,
        uploaded_at=stamp,
        has_file=len(data) <= 600000,
    )
    if entry["has_file"]:
        entry["file_data_b64"] = base64.b64encode(data).decode()
    return entry


class Report(FPDF):
    def header(self):
        self.image(
            str(Path(__file__).parent / "assets" / "MediChat logo.png"),
            x=16,
            y=10,
            w=11,
        )
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(16, 83, 83)
        self.set_xy(30, 10)
        self.cell(0, 11, "MediChat   /   " + self.title)
        self.set_xy(16, 26)
        self.set_font("Helvetica", "", 9)
        self.cell(
            0,
            5,
            self.author + "    |    Personal notes for discussion with a clinician",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.ln(5)

    def footer(self):
        self.set_y(-16)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(75, 96, 100)
        self.cell(
            0,
            6,
            f"Confidential   /   AI content may be incorrect. Verify with a clinician.                         Page {self.page_no()}",
        )


def pdf(title, stamp, sections):
    report = Report()
    report.set_title(title)
    report.set_author(stamp)
    report.set_margins(16, 15, 16)
    report.set_auto_page_break(True, 22)
    report.add_page()
    for label, body, picture in sections:
        if report.will_page_break(24):
            report.add_page()
        for text, bold in ((label, True), (body, False)):
            report.set_text_color(*((14, 108, 102) if bold else (30, 55, 68)))
            report.set_font("Helvetica", "B" if bold else "", 11)
            clean = (
                re.sub(r"\*\*", "", str(text))
                .replace("’", "'")
                .replace("–", "-")
                .replace("·", "-")
            )
            report.multi_cell(
                0,
                6,
                clean.encode("latin1", "replace").decode("latin1"),
                new_x="LMARGIN",
                new_y="NEXT",
            )
        if picture:
            report.image(io.BytesIO(picture), w=85, h=58, keep_aspect_ratio=True)
        report.ln(4)
    return bytes(report.output())
