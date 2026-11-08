"""The fictional Northwind Advisory documents Chapter 9 gives the Tender Writer.

    uv run python make_docs.py OUT_DIR

Writes three small documents, made here so no binary lives in the repo:

- ``Northwind writing guide.docx``: tone, structure, things to ask first, a glossary;
- ``Northwind day rates 2026.xlsx``: two sheets (day rates, volume discounts);
- ``Tender process.pdf``: the steps from go/no-go to submission.

All names, clients and figures are made up.
"""

from __future__ import annotations

import os
import sys

from docx import Document
from openpyxl import Workbook
from openpyxl.styles import Font
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer


def writing_guide(path: str) -> None:
    d = Document()
    d.add_heading("Northwind Advisory: how we write tenders", 0)
    d.add_paragraph("For everyone who writes or reviews a tender response. Last updated October 2026.")

    d.add_heading("Tone", 1)
    for line in [
        "Write in British English, in plain words. Short sentences, active voice.",
        "Speak to the client as \"you\" and to ourselves as \"we\". Never \"the Consultant\".",
        "No superlatives about ourselves (\"world-class\", \"leading\"). Show it with a reference instead.",
    ]:
        d.add_paragraph(line, style="List Bullet")

    d.add_heading("Structure of a response", 1)
    for line in [
        "Open with a one-page executive summary: the client's problem, our approach, the fee, the team.",
        "Then approach, plan, team, references and fee, in that order.",
        "Every requirement in the tender gets an answer, under the tender's own numbering.",
        "Close with the named contact: Maya Novak, maya@northwind.example.com.",
    ]:
        d.add_paragraph(line, style="List Number")

    d.add_heading("Ask first", 1)
    for line in [
        "Ask Maya before quoting a fee over €50,000.",
        "Ask Maya before naming a client as a reference: some references are confidential.",
        "Never promise a start date before the partner has signed off the resourcing.",
    ]:
        d.add_paragraph(line, style="List Bullet")

    d.add_heading("Cover letter template", 1)
    d.add_paragraph(
        "Dear [client team],\n\nThank you for the opportunity to respond to [tender name]. "
        "[One sentence on the client's problem.] [One sentence on our most relevant reference.]\n\n"
        "Our proposal sets out the approach, the team and a fixed fee of [fee].\n\n"
        "Kind regards,\nMaya Novak\nNorthwind Advisory")

    d.add_heading("Glossary", 1)
    t = d.add_table(rows=1, cols=2)
    t.style = "Light Grid Accent 1"
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Term", "What we mean"
    for term, meaning in [
        ("Go/no-go", "The decision, within two working days of a tender appearing, whether we bid."),
        ("Red team", "A colleague who reads the draft as the client would, three days before submission."),
        ("Fixed fee", "One price for the agreed scope; changes go through a change request."),
        ("Day rate", "What one consultant-day costs, from our day-rate sheet."),
    ]:
        row = t.add_row().cells
        row[0].text, row[1].text = term, meaning
    d.save(path)


def day_rates(path: str) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Day rates"
    ws.append(["Role", "Day rate (EUR)", "Notes"])
    for row in [
        ("Partner", 1850, "Sign-off and steering only"),
        ("Senior consultant", 1350, ""),
        ("Consultant", 1050, ""),
        ("Analyst", 750, ""),
        ("Data specialist", 1200, "Route and cost modelling"),
    ]:
        ws.append(row)
    ws2 = wb.create_sheet("Volume discounts")
    ws2.append(["Days booked", "Discount"])
    for row in [("Up to 20", "0%"), ("21 to 60", "5%"), ("61 or more", "8%")]:
        ws2.append(row)
    for sheet in (ws, ws2):
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for col, width in zip("ABC", (22, 16, 30)):
            sheet.column_dimensions[col].width = width
    wb.save(path)


def tender_process(path: str) -> None:
    styles = getSampleStyleSheet()
    steps = [
        ("Go/no-go", "Within two working days of a tender appearing. Maya decides, with the partner if the fee could pass €50,000."),
        ("Questions", "Send our questions to the buyer before the questions deadline. Keep a log of every answer."),
        ("First draft", "The writer drafts the response from our writing guide, with the day-rate sheet for the fee."),
        ("Red team", "Three working days before submission, a colleague reads it as the client would."),
        ("Sign-off", "The partner signs off the fee and the team two working days before submission."),
        ("Submission", "Submit through the buyer's portal at least one day early. Save the receipt in the tender folder."),
    ]
    story = [
        Paragraph("Northwind Advisory: tender process", styles["Title"]),
        Paragraph("From the first look at a tender to the receipt after submission.", styles["Normal"]),
        Spacer(1, 12),
        ListFlowable([ListItem(Paragraph(f"<b>{name}.</b> {text}", styles["Normal"])) for name, text in steps],
                     bulletType="1"),
        Spacer(1, 12),
        Paragraph("Deadlines are in the buyer's time zone. When in doubt, ask Maya.", styles["Italic"]),
    ]
    SimpleDocTemplate(path, pagesize=A4, title="Tender process").build(story)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    writing_guide(os.path.join(out, "Northwind writing guide.docx"))
    day_rates(os.path.join(out, "Northwind day rates 2026.xlsx"))
    tender_process(os.path.join(out, "Tender process.pdf"))
    print("wrote 3 documents to", out)
