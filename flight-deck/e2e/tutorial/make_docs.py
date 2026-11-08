"""The fictional Northwind Advisory documents Chapters 9 and 10 give the Tender Writer.

    uv run python make_docs.py OUT_DIR

Writes three small documents, made here so no binary lives in the repo:

- ``Northwind writing guide.docx``: tone, structure, fees, things to ask first, references, a glossary;
- ``Northwind day rates 2026.xlsx``: two sheets (day rates, volume discounts);
- ``Tender process.pdf``: the steps from go/no-go to submission, on two pages.

Each section is long enough for an onboarding exam to ask about (Chapter 10).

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
from reportlab.platypus import ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer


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
    d.add_paragraph(
        "Evaluators read dozens of responses in a week. Use the client's own terms from the tender, "
        "spell out an abbreviation the first time it appears, and write numbers as digits.")

    d.add_heading("Structure of a response", 1)
    for line in [
        "Open with a one-page executive summary: the client's problem, our approach, the fee, the team.",
        "Then approach, plan, team, references and fee, in that order.",
        "Every requirement in the tender gets an answer, under the tender's own numbering.",
        "Close with the named contact: Maya Novak, maya@northwind.example.com.",
    ]:
        d.add_paragraph(line, style="List Number")
    d.add_paragraph(
        "Keep within the tender's page limit. When it sets none, aim for 20 pages plus appendices. "
        "CVs go in an appendix, one page each.")

    d.add_heading("Fees", 1)
    for line in [
        "Build every fee from the day-rate sheet, in whole days.",
        "Apply the volume discount to the total days, but never to the partner's days.",
        "Round the fee down to the nearest €500.",
        "Quote a fixed fee, unless the tender asks for time and materials: then give day rates and a cap.",
        "Travel is charged at cost, capped at 5% of the fee.",
    ]:
        d.add_paragraph(line, style="List Bullet")
    d.add_paragraph(
        "Show the days per role in a table in the fee section, so the evaluator can check the sum: each role's "
        "days times its day rate, less the discount, rounded down.")

    d.add_heading("Ask first", 1)
    for line in [
        "Ask Maya before quoting a fee over €50,000.",
        "Ask Maya before naming a client as a reference: some references are confidential.",
        "Never promise a start date before the partner has signed off the resourcing.",
    ]:
        d.add_paragraph(line, style="List Bullet")
    d.add_paragraph(
        "Ask by message, with the tender's name, the question and what you suggest. If Maya is away, "
        "ask the partner, Jonas Berg. If no answer comes before the questions deadline, leave the point open "
        "and flag it in the draft.")

    d.add_heading("References", 1)
    d.add_paragraph(
        "Give three references, each from the last five years and each with a named contact who has agreed to "
        "be called. For a public tender, prefer public-sector references. Describe each in three sentences: the "
        "client's problem, what we did, and what changed. Never name a client in a dispute with us. "
        "The reference contacts are in the tender folder; check each is still in post before you name them.")

    d.add_heading("Cover letter template", 1)
    d.add_paragraph(
        "One page at most, addressed to the buyer's named contact when the tender gives one. Maya signs every "
        "cover letter herself; leave her signature block as it is.")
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
        ("Change request", "A written change of scope and fee, signed by both sides before the work starts."),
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
        ("Partner", 1850, "Sign-off and steering only. At most two days a month on one engagement."),
        ("Senior consultant", 1350, "Leads the day-to-day work. One on every engagement over 40 days."),
        ("Consultant", 1050, "Most of the analysis and writing."),
        ("Analyst", 750, "Research and first drafts. Never client-facing alone."),
        ("Data specialist", 1200, "Route and cost modelling. Booked in blocks of at least five days."),
    ]:
        ws.append(row)
    ws2 = wb.create_sheet("Volume discounts")
    ws2.append(["Days booked", "Discount", "Notes"])
    for row in [
        ("Up to 20", "0%", "Most short reviews and health checks."),
        ("21 to 60", "5%", "On all days but the partner's, counted across the whole engagement."),
        ("61 or more", "8%", "On all days but the partner's. Maya signs it off before it is quoted."),
        ("Framework call-off", "10%", "Only under a framework we have won. The framework's own rates come first."),
    ]:
        ws2.append(row)
    for sheet in (ws, ws2):
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for col, width in zip("ABC", (22, 16, 60)):
            sheet.column_dimensions[col].width = width
    wb.save(path)


def tender_process(path: str) -> None:
    styles = getSampleStyleSheet()
    steps = [
        ("Go/no-go", "Within two working days of a tender appearing. Maya decides, with the partner if the fee could "
         "pass €50,000. We bid when we have a reference in the same sector and the team is free."),
        ("Questions", "Send our questions to the buyer before the questions deadline. Keep a log of every answer, "
         "including the ones the buyer gives to other bidders."),
        ("First draft", "The writer drafts the response from our writing guide, with the day-rate sheet for the fee. "
         "The first draft is due five working days before submission."),
        ("Red team", "Three working days before submission, a colleague reads it as the client would and scores it "
         "against the tender's own criteria. The writer answers every comment."),
        ("Sign-off", "The partner signs off the fee and the team two working days before submission. Nothing about "
         "the fee changes after sign-off without the partner."),
        ("Submission", "Submit through the buyer's portal at least one day early. Save the receipt in the tender "
         "folder and tell Maya it is in."),
    ]
    item = lambda n, name, text: ListItem(Paragraph(f"<b>{name}.</b> {text}", styles["Normal"]), value=n)
    story = [
        Paragraph("Northwind Advisory: tender process", styles["Title"]),
        Paragraph("From the first look at a tender to the receipt after submission.", styles["Normal"]),
        Spacer(1, 12),
        ListFlowable([item(i + 1, *s) for i, s in enumerate(steps[:3])], bulletType="1"),
        PageBreak(),
        ListFlowable([item(i + 4, *s) for i, s in enumerate(steps[3:])], bulletType="1", start=4),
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
