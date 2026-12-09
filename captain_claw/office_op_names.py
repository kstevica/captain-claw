"""Names the Office tools list in their parameter schemas.

The docx, xlsx and pptx tools build their schemas when their classes are
defined, at every agent's startup. Kept in ``docx_ops`` / ``xlsx_ops`` /
``pptx_ops``, these names pulled python-docx, python-pptx, openpyxl,
xlsxwriter and numpy into every agent with them. Here they cost nothing; the
helper modules import them back under their old names.
"""

DOCX_OPS = ("replace", "delete", "insert", "insert_paragraphs", "format", "set_style", "comment")

XLSX_OPS = ("set", "fill", "clear", "append_rows", "insert_rows", "delete_rows", "insert_columns", "delete_columns",
            "format", "width", "height", "freeze", "merge", "unmerge", "filter", "add_sheet", "rename_sheet",
            "delete_sheet", "move_sheet", "define_name", "delete_name", "add_table", "add_chart", "comment",
            "recalculate")

PPTX_OPS = ("set_text", "replace", "format", "add_slide", "duplicate_slide", "delete_slide", "move_slide",
            "hide_slide", "set_notes", "add_text", "add_image", "set_image", "add_table", "set_table", "add_chart",
            "set_chart", "place", "delete_shape", "set_alt", "set_theme")

PPTX_POSITIONS = ("full", "left", "right", "top", "bottom", "center",
                  "top-left", "top-right", "bottom-left", "bottom-right")
