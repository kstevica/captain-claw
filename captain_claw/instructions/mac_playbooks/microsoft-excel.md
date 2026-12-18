---
name: Microsoft Excel
bundle: com.microsoft.Excel
aliases: Excel
after_copied: escape
cell_box: name box
---
Spreadsheets. A new blank workbook: keys cmd+n (the gallery it starts with needs no press). Sheets are tabs at the bottom.
- Cells are never in look or find: "nothing matches" says nothing about the cells. What shows: the Name Box, the formula bar (what the selected cell holds), the tab ("Selected, Sheet1, Used range: A1 to B6").
- To read cells, or check what you put in: Name Box A1:B6, return, then copied gives them (rows as lines, tabs between cells).
- Go to a cell by its name before you type, every time: set_text in the Name Box, then return (another sheet: Sheet3!A1, 'My sheet'!A1). Pressing the grid doesn't pick the cell you mean.
- Type, then keys return (down) or tab (right): until then what you typed is not in it yet. It shows no change and is in the cell: never type it again.
- Many cells: never one by one. clipboard them (rows as lines, a tab between cells), go to the first cell so it alone is selected (a paste into a range is cut or asks), cmd+v. Or make the .xlsx, put_file it, open it with with_app='Microsoft Excel'.
- New sheet shift+f11 (left of the one you are on). Change a cell without replacing it: ctrl+u. A formula starts with "=".
- Fill down cmd+d · right cmd+r · sum of the cells above cmd+shift+t · table cmd+t · filters cmd+shift+f.
- Save cmd+s. Another kind (CSV, PDF): File > Save As…, the File Format pop-up; "On My Mac" gives a folder.
- A big sheet: save a copy into the Captain folder and get_file it.
