---
name: Microsoft Excel
bundle: com.microsoft.Excel
aliases: Excel
---
Spreadsheets. Started on its own it shows a gallery: select "Blank Workbook" and press Create. Sheets are tabs at the bottom.
- The grid is huge: never look with all. Go to a cell by its name before you type, every time: keys ctrl+g (type B12, return), or set_text in the Name Box, then return. Pressing the grid doesn't pick the cell you mean.
- Sheets: shift+f11 adds one (to the left of the sheet you are on). To go to a sheet, type its name and a cell in the Name Box, then return: Sheet3!A1 (a name with spaces in quotes: 'My sheet'!A1). The tab that is on reads "Selected, Sheet3" in the outline: find Selected to check.
- Type into the selected cell, then keys return (goes down) or tab (goes right): until then the cell is only being edited and what you typed is not in it yet. The formula bar shows what the cell really holds.
- Change a cell without replacing it: ctrl+u. A formula starts with "=".
- Fill down cmd+d · fill right cmd+r · sum of the cells above: cmd+shift+t · whole column ctrl+space · whole row shift+space.
- Table of the data cmd+t · filters cmd+shift+f.
- Save cmd+s. Another kind (CSV, PDF): File > Save As…, the File Format pop-up; a cloud place may be offered first — "On My Mac" gives a folder.
- Many cells: never one by one. clipboard them (rows as lines, a tab between cells), go to the first cell, cmd+v. Or make the .csv/.xlsx, put_file it, open it with with_app='Microsoft Excel'.
- To read a big sheet, save a copy into the Captain folder and get_file it.
