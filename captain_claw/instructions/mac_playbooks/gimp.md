---
name: GIMP
bundle: org.gimp.gimp
aliases: GNU Image Manipulation Program, Gimp 3, GIMP 2.10
---
Picture editing. GIMP draws its window by itself: the outline is thin, so use the menus, keys, and shots with at=[x, y].
- Find any command: keys /, type its name, return. (The picture must be in focus, not a text field.)
- Save writes GIMP's own XCF. A PNG or JPG is written with File > Export As… (cmd+shift+e): the ending of the name decides the kind. File > Overwrite … writes over the original: use another name instead.
- Select the right layer in the Layers panel first. A command that is grey often means a group, a locked layer, or an indexed picture (Image > Mode > RGB).
- Resize: Image > Scale Image… · cut to the selection: Image > Crop to Selection · turn: Image > Transform > ….
- No see-through background? Layer > Transparency > Add Alpha Channel first.
- One-letter tools: r rectangle select · f free select · u fuzzy select · p paintbrush · n pencil · t text · o colour picker. The tool's options are in their own panel.
- Nothing selected means the whole layer; after a selection, painting works only inside it. None: cmd+shift+a · all cmd+a · invert cmd+i.
- Fit the window cmd+shift+j · undo cmd+z.
- A floating layer after pasting: make it a new layer, or anchor it, before going on.
- Get it out: export into the Captain folder, then get_file.
- Closing asks about unsaved changes even after an export: the XCF is meant. Ask the person when it is their picture.
