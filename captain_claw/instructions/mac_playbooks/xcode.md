---
name: Xcode
bundle: com.apple.dt.Xcode
---
A very large window: use find for what you need rather than look at all of it.
- Navigator at the left (keys cmd+1 files … cmd+5 issues, cmd+9 reports; cmd+0 hides it), editor in the middle, inspectors at the right (cmd+option+0), debug area below (cmd+shift+y).
- Open a file or a symbol: cmd+shift+o, type its name, return.
- Build cmd+b · run cmd+r · stop cmd+. · test cmd+u · clean cmd+shift+k · find in the project cmd+shift+f.
- What went wrong: the issue navigator (cmd+5) lists errors and warnings; the report navigator (cmd+9) has the whole build log. Wait for "Build Succeeded" or "Build Failed" in the bar at the top before reading.
- The scheme and the device to run on are pop-ups in the toolbar.
- Typing code here is slow and auto-completion changes what you type. If you have the project's files, change them with your own tools and let Xcode reload; for a small change, clipboard then cmd+v.
- Signing, accounts and certificates are the person's: never change them.
