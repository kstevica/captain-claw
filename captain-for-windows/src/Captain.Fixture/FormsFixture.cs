// The Win32 fixture: WinForms' controls are the system's own (BUTTON, EDIT, SysListView32, COMBOBOX), and the
// menu bar is a real Win32 menu, so UI Automation sees what it sees in Notepad or regedit.

using System.Drawing;
using System.Runtime.InteropServices;
using System.Windows.Forms;

namespace Captain.Fixture;

sealed class FormsFixture : Form
{
    const int BumpId = 1001;

    [DllImport("user32.dll")] static extern IntPtr CreateMenu();
    [DllImport("user32.dll")] static extern IntPtr CreatePopupMenu();
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern bool AppendMenu(IntPtr menu, uint flags, IntPtr id, string text);
    [DllImport("user32.dll")] static extern bool SetMenu(IntPtr hwnd, IntPtr menu);

    readonly State _state;

    protected override bool ShowWithoutActivation => true;

    public FormsFixture(State state, int x, int y)
    {
        _state = state;
        Text = "Captain fixture (forms)";
        StartPosition = FormStartPosition.Manual;
        AutoScaleMode = AutoScaleMode.Dpi;
        Location = new Point(x, y);
        ClientSize = new Size(500, 430);

        var button = new Button { Name = "button", Text = "Press me", Location = new Point(12, 12), Size = new Size(120, 30) };
        button.Click += (_, _) => _state.Bump("button");

        var check = new CheckBox { Name = "check", Text = "Allow", Location = new Point(150, 16), AutoSize = true };
        check.CheckedChanged += (_, _) => _state.Set("check", check.Checked);

        var pointerOnly = new PointerOnly { Name = "pointer-only", Location = new Point(260, 12), Size = new Size(120, 30) };
        pointerOnly.MouseDown += (_, _) => _state.Bump("pointerOnly");

        var field = new TextBox { Name = "field", Location = new Point(12, 56), Size = new Size(260, 26), AccessibleName = "Message" };
        field.TextChanged += (_, _) => _state.Set("field", field.Text);

        var popup = new ComboBox { Name = "popup", DropDownStyle = ComboBoxStyle.DropDownList, Location = new Point(290, 56), Size = new Size(120, 26), AccessibleName = "Choice" };
        popup.Items.AddRange(new object[] { "One", "Two", "Three" });
        popup.SelectedIndex = 0;
        popup.SelectedIndexChanged += (_, _) => _state.Set("popup", popup.SelectedItem?.ToString() ?? "");

        var textView = new TextBox { Name = "textview", Multiline = true, Location = new Point(12, 92), Size = new Size(470, 70), AccessibleName = "Notes" };
        textView.TextChanged += (_, _) => _state.Set("textView", textView.Text);

        var table = new ListView { Name = "table", View = View.Details, FullRowSelect = true, MultiSelect = false, HideSelection = false,
            Location = new Point(12, 172), Size = new Size(470, 240), AccessibleName = "Rows" };
        table.Columns.Add("Row", 200);
        table.Columns.Add("Size", 120);
        for (var i = 0; i < 40; i++) table.Items.Add(new ListViewItem(new[] { $"Row {i}", $"{i * 3} KB" }));
        table.SelectedIndexChanged += (_, _) => { if (table.SelectedIndices.Count > 0) _state.Set("selectedRow", table.SelectedIndices[0]); };

        Controls.AddRange(new Control[] { button, check, pointerOnly, field, popup, textView, table });
        ActiveControl = field;

        Load += (_, _) =>
        {
            var bar = CreateMenu();
            var sub = CreatePopupMenu();
            AppendMenu(sub, 0, BumpId, "&Bump\tCtrl+Shift+B");
            AppendMenu(bar, 0x10 /* MF_POPUP */, sub, "&Fixture");
            SetMenu(Handle, bar);
            _state.Set("popup", "One");
            _state.Set("selectedRow", -1);
            _state.Set("hwnd", (long)Handle);
            _state.Set("fieldHwnd", (long)field.Handle);
            _state.Set("buttonHwnd", (long)button.Handle);
            _state.Set("textviewHwnd", (long)textView.Handle);
            _state.Set("ready", true);
        };
    }

    protected override void WndProc(ref Message m)
    {
        if (m.Msg == 0x0111 /* WM_COMMAND */ && (m.WParam.ToInt64() & 0xFFFF) == BumpId && m.LParam == IntPtr.Zero)
        {
            _state.Bump("menu");
            return;
        }
        base.WndProc(ref m);
    }

    protected override bool ProcessCmdKey(ref Message msg, Keys keyData)
    {
        if (keyData == (Keys.Control | Keys.Shift | Keys.B)) { _state.Bump("menu"); return true; }
        return base.ProcessCmdKey(ref msg, keyData);
    }

    /// Looks like a button and says it is one, but takes no press: only a real click works it.
    sealed class PointerOnly : Panel
    {
        public PointerOnly()
        {
            AccessibleRole = AccessibleRole.PushButton;
            AccessibleName = "Pointer only";
            BorderStyle = BorderStyle.FixedSingle;
            BackColor = SystemColors.ControlLight;
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            base.OnPaint(e);
            TextRenderer.DrawText(e.Graphics, "Pointer only", Font, ClientRectangle, ForeColor,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);
        }
    }
}
