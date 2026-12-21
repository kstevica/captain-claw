// Where a file drop begins: a small window of Captain's own, put beside the window the files go to. The button goes
// down on it and it hands the files to Windows' own drag (OLE, as Explorer does), as a copy, never a move; the
// pointer then carries them over and lets go. Whether the app took them is what the drag says when it ends.
//
// It lives on a thread of its own with its own message loop: OLE's drag runs a loop of its own on that thread until
// the button comes up.

using System.Drawing;
using System.Runtime.InteropServices;
using System.Windows.Forms;

namespace Captain.Windows.Hands;

public sealed class FileDropSource
{
    public static readonly FileDropSource Shared = new();

    sealed class Pad : Form
    {
        public string[] Files = Array.Empty<string>();
        public volatile bool Began;
        public TaskCompletionSource<DragDropEffects>? Ended;

        public Pad()
        {
            FormBorderStyle = FormBorderStyle.None;
            ShowInTaskbar = false;
            TopMost = true;
            StartPosition = FormStartPosition.Manual;
            BackColor = Color.FromArgb(0x2B, 0x59, 0xC3);
            AllowDrop = false;
            DoubleBuffered = true;
        }

        protected override bool ShowWithoutActivation => true;

        protected override CreateParams CreateParams
        {
            get
            {
                var p = base.CreateParams;
                p.ExStyle |= 0x08000000 /* WS_EX_NOACTIVATE */ | 0x00000080 /* WS_EX_TOOLWINDOW */ | 0x00000008 /* WS_EX_TOPMOST */;
                return p;
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            var g = e.Graphics;
            g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
            var w = ClientSize.Width;
            var h = ClientSize.Height;
            // A sheet with a folded corner, and how many files it stands for.
            var sheet = new Rectangle(w / 4, h / 6, w / 2, h * 2 / 3);
            var fold = sheet.Width / 3;
            using var white = new SolidBrush(Color.White);
            g.FillPolygon(white, new[]
            {
                new Point(sheet.Left, sheet.Top), new Point(sheet.Right - fold, sheet.Top), new Point(sheet.Right, sheet.Top + fold),
                new Point(sheet.Right, sheet.Bottom), new Point(sheet.Left, sheet.Bottom),
            });
            if (Files.Length > 1)
            {
                using var font = new Font("Segoe UI", Math.Max(6, h / 7f), FontStyle.Bold, GraphicsUnit.Pixel);
                using var ink = new SolidBrush(BackColor);
                var s = Files.Length.ToString();
                var size = g.MeasureString(s, font);
                g.DrawString(s, font, ink, sheet.Left + (sheet.Width - size.Width) / 2, sheet.Top + (sheet.Height - size.Height) / 2 + fold / 3f);
            }
        }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            if (e.Button != MouseButtons.Left || Began || Files.Length == 0) return;
            Began = true;
            var data = new DataObject(DataFormats.FileDrop, Files);
            DragDropEffects took;
            try { took = DoDragDrop(data, DragDropEffects.Copy); }
            catch { took = DragDropEffects.None; }
            Ended?.TrySetResult(took);
        }
    }

    Thread? _thread;
    Pad? _pad;
    readonly object _lock = new();

    Pad Make()
    {
        lock (_lock)
        {
            if (_pad != null) return _pad;
            var ready = new ManualResetEventSlim();
            _thread = new Thread(() =>
            {
                Application.OleRequired();
                _pad = new Pad();
                _ = _pad.Handle;
                ready.Set();
                Application.Run();
            }) { IsBackground = true, Name = "Captain file drop" };
            _thread.SetApartmentState(ApartmentState.STA);
            _thread.Start();
            ready.Wait(3000);
            return _pad ?? throw new InvalidOperationException("The file drop window couldn't be made.");
        }
    }

    [DllImport("user32.dll")] static extern bool SetWindowPos(IntPtr hwnd, IntPtr after, int x, int y, int cx, int cy, uint flags);
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr hwnd, int cmd);

    /// The window, *side* pixels square, centred on *at*, holding *files*.
    public void Show(string[] files, Native.POINT at, int side)
    {
        var pad = Make();
        pad.Invoke(() =>
        {
            pad.Files = files;
            pad.Began = false;
            pad.Ended = new TaskCompletionSource<DragDropEffects>(TaskCreationOptions.RunContinuationsAsynchronously);
            pad.Opacity = 1;
            pad.Invalidate();
            // Pixels, as they are: the window isn't sized by WinForms' own idea of the screen's scale.
            SetWindowPos(pad.Handle, new IntPtr(-1) /* HWND_TOPMOST */, at.X - side / 2, at.Y - side / 2, side, side, 0x0010 /* SWP_NOACTIVATE */);
            ShowWindow(pad.Handle, 4 /* SW_SHOWNOACTIVATE */);
            SetWindowPos(pad.Handle, new IntPtr(-1), at.X - side / 2, at.Y - side / 2, side, side, 0x0010 | 0x0040 /* SWP_SHOWWINDOW */);
        });
    }

    /// Did the button going down on it start the drag?
    public bool Began => _pad?.Began == true;

    /// The handle of the window (what is under the pointer as the drag begins).
    public IntPtr Handle => _pad?.IsHandleCreated == true ? _pad.Handle : IntPtr.Zero;

    /// Out of sight while the files are carried (the drag goes on without it).
    public void Fade()
    {
        var pad = _pad;
        if (pad == null) return;
        try { pad.BeginInvoke(() => pad.Opacity = 0); } catch { }
    }

    /// What the app the files were let go over did with them: Copy when it took them, None when it didn't; null when
    /// the drag hasn't ended within *seconds*.
    public async Task<DragDropEffects?> End(double seconds)
    {
        var ended = _pad?.Ended;
        if (ended == null) return null;
        var first = await Task.WhenAny(ended.Task, Task.Delay(TimeSpan.FromSeconds(seconds)));
        return first == ended.Task ? ended.Task.Result : null;
    }

    public void Hide()
    {
        var pad = _pad;
        if (pad == null) return;
        try { pad.BeginInvoke(() => { pad.Hide(); pad.Files = Array.Empty<string>(); }); } catch { }
    }
}
