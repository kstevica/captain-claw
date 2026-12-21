// An answer drawn from Markdown (Md.Blocks): a read-only rich text box, so it can be selected and copied.

using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Media;
using Captain.Core;

namespace CaptainForWindows;

static class MarkdownView
{
    public static RichTextBox Make(string text, double size, Brush? color = null)
    {
        var doc = new FlowDocument
        {
            FontFamily = Theme.Font, FontSize = size, Foreground = color ?? Theme.Text, PagePadding = new Thickness(0),
            TextAlignment = TextAlignment.Left,
        };
        foreach (var b in Md.Blocks(text)) doc.Blocks.Add(Block(b, size));
        return new RichTextBox
        {
            Document = doc, IsReadOnly = true, IsDocumentEnabled = true, BorderThickness = new Thickness(0),
            Background = Brushes.Transparent, Padding = new Thickness(0), Foreground = color ?? Theme.Text,
            VerticalScrollBarVisibility = ScrollBarVisibility.Disabled, FocusVisualStyle = null,
        };
    }

    static System.Windows.Documents.Block Block(Md.Block b, double size)
    {
        switch (b.Kind)
        {
            case Md.BlockKind.Heading:
                var h = Para(b.Text, size + (b.Level <= 1 ? 5 : b.Level == 2 ? 3 : 1));
                h.FontWeight = FontWeights.SemiBold;
                h.Margin = new Thickness(0, 6, 0, 4);
                return h;
            case Md.BlockKind.Item:
                var item = new Paragraph { Margin = new Thickness(b.Indent * 14, 1, 0, 1), TextIndent = 0 };
                item.Inlines.Add(new Run(b.Marker + " ") { Foreground = Theme.Sub });
                foreach (var i in Inlines(b.Text)) item.Inlines.Add(i);
                return item;
            case Md.BlockKind.Quote:
                var q = Para(b.Text, size);
                q.Foreground = Theme.Sub;
                q.BorderBrush = Theme.Line;
                q.BorderThickness = new Thickness(3, 0, 0, 0);
                q.Padding = new Thickness(8, 0, 0, 0);
                return q;
            case Md.BlockKind.Code:
                return new Paragraph(new Run(b.Text))
                {
                    FontFamily = Theme.Mono, FontSize = size - 1, Background = Theme.Code, Padding = new Thickness(8),
                    Margin = new Thickness(0, 4, 0, 4),
                };
            case Md.BlockKind.Rule:
                return new BlockUIContainer(new Border { Height = 1, Background = Theme.Line, Margin = new Thickness(0, 6, 0, 6) });
            default:
                return Para(b.Text, size);
        }
    }

    static Paragraph Para(string text, double size)
    {
        var p = new Paragraph { FontSize = size, Margin = new Thickness(0, 0, 0, 7) };
        foreach (var i in Inlines(text)) p.Inlines.Add(i);
        return p;
    }

    static IEnumerable<Inline> Inlines(string text)
    {
        foreach (var s in Md.Inline(text))
        {
            switch (s.Kind)
            {
                case Md.SpanKind.Bold: yield return new Bold(new Run(s.Text)); break;
                case Md.SpanKind.Italic: yield return new Italic(new Run(s.Text)); break;
                case Md.SpanKind.BoldItalic: yield return new Bold(new Italic(new Run(s.Text))); break;
                case Md.SpanKind.Code: yield return new Run(s.Text) { FontFamily = Theme.Mono, Background = Theme.Code }; break;
                case Md.SpanKind.Link:
                    var link = new Hyperlink(new Run(s.Text)) { Foreground = Theme.Accent, ToolTip = s.Url };
                    if (Uri.TryCreate(s.Url, UriKind.Absolute, out var u) && u.Scheme is "http" or "https")
                        link.Click += (_, _) => Brain.OpenUrl(u.ToString());
                    yield return link;
                    break;
                default:
                    // Line breaks inside a paragraph are kept.
                    var lines = s.Text.Split('\n');
                    for (var i = 0; i < lines.Length; i++)
                    {
                        if (i > 0) yield return new LineBreak();
                        if (lines[i].Length > 0) yield return new Run(lines[i]);
                    }
                    break;
            }
        }
    }
}
