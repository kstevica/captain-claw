// Colours and styles: Windows' light or dark app mode, the Mac panel's purple for Captain's own marks. The styles
// are XAML in a string, loaded once: triggers (hover, pressed, off) say it shorter than code does.

using System.Windows;
using System.Windows.Controls;
using System.Windows.Markup;
using System.Windows.Media;
using Microsoft.Win32;

namespace CaptainForWindows;

static class Theme
{
    public static readonly bool Dark = ReadDark();

    static bool ReadDark()
    {
        try
        {
            using var k = Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize");
            return k?.GetValue("AppsUseLightTheme") is int v && v == 0;
        }
        catch { return false; }
    }

    /// Windows 11's own look (WPF's Fluent theme) for the standard controls — tabs, lists, check boxes, menus —
    /// in the app's light or dark; Captain's own (the styles below) are set on each control and keep theirs.
    public static void Use(Application app)
    {
#pragma warning disable WPF0001   // ThemeMode is new in WPF and marked for evaluation
        app.ThemeMode = Dark ? ThemeMode.Dark : ThemeMode.Light;
#pragma warning restore WPF0001
    }

    /// A window's title bar in the app's light or dark (DWMWA_USE_IMMERSIVE_DARK_MODE).
    public static void TitleBar(Window w)
    {
        w.SourceInitialized += (_, _) =>
        {
            var on = Dark ? 1 : 0;
            DwmSetWindowAttribute(new System.Windows.Interop.WindowInteropHelper(w).Handle, 20, ref on, 4);
        };
    }

    [System.Runtime.InteropServices.DllImport("dwmapi.dll")]
    static extern int DwmSetWindowAttribute(IntPtr h, int attr, ref int v, int size);

    static SolidColorBrush B(string hex)
    {
        var b = new SolidColorBrush((Color)ColorConverter.ConvertFromString(hex));
        b.Freeze();
        return b;
    }

    public static readonly SolidColorBrush
        Bg = B(Dark ? "#202024" : "#F6F6F8"),
        Card = B(Dark ? "#2A2A30" : "#FFFFFF"),
        Line = B(Dark ? "#3B3B43" : "#E1E1E7"),
        Text = B(Dark ? "#F1F1F4" : "#1C1C21"),
        Sub = B(Dark ? "#A3A3AE" : "#686874"),
        Hover = B(Dark ? "#34343B" : "#EDEDF2"),
        Press = B(Dark ? "#3E3E46" : "#E2E2EA"),
        Accent = B("#8C73FF"),
        AccentDeep = B("#7457F0"),
        AccentSoft = B(Dark ? "#3A3357" : "#EEEAFF"),
        Bubble = B(Dark ? "#3A3357" : "#EEEAFF"),
        Error = B(Dark ? "#FF7B7B" : "#C42B1C"),
        Warn = B(Dark ? "#F0B35A" : "#9A5B00"),
        Good = B(Dark ? "#6CCB7F" : "#107C10"),
        Code = B(Dark ? "#26262B" : "#F0F0F4");

    public static readonly FontFamily Font = new("Segoe UI Variable Text, Segoe UI");
    public static readonly FontFamily Mono = new("Cascadia Mono, Consolas");

    static string Hex(SolidColorBrush b) => b.Color.ToString();

    static ResourceDictionary? _styles;

    public static ResourceDictionary Styles => _styles ??= (ResourceDictionary)XamlReader.Parse($$"""
        <ResourceDictionary xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
                            xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml">
          <Style x:Key="Flat" TargetType="Button">
            <Setter Property="Foreground" Value="{{Hex(Text)}}"/>
            <Setter Property="Background" Value="Transparent"/>
            <Setter Property="BorderBrush" Value="{{Hex(Line)}}"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="Padding" Value="10,4"/>
            <Setter Property="Cursor" Value="Hand"/>
            <Setter Property="FocusVisualStyle" Value="{x:Null}"/>
            <Setter Property="Template">
              <Setter.Value>
                <ControlTemplate TargetType="Button">
                  <Border x:Name="b" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}"
                          BorderThickness="{TemplateBinding BorderThickness}" CornerRadius="6" Padding="{TemplateBinding Padding}">
                    <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                  </Border>
                  <ControlTemplate.Triggers>
                    <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="b" Property="Background" Value="{{Hex(Hover)}}"/></Trigger>
                    <Trigger Property="IsPressed" Value="True"><Setter TargetName="b" Property="Background" Value="{{Hex(Press)}}"/></Trigger>
                    <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="b" Property="BorderBrush" Value="{{Hex(Accent)}}"/></Trigger>
                    <Trigger Property="IsEnabled" Value="False"><Setter TargetName="b" Property="Opacity" Value="0.45"/></Trigger>
                  </ControlTemplate.Triggers>
                </ControlTemplate>
              </Setter.Value>
            </Setter>
          </Style>
          <Style x:Key="Bare" TargetType="Button" BasedOn="{StaticResource Flat}">
            <Setter Property="BorderThickness" Value="0"/>
            <Setter Property="Padding" Value="6,3"/>
          </Style>
          <Style x:Key="Primary" TargetType="Button" BasedOn="{StaticResource Flat}">
            <Setter Property="Foreground" Value="White"/>
            <Setter Property="Background" Value="{{Hex(Accent)}}"/>
            <Setter Property="BorderThickness" Value="0"/>
            <Setter Property="Padding" Value="14,5"/>
            <Setter Property="Template">
              <Setter.Value>
                <ControlTemplate TargetType="Button">
                  <Border x:Name="b" Background="{TemplateBinding Background}" CornerRadius="6" Padding="{TemplateBinding Padding}">
                    <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                  </Border>
                  <ControlTemplate.Triggers>
                    <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="b" Property="Background" Value="{{Hex(AccentDeep)}}"/></Trigger>
                    <Trigger Property="IsEnabled" Value="False"><Setter TargetName="b" Property="Opacity" Value="0.5"/></Trigger>
                  </ControlTemplate.Triggers>
                </ControlTemplate>
              </Setter.Value>
            </Setter>
          </Style>
          <Style x:Key="Chip" TargetType="ToggleButton">
            <Setter Property="Foreground" Value="{{Hex(Text)}}"/>
            <Setter Property="Cursor" Value="Hand"/>
            <Setter Property="FocusVisualStyle" Value="{x:Null}"/>
            <Setter Property="Margin" Value="0,0,6,6"/>
            <Setter Property="Template">
              <Setter.Value>
                <ControlTemplate TargetType="ToggleButton">
                  <Border x:Name="b" Background="Transparent" BorderBrush="{{Hex(Line)}}" BorderThickness="1" CornerRadius="10" Padding="8,2">
                    <ContentPresenter VerticalAlignment="Center"/>
                  </Border>
                  <ControlTemplate.Triggers>
                    <Trigger Property="IsChecked" Value="True">
                      <Setter TargetName="b" Property="Background" Value="{{Hex(AccentSoft)}}"/>
                      <Setter TargetName="b" Property="BorderBrush" Value="{{Hex(Accent)}}"/>
                    </Trigger>
                    <Trigger Property="IsChecked" Value="False"><Setter TargetName="b" Property="Opacity" Value="0.5"/></Trigger>
                  </ControlTemplate.Triggers>
                </ControlTemplate>
              </Setter.Value>
            </Setter>
          </Style>
          <Style x:Key="Box" TargetType="TextBox">
            <Setter Property="Foreground" Value="{{Hex(Text)}}"/>
            <Setter Property="Background" Value="{{Hex(Card)}}"/>
            <Setter Property="CaretBrush" Value="{{Hex(Text)}}"/>
            <Setter Property="BorderBrush" Value="{{Hex(Line)}}"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="Padding" Value="6,5"/>
            <Setter Property="Template">
              <Setter.Value>
                <ControlTemplate TargetType="TextBox">
                  <Border x:Name="b" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}"
                          BorderThickness="{TemplateBinding BorderThickness}" CornerRadius="8">
                    <ScrollViewer x:Name="PART_ContentHost" Margin="{TemplateBinding Padding}" VerticalScrollBarVisibility="Auto"/>
                  </Border>
                  <ControlTemplate.Triggers>
                    <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="b" Property="BorderBrush" Value="{{Hex(Accent)}}"/></Trigger>
                  </ControlTemplate.Triggers>
                </ControlTemplate>
              </Setter.Value>
            </Setter>
          </Style>
        </ResourceDictionary>
        """);

    public static Style Style(string key) => (Style)Styles[key];

    public static TextBlock T(string text, double size, Brush? brush = null, FontWeight? weight = null, bool wrap = true) => new()
    {
        Text = text, FontSize = size, Foreground = brush ?? Text, FontWeight = weight ?? FontWeights.Normal, FontFamily = Font,
        TextWrapping = wrap ? TextWrapping.Wrap : TextWrapping.NoWrap, TextTrimming = wrap ? TextTrimming.None : TextTrimming.CharacterEllipsis,
    };

    public static Button Btn(object content, Action click, string style = "Flat", string? tip = null)
    {
        var b = new Button { Content = content, Style = Style(style), ToolTip = tip, FontFamily = Font };
        b.Click += (_, _) => click();
        return b;
    }

    /// A small turning arc: something is on its way.
    public static FrameworkElement Spinner(double size = 14)
    {
        var arc = new System.Windows.Shapes.Path
        {
            Data = Geometry.Parse("M 7,1 A 6,6 0 1 1 1,7"), Stroke = Accent, StrokeThickness = 2,
            Width = 14, Height = 14, Stretch = Stretch.None, RenderTransformOrigin = new Point(0.5, 0.5),
        };
        var turn = new RotateTransform();
        arc.RenderTransform = turn;
        turn.BeginAnimation(RotateTransform.AngleProperty, new System.Windows.Media.Animation.DoubleAnimation(0, 360,
            new Duration(TimeSpan.FromSeconds(0.9))) { RepeatBehavior = System.Windows.Media.Animation.RepeatBehavior.Forever });
        return new Viewbox { Width = size, Height = size, Child = arc, VerticalAlignment = VerticalAlignment.Center };
    }

    /// Captain's mark: a purple disc with a C.
    public static FrameworkElement Mark(double size = 18) => new Border
    {
        Width = size, Height = size, CornerRadius = new CornerRadius(size / 2), Background = Accent,
        Child = new TextBlock
        {
            Text = "C", Foreground = Brushes.White, FontWeight = FontWeights.Bold, FontSize = size * 0.6, FontFamily = Font,
            HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Center,
        },
    };
}
