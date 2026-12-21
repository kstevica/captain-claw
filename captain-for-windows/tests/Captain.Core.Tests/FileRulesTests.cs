using Captain.Core.Hands;
using Xunit;

namespace Captain.Core.Tests;

public class FileRulesTests
{
    // A made-up PC: none of these are read, only compared.
    static readonly FileRules.Places At = new(@"C:\Users\someone", @"C:\Windows",
        new[] { @"C:\Program Files", @"C:\Program Files (x86)", @"C:\ProgramData" }, @"C:\Users\someone\AppData\Local\Temp\");

    [Theory]
    [InlineData(@"C:\Users\someone\Documents\report.pdf")]
    [InlineData(@"C:\Users\someone\Downloads\Captain\notes.txt")]
    [InlineData(@"D:\Work\plan.docx")]
    [InlineData(@"C:\Users\someone\AppData\Local\Temp\made.png")]
    [InlineData(@"C:\Users\someone\Documents\keys.txt")]
    public void An_ordinary_file_may_be_handled(string path) => Assert.Null(FileRules.Why(path, At));

    [Theory]
    [InlineData(@"C:\Users\someone", "whole user folder")]
    [InlineData(@"C:\Users\someone\", "whole user folder")]
    [InlineData(@"C:\Users", "whole user folder")]
    [InlineData(@"C:\", "whole user folder")]
    [InlineData(@"C:\Users\someone\.ssh\config", "key or a sign-in")]
    [InlineData(@"C:\Users\someone\.SSH", "key or a sign-in")]
    [InlineData(@"C:\Users\someone\Documents\id_ed25519", "key or a sign-in")]
    [InlineData(@"C:\Users\someone\Documents\server.pem", "key or a sign-in")]
    [InlineData(@"C:\Users\someone\Documents\vault.kdbx", "key or a sign-in")]
    [InlineData(@"C:\Users\someone\code\.env", "key or a sign-in")]
    [InlineData(@"C:\Users\someone\code\.env.local", "key or a sign-in")]
    [InlineData(@"C:\Users\someone\_netrc", "key or a sign-in")]
    [InlineData(@"C:\Users\someone\AppData\Roaming\App\settings.json", "AppData")]
    [InlineData(@"C:\Users\someone\AppData\Local\Google\Chrome\User Data\Default\History", "AppData")]
    [InlineData(@"C:\Users\someone\AppData", "AppData")]
    [InlineData(@"C:\Windows\System32\drivers\etc\hosts", "Windows or to an installed program")]
    [InlineData(@"C:\Program Files\App\app.dll", "Windows or to an installed program")]
    [InlineData(@"C:\ProgramData\App\state.db", "Windows or to an installed program")]
    [InlineData(@"D:\$Recycle.Bin\S-1\x.txt", "belongs to Windows")]
    public void What_never_leaves(string path, string why) => Assert.Contains(why, FileRules.Why(path, At));

    [Fact]
    public void A_key_file_is_small()
    {
        Assert.Contains("key or a sign-in", FileRules.Why(@"D:\Work\server.key", At, 1700));
        Assert.Contains("key or a sign-in", FileRules.Why(@"D:\Work\server.key", At));
        // A talk of many megabytes is a Keynote file.
        Assert.Null(FileRules.Why(@"D:\Work\talk.key", At, 12 * 1024 * 1024));
    }

    [Fact]
    public void The_folder_files_pass_through_is_never_a_place_they_never_leave()
    {
        Assert.Null(FileRules.BadFolder(@"C:\Users\someone\Downloads\Captain", At));
        Assert.Null(FileRules.BadFolder(@"D:\Shared", At));
        Assert.Contains("user folder", FileRules.BadFolder(@"C:\Users\someone", At));
        Assert.Contains("user folder", FileRules.BadFolder(@"C:\Users", At));
        Assert.Contains("never passed", FileRules.BadFolder(@"C:\Users\someone\AppData\Roaming\Box", At));
        Assert.Contains("never passed", FileRules.BadFolder(@"C:\Users\someone\.ssh", At));
        Assert.Contains("never passed", FileRules.BadFolder(@"C:\Program Files\Captain", At));
    }

    [Theory]
    [InlineData("../../.report:final.txt", "reportfinal.txt")]
    [InlineData(@"C:\Users\x\plan.pdf", "plan.pdf")]
    [InlineData("CON.txt", "_CON.txt")]
    [InlineData("nul", "_nul")]
    [InlineData("...", "file")]
    [InlineData("", "file")]
    [InlineData("a\u0001b?.txt", "ab.txt")]
    [InlineData("name. ", "name")]
    [InlineData("  .hidden  ", "hidden")]
    public void A_name_is_made_safe(string raw, string safe) => Assert.Equal(safe, FileRules.SafeName(raw));

    [Fact]
    public void A_long_name_is_cut()
    {
        var name = FileRules.SafeName(new string('a', 300) + ".txt");
        Assert.Equal(154, name.Length);
        Assert.EndsWith(".txt", name);
    }

    [Fact]
    public void Nothing_there_is_written_over()
    {
        var dir = Path.Combine(Path.GetTempPath(), "captain-files-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            Assert.Equal(Path.Combine(dir, "a.txt"), FileRules.Unused("a.txt", dir));
            File.WriteAllText(Path.Combine(dir, "a.txt"), "1");
            Assert.Equal(Path.Combine(dir, "a 2.txt"), FileRules.Unused("a.txt", dir));
            File.WriteAllText(Path.Combine(dir, "a 2.txt"), "2");
            Directory.CreateDirectory(Path.Combine(dir, "a 3.txt"));
            Assert.Equal(Path.Combine(dir, "a 4.txt"), FileRules.Unused("a.txt", dir));
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void Sizes_read_plainly()
    {
        Assert.Equal("10 bytes", FileRules.Size(10));
        Assert.Equal("2 KB", FileRules.Size(2048));
        Assert.Equal("1.5 MB", FileRules.Size(1536 * 1024));
    }
}
