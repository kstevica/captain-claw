// Apps and windows no answer can open to an agent (the Mac's NeverList, for Windows: requirements 4 and 5). Each is
// known by its program file, and where one program shows many things (Explorer, the shell), by its window too:
// never by a title alone.

namespace Captain.Core.Hands;

/// What is known of a window before an agent touches it.
public sealed record WindowFacts(string Exe, string Name, string ClassName = "", string Title = "", string Address = "");

public static class NeverList
{
    /// Password managers.
    public static readonly HashSet<string> Passwords = new(StringComparer.OrdinalIgnoreCase)
    {
        "1password.exe", "bitwarden.exe", "keepass.exe", "keepassxc.exe", "dashlane.exe", "dashlaneplugin.exe", "lastpass.exe",
        "enpass.exe", "keeperpasswordmanager.exe", "keeper.exe", "nordpass.exe", "proton pass.exe", "protonpass.exe",
        "roboform.exe", "robotaskbaricon.exe", "pwsafe.exe", "stickypassword.exe", "passwarden.exe", "credwiz.exe",
    };

    /// Windows' own prompts (sign-in, UAC, Windows Hello), its lock screen, Settings and Windows Security.
    public static readonly HashSet<string> System = new(StringComparer.OrdinalIgnoreCase)
    {
        "systemsettings.exe", "consent.exe", "credentialuibroker.exe", "logonui.exe", "lockapp.exe", "sechealthui.exe",
        "securityhealthtray.exe", "securityhealthhost.exe", "useraccountcontrolsettings.exe", "msiexec.exe", "regedit.exe",
        "windowsdefender.exe", "smartscreen.exe", "secureassessmentbrowser.exe", "fodhelper.exe",
        "bioenrollmenthost.exe", "microsoft.aad.brokerplugin.exe",
    };

    /// This app: the development build's program, and the one build.ps1 ships.
    public static readonly HashSet<string> Captain = new(StringComparer.OrdinalIgnoreCase) { "captainforwindows.exe", "captain for windows.exe" };

    /// Apps that run commands: there, nothing asks again before each command. Asked for with their own words,
    /// switched off together in Settings, and never used for a task that didn't start at the PC.
    public static readonly HashSet<string> Terminals = new(StringComparer.OrdinalIgnoreCase)
    {
        "cmd.exe", "powershell.exe", "pwsh.exe", "powershell_ise.exe", "windowsterminal.exe", "wt.exe", "openconsole.exe",
        "conhost.exe", "wsl.exe", "wslhost.exe", "bash.exe", "mintty.exe", "git-bash.exe", "alacritty.exe", "wezterm-gui.exe",
        "tabby.exe", "hyper.exe", "putty.exe", "kitty.exe", "mobaxterm.exe", "termius.exe", "windowsterminalpreview.exe",
        // Places that take a command line: Task Scheduler and the other consoles, Task Manager's "Run new task",
        // Start and its search, PowerToys Run.
        "mmc.exe", "taskmgr.exe", "searchhost.exe", "searchapp.exe", "startmenuexperiencehost.exe",
        "powertoys.powerlauncher.exe",
    };

    /// Control Panel's pages that hold sign-ins, keys or the PC's defences (shown in Explorer's window).
    public static readonly string[] SecurityPages =
    {
        "credential manager", "user accounts", "windows defender firewall", "windows firewall", "bitlocker",
        "security and maintenance", "windows tools", "administrative tools", "device encryption", "windows security",
        "family options", "parental controls",
    };

    static bool IsExplorerFolder(WindowFacts w) =>
        w.Exe.Equals("explorer.exe", StringComparison.OrdinalIgnoreCase) && w.ClassName == "CabinetWClass";

    /// The Run dialog (Win+R): a command line of Explorer's.
    public static bool IsRunDialog(WindowFacts w) =>
        w.Exe.Equals("explorer.exe", StringComparison.OrdinalIgnoreCase) && w.ClassName == "#32770"
        && Risk.Fold(w.Title) is "run" or "ausfuhren" or "executer" or "ejecutar" or "esegui" or "pokreni";

    /// A Control Panel page in Explorer's window that is one of the security pages. Its address says so (the
    /// address bar reads "Control Panel › …"), not only its title.
    public static bool IsSecurityPage(WindowFacts w)
    {
        if (!IsExplorerFolder(w)) return false;
        var address = Risk.Fold(w.Address);
        if (!address.Contains("control panel") && !address.Contains("systemsteuerung") && !address.Contains("upravljacka ploca"))
            return false;
        var title = Risk.Fold(w.Title);
        return SecurityPages.Any(p => address.Contains(p) || title.Contains(p));
    }

    /// Does this window run commands (a terminal, the Run dialog, Start's search)?
    public static bool RunsCommands(WindowFacts w) => Terminals.Contains(w.Exe) || IsRunDialog(w);

    /// Why this app or window is never an agent's to use (null: it can be asked for).
    public static string? Why(WindowFacts w, bool terminalsOn)
    {
        var name = string.IsNullOrWhiteSpace(w.Name) ? "That app" : w.Name;
        if (Passwords.Contains(w.Exe)) return $"{name} keeps passwords: an agent never reads or works it.";
        if (System.Contains(w.Exe))
        {
            return w.Exe.Equals("systemsettings.exe", StringComparison.OrdinalIgnoreCase)
                ? "Settings is the person's to change: an agent never works it."
                : $"{name} is Windows asking the person something or guarding the PC: only the person works it.";
        }
        if (IsSecurityPage(w)) return "That Control Panel page holds sign-ins or the PC's defences: an agent never works it.";
        if (Captain.Contains(w.Exe)) return $"{name} is where the person answers their agents: an agent never works it.";
        if (RunsCommands(w) && !terminalsOn)
            return $"{name} runs commands, and the person has such apps switched off for agents (Captain for Windows › Settings › Hands).";
        return null;
    }
}
