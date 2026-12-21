// What the agent is doing, in the panel: lines from a run's events, and the one line for now ("Scout is
// thinking"). Port of ActivityLog.swift, the same story the web chat tells.

using System.Globalization;

namespace Captain.Core;

public sealed class RunLog
{
    public enum Kind { Words, Step, Note, Said }

    public sealed class Line
    {
        public int Id;
        public Kind Kind;
        public string Text = "";
        public int Times = 1;   // the same step several times in a row is one line
    }

    public readonly List<Line> Lines = new();
    /// What is happening now, without the dots.
    public string Now;
    /// Tool calls: what the agent only wrote is never counted as a step.
    public int Steps;

    static readonly Dictionary<string, string> Tools = new()
    {
        ["mac"] = "Working on your PC", ["web_search"] = "Searching the web", ["web_fetch"] = "Reading a web page",
        ["web_get"] = "Reading a web page", ["read"] = "Reading a file", ["write"] = "Writing a file", ["edit"] = "Editing a file",
        ["vfs"] = "Looking through your files", ["image_vision"] = "Looking at the picture", ["image_ocr"] = "Reading text in a picture",
        ["ocr_image"] = "Reading text in a picture", ["pdf_extract"] = "Reading a PDF", ["docx_extract"] = "Reading a document",
        ["xlsx_extract"] = "Reading a spreadsheet", ["xlsx"] = "Building a spreadsheet", ["docx"] = "Writing a document",
        ["browser"] = "Browsing the web", ["shell"] = "Running a command", ["ask_user"] = "Waiting for your answer",
        ["insights"] = "Checking its notes", ["datastore"] = "Checking its tables",
    };

    public static string ToolWords(string tool) => Tools.TryGetValue(tool, out var w) ? w : "Using " + tool.Replace('_', ' ');

    /// "Calling LLM (model) · 51,689 ctx tokens…": the model was asked. With ⚡ in front its answer has begun.
    static (bool Is, bool Writing) Model(string text)
    {
        var writing = text.Length > 0 && text[0] == '\u26A1';
        var bare = new string(text.SkipWhile(ch => !char.IsLetter(ch)).ToArray());
        return (bare.StartsWith("Calling LLM", StringComparison.Ordinal), writing);
    }

    static bool Plain(string text, string tool) => text.Length == 0 || text == $"Running: {tool}" || text == $"Using {tool}";

    public RunLog(IReadOnlyList<RunEvent> events, string agent)
    {
        var who = agent.Length == 0 ? "Captain" : agent;
        Now = $"Sent — waiting for {who}";
        for (var i = 0; i < events.Count; i++)
        {
            var e = events[i];
            var text = (e.text ?? "").Trim();
            if (e.kind == "said")
            {
                if (text.Length > 0) Lines.Add(new Line { Id = i, Kind = Kind.Said, Text = text });
                continue;
            }
            var model = Model(text);
            if (model.Is) { Now = model.Writing ? $"{who} is writing" : $"{who} is thinking"; continue; }
            if (text.StartsWith("thinking", StringComparison.OrdinalIgnoreCase)) { Now = $"{who} is thinking"; continue; }
            if (e.kind == "activity")
            {
                var tool = e.tool ?? "";
                var said = Plain(text, tool) ? ToolWords(tool) : text;
                Steps++;
                Now = $"{who} is on it";
                if (Lines.Count > 0 && Lines[^1].Kind == Kind.Step && Lines[^1].Text == said) Lines[^1].Times++;
                else Lines.Add(new Line { Id = i, Kind = Kind.Step, Text = said });
            }
            else if (e.narration == true)
            {
                Lines.Add(new Line { Id = i, Kind = Kind.Words, Text = text });
                Now = $"{who} is on it";
            }
            else if (text.Length > 0)
            {
                Lines.Add(new Line { Id = i, Kind = Kind.Note, Text = text });
                if (text.StartsWith("Sent to", StringComparison.Ordinal)) Now = $"{who} is thinking";
                if (text.StartsWith("Stopping", StringComparison.Ordinal)) Now = "Stopping";
            }
        }
    }

    /// For the folded line once it is over.
    public string Summary => Steps == 0 ? "No steps recorded" : $"Worked through {Steps} step{(Steps == 1 ? "" : "s")}";

    /// "42s", "3m 05s".
    public static string Time(TimeSpan t)
    {
        var s = Math.Max(0, (int)t.TotalSeconds);
        return s < 60 ? $"{s}s" : $"{s / 60}m {s % 60:00}s";
    }

    /// A run as text, for the clipboard: what was asked, every line with how far into the run it came, the answer.
    /// Nothing is shortened or folded.
    public static string Text(string asked, IReadOnlyList<RunEvent> events, IReadOnlyList<DateTimeOffset> times,
        DateTimeOffset startedAt, string agent, string about, string answer, string? receipt, string? error, bool running,
        DateTimeOffset now)
    {
        var who = agent.Length == 0 ? "Captain" : agent;
        string At(int i)
        {
            if (i >= times.Count) return "     ";
            var s = Math.Max(0, (int)(times[i] - startedAt).TotalSeconds);
            return $"{s / 60,2}:{s % 60:00}";
        }
        static string Laid(string text) => text.Replace("\r\n", "\n").Replace("\n", "\n       ");
        var o = new List<string> { "Captain for Windows: log of a run", $"Agent: {who}" };
        if (about.Length > 0) o.Add($"About: {about}");
        o.Add("Started: " + startedAt.LocalDateTime.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture));
        if (running) o.Add($"Still running after {Time(now - startedAt)}");
        else if (times.Count > 0) o.Add($"Last line after {Time(times[^1] - startedAt)}");
        o.Add("");
        o.Add("Asked: " + Laid(asked.Trim()));
        o.Add("");
        for (var i = 0; i < events.Count; i++)
        {
            var e = events[i];
            var text = (e.text ?? "").Trim();
            string line;
            if (e.kind == "said")
            {
                if (text.Length == 0) continue;
                line = $"You added: {text}";
            }
            else if (e.kind == "activity")
            {
                var tool = e.tool ?? "";
                var label = ToolWords(tool);
                line = Plain(text, tool) ? (tool.Length == 0 ? label : $"{label} ({tool})") : text;
            }
            else if (e.narration == true) line = $"{who}: {text}";
            else
            {
                if (text.Length == 0) continue;
                line = text;
            }
            o.Add($"{At(i)}  {Laid(line)}");
        }
        if (events.Count == 0) o.Add("(no lines came)");
        o.Add("");
        var said = answer.Trim();
        o.Add(said.Length == 0 ? (running ? "No answer yet." : "No answer.") : (running ? "Answer so far:\n" : "Answer:\n") + said);
        if (!string.IsNullOrEmpty(receipt)) o.Add($"\nOn this PC, by Captain's count: {receipt}");
        if (!string.IsNullOrEmpty(error)) o.Add($"\nProblem: {error}");
        return string.Join("\n", o) + "\n";
    }
}

/// A run being followed: what the deck has said of it so far (Captain.apply).
public sealed class RunFollow
{
    public string ClipId = "";
    public string Asked = "";
    public readonly List<RunEvent> Events = new();
    public readonly List<DateTimeOffset> Times = new();
    public int Next;
    public string Live = "";
    public string Answer = "";
    public Receipt? Receipt;
    public string? Error;
    public List<RunFile> Files = new();
    public string Status = "starting";
    public bool Done;
    public List<string> Unsaid = new();
    public DateTimeOffset StartedAt = DateTimeOffset.Now;
    public bool StopAsked;

    public void Apply(RunState r, DateTimeOffset now)
    {
        if (r.events is { Count: > 0 })
        {
            Events.AddRange(r.events);
            Times.AddRange(Enumerable.Repeat(now, r.events.Count));
        }
        Next = r.next;
        Live = r.live ?? "";
        if (r.result != null) Answer = r.result;
        if (r.mac != null) Receipt = r.mac;
        if (r.error != null) Error = r.error;
        if (r.files != null) Files = r.files.Where(f => !Ask.SentFiles.Contains(f.path)).ToList();
        Status = r.status;
        Done = r.done;
        if (r.unsaid != null) Unsaid = r.unsaid;
    }
}
