// The person's recordings on the deck (the Mac's DeckClient recordings calls; flight_deck/browser_recordings.py keeps
// them, marked as a computer's, and lists this PC only its own).

using System.Text;
using System.Text.Json.Nodes;

namespace Captain.Core;

/// A value a recording asks for before it runs.
public sealed record RecordingAsk(string id, string label, string? was, List<string>? options);

/// One of the person's recordings, as the deck lists it.
public sealed record RecordingInfo(string id, string name, string? about, int steps, List<string>? apps, List<RecordingAsk>? asks,
    List<string>? asks_during, List<string>? agent_decides, int? runs, string? last_run_at, string? os);

public sealed record SavedRecording(string id, string name);

public sealed partial class DeckClient
{
    sealed record RecordingList(List<RecordingInfo> recordings);

    /// This PC's recordings, the newest first. (A deck from before PCs recorded lists every computer's: only those
    /// that say they are a PC's, or say nothing of where, are kept.)
    public async Task<List<RecordingInfo>> RecordingsAsync() =>
        Parse<RecordingList>(await Request(HttpMethod.Get, "/fd/clip/recordings?where=mac&os=windows", timeoutSeconds: 20)).recordings
            .Where(r => r.os is null or "windows").ToList();

    /// *payload*: Recording.Payload — name, about, where, os, steps.
    public async Task<SavedRecording> SaveRecordingAsync(JsonObject payload) =>
        Parse<SavedRecording>(await Request(HttpMethod.Post, "/fd/clip/recordings",
            new StringContent(payload.ToJsonString(), Encoding.UTF8, "application/json"), timeoutSeconds: 30));

    public async Task DeleteRecordingAsync(string id) =>
        await Request(HttpMethod.Post, $"/fd/clip/recordings/{Uri.EscapeDataString(id)}/delete", timeoutSeconds: 20);

    /// Hand a recording to an agent. *inputs*: this run's values for the steps that ask before it, by step id.
    /// *hands*: whether agents can use this PC right now (the agent is told, when they can't).
    public async Task<SendResult> RunRecordingAsync(string id, string agent, Dictionary<string, string> inputs, string note, string label,
        bool hands) =>
        Parse<SendResult>(await Request(HttpMethod.Post, $"/fd/clip/recordings/{Uri.EscapeDataString(id)}/run",
            JsonBody(new { agent, inputs, note, browser = label, hands }), timeoutSeconds: 60));
}
