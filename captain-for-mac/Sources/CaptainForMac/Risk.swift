import Foundation

// Hands plan H2: which acts need the person's yes first. Code decides, never
// the model — by the words on what the act lands on: a control's label, a
// menu command, the command a shortcut stands for, the button Return presses,
// the text of the dialog a button answers.
//
// Asking once too often costs a click; not asking can cost something that
// can't be taken back. So the lists lean toward asking.

enum Risk {
    /// Whole words, folded (no case, no accents). English first, then the same
    /// handful in German, French, Spanish, Italian and Croatian.
    static let words: Set<String> = [
        "send", "resend", "post", "repost", "publish", "tweet", "submit", "invite",
        "delete", "erase", "remove", "trash", "empty", "discard", "wipe", "format", "uninstall", "overwrite", "revert",
        "pay", "buy", "purchase", "checkout", "subscribe", "unsubscribe", "transfer", "wire", "donate", "withdraw", "redeem", "bid",
        "sign", "install", "allow", "grant", "authorize", "authorise", "approve", "accept", "agree", "confirm", "revoke",
        "merge", "deploy", "restart",
        // de
        "senden", "absenden", "loschen", "entfernen", "papierkorb", "entleeren", "bezahlen", "zahlen", "kaufen", "bestellen",
        "veroffentlichen", "posten", "installieren", "erlauben", "zulassen", "uberweisen", "unterschreiben", "signieren",
        // fr
        "envoyer", "supprimer", "effacer", "corbeille", "vider", "payer", "acheter", "commander", "publier", "installer",
        "autoriser", "virement", "transferer", "signer",
        // es
        "enviar", "eliminar", "borrar", "papelera", "vaciar", "pagar", "comprar", "publicar", "instalar", "permitir",
        "transferir", "firmar",
        // it
        "invia", "inviare", "elimina", "eliminare", "cancella", "cestino", "svuota", "paga", "pagare", "acquista", "compra",
        "pubblica", "installa", "consenti", "trasferisci", "firma",
        // hr
        "posalji", "izbrisi", "obrisi", "ukloni", "smece", "isprazni", "plati", "kupi", "objavi", "instaliraj", "dopusti",
        "dozvoli", "prenesi", "potpisi",
    ]

    /// Risky as a run of words, whatever the single words say.
    static let phrases: [[String]] = [
        ["dont", "save"], ["move", "to", "trash"], ["move", "to", "bin"], ["place", "order"], ["order", "now"],
        ["complete", "order"], ["check", "out"], ["book", "now"], ["shut", "down"], ["log", "out"], ["force", "quit"],
        ["close", "without", "saving"], ["discard", "changes"], ["update", "now"],
    ]

    /// Runs of words that hold a risky word and aren't: taken out before the words are checked.
    static let harmless: [[String]] = [
        ["sign", "in"], ["sign", "up"], ["sign", "on"], ["sign", "out"], ["send", "to", "back"], ["send", "backward"],
        ["send", "backwards"],
    ]

    /// The words that make a Return in a text field something that goes out.
    static let outgoing: Set<String> = [
        "send", "post", "publish", "tweet", "submit", "pay", "buy", "purchase", "checkout", "subscribe", "transfer", "donate",
        "sign", "bid", "reply", "comment",
        "senden", "absenden", "posten", "bezahlen", "kaufen", "envoyer", "publier", "payer", "acheter", "enviar", "publicar",
        "pagar", "comprar", "invia", "pubblica", "paga", "acquista", "posalji", "objavi", "plati", "kupi",
    ]

    /// More words that matter in the text of a dialog ("…can't be undone").
    static let dialogWords: Set<String> = ["replace", "permanently", "undone", "lose", "lost", "irreversible", "forever"]

    /// A button that backs out of a dialog.
    static let backingOut: Set<String> = [
        "cancel", "no", "back", "close", "later", "keep", "skip", "help", "abbrechen", "annuler", "cancelar", "annulla", "odustani",
    ]

    static func tokens(_ s: String) -> [String] {
        let folded = s.folding(options: [.caseInsensitive, .diacriticInsensitive], locale: nil)
            .replacingOccurrences(of: "'", with: "").replacingOccurrences(of: "’", with: "")
        return folded.split { !$0.isLetter }.map(String.init)
    }

    private static func has(_ t: [String], _ run: [String]) -> Int? {
        guard run.count <= t.count else { return nil }
        for i in 0...(t.count - run.count) where Array(t[i..<(i + run.count)]) == run { return i }
        return nil
    }

    private static func negated(_ t: [String]) -> Bool {
        guard let first = t.first else { return false }
        return ["dont", "never", "not"].contains(first) || (first == "do" && t.dropFirst().first == "not")
    }

    /// The risky word in a label, or nil. "Don't Allow" isn't one; "Don't Save" is.
    static func hit(_ label: String, extra: Set<String> = []) -> String? {
        var t = tokens(String(label.prefix(4000)))
        guard !t.isEmpty else { return nil }
        for p in phrases where has(t, p) != nil { return p.joined(separator: " ") }
        if negated(t) { return nil }
        for h in harmless { while let i = has(t, h) { t.removeSubrange(i..<(i + h.count)) } }
        return t.first { words.contains($0) || extra.contains($0) }
    }

    /// Would Return in a text field beside this control send something out?
    static func sends(_ label: String) -> Bool {
        let t = tokens(String(label.prefix(200)))
        if negated(t) { return false }
        return t.contains { outgoing.contains($0) }
    }

    static func backsOut(_ label: String) -> Bool {
        let t = tokens(label)
        guard let first = t.first else { return true }       // a button with no words: the close box
        return negated(t) || backingOut.contains(first) || (first == "not" && t.dropFirst().first == "now")
    }

    /// Files that run something when opened.
    static let runnable: Set<String> = [
        "app", "pkg", "mpkg", "dmg", "command", "terminal", "tool", "workflow", "action", "scpt", "scptd", "applescript",
        "jar", "sh", "zsh", "bash", "py", "rb", "pl", "shortcut", "prefpane", "mobileconfig", "kext", "plugin", "osax",
        "inetloc", "webloc", "fileloc", "url",
    ]

    /// Apps where Return in the text box sends what was typed.
    static let chatApps: Set<String> = [
        "com.apple.MobileSMS", "com.tinyspeck.slackmacgap", "net.whatsapp.WhatsApp", "ru.keepcoder.Telegram",
        "org.telegram.desktop", "org.whispersystems.signal-desktop", "com.hnc.Discord", "com.microsoft.teams",
        "com.microsoft.teams2", "com.facebook.archon", "com.viber.osx", "us.zoom.xos", "com.skype.skype",
    ]
}
