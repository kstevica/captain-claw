import AppKit

// Hands plan H2: the question to the person — "Let <agent> use Mail?", "<agent>
// wants to press Send". A small window of this app, above everything, that
// doesn't take the keyboard (what the person is typing can't answer it by
// accident) and that only a click of the real mouse answers: a click made by a
// program, or a press asked of the button from outside, does nothing.

/// Whose hand made an event.
enum RealInput {
    /// Not something this app made (its own keys and clicks carry a mark).
    static func notOurs(_ e: NSEvent) -> Bool {
        guard let cg = e.cgEvent else { return true }
        return cg.getIntegerValueField(.eventSourceUserData) != Synth.mark
    }

    /// From the mouse or keyboard itself, just now: no program made it.
    static func hardware(_ e: NSEvent?) -> Bool {
        guard let e, let cg = e.cgEvent else { return false }
        if cg.getIntegerValueField(.eventSourceUserData) == Synth.mark { return false }
        if cg.getIntegerValueField(.eventSourceUnixProcessID) != 0 { return false }
        return ProcessInfo.processInfo.systemUptime - e.timestamp < 1.5
    }

    /// A click of the real mouse, the event being handled right now.
    static var click: Bool {
        guard let e = NSApp.currentEvent, e.type == .leftMouseUp || e.type == .leftMouseDown else { return false }
        return hardware(e)
    }
}

final class AskWindow: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

final class AnswerButton: NSButton {
    var answer = ""
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

@MainActor
final class PanelAsker: NSObject, Asker {
    private var window: AskWindow?
    private var waiting: CheckedContinuation<String?, Never>?
    private var timer: Timer?
    private(set) var buttons: [String: AnswerButton] = [:]
    /// Presses that didn't come from the real mouse (the self-test reads it).
    private(set) var turnedAway = 0

    func ask(_ r: AskRequest) async -> String? {
        finish(nil)
        build(r)
        Speaker.shared.question(r)
        return await withCheckedContinuation { c in
            waiting = c
            timer = Timer.scheduledTimer(withTimeInterval: r.timeout, repeats: false) { [weak self] _ in
                MainActor.assumeIsolated { self?.finish(nil) }
            }
        }
    }

    func cancel() { finish(nil) }

    private func finish(_ answer: String?) {
        timer?.invalidate()
        timer = nil
        if window != nil { Speaker.shared.questionOver() }
        window?.orderOut(nil)
        window = nil
        buttons = [:]
        let c = waiting
        waiting = nil
        c?.resume(returning: answer)
    }

    @objc private func pressed(_ sender: AnswerButton) {
        // Only the person's own click counts.
        guard RealInput.click else {
            turnedAway += 1
            return
        }
        finish(sender.answer)
    }

    /// Where a button is on screen (top-left points), for the self-test.
    func point(of answer: String) -> CGPoint? {
        guard let b = buttons[answer], let w = b.window, let top = NSScreen.screens.first?.frame.height else { return nil }
        let r = w.convertToScreen(b.convert(b.bounds, to: nil))
        return CGPoint(x: r.midX, y: top - r.midY)
    }

    private func build(_ r: AskRequest) {
        let width: CGFloat = r.answers.count > 3 ? 500 : 440
        let title = NSTextField(wrappingLabelWithString: r.title)
        title.font = .systemFont(ofSize: 14, weight: .semibold)
        let detail = NSTextField(wrappingLabelWithString: r.says)
        detail.font = .systemFont(ofSize: 12)
        detail.textColor = .secondaryLabelColor
        let hint = NSTextField(labelWithString: "Only a click of your own mouse answers this.")
        hint.font = .systemFont(ofSize: 10)
        hint.textColor = .tertiaryLabelColor
        let icon = NSImageView(image: NSImage(systemSymbolName: r.kind == .yes ? "hand.raised.fill" : "hand.point.up.left.fill",
                                              accessibilityDescription: nil) ?? NSImage())
        icon.symbolConfiguration = .init(pointSize: 22, weight: .regular)
        icon.contentTintColor = r.kind == .yes ? .systemOrange : .controlAccentColor

        let row = NSStackView()
        row.orientation = .horizontal
        row.spacing = 8
        let gap = NSView()
        gap.setContentHuggingPriority(.defaultLow, for: .horizontal)
        row.addArrangedSubview(gap)
        for a in r.answers {
            let b = AnswerButton(title: a.title, target: self, action: #selector(pressed(_:)))
            b.answer = a.id
            b.bezelStyle = .rounded
            b.refusesFirstResponder = true
            buttons[a.id] = b
            row.addArrangedSubview(b)
        }

        // The hint has a line of its own: beside the buttons there was no room for all of it.
        let text = NSStackView(views: [title, detail, hint])
        text.orientation = .vertical
        text.alignment = .leading
        text.spacing = 6
        let head = NSStackView(views: [icon, text])
        head.orientation = .horizontal
        head.alignment = .top
        head.spacing = 12
        let all = NSStackView(views: [head, row])
        all.orientation = .vertical
        all.alignment = .leading
        all.spacing = 14
        all.edgeInsets = NSEdgeInsets(top: 16, left: 16, bottom: 14, right: 16)
        all.translatesAutoresizingMaskIntoConstraints = false

        let back = NSVisualEffectView()
        back.material = .hudWindow
        back.state = .active
        back.wantsLayer = true
        back.layer?.cornerRadius = 12
        back.layer?.masksToBounds = true
        back.addSubview(all)
        NSLayoutConstraint.activate([
            all.leadingAnchor.constraint(equalTo: back.leadingAnchor), all.trailingAnchor.constraint(equalTo: back.trailingAnchor),
            all.topAnchor.constraint(equalTo: back.topAnchor), all.bottomAnchor.constraint(equalTo: back.bottomAnchor),
            all.widthAnchor.constraint(equalToConstant: width), row.widthAnchor.constraint(equalToConstant: width - 32),
            title.widthAnchor.constraint(lessThanOrEqualToConstant: width - 80),
            detail.widthAnchor.constraint(lessThanOrEqualToConstant: width - 80),
        ])

        let w = AskWindow(contentRect: NSRect(x: 0, y: 0, width: width, height: 120),
                          styleMask: [.nonactivatingPanel, .borderless, .fullSizeContentView], backing: .buffered, defer: false)
        w.isOpaque = false
        w.backgroundColor = .clear
        w.hasShadow = true
        w.level = .statusBar
        w.hidesOnDeactivate = false
        w.isReleasedWhenClosed = false
        w.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        w.contentView = back
        back.layoutSubtreeIfNeeded()
        let size = back.fittingSize
        // On the screen the pointer is on, under its top edge.
        let mouse = NSEvent.mouseLocation
        let screen = NSScreen.screens.first { $0.frame.contains(mouse) } ?? NSScreen.main
        let vf = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1200, height: 800)
        w.setFrame(NSRect(x: vf.midX - size.width / 2, y: vf.maxY - size.height - 70, width: size.width, height: size.height), display: true)
        w.orderFrontRegardless()
        window = w
    }
}
