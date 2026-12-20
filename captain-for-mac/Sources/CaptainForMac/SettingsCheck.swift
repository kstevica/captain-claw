import AppKit
import SwiftUI

// A check of the Settings window off the screen (debug builds only): every page is laid out at the window's
// usual size and at its least, has to leave the window that size, and a picture of each is written to look at.
// Nothing the person set is changed: the one switch turned for a picture is put back as it was.
//
//   CaptainForMac --settings-picture <folder>

@MainActor
enum SettingsCheck {
    static func run(_ args: [String]) {
        guard let i = args.firstIndex(of: "--settings-picture"), i + 1 < args.count else {
            FileHandle.standardError.write(Data("--settings-picture <folder>\n".utf8))
            exit(2)
        }
        let folder = URL(fileURLWithPath: args[i + 1])
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let captain = Captain.shared
        let window = NSWindow(contentRect: NSRect(origin: .zero, size: SettingsSize.usual), styleMask: [.borderless], backing: .buffered, defer: false)
        window.backgroundColor = .windowBackgroundColor
        func fill() {
            let host = NSHostingController(rootView: SettingsView().environmentObject(captain).environmentObject(Prefs.shared))
            host.sizingOptions = []
            window.contentViewController = host
        }
        fill()

        func spin(_ seconds: TimeInterval) {
            let until = Date().addingTimeInterval(seconds)
            while Date() < until { RunLoop.main.run(mode: .default, before: Date().addingTimeInterval(0.02)) }
        }
        var failed: [[String: String]] = []
        var passed = 0
        func check(_ name: String, _ ok: Bool, _ note: String = "") {
            if ok { passed += 1 } else { failed.append(["check": name, "note": note]) }
        }
        func picture(_ name: String, _ page: SettingsPage, _ size: NSSize) {
            window.setContentSize(size)
            captain.settingsTab = page.rawValue
            spin(0.5)
            let got = window.frame.size
            check("\(name): the window is the size it was given", got == size, "\(got)")
            guard let view = window.contentView, let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else {
                check("\(name): a picture could be made", false)
                return
            }
            view.cacheDisplay(in: view.bounds, to: rep)
            if let png = rep.representation(using: .png, properties: [:]) {
                try? png.write(to: folder.appendingPathComponent("\(name).png"))
            }
        }

        let store = HandsStore.shared
        let was = store.on
        for page in SettingsPage.allCases {
            picture(page.rawValue, page, SettingsSize.usual)
        }
        // The least the window can be, on the pages with the most on them.
        for page in [SettingsPage.overview, .voice, .hands, .live] {
            picture(page.rawValue + "-least", page, SettingsSize.least)
        }
        // The agent pages with agents let in, and every long explanation open.
        store.on = true
        MoreAbout.beginOpen = true
        fill()
        for page in [SettingsPage.overview, .hands, .turbo, .liveView, .away, .voice] {
            picture(page.rawValue + "-open", page, SettingsSize.usual)
        }
        MoreAbout.beginOpen = false
        store.on = was
        // Each service's own words about its key.
        let service = Prefs.shared.streamService
        for s in StreamService.allCases where s != service {
            Prefs.shared.streamService = s
            picture("live-\(s.rawValue)", .live, SettingsSize.usual)
        }
        Prefs.shared.streamService = service
        // Every text size that can be chosen, on the pages with the most on them.
        let size = Prefs.shared.textSize
        for s in [12.0, 13.0, 15.0, 17.0] {
            Prefs.shared.textSize = s
            for page in [SettingsPage.overview, .hands, .voice, .live, .general] {
                picture("\(page.rawValue)-text\(Int(s))", page, SettingsSize.usual)
            }
        }
        picture("overview-text17-least", .overview, SettingsSize.least)
        Prefs.shared.textSize = size
        check("the switches turned for the pictures are as they were",
              store.on == was && Prefs.shared.streamService == service && Prefs.shared.textSize == size)

        let report: [String: Any] = ["ok": failed.isEmpty, "passed": passed, "failed": failed, "folder": folder.path]
        let data = (try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])) ?? Data()
        FileHandle.standardOutput.write(data + Data("\n".utf8))
        exit(failed.isEmpty ? 0 : 1)
    }
}
