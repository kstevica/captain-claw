import CoreAudio
import Foundation

// Where this Mac's sound goes. Through speakers the microphone hears Captain's
// own voice; in headphones it doesn't. Captain listens while it talks only
// when macOS says the sound is in the person's ears: anything else, and
// anything unknown, is taken for speakers.

enum SoundOutput {
    /// What macOS calls headphones: the built-in jack's source, and the terminal types of a stream
    /// ("hdph"; USB's headphones, head-mounted display and headsets).
    private static let jack = fourCC("hdpn")
    private static let ears: Set<UInt32> = [fourCC("hdph"), 0x0302, 0x0303, 0x0402]

    static func fourCC(_ s: String) -> UInt32 { s.utf8.reduce(0) { $0 << 8 | UInt32($1) } }

    static func inEars(source: UInt32?, terminals: [UInt32]) -> Bool {
        if let source, source != 0 { return source == jack }
        return !terminals.isEmpty && terminals.allSatisfy(ears.contains)
    }

    /// The sound of this Mac now reaches only whoever wears the headphones.
    static func inEars() -> Bool {
        guard let device = number(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultOutputDevice), device != 0 else { return false }
        return inEars(source: number(device, kAudioDevicePropertyDataSource, kAudioObjectPropertyScopeOutput),
                      terminals: streams(device).map { number($0, kAudioStreamPropertyTerminalType) ?? 0 })
    }

    private static func number(_ object: AudioObjectID, _ what: AudioObjectPropertySelector,
                               _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> UInt32? {
        var address = AudioObjectPropertyAddress(mSelector: what, mScope: scope, mElement: kAudioObjectPropertyElementMain)
        var value: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        return AudioObjectGetPropertyData(object, &address, 0, nil, &size, &value) == noErr ? value : nil
    }

    private static func streams(_ device: AudioObjectID) -> [AudioObjectID] {
        var address = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams, mScope: kAudioObjectPropertyScopeOutput,
                                                 mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(device, &address, 0, nil, &size) == noErr, size > 0 else { return [] }
        var out = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
        return AudioObjectGetPropertyData(device, &address, 0, nil, &size, &out) == noErr ? out : []
    }
}
