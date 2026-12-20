import Foundation
import Network

// Going live (GoLive.swift) sends its picture and sound to a streaming service the way those services take
// them in: RTMP, or RTMPS, which is the same inside TLS. This file is that way of talking and nothing else:
// the values the commands are written in (AMF0), how a message is cut into chunks and put together again,
// how H.264 and AAC are wrapped for it, and the connection that says hello, asks to publish under the
// person's stream key and then carries what it is handed.
//
// The stream key is a secret: it goes to the service and nowhere else. Nothing here writes it to a log, and
// what the service says back is shown with the key taken out of it.

// ── values ────────────────────────────────────────────────────────────

indirect enum AMF: Equatable {
    case number(Double)
    case bool(Bool)
    case string(String)
    case object([String: AMF])
    case list([String: AMF])       // an "ECMA array": named values, as onMetaData is sent
    case array([AMF])
    case null

    var number: Double? { if case .number(let n) = self { return n }; return nil }
    var string: String? { if case .string(let s) = self { return s }; return nil }
    var named: [String: AMF]? {
        switch self {
        case .object(let o), .list(let o): return o
        default: return nil
        }
    }

    func encoded() -> Data {
        var out = Data()
        write(to: &out)
        return out
    }

    private static func key(_ k: String, to out: inout Data) {
        let b = Array(k.utf8.prefix(0xFFFF))
        out.append(contentsOf: [UInt8(b.count >> 8), UInt8(b.count & 0xFF)])
        out.append(contentsOf: b)
    }

    private func write(to out: inout Data) {
        switch self {
        case .number(let n):
            out.append(0x00)
            withUnsafeBytes(of: n.bitPattern.bigEndian) { out.append(contentsOf: $0) }
        case .bool(let b):
            out.append(contentsOf: [0x01, b ? 1 : 0])
        case .string(let s):
            out.append(0x02)
            Self.key(s, to: &out)
        case .object(let o):
            out.append(0x03)
            for k in o.keys.sorted() {
                Self.key(k, to: &out)
                o[k]?.write(to: &out)
            }
            out.append(contentsOf: [0, 0, 0x09])
        case .list(let o):
            out.append(0x08)
            withUnsafeBytes(of: UInt32(o.count).bigEndian) { out.append(contentsOf: $0) }
            for k in o.keys.sorted() {
                Self.key(k, to: &out)
                o[k]?.write(to: &out)
            }
            out.append(contentsOf: [0, 0, 0x09])
        case .array(let a):
            out.append(0x0A)
            withUnsafeBytes(of: UInt32(a.count).bigEndian) { out.append(contentsOf: $0) }
            a.forEach { $0.write(to: &out) }
        case .null:
            out.append(0x05)
        }
    }

    /// Every value of a message's body, in order. What can't be read ends it: what was read so far is kept.
    static func decode(_ data: Data) -> [AMF] {
        let b = [UInt8](data)
        var at = 0
        var out: [AMF] = []
        while at < b.count, let v = read(b, &at, depth: 0) { out.append(v) }
        return out
    }

    private static func read(_ b: [UInt8], _ at: inout Int, depth: Int) -> AMF? {
        guard depth < 16, at < b.count else { return nil }
        let kind = b[at]
        at += 1
        func u16() -> Int? {
            guard at + 2 <= b.count else { return nil }
            defer { at += 2 }
            return Int(b[at]) << 8 | Int(b[at + 1])
        }
        func u32() -> Int? {
            guard at + 4 <= b.count else { return nil }
            defer { at += 4 }
            return Int(b[at]) << 24 | Int(b[at + 1]) << 16 | Int(b[at + 2]) << 8 | Int(b[at + 3])
        }
        func text(_ n: Int) -> String? {
            guard at + n <= b.count else { return nil }
            defer { at += n }
            return String(decoding: b[at..<at + n], as: UTF8.self)
        }
        func pairs() -> [String: AMF]? {
            var o: [String: AMF] = [:]
            while true {
                guard let n = u16() else { return nil }
                if n == 0 {
                    guard at < b.count, b[at] == 0x09 else { return nil }
                    at += 1
                    return o
                }
                guard let k = text(n), let v = read(b, &at, depth: depth + 1) else { return nil }
                o[k] = v
            }
        }
        switch kind {
        case 0x00:
            guard at + 8 <= b.count else { return nil }
            var bits: UInt64 = 0
            for i in 0..<8 { bits = bits << 8 | UInt64(b[at + i]) }
            at += 8
            return .number(Double(bitPattern: bits))
        case 0x01:
            guard at < b.count else { return nil }
            defer { at += 1 }
            return .bool(b[at] != 0)
        case 0x02:
            guard let n = u16(), let s = text(n) else { return nil }
            return .string(s)
        case 0x03:
            return pairs().map { .object($0) }
        case 0x05, 0x06:
            return .null
        case 0x08:
            guard u32() != nil else { return nil }
            return pairs().map { .list($0) }
        case 0x0A:
            guard let n = u32(), n <= 4096 else { return nil }
            var a: [AMF] = []
            for _ in 0..<n {
                guard let v = read(b, &at, depth: depth + 1) else { return nil }
                a.append(v)
            }
            return .array(a)
        case 0x0B:
            guard at + 10 <= b.count else { return nil }
            at += 10
            return .null
        case 0x0C:
            guard let n = u32(), let s = text(n) else { return nil }
            return .string(s)
        default:
            return nil
        }
    }
}

// ── messages and chunks ───────────────────────────────────────────────

enum RTMP {
    struct Message: Equatable {
        var type: UInt8
        var stream: UInt32
        var time: UInt32
        var body: Data
    }

    static let handshakeSize = 1536
    /// How large the chunks this side sends are (the service is told before the first large message).
    static let chunkSize = 4096

    /// One message as the bytes that go out: its header, then its body in chunks of *size*.
    static func chunks(csid: UInt8, type: UInt8, stream: UInt32, time: UInt32, body: Data, size: Int) -> Data {
        var out = Data(capacity: body.count + 16 + body.count / max(1, size) * 5)
        let far = time >= 0xFF_FFFF            // past 4 h 39 min the time no longer fits in three bytes
        let t = far ? 0xFF_FFFF : time
        out.append(csid & 0x3F)
        out.append(contentsOf: [UInt8(t >> 16 & 0xFF), UInt8(t >> 8 & 0xFF), UInt8(t & 0xFF)])
        out.append(contentsOf: [UInt8(body.count >> 16 & 0xFF), UInt8(body.count >> 8 & 0xFF), UInt8(body.count & 0xFF)])
        out.append(type)
        withUnsafeBytes(of: stream.littleEndian) { out.append(contentsOf: $0) }
        func long() { withUnsafeBytes(of: time.bigEndian) { out.append(contentsOf: $0) } }
        if far { long() }
        var at = body.startIndex
        while at < body.endIndex {
            let end = min(body.endIndex, at + max(1, size))
            if at > body.startIndex {
                out.append(0xC0 | (csid & 0x3F))
                if far { long() }
            }
            out.append(body[at..<end])
            at = end
        }
        return out
    }

    /// What comes from the service, put together again into messages.
    struct Reader {
        private struct Part {
            var time: UInt32 = 0
            var length = 0
            var type: UInt8 = 0
            var stream: UInt32 = 0
            var far = false
            var body = Data()
        }

        private var buf: [UInt8] = []
        private var parts: [Int: Part] = [:]
        private(set) var chunkSize = 128
        /// It stopped making sense: nothing more is read.
        private(set) var broken = false

        mutating func feed(_ data: Data) -> [Message] {
            guard !broken else { return [] }
            buf.append(contentsOf: data)
            var out: [Message] = []
            var at = 0
            while let (next, message) = one(from: at) {
                at = next
                if let message {
                    if message.type == 1, message.body.count >= 4 {
                        let b = [UInt8](message.body)
                        let n = Int(b[0] & 0x7F) << 24 | Int(b[1]) << 16 | Int(b[2]) << 8 | Int(b[3])
                        if n >= 1 { chunkSize = n }
                    }
                    out.append(message)
                }
                if broken { break }
            }
            if at > 0 { buf.removeFirst(at) }
            return out
        }

        /// One chunk at *p*: where the next begins, and the message it completed (if it did). nil: not all here yet.
        private mutating func one(from p: Int) -> (Int, Message?)? {
            guard p < buf.count else { return nil }
            let fmt = buf[p] >> 6
            var cs = Int(buf[p] & 0x3F)
            var at = p + 1
            if cs == 0 {
                guard at + 1 <= buf.count else { return nil }
                cs = 64 + Int(buf[at])
                at += 1
            } else if cs == 1 {
                guard at + 2 <= buf.count else { return nil }
                cs = 64 + Int(buf[at]) + Int(buf[at + 1]) << 8
                at += 2
            }
            let head = [11, 7, 3, 0][Int(fmt)]
            guard at + head <= buf.count else { return nil }
            var part = parts[cs] ?? Part()
            func u24(_ i: Int) -> Int { Int(buf[i]) << 16 | Int(buf[i + 1]) << 8 | Int(buf[i + 2]) }
            var stamp = 0
            if fmt <= 2 {
                stamp = u24(at)
                part.far = stamp == 0xFF_FFFF
            }
            if fmt <= 1 {
                part.length = u24(at + 3)
                part.type = buf[at + 6]
            }
            if fmt == 0 {
                part.stream = UInt32(buf[at + 7]) | UInt32(buf[at + 8]) << 8 | UInt32(buf[at + 9]) << 16 | UInt32(buf[at + 10]) << 24
            }
            at += head
            if part.far {
                guard at + 4 <= buf.count else { return nil }
                stamp = Int(buf[at]) << 24 | Int(buf[at + 1]) << 16 | Int(buf[at + 2]) << 8 | Int(buf[at + 3])
                at += 4
            }
            if fmt == 0 {
                part.time = UInt32(truncatingIfNeeded: stamp)
            } else if fmt <= 2 {
                part.time = part.time &+ UInt32(truncatingIfNeeded: stamp)
            }
            guard part.length <= 8 << 20 else {
                broken = true
                return (buf.count, nil)
            }
            let take = min(chunkSize, part.length - part.body.count)
            guard at + take <= buf.count else { return nil }
            part.body.append(contentsOf: buf[at..<at + take])
            at += take
            var done: Message?
            if part.body.count >= part.length {
                done = Message(type: part.type, stream: part.stream, time: part.time, body: part.body)
                part.body = Data()
            }
            parts[cs] = part
            return (at, done)
        }
    }
}

// ── H.264 and AAC, wrapped as these services take them ────────────────

enum FLV {
    static let rates = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000]

    /// What tells a decoder how the AAC that follows is made (AAC-LC).
    static func aacConfig(rate: Int, channels: Int) -> Data {
        let idx = rates.firstIndex(of: rate) ?? 3
        return Data([0xAF, 0x00, UInt8(2 << 3 | idx >> 1), UInt8((idx & 1) << 7 | (channels & 0x0F) << 3)])
    }

    static func audio(_ raw: Data) -> Data { Data([0xAF, 0x01]) + raw }

    /// What tells a decoder how the H.264 that follows is made: its parameter sets.
    static func avcConfig(sps: Data, pps: Data) -> Data? {
        guard sps.count >= 4, sps.count <= 0xFFFF, !pps.isEmpty, pps.count <= 0xFFFF else { return nil }
        let s = [UInt8](sps)
        var out = Data([0x17, 0x00, 0, 0, 0, 0x01, s[1], s[2], s[3], 0xFF, 0xE1, UInt8(sps.count >> 8), UInt8(sps.count & 0xFF)])
        out.append(sps)
        out.append(contentsOf: [0x01, UInt8(pps.count >> 8), UInt8(pps.count & 0xFF)])
        out.append(pps)
        return out
    }

    /// One picture: its parts, each behind its four-byte length.
    static func video(_ units: Data, key: Bool) -> Data { Data([key ? 0x17 : 0x27, 0x01, 0, 0, 0]) + units }

    static func meta(width: Int, height: Int, fps: Int, videoKbps: Int, audioKbps: Int) -> Data {
        AMF.string("@setDataFrame").encoded() + AMF.string("onMetaData").encoded() + AMF.list([
            "width": .number(Double(width)), "height": .number(Double(height)), "framerate": .number(Double(fps)),
            "videocodecid": .number(7), "videodatarate": .number(Double(videoKbps)),
            "audiocodecid": .number(10), "audiodatarate": .number(Double(audioKbps)),
            "audiosamplerate": .number(48000), "audiosamplesize": .number(16), "stereo": .bool(true),
            "encoder": .string("Captain for Mac"),
        ]).encoded()
    }
}

// ── where it goes ─────────────────────────────────────────────────────

struct StreamTarget: Equatable {
    var tls: Bool
    var host: String
    var port: UInt16
    var app: String
    var key: String
    /// The address names its port, though it is the usual one: the service is told the address as it gives it.
    var portWritten = false

    /// The address without the key, as the service is told it.
    var address: String { "\(tls ? "rtmps" : "rtmp")://\(host)\((tls ? 443 : 1935) == port && !portWritten ? "" : ":\(port)")/\(app)" }

    /// *server* as a service gives it ("rtmps://host/app") and the stream *key*. A key that was left empty is
    /// taken from the end of the address, where some services put it.
    static func parse(server: String, key: String) -> StreamTarget? {
        let s = server.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let c = URLComponents(string: s), let scheme = c.scheme?.lowercased(), scheme == "rtmp" || scheme == "rtmps",
              let host = c.host, !host.isEmpty else { return nil }
        let tls = scheme == "rtmps"
        var path = c.percentEncodedPath
        while path.hasPrefix("/") { path.removeFirst() }
        while path.hasSuffix("/") { path.removeLast() }
        var key = key.trimmingCharacters(in: .whitespacesAndNewlines)
        if key.isEmpty, let cut = path.lastIndex(of: "/") {
            key = String(path[path.index(after: cut)...])
            path = String(path[..<cut])
            if let q = c.percentEncodedQuery, !q.isEmpty { key += "?" + q }
        } else if let q = c.percentEncodedQuery, !q.isEmpty {
            path += "?" + q
        }
        guard !path.isEmpty, !key.isEmpty, let port = UInt16(exactly: c.port ?? (tls ? 443 : 1935)) else { return nil }
        return StreamTarget(tls: tls, host: host, port: port, app: path, key: key, portWritten: c.port != nil)
    }

    /// Is *host* this Mac itself?
    var local: Bool { ["localhost", "127.0.0.1", "::1"].contains(host.lowercased()) }
}

// ── the connection ────────────────────────────────────────────────────

final class RTMPConnection {
    /// The service took the stream: pictures and sound may follow.
    var onLive: (() -> Void)?
    /// It is over, and why, in words (never with the key in them).
    var onEnd: ((String) -> Void)?

    private let target: StreamTarget
    private let queue = DispatchQueue(label: "captain.rtmp")
    private var conn: NWConnection?
    private var reader = RTMP.Reader()
    private var hello = Data()
    private var answered = false
    private var shook = false
    private var streamID: UInt32 = 0
    private var live = false
    private var ended = false
    private var ackWindow = 0
    private var got = 0
    private var acked = 0
    private var waitLive: DispatchWorkItem?
    private let lock = NSLock()
    private var _pending = 0
    private var _sent = 0
    /// A check against a server on this Mac may use a certificate nobody signed. Never for another host.
    private let trustLocal: Bool

    init(target: StreamTarget, trustLocal: Bool = false) {
        self.target = target
        self.trustLocal = trustLocal && target.local
    }

    /// Bytes handed to the network that haven't left yet: a line that is too slow shows here.
    var pending: Int { lock.lock(); defer { lock.unlock() }; return _pending }
    /// Bytes that left.
    var sent: Int { lock.lock(); defer { lock.unlock() }; return _sent }

    func start() {
        queue.async { [self] in
            let tcp = NWProtocolTCP.Options()
            tcp.noDelay = true
            tcp.connectionTimeout = 10
            var tls: NWProtocolTLS.Options?
            if target.tls {
                let o = NWProtocolTLS.Options()
                if trustLocal {
                    sec_protocol_options_set_verify_block(o.securityProtocolOptions, { _, _, done in done(true) }, queue)
                }
                tls = o
            }
            guard let port = NWEndpoint.Port(rawValue: target.port) else { return end("That isn't an address to stream to.") }
            let c = NWConnection(host: NWEndpoint.Host(target.host), port: port, using: NWParameters(tls: tls, tcp: tcp))
            conn = c
            c.stateUpdateHandler = { [weak self] state in
                guard let self else { return }
                switch state {
                case .ready:
                    self.begin()
                case .waiting(let e), .failed(let e):
                    self.end("Couldn't reach \(self.target.host): \(e.localizedDescription)")
                case .cancelled:
                    self.end("The connection was closed.")
                default:
                    break
                }
            }
            c.start(queue: queue)
            let late = DispatchWorkItem { [weak self] in
                guard let self, !self.live else { return }
                self.end("\(self.target.host) didn't take the stream in time.")
            }
            waitLive = late
            queue.asyncAfter(deadline: .now() + 20, execute: late)
        }
    }

    func close() {
        queue.async { [self] in
            guard !ended else { return }
            if live {
                put(csid: 3, type: 20, stream: 0, time: 0,
                    body: AMF.string("FCUnpublish").encoded() + AMF.number(6).encoded() + AMF.null.encoded() + AMF.string(target.key).encoded())
                put(csid: 3, type: 20, stream: 0, time: 0,
                    body: AMF.string("deleteStream").encoded() + AMF.number(7).encoded() + AMF.null.encoded() + AMF.number(Double(streamID)).encoded())
            }
            ended = true
            live = false
            waitLive?.cancel()
            let c = conn
            conn = nil
            // What was just written goes out first.
            c?.send(content: nil, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { _ in c?.cancel() })
            queue.asyncAfter(deadline: .now() + 2) { c?.cancel() }
        }
    }

    /// One picture (*key*: one a viewer can begin with) or the H.264 parameter sets, at *ms* into the stream.
    func video(_ body: Data, ms: UInt32) {
        queue.async { [self] in if live { put(csid: 6, type: 9, stream: streamID, time: ms, body: body) } }
    }

    func audio(_ body: Data, ms: UInt32) {
        queue.async { [self] in if live { put(csid: 4, type: 8, stream: streamID, time: ms, body: body) } }
    }

    func meta(_ body: Data) {
        queue.async { [self] in if live { put(csid: 5, type: 18, stream: streamID, time: 0, body: body) } }
    }

    // ── on the queue ──

    private func end(_ why: String) {
        guard !ended else { return }
        ended = true
        live = false
        waitLive?.cancel()
        conn?.cancel()
        conn = nil
        onEnd?(why.replacingOccurrences(of: target.key, with: "(the stream key)"))
    }

    private func raw(_ data: Data) {
        guard let conn, !ended else { return }
        lock.lock(); _pending += data.count; lock.unlock()
        conn.send(content: data, completion: .contentProcessed { [weak self] error in
            guard let self else { return }
            self.lock.lock()
            self._pending -= data.count
            if error == nil { self._sent += data.count }
            self.lock.unlock()
            if let error { self.queue.async { self.end("The stream stopped: \(error.localizedDescription)") } }
        })
    }

    private func put(csid: UInt8, type: UInt8, stream: UInt32, time: UInt32, body: Data) {
        raw(RTMP.chunks(csid: csid, type: type, stream: stream, time: time, body: body, size: RTMP.chunkSize))
    }

    private func command(_ name: String, _ tx: Double, _ rest: [AMF], stream: UInt32 = 0) {
        put(csid: 3, type: 20, stream: stream, time: 0,
            body: AMF.string(name).encoded() + AMF.number(tx).encoded() + rest.reduce(Data()) { $0 + $1.encoded() })
    }

    private func begin() {
        var c1 = Data(count: 8)
        c1.append(contentsOf: (0..<RTMP.handshakeSize - 8).map { _ in UInt8.random(in: 0...255) })
        raw(Data([0x03]) + c1)
        read()
    }

    private func read() {
        conn?.receive(minimumIncompleteLength: 1, maximumLength: 64 << 10) { [weak self] data, _, complete, error in
            guard let self, !self.ended else { return }
            if let data, !data.isEmpty { self.took(data) }
            if let error { return self.end("The stream stopped: \(error.localizedDescription)") }
            if complete { return self.end("\(self.target.host) closed the stream.") }
            self.read()
        }
    }

    private func took(_ data: Data) {
        var data = data
        if !shook {
            hello.append(data)
            let base = hello.startIndex
            if !answered {
                guard hello.count >= 1 + RTMP.handshakeSize else { return }
                guard hello.first == 0x03 else { return end("\(target.host) doesn't answer as a streaming service does.") }
                raw(hello.subdata(in: base + 1..<base + 1 + RTMP.handshakeSize))        // its own bytes back: C2
                answered = true
            }
            let need = 1 + 2 * RTMP.handshakeSize
            guard hello.count >= need else { return }
            data = hello.subdata(in: base + need..<hello.endIndex)
            hello = Data()
            shook = true
            var size = UInt32(RTMP.chunkSize).bigEndian
            raw(RTMP.chunks(csid: 2, type: 1, stream: 0, time: 0, body: Data(bytes: &size, count: 4), size: 128))
            command("connect", 1, [.object([
                "app": .string(target.app), "type": .string("nonprivate"), "flashVer": .string("FMLE/3.0 (compatible; Captain for Mac)"),
                "tcUrl": .string(target.address),
            ])])
        }
        got += data.count
        for m in reader.feed(data) { heard(m) }
        if reader.broken { return end("\(target.host) sent something that isn't a stream's answer.") }
        if ackWindow > 0, got - acked >= ackWindow {
            acked = got
            var n = UInt32(truncatingIfNeeded: got).bigEndian
            put(csid: 2, type: 3, stream: 0, time: 0, body: Data(bytes: &n, count: 4))
        }
    }

    private func heard(_ m: RTMP.Message) {
        let b = [UInt8](m.body)
        switch m.type {
        case 4:                                 // a ping is answered with what it carried
            guard b.count >= 6, b[0] == 0, b[1] == 6 else { return }
            put(csid: 2, type: 4, stream: 0, time: 0, body: Data([0, 7] + b[2..<6]))
        case 5:
            guard b.count >= 4 else { return }
            ackWindow = Int(b[0]) << 24 | Int(b[1]) << 16 | Int(b[2]) << 8 | Int(b[3])
        case 20, 17:
            let v = AMF.decode(m.type == 17 ? m.body.dropFirst() : m.body)
            guard let name = v.first?.string else { return }
            let tx = v.count > 1 ? v[1].number ?? 0 : 0
            let info = v.count > 3 ? v[3].named : nil
            func said() -> String {
                info?["description"]?.string ?? info?["code"]?.string ?? "no reason given"
            }
            switch name {
            case "_result" where tx == 1:
                command("releaseStream", 2, [.null, .string(target.key)])
                command("FCPublish", 3, [.null, .string(target.key)])
                command("createStream", 4, [.null])
            case "_result" where tx == 4:
                streamID = UInt32(v.count > 3 ? v[3].number ?? 1 : 1)
                put(csid: 4, type: 20, stream: streamID, time: 0,
                    body: AMF.string("publish").encoded() + AMF.number(5).encoded() + AMF.null.encoded()
                        + AMF.string(target.key).encoded() + AMF.string("live").encoded())
            case "_error" where tx == 1 || tx == 4 || tx == 5:
                end("\(target.host) refused the stream: \(said())")
            case "onStatus":
                let code = info?["code"]?.string ?? ""
                if code == "NetStream.Publish.Start" {
                    guard !live else { return }
                    live = true
                    waitLive?.cancel()
                    onLive?()
                } else if info?["level"]?.string == "error" || ["BadName", "Failed", "Rejected", "Denied", "Unpublish"].contains(where: code.contains) {
                    end("\(target.host) refused the stream: \(said())")
                }
            case "close":
                end("\(target.host) closed the stream.")
            default:
                break
            }
        default:
            break
        }
    }
}

// ── checks that need no network ───────────────────────────────────────

extension RTMP {
    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }

        let values: [AMF] = [.string("connect"), .number(1), .object(["app": .string("live"), "n": .number(-2.5), "ok": .bool(true)]),
                             .null, .list(["width": .number(1920)]), .array([.number(1), .string("a")])]
        let bytes = values.reduce(Data()) { $0 + $1.encoded() }
        add("stream: a command's values are written and read back the same", AMF.decode(bytes) == values)
        add("…a number is eight bytes, high byte first", AMF.number(1).encoded() == Data([0, 0x3F, 0xF0, 0, 0, 0, 0, 0, 0]))
        add("…and bytes that break off give what was whole", AMF.decode(bytes.prefix(bytes.count - 3)).count == values.count - 1)

        // A message cut into chunks comes back as it was, however the bytes arrive.
        let body = Data((0..<10_000).map { UInt8($0 % 251) })
        let small = Data([1, 2, 3])
        var wire = chunks(csid: 6, type: 9, stream: 1, time: 1234, body: body, size: 4096)
        wire += chunks(csid: 4, type: 8, stream: 1, time: 1250, body: small, size: 4096)
        var r = Reader()
        var size = UInt32(4096).bigEndian
        var got = r.feed(chunks(csid: 2, type: 1, stream: 0, time: 0, body: Data(bytes: &size, count: 4), size: 128))
        var at = wire.startIndex
        while at < wire.endIndex {
            let end = min(wire.endIndex, at + 777)
            got += r.feed(wire.subdata(in: at..<end))
            at = end
        }
        add("…a long message goes out in chunks and comes back whole, in pieces of any size",
            got.count == 3 && got[1] == Message(type: 9, stream: 1, time: 1234, body: body) && got[2].body == small && r.chunkSize == 4096,
            note: "\(got.count) messages")
        add("…chunks are as large as was said", wire.count == body.count + 12 + 2 + small.count + 12)
        // Past 4 h 39 min the time takes four more bytes, in every chunk of the message.
        let late = chunks(csid: 6, type: 9, stream: 1, time: 0x0123_4567, body: body, size: 4096)
        var r2 = Reader()
        _ = r2.feed(chunks(csid: 2, type: 1, stream: 0, time: 0, body: Data(bytes: &size, count: 4), size: 128))
        let back = r2.feed(late)
        add("…a stream longer than four and a half hours keeps its time", back.count == 1 && back[0].time == 0x0123_4567 && back[0].body == body
            && late.count == body.count + 12 + 4 + 2 * 5)

        add("…AAC at 48 kHz in stereo is announced as that", FLV.aacConfig(rate: 48000, channels: 2) == Data([0xAF, 0x00, 0x11, 0x90]))
        let sps = Data([0x67, 0x64, 0x00, 0x1F, 0xAC]), pps = Data([0x68, 0xEE, 0x3C])
        let cfg = FLV.avcConfig(sps: sps, pps: pps)
        add("…H.264 is announced with its parameter sets",
            cfg == Data([0x17, 0, 0, 0, 0, 1, 0x64, 0x00, 0x1F, 0xFF, 0xE1, 0, 5]) + sps + Data([1, 0, 3]) + pps)
        add("…a picture says whether a viewer can begin with it",
            FLV.video(Data([0, 0, 0, 1, 0x65]), key: true).first == 0x17 && FLV.video(Data([0, 0, 0, 1, 0x41]), key: false).first == 0x27)
        let meta = AMF.decode(FLV.meta(width: 1920, height: 1080, fps: 30, videoKbps: 6000, audioKbps: 160))
        add("…the stream says its size and rates", meta.count == 3 && meta[2].named?["width"] == .number(1920) && meta[2].named?["videocodecid"] == .number(7))

        let a = StreamTarget.parse(server: "rtmps://ingest.example.com/app", key: "abc_123")
        add("…an address and a key are taken apart", a == StreamTarget(tls: true, host: "ingest.example.com", port: 443, app: "app", key: "abc_123")
            && a?.address == "rtmps://ingest.example.com/app")
        let b = StreamTarget.parse(server: " rtmp://127.0.0.1:1936/live/room/secret ", key: "")
        add("…a key left empty is taken from the end of the address", b == StreamTarget(tls: false, host: "127.0.0.1", port: 1936, app: "live/room", key: "secret", portWritten: true)
            && b?.local == true && b?.address == "rtmp://127.0.0.1:1936/live/room")
        add("…what isn't a stream's address is refused",
            StreamTarget.parse(server: "https://example.com/app", key: "k") == nil && StreamTarget.parse(server: "rtmp://example.com", key: "k") == nil
                && StreamTarget.parse(server: "rtmp://example.com/app", key: "") == nil)
        return out
    }
}
