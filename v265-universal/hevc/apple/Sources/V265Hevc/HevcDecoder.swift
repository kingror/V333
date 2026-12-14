import Foundation
import HevcCodec

/// Idiomatic Swift wrapper for the pure-Rust `v265-universal` H.265 / HEVC decoder.
/// Created by RORN (Neeraj Ror).
public final class HevcDecoder {
    public enum PixelFormat: Int32 {
        case rgba8888 = 0
        case rgb888 = 1
        case nv12 = 2
        case bgra8888 = 3
        case i420 = 4
        case p010 = 5
    }

    public enum ColorMatrix: Int32 {
        case bt601 = 0
        case bt709 = 1
        case bt2020 = 2
    }

    public enum ErrorResilience: Int32 {
        case strict = 0
        case waitForIrap = 1
        case skipCorrupt = 2
    }

    public enum DecoderError: Error, CustomStringConvertible {
        case initFailed
        case status(Int32, String)

        public var description: String {
            switch self {
            case .initFailed:
                return "Failed to initialize native H.265 decoder handle"
            case let .status(code, message):
                return "HevcDecoder error (\(code)): \(message)"
            }
        }
    }

    public struct DecodedFrame {
        public let width: UInt32
        public let height: UInt32
        public let pts: Int64
        public let data: Data
    }

    public static var version: String {
        String(cString: hevc_version())
    }

    private var handle: UInt64

    public init(maxWidth: UInt32 = 4096, maxHeight: UInt32 = 2160, threads: UInt32 = 0) throws {
        let created = hevc_decoder_create(maxWidth, maxHeight, threads)
        guard created != 0 else {
            throw DecoderError.initFailed
        }
        self.handle = created
    }

    deinit {
        close()
    }

    public func close() {
        if handle != 0 {
            _ = hevc_decoder_destroy(handle)
            handle = 0
        }
    }

    public func reset() throws {
        let rc = hevc_decoder_reset(handle)
        if rc != HEVC_OK { throw makeError(rc) }
    }

    public func setResilience(_ mode: ErrorResilience) throws {
        let rc = hevc_decoder_set_resilience(handle, mode.rawValue)
        if rc != HEVC_OK { throw makeError(rc) }
    }

    public func setColor(matrix: ColorMatrix, fullRange: Bool) throws {
        let rc = hevc_decoder_set_color(handle, matrix.rawValue, fullRange ? 1 : 0)
        if rc != HEVC_OK { throw makeError(rc) }
    }

    public func pushHvcc(_ data: Data) throws {
        let rc = data.withUnsafeBytes { ptr in
            hevc_decoder_push_hvcc(
                handle,
                ptr.bindMemory(to: UInt8.self).baseAddress,
                data.count
            )
        }
        if rc != HEVC_OK { throw makeError(rc) }
    }

    public func pushAuto(_ data: Data, pts: Int64 = 0) throws {
        let rc = data.withUnsafeBytes { ptr in
            hevc_decoder_push_auto(
                handle,
                ptr.bindMemory(to: UInt8.self).baseAddress,
                data.count,
                pts
            )
        }
        if rc != HEVC_OK { throw makeError(rc) }
    }

    public func pushAnnexB(_ data: Data, pts: Int64 = 0) throws {
        let rc = data.withUnsafeBytes { ptr in
            hevc_decoder_push_annex_b(
                handle,
                ptr.bindMemory(to: UInt8.self).baseAddress,
                data.count,
                pts
            )
        }
        if rc != HEVC_OK { throw makeError(rc) }
    }

    public func pushLengthPrefixed(_ data: Data, lengthSize: UInt8 = 0, pts: Int64 = 0) throws {
        let rc = data.withUnsafeBytes { ptr in
            hevc_decoder_push_length_prefixed(
                handle,
                ptr.bindMemory(to: UInt8.self).baseAddress,
                data.count,
                lengthSize,
                pts
            )
        }
        if rc != HEVC_OK { throw makeError(rc) }
    }

    public func flush() throws {
        let rc = hevc_decoder_flush(handle)
        if rc != HEVC_OK { throw makeError(rc) }
    }

    public func streamInfo() throws -> HevcStreamInfo {
        var info = HevcStreamInfo()
        let rc = hevc_decoder_get_stream_info(handle, &info)
        if rc != HEVC_OK { throw makeError(rc) }
        return info
    }

    public var isEosReached: Bool {
        hevc_decoder_is_eos(handle) == 1
    }

    public func popFrame(
        format: PixelFormat = .bgra8888,
        strideBytes: Int = 0,
        buffer: inout Data
    ) throws -> DecodedFrame? {
        if buffer.isEmpty {
            buffer = Data(count: 4)
        }
        var w: UInt32 = 0
        var h: UInt32 = 0
        var pts: Int64 = 0
        var written: Int = 0

        func tryPop(_ dst: inout Data) -> Int32 {
            let cap = dst.count
            return dst.withUnsafeMutableBytes { ptr in
                hevc_decoder_pop_frame_strided(
                    handle,
                    format.rawValue,
                    strideBytes,
                    ptr.bindMemory(to: UInt8.self).baseAddress,
                    cap,
                    &w,
                    &h,
                    &pts,
                    &written
                )
            }
        }

        var rc = tryPop(&buffer)
        if rc == HEVC_ERR_BUFFER_TOO_SMALL && written > buffer.count {
            buffer.count = written
            rc = tryPop(&buffer)
        }
        if rc == HEVC_FRAME_READY {
            return DecodedFrame(width: w, height: h, pts: pts, data: buffer.prefix(written))
        }
        if rc == HEVC_NEED_MORE_DATA {
            return nil
        }
        throw makeError(rc)
    }

    public static func encodeRgbaIFrame(width: UInt32, height: UInt32, rgba: Data) throws -> Data {
        var outPtr: UnsafeMutablePointer<UInt8>?
        var outLen: Int = 0
        let rc = rgba.withUnsafeBytes { ptr in
            hevc_encode_rgba_i_frame(
                width,
                height,
                ptr.bindMemory(to: UInt8.self).baseAddress,
                rgba.count,
                &outPtr,
                &outLen
            )
        }
        guard rc == HEVC_OK, let validPtr = outPtr else {
            throw DecoderError.status(rc, "Failed to encode RGBA I-frame")
        }
        defer { hevc_free_buffer(validPtr, outLen) }
        return Data(bytes: validPtr, count: outLen)
    }

    private func makeError(_ code: Int32) -> DecoderError {
        var buf = [UInt8](repeating: 0, count: 512)
        let len = hevc_decoder_last_error(handle, &buf, buf.count)
        let msg = String(decoding: buf.prefix(min(len, buf.count - 1)), as: UTF8.self)
        return .status(code, msg)
    }
}
