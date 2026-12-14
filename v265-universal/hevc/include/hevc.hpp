#ifndef V265_HEVC_HPP
#define V265_HEVC_HPP

/* Pure-Rust H.265 / HEVC Cross-Platform Codec C++17 RAII Wrapper — Created by RORN (Neeraj Ror) */

#include "hevc.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace v265 {

enum class Format : int32_t {
    Rgba8888 = HEVC_FMT_RGBA8888,
    Rgb888   = HEVC_FMT_RGB888,
    Nv12     = HEVC_FMT_NV12,
    Bgra8888 = HEVC_FMT_BGRA8888,
    I420     = HEVC_FMT_I420,
    P010     = HEVC_FMT_P010,
};

enum class ColorMatrix : int32_t {
    Bt601  = HEVC_MATRIX_BT601,
    Bt709  = HEVC_MATRIX_BT709,
    Bt2020 = HEVC_MATRIX_BT2020,
};

enum class Resilience : int32_t {
    Strict      = HEVC_RESILIENCE_STRICT,
    WaitForIrap = HEVC_RESILIENCE_WAIT_FOR_IRAP,
    SkipCorrupt = HEVC_RESILIENCE_SKIP_CORRUPT,
};

struct FrameMeta {
    uint32_t width = 0;
    uint32_t height = 0;
    int64_t pts = 0;
    size_t written_bytes = 0;
};

class Error : public std::runtime_error {
public:
    Error(int32_t code, const std::string& message)
        : std::runtime_error(message), code_(code) {}

    [[nodiscard]] int32_t code() const noexcept { return code_; }

private:
    int32_t code_;
};

class Decoder {
public:
    explicit Decoder(uint32_t max_width = 8192, uint32_t max_height = 4320, uint32_t threads = 0)
        : handle_(hevc_decoder_create(max_width, max_height, threads)) {
        if (handle_ == 0) {
            throw Error(HEVC_ERR_INVALID_ARG, "Failed to create v265 HEVC decoder handle");
        }
    }

    ~Decoder() { close(); }

    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;

    Decoder(Decoder&& other) noexcept : handle_(other.handle_) { other.handle_ = 0; }
    Decoder& operator=(Decoder&& other) noexcept {
        if (this != &other) {
            close();
            handle_ = other.handle_;
            other.handle_ = 0;
        }
        return *this;
    }

    void close() noexcept {
        if (handle_ != 0) {
            (void)hevc_decoder_destroy(handle_);
            handle_ = 0;
        }
    }

    [[nodiscard]] static std::string version() {
        const char* v = hevc_version();
        return v ? std::string(v) : std::string();
    }

    void reset() { check(hevc_decoder_reset(require_handle())); }

    void set_resilience(Resilience mode) {
        check(hevc_decoder_set_resilience(require_handle(), static_cast<int32_t>(mode)));
    }

    void set_color(ColorMatrix matrix, bool full_range) {
        check(hevc_decoder_set_color(
            require_handle(), static_cast<int32_t>(matrix), full_range ? 1 : 0));
    }

    void push_hvcc(const uint8_t* data, size_t len) {
        check(hevc_decoder_push_hvcc(require_handle(), data, len));
    }

    void push_hvcc(const std::vector<uint8_t>& hvcc) {
        push_hvcc(hvcc.data(), hvcc.size());
    }

    void push_auto(const uint8_t* data, size_t len, int64_t pts = 0) {
        check(hevc_decoder_push_auto(require_handle(), data, len, pts));
    }

    void push_auto(const std::vector<uint8_t>& data, int64_t pts = 0) {
        push_auto(data.data(), data.size(), pts);
    }

    void push_annex_b(const uint8_t* data, size_t len, int64_t pts = 0) {
        check(hevc_decoder_push_annex_b(require_handle(), data, len, pts));
    }

    void push_length_prefixed(
        const uint8_t* data, size_t len, uint8_t length_size = 0, int64_t pts = 0) {
        check(hevc_decoder_push_length_prefixed(require_handle(), data, len, length_size, pts));
    }

    void flush() { check(hevc_decoder_flush(require_handle())); }

    [[nodiscard]] HevcStreamInfo stream_info() const {
        HevcStreamInfo info{};
        check(hevc_decoder_get_stream_info(require_handle(), &info));
        return info;
    }

    [[nodiscard]] bool is_eos() const {
        const int32_t rc = hevc_decoder_is_eos(require_handle());
        if (rc < 0) {
            throw Error(rc, format_error(rc));
        }
        return rc != 0;
    }

    [[nodiscard]] std::string last_error() const {
        if (handle_ == 0) {
            return {};
        }
        std::string buf(256, '\0');
        const size_t full_len =
            hevc_decoder_last_error(handle_, reinterpret_cast<uint8_t*>(buf.data()), buf.size());
        if (full_len == 0) {
            return {};
        }
        if (full_len >= buf.size()) {
            buf.resize(full_len + 1, '\0');
            (void)hevc_decoder_last_error(
                handle_, reinterpret_cast<uint8_t*>(buf.data()), buf.size());
        }
        buf.resize(full_len);
        return buf;
    }

    std::optional<FrameMeta> pop_into(
        std::vector<uint8_t>& out, Format format = Format::Rgba8888, size_t stride_bytes = 0) {
        const uint64_t h = require_handle();
        if (out.empty()) {
            out.resize(4);
        }
        FrameMeta meta{};
        int32_t rc = hevc_decoder_pop_frame_strided(
            h,
            static_cast<int32_t>(format),
            stride_bytes,
            out.data(),
            out.size(),
            &meta.width,
            &meta.height,
            &meta.pts,
            &meta.written_bytes);
        if (rc == HEVC_ERR_BUFFER_TOO_SMALL && meta.written_bytes > out.size()) {
            out.resize(meta.written_bytes);
            rc = hevc_decoder_pop_frame_strided(
                h,
                static_cast<int32_t>(format),
                stride_bytes,
                out.data(),
                out.size(),
                &meta.width,
                &meta.height,
                &meta.pts,
                &meta.written_bytes);
        }
        if (rc == HEVC_FRAME_READY) {
            return meta;
        }
        if (rc == HEVC_NEED_MORE_DATA) {
            return std::nullopt;
        }
        throw Error(rc, format_error(rc));
    }

private:
    uint64_t handle_ = 0;

    [[nodiscard]] uint64_t require_handle() const {
        if (handle_ == 0) {
            throw Error(HEVC_ERR_INVALID_ARG, "v265::Decoder handle is closed");
        }
        return handle_;
    }

    void check(int32_t rc) const {
        if (rc != HEVC_OK) {
            throw Error(rc, format_error(rc));
        }
    }

    [[nodiscard]] std::string format_error(int32_t rc) const {
        std::string msg = last_error();
        if (!msg.empty()) {
            return msg;
        }
        return "v265 C ABI error code " + std::to_string(rc);
    }
};

[[nodiscard]] inline std::vector<uint8_t> encode_rgba_i_frame(
    uint32_t width, uint32_t height, const uint8_t* rgba, size_t rgba_len) {
    uint8_t* ptr = nullptr;
    size_t len = 0;
    const int32_t rc = hevc_encode_rgba_i_frame(width, height, rgba, rgba_len, &ptr, &len);
    if (rc != HEVC_OK || ptr == nullptr) {
        throw Error(rc, "hevc_encode_rgba_i_frame failed (" + std::to_string(rc) + ")");
    }
    struct Guard {
        uint8_t* p;
        size_t n;
        ~Guard() { hevc_free_buffer(p, n); }
    } guard{ptr, len};
    return std::vector<uint8_t>(ptr, ptr + len);
}

} // namespace v265

#endif // V265_HEVC_HPP
