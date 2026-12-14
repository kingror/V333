#ifndef V265_HEVC_H
#define V265_HEVC_H

/* Pure-Rust H.265 / HEVC Cross-Platform Codec C ABI — Created by RORN (Neeraj Ror) */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
#define HEVC_OK                   0
#define HEVC_FRAME_READY          1
#define HEVC_NEED_MORE_DATA       2
#define HEVC_ERR_INVALID_ARG     -1
#define HEVC_ERR_BUFFER_TOO_SMALL -2
#define HEVC_ERR_DECODE          -3
#define HEVC_ERR_PANIC          -99

/* Color matrices for hevc_decoder_set_color */
#define HEVC_MATRIX_BT601         0
#define HEVC_MATRIX_BT709         1
#define HEVC_MATRIX_BT2020        2

/* Output pixel formats for hevc_decoder_pop_frame / hevc_decoder_pop_frame_strided */
#define HEVC_FMT_RGBA8888         0
#define HEVC_FMT_RGB888           1
#define HEVC_FMT_NV12             2
#define HEVC_FMT_BGRA8888         3
#define HEVC_FMT_I420             4
#define HEVC_FMT_P010             5

/* Error resilience modes for hevc_decoder_set_resilience */
#define HEVC_RESILIENCE_STRICT        0
#define HEVC_RESILIENCE_WAIT_FOR_IRAP 1
#define HEVC_RESILIENCE_SKIP_CORRUPT  2

typedef struct HevcStreamInfo {
    uint32_t active_width;
    uint32_t active_height;
    uint8_t  active_bit_depth;
    uint8_t  profile_idc;
    uint8_t  level_idc;
    uint8_t  is_hdr;
    uint32_t reserved_head;
    uint64_t frames_decoded;
    uint64_t frames_dropped;
    uint64_t errors_recovered;
    uint64_t queued_frames;
    uint16_t max_cll;
    uint16_t max_fall;
    int32_t  color_matrix;
    int32_t  full_range;
    uint32_t reserved_tail;
} HevcStreamInfo;

const char *hevc_version(void);

uint64_t hevc_decoder_create(uint32_t max_width, uint32_t max_height, uint32_t threads);
int32_t  hevc_decoder_destroy(uint64_t handle);
int32_t  hevc_decoder_reset(uint64_t handle);
int32_t  hevc_decoder_set_resilience(uint64_t handle, int32_t mode);
int32_t  hevc_decoder_set_color(uint64_t handle, int32_t matrix, int32_t full_range);

int32_t  hevc_decoder_push_hvcc(uint64_t handle, const uint8_t *hvcc, size_t len);
int32_t  hevc_decoder_push_auto(uint64_t handle, const uint8_t *data, size_t len, int64_t pts);
int32_t  hevc_decoder_push_annex_b(uint64_t handle, const uint8_t *data, size_t len, int64_t pts);
int32_t  hevc_decoder_push_length_prefixed(
    uint64_t handle,
    const uint8_t *data,
    size_t len,
    uint8_t length_size,
    int64_t pts
);
int32_t  hevc_decoder_flush(uint64_t handle);

int32_t  hevc_decoder_get_stream_info(uint64_t handle, HevcStreamInfo *out_info);
int32_t  hevc_decoder_is_eos(uint64_t handle);
size_t   hevc_decoder_last_error(uint64_t handle, uint8_t *out_buf, size_t out_cap);

int32_t  hevc_decoder_pop_frame(
    uint64_t handle,
    int32_t pixel_format,
    uint8_t *out_buf,
    size_t out_cap,
    uint32_t *out_width,
    uint32_t *out_height,
    int64_t *out_pts,
    size_t *out_bytes
);

int32_t  hevc_decoder_pop_frame_strided(
    uint64_t handle,
    int32_t pixel_format,
    size_t stride_bytes,
    uint8_t *out_buf,
    size_t out_cap,
    uint32_t *out_width,
    uint32_t *out_height,
    int64_t *out_pts,
    size_t *out_bytes
);

int32_t  hevc_scale_rgba_bilinear(
    const uint8_t *src,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t dst_w,
    uint32_t dst_h,
    uint8_t *dst,
    size_t dst_cap
);

int32_t  hevc_encode_rgba_i_frame(
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len,
    uint8_t **out_ptr,
    size_t *out_len
);
void     hevc_free_buffer(uint8_t *ptr, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* V265_HEVC_H */
