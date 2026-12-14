package com.v265.hevc

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Pure-Rust H.265 / HEVC decoder wrapper backed by libhevc.so (16 KB ELF aligned).
 * Created by RORN (Neeraj Ror).
 */
class HevcDecoder(
    maxWidth: Int = 4096,
    maxHeight: Int = 2160,
    threads: Int = 0
) : AutoCloseable {

    data class DecodedFrame(
        val width: Int,
        val height: Int,
        val pts: Long,
        val byteCount: Int,
        val buffer: ByteBuffer
    )

    data class StreamInfo(
        val width: Int,
        val height: Int,
        val bitDepth: Int,
        val framesDecoded: Long,
        val queuedFrames: Long,
        val profileIdc: Int = 0,
        val levelIdc: Int = 0,
        val isHdr: Boolean = false,
        val maxCll: Int = 0,
        val maxFall: Int = 0,
        val framesDropped: Long = 0L,
        val errorsRecovered: Long = 0L
    )

    private var handle: Long = 0L
    private val metaScratch = LongArray(4)
    private val infoScratch = LongArray(12)

    init {
        ensureLoaded()
        handle = nativeCreate(maxWidth, maxHeight, threads)
        check(handle > 0L) { "Failed to create native H.265 decoder" }
    }

    fun reset() {
        checkOpen()
        nativeReset(handle)
    }

    fun setResilience(mode: Int) {
        checkOpen()
        nativeSetResilience(handle, mode)
    }

    fun setColorConfig(matrix: Int, fullRange: Boolean) {
        checkOpen()
        nativeSetColorConfig(handle, matrix, fullRange)
    }

    fun pushHvccConfig(hvcc: ByteArray, offset: Int = 0, length: Int = hvcc.size): Int {
        checkOpen()
        return nativePushHvccConfig(handle, hvcc, offset, length)
    }

    fun pushAuto(data: ByteArray, offset: Int = 0, length: Int = data.size, pts: Long = 0L): Int {
        checkOpen()
        return nativePushAuto(handle, data, offset, length, pts)
    }

    fun pushAnnexB(data: ByteArray, offset: Int = 0, length: Int = data.size, pts: Long = 0L): Int {
        checkOpen()
        return nativePushAnnexB(handle, data, offset, length, pts)
    }

    fun pushLengthPrefixed(
        data: ByteArray,
        offset: Int = 0,
        length: Int = data.size,
        lengthSize: Int = 0,
        pts: Long = 0L
    ): Int {
        checkOpen()
        return nativePushLengthPrefixed(handle, data, offset, length, lengthSize, pts)
    }

    /**
     * Zero-copy bitstream push from a direct ByteBuffer (e.g. MediaExtractor.readSampleData).
     */
    fun pushDirectAuto(
        directBuffer: ByteBuffer,
        offset: Int = directBuffer.position(),
        length: Int = directBuffer.remaining(),
        pts: Long = 0L
    ): Int {
        checkOpen()
        require(directBuffer.isDirect) { "Input buffer must be a direct ByteBuffer" }
        return nativePushDirectBuffer(handle, directBuffer, offset, length, FRAMING_AUTO, pts)
    }

    fun pushDirectAnnexB(
        directBuffer: ByteBuffer,
        offset: Int = directBuffer.position(),
        length: Int = directBuffer.remaining(),
        pts: Long = 0L
    ): Int {
        checkOpen()
        require(directBuffer.isDirect) { "Input buffer must be a direct ByteBuffer" }
        return nativePushDirectBuffer(handle, directBuffer, offset, length, FRAMING_ANNEX_B, pts)
    }

    fun pushDirectHvcc(
        directBuffer: ByteBuffer,
        offset: Int = directBuffer.position(),
        length: Int = directBuffer.remaining()
    ): Int {
        checkOpen()
        require(directBuffer.isDirect) { "Input buffer must be a direct ByteBuffer" }
        return nativePushDirectBuffer(handle, directBuffer, offset, length, FRAMING_HVCC, 0L)
    }

    fun pushDirectLengthPrefixed(
        directBuffer: ByteBuffer,
        offset: Int = directBuffer.position(),
        length: Int = directBuffer.remaining(),
        pts: Long = 0L
    ): Int {
        checkOpen()
        require(directBuffer.isDirect) { "Input buffer must be a direct ByteBuffer" }
        return nativePushDirectBuffer(handle, directBuffer, offset, length, FRAMING_LENGTH_PREFIXED, pts)
    }

    fun flush(): Int {
        checkOpen()
        return nativeFlush(handle)
    }

    fun isEosReached(): Boolean {
        checkOpen()
        return nativeIsEosReached(handle)
    }

    fun streamInfo(): StreamInfo {
        checkOpen()
        nativeGetStreamInfo(handle, infoScratch)
        return StreamInfo(
            width = infoScratch[0].toInt(),
            height = infoScratch[1].toInt(),
            bitDepth = infoScratch[2].toInt(),
            framesDecoded = infoScratch[3],
            queuedFrames = infoScratch[4],
            profileIdc = infoScratch[5].toInt(),
            levelIdc = infoScratch[6].toInt(),
            isHdr = infoScratch[7] != 0L,
            maxCll = infoScratch[8].toInt(),
            maxFall = infoScratch[9].toInt(),
            framesDropped = infoScratch[10],
            errorsRecovered = infoScratch[11]
        )
    }

    fun lastError(): String {
        return if (handle > 0L) nativeGetLastError(handle) else ""
    }

    /**
     * Pops the next RGBA8888 frame into a caller-owned direct ByteBuffer (reused across frames).
     */
    fun popRgbaInto(directRgbaBuffer: ByteBuffer): DecodedFrame? {
        return popFormattedInto(FMT_RGBA8888, 0, directRgbaBuffer)
    }

    /**
     * Pops the next frame into a caller-owned direct ByteBuffer in any supported pixel format.
     */
    fun popFormattedInto(
        pixelFormat: Int,
        strideBytes: Int = 0,
        directBuffer: ByteBuffer
    ): DecodedFrame? {
        checkOpen()
        require(directBuffer.isDirect) { "Output buffer must be a direct ByteBuffer" }
        directBuffer.clear()
        val rc = nativePopFormattedDirect(handle, pixelFormat, strideBytes, directBuffer, metaScratch)
        return when (rc) {
            1 -> {
                val byteCount = metaScratch[3].toInt()
                directBuffer.limit(byteCount)
                DecodedFrame(
                    width = metaScratch[0].toInt(),
                    height = metaScratch[1].toInt(),
                    pts = metaScratch[2],
                    byteCount = byteCount,
                    buffer = directBuffer
                )
            }
            2 -> null
            else -> throw IllegalStateException("Decode pop failed ($rc): ${lastError()}")
        }
    }

    /**
     * Pops an RGBA8888 frame into `directBuffer`, automatically allocating a larger direct ByteBuffer
     * if the stream resolution grew and native returned `-2` (BufferTooSmall).
     */
    fun popRgbaAutoGrow(directBuffer: ByteBuffer? = null): DecodedFrame? {
        return popFormattedAutoGrow(FMT_RGBA8888, 0, directBuffer)
    }

    /**
     * Pops a formatted frame, reallocating a direct ByteBuffer cleanly on `-2` (BufferTooSmall).
     */
    fun popFormattedAutoGrow(
        pixelFormat: Int,
        strideBytes: Int = 0,
        directBuffer: ByteBuffer? = null
    ): DecodedFrame? {
        checkOpen()
        var buf = directBuffer ?: ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())
        require(buf.isDirect) { "Output buffer must be a direct ByteBuffer" }
        buf.clear()
        var rc = nativePopFormattedDirect(handle, pixelFormat, strideBytes, buf, metaScratch)
        if (rc == -2) {
            val required = metaScratch[3].toInt()
            check(required > 0) { "Buffer too small and required size unavailable: ${lastError()}" }
            buf = ByteBuffer.allocateDirect(required).order(ByteOrder.nativeOrder())
            rc = nativePopFormattedDirect(handle, pixelFormat, strideBytes, buf, metaScratch)
        }
        return when (rc) {
            1 -> {
                val byteCount = metaScratch[3].toInt()
                buf.limit(byteCount)
                DecodedFrame(
                    width = metaScratch[0].toInt(),
                    height = metaScratch[1].toInt(),
                    pts = metaScratch[2],
                    byteCount = byteCount,
                    buffer = buf
                )
            }
            2 -> null
            else -> throw IllegalStateException("Decode pop failed ($rc): ${lastError()}")
        }
    }

    override fun close() {
        val h = handle
        if (h != 0L) {
            handle = 0L
            nativeDestroy(h)
        }
    }

    private fun checkOpen() {
        check(handle != 0L) { "HevcDecoder has already been closed" }
    }

    companion object {
        const val MATRIX_BT601 = 0
        const val MATRIX_BT709 = 1
        const val MATRIX_BT2020 = 2

        const val FMT_RGBA8888 = 0
        const val FMT_RGB888 = 1
        const val FMT_NV12 = 2
        const val FMT_BGRA8888 = 3
        const val FMT_I420 = 4
        const val FMT_P010 = 5

        const val RESILIENCE_STRICT = 0
        const val RESILIENCE_WAIT_FOR_IRAP = 1
        const val RESILIENCE_SKIP_CORRUPT = 2

        const val FRAMING_AUTO = 0
        const val FRAMING_ANNEX_B = 1
        const val FRAMING_HVCC = 2
        const val FRAMING_LENGTH_PREFIXED = 3

        @Volatile
        private var loaded = false

        @Synchronized
        fun ensureLoaded() {
            if (!loaded) {
                System.loadLibrary("hevc")
                check(nativeInit()) { "Failed to initialize native H.265 library" }
                loaded = true
            }
        }

        fun allocateDirectRgbaBuffer(width: Int, height: Int): ByteBuffer {
            val bytes = Math.multiplyExact(Math.multiplyExact(width, height), 4)
            return ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())
        }

        fun allocateDirectFormatBuffer(width: Int, height: Int, pixelFormat: Int): ByteBuffer {
            val pixels = Math.multiplyExact(width, height)
            val bytes = when (pixelFormat) {
                FMT_RGBA8888, FMT_BGRA8888 -> Math.multiplyExact(pixels, 4)
                FMT_RGB888 -> Math.multiplyExact(pixels, 3)
                FMT_NV12, FMT_I420 -> {
                    val uv = Math.multiplyExact((width + 1) / 2, (height + 1) / 2)
                    Math.addExact(pixels, Math.multiplyExact(uv, 2))
                }
                FMT_P010 -> {
                    val uv = Math.multiplyExact((width + 1) / 2, (height + 1) / 2)
                    Math.addExact(Math.multiplyExact(pixels, 2), Math.multiplyExact(uv, 4))
                }
                else -> throw IllegalArgumentException("Unsupported pixelFormat: $pixelFormat")
            }
            return ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())
        }

        fun encodeRgbaIFrame(width: Int, height: Int, rgba: ByteArray): ByteArray {
            ensureLoaded()
            return nativeEncodeRgbaIFrame(width, height, rgba)
        }

        @JvmStatic private external fun nativeInit(): Boolean
        @JvmStatic private external fun nativeCreate(maxWidth: Int, maxHeight: Int, threads: Int): Long
        @JvmStatic private external fun nativeDestroy(handle: Long)
        @JvmStatic private external fun nativeReset(handle: Long): Int
        @JvmStatic private external fun nativeSetResilience(handle: Long, mode: Int): Int
        @JvmStatic private external fun nativeSetColorConfig(handle: Long, matrix: Int, fullRange: Boolean): Int
        @JvmStatic private external fun nativePushHvccConfig(handle: Long, hvcc: ByteArray, offset: Int, length: Int): Int
        @JvmStatic private external fun nativePushAuto(handle: Long, data: ByteArray, offset: Int, length: Int, pts: Long): Int
        @JvmStatic private external fun nativePushAnnexB(handle: Long, data: ByteArray, offset: Int, length: Int, pts: Long): Int
        @JvmStatic private external fun nativePushLengthPrefixed(handle: Long, data: ByteArray, offset: Int, length: Int, lengthSize: Int, pts: Long): Int
        @JvmStatic private external fun nativePushDirectBuffer(handle: Long, directBuf: ByteBuffer, offset: Int, length: Int, framingMode: Int, pts: Long): Int
        @JvmStatic private external fun nativeFlush(handle: Long): Int
        @JvmStatic private external fun nativeIsEosReached(handle: Long): Boolean
        @JvmStatic private external fun nativeGetStreamInfo(handle: Long, outInfo: LongArray): Int
        @JvmStatic private external fun nativeGetLastError(handle: Long): String
        @JvmStatic private external fun nativePopRgbaDirect(handle: Long, outDirectBuf: ByteBuffer, outMeta: LongArray): Int
        @JvmStatic private external fun nativePopFormattedDirect(handle: Long, pixelFormat: Int, strideBytes: Int, outDirectBuf: ByteBuffer, outMeta: LongArray): Int
        @JvmStatic private external fun nativeEncodeRgbaIFrame(width: Int, height: Int, rgba: ByteArray): ByteArray
    }
}
