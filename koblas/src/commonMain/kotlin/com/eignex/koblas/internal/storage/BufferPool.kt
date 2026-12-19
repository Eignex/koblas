package com.eignex.koblas.internal.storage

/**
 * Call-local temporary [DoubleArray] buffers lent by exact length and retained under a bound on idle lengths.
 *
 * [MAX_IDLE_LENGTHS] accommodates repeated shapes within one blocked Level 3 routine; evicting the least
 * recently returned length bounds retention across changing shapes. Only lent buffers can be returned.
 */
internal class BufferPool {
    private val idle = ArrayList<DoubleArray>()
    private val lent = ArrayList<DoubleArray>()

    fun take(size: Int): DoubleArray {
        require(size >= 0) { "buffer size must not be negative, got $size" }
        val index = idleWithSize(size)
        val buffer = if (index >= 0) idle.removeAt(index) else DoubleArray(size)
        lent += buffer
        return buffer
    }

    fun release(buffer: DoubleArray) {
        val index = lentIndexOf(buffer)
        check(index >= 0) { "released a buffer this pool did not lend" }
        lent.removeAt(index)
        makeRoomFor(buffer.size)
        idle += buffer
    }

    fun available(size: Int): Int {
        var count = 0
        for (i in idle.indices) if (idle[i].size == size) count++
        return count
    }

    /** Counts distinct idle lengths without allocating a set on every release. */
    fun idleLengths(): Int {
        var count = 0
        for (i in idle.indices) {
            var seen = false
            for (j in 0 until i) {
                if (idle[j].size == idle[i].size) {
                    seen = true
                    break
                }
            }
            if (!seen) count++
        }
        return count
    }

    /** Evicts all buffers of the least recently returned length when [size] would exceed the bound. */
    private fun makeRoomFor(size: Int) {
        if (idleWithSize(size) >= 0 || idleLengths() < MAX_IDLE_LENGTHS) return
        val oldest = leastRecentlyReturnedLength()
        for (i in idle.lastIndex downTo 0) if (idle[i].size == oldest) idle.removeAt(i)
    }

    private fun leastRecentlyReturnedLength(): Int {
        for (i in idle.indices) {
            val size = idle[i].size
            var returnedAgain = false
            for (j in i + 1 until idle.size) {
                if (idle[j].size == size) {
                    returnedAgain = true
                    break
                }
            }
            if (!returnedAgain) return size
        }
        error("no idle buffer to evict")
    }

    private fun idleWithSize(size: Int): Int {
        for (i in idle.indices) if (idle[i].size == size) return i
        return -1
    }

    private fun lentIndexOf(buffer: DoubleArray): Int {
        for (i in lent.indices) if (lent[i] === buffer) return i
        return -1
    }
}

/** Distinct idle lengths retained per pool. */
internal const val MAX_IDLE_LENGTHS = 8

internal inline fun <T> BufferPool?.borrow(size: Int, block: (DoubleArray) -> T): T {
    val buffer = this?.take(size) ?: DoubleArray(size)
    try {
        return block(buffer)
    } finally {
        this?.release(buffer)
    }
}

private val EMPTY_BUFFER = DoubleArray(0)

/** Unused panels consume neither a loan nor a retained length. */
internal inline fun <T> BufferPool?.borrowOptional(size: Int, block: (DoubleArray) -> T): T =
    if (size == 0) block(EMPTY_BUFFER) else borrow(size, block)
