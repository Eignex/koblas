package com.eignex.koblas.internal.storage

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotSame
import kotlin.test.assertSame

class BufferPoolTest {
    @Test
    fun `nested panels of the same size have independent storage`() {
        val pool = BufferPool()

        pool.borrow(1) { first ->
            pool.borrow(1) { second -> assertNotSame(first, second) }
        }

        assertEquals(2, pool.available(1))
    }

    @Test
    fun `a failed operation returns its scratch for reuse`() {
        val pool = BufferPool()
        val previous = pool.borrow(3) { it }

        assertFailsWith<IllegalStateException> {
            pool.borrow(3) { error("arithmetic failed") }
        }

        pool.borrow(3) { assertSame(previous, it) }
    }

    @Test
    fun `an unused panel retains no scratch`() {
        val pool = BufferPool()

        pool.borrow(0) { assertEquals(0, it.size) }

        assertEquals(0, pool.idleLengths())
    }

    @Test
    fun `eviction removes all buffers of the oldest length`() {
        val pool = fullPoolWithTwoEqualBuffers()

        pool.borrow(MAX_IDLE_LENGTHS + 1) {}

        assertEquals(0, pool.available(1))
        assertEquals(MAX_IDLE_LENGTHS, pool.idleLengths())
    }

    @Test
    fun `eviction uses the most recent return of each length`() {
        val pool = fullPoolWithTwoEqualBuffers()
        pool.borrow(1) {}

        pool.borrow(MAX_IDLE_LENGTHS + 1) {}

        assertEquals(2, pool.available(1))
        assertEquals(0, pool.available(2))
        assertEquals(MAX_IDLE_LENGTHS, pool.idleLengths())
    }

    private fun fullPoolWithTwoEqualBuffers(): BufferPool {
        val pool = BufferPool()
        pool.borrow(1) { pool.borrow(1) {} }
        for (length in 2..MAX_IDLE_LENGTHS) pool.borrow(length) {}
        return pool
    }
}
