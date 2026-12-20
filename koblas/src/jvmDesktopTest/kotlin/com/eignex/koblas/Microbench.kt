package com.eignex.koblas

/** Quick local timings for development. Use the lab for paired comparisons. */
internal object Microbench {
    @JvmStatic
    fun main(args: Array<String>) {
        require(args.size <= 3) { "Expected [operation] [length] [engine]" }
        val operation = args.getOrElse(0) { "dot" }
        val n = args.getOrNull(1)?.toInt() ?: 4096
        require(n in 1 until Int.MAX_VALUE)
        val engine = KoblasEngine.select(args.getOrElse(2) { "owned" })
        val x = DoubleArray(n + 1) { (it % 29 - 13) / 29.0 }
        val y = DoubleArray(n) { (it % 17 - 7) / 17.0 }
        println("$operation n=$n engine=${engine.name}")
        when (operation) {
            "dot" -> time { engine.dot(n, x, y, xOffset = it) }
            "asum" -> time { engine.asum(n, x, xOffset = it) }
            "nrm2" -> time { engine.nrm2(n, x, xOffset = it) }
            "sum" -> time { engine.sum(n, x, xOffset = it) }
            else -> error("Choose dot, asum, nrm2 or sum")
        }
    }

    private inline fun time(call: (Int) -> Double) {
        var sink = 0.0
        val samples = DoubleArray(9)
        for (sample in samples.indices) {
            var calls = 0L
            val start = System.nanoTime()
            do {
                // Alternate windows and consume every result to keep the arithmetic observable.
                repeat(32) { sink += call(it and 1) }
                calls += 32
            } while (System.nanoTime() - start < 50_000_000L)
            samples[sample] = (System.nanoTime() - start).toDouble() / calls
        }
        val measured = samples.drop(4).sorted()
        println("Median ${measured[measured.size / 2]} ns/op over five batches (checksum $sink)")
    }
}
