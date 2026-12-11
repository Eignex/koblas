package com.eignex.koblas.bench

import com.eignex.lab.bench.BenchCase
import com.eignex.lab.bench.BenchCli
import com.eignex.lab.bench.BenchRequest
import com.eignex.lab.bench.BenchSuite

/** Runs the owned JVM controls through the regular JMH adapter on an automatically selected worker. */
public object JvmStartupWarmLab : BenchSuite by KoblasLabSuite {
    @JvmStatic
    public fun main(args: Array<String>): Unit = BenchCli.execute(this, args)

    override fun plan(request: BenchRequest): List<BenchCase> {
        require(request.parameters["targets"] == "jvm-owned" && request.parameters["vendor"] == null)
        return KoblasLabSuite.plan(request).map { case ->
            case.copy(id = "owned-jvm/warm/${case.id.split('/', limit = 3).last()}",
                resources = case.resources.copy(requiredTags = emptySet()))
        }
    }
}
