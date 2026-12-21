package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.internal.engine.EngineImplementation
import com.eignex.koblas.internal.engine.EngineImplementation.Asum
import com.eignex.koblas.internal.engine.EngineImplementation.Axpy
import com.eignex.koblas.internal.engine.EngineImplementation.Copy
import com.eignex.koblas.internal.engine.EngineImplementation.Dot
import com.eignex.koblas.internal.engine.EngineImplementation.Gemm
import com.eignex.koblas.internal.engine.EngineImplementation.Gemmt
import com.eignex.koblas.internal.engine.EngineImplementation.Gemv
import com.eignex.koblas.internal.engine.EngineImplementation.GemvTransposed
import com.eignex.koblas.internal.engine.EngineImplementation.Ger
import com.eignex.koblas.internal.engine.EngineImplementation.Iamax
import com.eignex.koblas.internal.engine.EngineImplementation.Nrm2
import com.eignex.koblas.internal.engine.EngineImplementation.Rot
import com.eignex.koblas.internal.engine.EngineImplementation.Scale
import com.eignex.koblas.internal.engine.EngineImplementation.Swap
import com.eignex.koblas.internal.engine.EngineImplementation.Symm
import com.eignex.koblas.internal.engine.EngineImplementation.Symv
import com.eignex.koblas.internal.engine.EngineImplementation.Syr
import com.eignex.koblas.internal.engine.EngineImplementation.Syr2
import com.eignex.koblas.internal.engine.EngineImplementation.Syr2k
import com.eignex.koblas.internal.engine.EngineImplementation.Syrk
import com.eignex.koblas.internal.engine.EngineImplementation.Trmm
import com.eignex.koblas.internal.engine.EngineImplementation.Trmv
import com.eignex.koblas.internal.engine.EngineImplementation.TrmvTransposed
import com.eignex.koblas.internal.engine.EngineImplementation.Trsm
import com.eignex.koblas.internal.engine.EngineImplementation.Trsv
import com.eignex.koblas.internal.engine.EngineImplementation.TrsvTransposed

/** Case syntax and arithmetic identity share one specification; shapes remain routine-specific. */
internal class OperationSpec(
    val dimensions: Int,
    val implementation: EngineImplementation,
    val fixture: String = "uniform",
    val required: Set<String> = emptySet(),
    optional: Set<String> = emptySet(),
    val transposed: EngineImplementation? = null,
) {
    val allowed: Set<String> = required + optional
}

internal val operationSpecs: Map<String, OperationSpec> = mapOf(
    "dot" to OperationSpec(1, Dot, optional = setOf("stride")),
    "axpy" to OperationSpec(1, Axpy, optional = setOf("stride")),
    "scal" to OperationSpec(1, Scale, optional = setOf("stride")),
    "nrm2" to OperationSpec(1, Nrm2, optional = setOf("stride")),
    "asum" to OperationSpec(1, Asum, optional = setOf("stride")),
    "iamax" to OperationSpec(1, Iamax, optional = setOf("stride")),
    "swap" to OperationSpec(1, Swap, optional = setOf("stride")),
    "rot" to OperationSpec(1, Rot, optional = setOf("stride")),
    "copy" to OperationSpec(1, Copy, optional = setOf("stride")),
    "gemv" to OperationSpec(2, Gemv, optional = setOf("transA"), transposed = GemvTransposed),
    "symv" to OperationSpec(1, Symv, required = setOf("uplo")),
    "ger" to OperationSpec(2, Ger),
    "syr" to OperationSpec(1, Syr, required = setOf("uplo")),
    "syr2" to OperationSpec(1, Syr2, required = setOf("uplo")),
    "trsv" to OperationSpec(
        1,
        Trsv,
        fixture = "triangular",
        required = setOf("uplo", "transA", "diag"),
        transposed = TrsvTransposed,
    ),
    "trmv" to OperationSpec(
        1,
        Trmv,
        fixture = "triangular",
        required = setOf("uplo", "transA", "diag"),
        transposed = TrmvTransposed,
    ),
    "gemm" to OperationSpec(3, Gemm, optional = setOf("transA", "transB", "layout")),
    "symm" to OperationSpec(2, Symm, required = setOf("side", "uplo")),
    "gemmt" to OperationSpec(2, Gemmt, required = setOf("uplo", "transA", "transB")),
    "syrk" to OperationSpec(2, Syrk, required = setOf("uplo", "transA")),
    "syr2k" to OperationSpec(2, Syr2k, required = setOf("uplo", "transA")),
    "trsm" to OperationSpec(2, Trsm, fixture = "triangular", required = setOf("side", "uplo", "transA", "diag")),
    "trmm" to OperationSpec(2, Trmm, fixture = "triangular", required = setOf("side", "uplo", "transA", "diag")),
)

internal data class BenchCase(
    val operation: String,
    val dimensions: List<Int>,
    val fixture: String,
    val options: Map<String, String>,
    val id: String,
) {
    val stride: Int get() = option("stride", "1").toInt()
    val spec: OperationSpec get() = operationSpecs.getValue(operation)
    val implementation: EngineImplementation
        get() = if (flag("transA")) spec.transposed ?: spec.implementation else spec.implementation

    fun option(name: String, default: String): String = options[name] ?: default
    fun flag(name: String, default: String = "N"): Boolean = option(name, default) == "T"
    fun dimension(index: Int): Int = dimensions[index]

    /** Shape passed to the dispatcher for provider attribution outside timing. */
    fun routingKey(): RoutingKey {
        val selected = implementation
        val rows = dimension(0)
        if (selected.vector) return RoutingKey(selected, rows, 1, contiguous = stride == 1)
        val columns = dimensions.getOrNull(1) ?: rows
        return when (selected) {
            GemvTransposed -> RoutingKey(selected, columns, rows)
            Gemm -> RoutingKey(selected, rows, columns, dimension(2), borrowed = options["layout"] == "borrowed")
            Gemmt, Syrk, Syr2k -> RoutingKey(selected, rows, rows, depth = columns)
            Symm, Trmm, Trsm -> RoutingKey(
                selected,
                rows,
                columns,
                depth = if (options["side"] == "R") columns else rows,
            )
            else -> RoutingKey(selected, rows, columns)
        }
    }
}

internal data class RoutingKey(
    val operation: EngineImplementation,
    val rows: Int,
    val columns: Int,
    val depth: Int = 1,
    val borrowed: Boolean = false,
    val contiguous: Boolean = true,
) {
    fun provider(engine: KoblasEngine): String =
        engine.providerFor(operation, rows, columns, depth, contiguous, borrowed)
}

internal object Cases {
    private val fixtures = operationSpecs.values.mapTo(mutableSetOf()) { it.fixture }
    private val optionOrder = listOf("side", "uplo", "transA", "transB", "diag", "layout", "stride")
    private val defaults = mapOf("side" to "L", "uplo" to "L", "transA" to "N", "transB" to "N", "diag" to "N")

    fun parseSingle(line: String): BenchCase = parse(line).single()

    fun parse(text: String): List<BenchCase> {
        val cases = text.lineSequence().mapIndexedNotNull { index, raw ->
            val line = raw.trim()
            if (line.isEmpty() || line.startsWith('#')) null else parseLine(line, index + 1)
        }.toList()
        require(cases.isNotEmpty()) { "case file contains no cases" }
        val duplicate = cases.groupBy { it.id }.entries.firstOrNull { it.value.size > 1 }
        require(duplicate == null) { "duplicate case: ${duplicate?.key}" }
        return cases
    }

    private fun parseLine(line: String, lineNumber: Int): BenchCase {
        fun invalid(message: String): Nothing = throw IllegalArgumentException("line $lineNumber: $message")
        val parts = line.split('+')
        if (parts.size < 3 || parts.any { it.isEmpty() }) invalid("expected operation+dimensions+fixture")
        val operation = parts[0]
        val spec = operationSpecs[operation] ?: invalid("unknown operation '$operation'")
        val dimensions = parts[1].split('x').map {
            it.toIntOrNull()?.takeIf { value -> value > 0 } ?: invalid("invalid positive dimension '$it'")
        }
        if (dimensions.size != spec.dimensions) invalid("$operation requires ${spec.dimensions} dimensions")
        val fixture = parts[2]
        if (fixture !in fixtures) invalid("unknown fixture '$fixture'")
        val options = linkedMapOf<String, String>()
        for (field in parts.drop(3)) {
            val pair = field.split('=', limit = 2)
            if (pair.size != 2 || pair[0] !in optionOrder || pair[1].isEmpty()) invalid("unknown option '$field'")
            if (pair[0] in options) invalid("duplicate option '${pair[0]}'")
            validateOption(pair[0], pair[1], invalid = ::invalid)
            options[pair[0]] = pair[1]
        }
        validateCompatibility(operation, spec, fixture, options, invalid = ::invalid)
        val ordered = optionOrder.filter { it in options }.associateWith { options.getValue(it) }
        val id = (
            listOf(operation, dimensions.joinToString("x"), fixture) + ordered.map {
                "${it.key}=${it.value}"
            }
            ).joinToString("+")
        return BenchCase(operation, dimensions, fixture, ordered, id)
    }

    private fun validateOption(name: String, value: String, invalid: (String) -> Nothing) {
        when (name) {
            "side" -> if (value !in setOf("L", "R")) invalid("invalid side '$value'")
            "uplo" -> if (value !in setOf("L", "U")) invalid("invalid uplo '$value'")
            "transA", "transB" -> if (value !in setOf("N", "T")) invalid("invalid transpose '$value'")
            "diag" -> if (value !in setOf("N", "U")) invalid("invalid diag '$value'")
            "layout" -> if (value != "borrowed") invalid("layout must be borrowed")
            "stride" -> if (value.toIntOrNull()?.let { it != 0 && it != Int.MIN_VALUE } != true) {
                invalid("invalid stride '$value'")
            }
        }
    }

    private fun validateCompatibility(
        operation: String,
        spec: OperationSpec,
        fixture: String,
        options: Map<String, String>,
        invalid: (String) -> Nothing,
    ) {
        if (fixture != spec.fixture) invalid("$operation requires fixture '${spec.fixture}'")
        val incompatible = options.keys.firstOrNull { it !in spec.allowed }
        if (incompatible != null) invalid("option '$incompatible' is incompatible with $operation")
        val missing = spec.required.firstOrNull { it !in options }
        if (missing != null) invalid("$operation requires option '$missing'")
        val redundant = options.entries.firstOrNull { (name, value) ->
            name !in spec.required && defaults[name] == value
        }
        if (redundant != null) invalid("redundant default option '${redundant.key}=${redundant.value}'")
    }
}
