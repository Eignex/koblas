package com.eignex.koblas.internal.jvm25.host

import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemorySegment
import java.lang.foreign.SymbolLookup
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.invoke.MethodHandle
import java.nio.file.Path

/** Cached Kernel32 downcall handles so Windows probing does not re-bind them per PATH candidate. */
private object Kernel32 {
    private val linker = Linker.nativeLinker()

    // Kernel32 is a Windows KnownDLL, independent of the working directory and PATH.
    private val lookup = SymbolLookup.libraryLookup("kernel32.dll", Arena.global())

    val loadLibraryExW: MethodHandle = linker.downcallHandle(
        lookup.find("LoadLibraryExW").orElseThrow(),
        FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_INT),
    )
    val freeLibrary: MethodHandle = linker.downcallHandle(
        lookup.find("FreeLibrary").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS),
    )
    val getThreadErrorMode: MethodHandle = linker.downcallHandle(
        lookup.find("GetThreadErrorMode").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT),
    )
    val setThreadErrorMode: MethodHandle = linker.downcallHandle(
        lookup.find("SetThreadErrorMode").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, JAVA_INT, ADDRESS),
    )
    val getModuleHandleExW: MethodHandle = linker.downcallHandle(
        lookup.find("GetModuleHandleExW").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, JAVA_INT, ADDRESS, ADDRESS),
    )
    val getModuleFileNameW: MethodHandle = linker.downcallHandle(
        lookup.find("GetModuleFileNameW").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_INT),
    )
    val setEnvironmentVariableW: MethodHandle = linker.downcallHandle(
        lookup.find("SetEnvironmentVariableW").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS),
    )
}

/** Preload with the same dependency search and quiet failure policy as the Kotlin/Native Windows arm. */
@Suppress("UNUSED_PARAMETER")
internal fun windowsLibraryLookup(candidate: String, linker: Linker): SymbolLookup? {
    val previous = Kernel32.getThreadErrorMode.invokeExact() as Int
    if ((Kernel32.setThreadErrorMode.invokeExact(previous or FAIL_CRITICAL_ERRORS, MemorySegment.NULL) as Int) == 0) {
        return null
    }
    try {
        Arena.ofConfined().use { arena ->
            val path = arena.allocateFrom(candidate.replace('/', '\\'), Charsets.UTF_16LE)
            val module = Kernel32.loadLibraryExW.invokeExact(
                path, MemorySegment.NULL, SEARCH_DLL_DIRECTORY_AND_DEFAULTS,
            ) as MemorySegment
            if (module == MemorySegment.NULL) return null
            try {
                // The FFM lookup retains the already loaded module for the process lifetime.
                return SymbolLookup.libraryLookup(Path.of(candidate), Arena.global())
            } finally {
                val released = Kernel32.freeLibrary.invokeExact(module) as Int
                check(released != 0) { "Cannot release preloaded Windows library: $candidate" }
            }
        }
    } finally {
        val restored = Kernel32.setThreadErrorMode.invokeExact(previous, MemorySegment.NULL) as Int
        check(restored != 0) { "Cannot restore Windows thread error mode" }
    }
}

/** Resolve the actual DLL, including a forwarded export, through the Windows loader. */
internal fun windowsSymbolOwner(address: MemorySegment): String? = Arena.ofConfined().use { arena ->
    val owner = arena.allocate(ADDRESS)
    // FROM_ADDRESS | UNCHANGED_REFCOUNT keeps this query from retaining another module handle.
    if ((Kernel32.getModuleHandleExW.invokeExact(WINDOWS_MODULE_FLAGS, address, owner) as Int) == 0) return null
    val module = owner.get(ADDRESS, 0L)
    val path = arena.allocate(WINDOWS_PATH_CHARACTERS * 2L, 2L)
    val length = Kernel32.getModuleFileNameW.invokeExact(module, path, WINDOWS_PATH_CHARACTERS) as Int
    if (length <= 0 || length >= WINDOWS_PATH_CHARACTERS) return null
    path.getString(0L, Charsets.UTF_16LE)
}

internal fun windowsSetEnvironmentVariable(name: String, value: String) {
    Arena.ofConfined().use { arena ->
        val wideName = arena.allocateFrom(name, Charsets.UTF_16LE)
        val wideValue = arena.allocateFrom(value, Charsets.UTF_16LE)
        Kernel32.setEnvironmentVariableW.invokeExact(wideName, wideValue) as Int
    }
}

private const val FAIL_CRITICAL_ERRORS = 0x0001
private const val WINDOWS_PATH_CHARACTERS = 32768
private const val WINDOWS_MODULE_FLAGS = 6

// LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS excludes the working directory.
private const val SEARCH_DLL_DIRECTORY_AND_DEFAULTS = 0x1100
