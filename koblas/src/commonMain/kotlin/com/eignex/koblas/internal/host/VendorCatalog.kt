package com.eignex.koblas.internal.host

import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.engine.OperatingSystem
import com.eignex.koblas.internal.engine.hostPlatform

/** Stands in for the user's home directory inside a vendor's candidate library path. */
private const val USER_HOME: String = "{home}"

/** Symbol every candidate must export to be accepted as a vendor library. */
internal val Vendor.keySymbol: String get() = "cblas_dgemm"

/** How this vendor is held to one compute thread; see [ThreadControl]. */
internal val Vendor.threadControl: ThreadControl
    get() = when (this) {
        Vendor.Accelerate -> ThreadControl.Environment
        Vendor.OneMkl -> ThreadControl.Mkl
        Vendor.Aocl -> ThreadControl.Blis
        Vendor.ArmPl -> ThreadControl.OpenMp
        Vendor.OpenBlas -> ThreadControl.OpenBlas
    }

/** Unix library file names tried in order. The first that opens and exports [keySymbol] wins. */
private val Vendor.unixCandidates: List<String>
    get() = when (this) {
        Vendor.Accelerate -> listOf("/System/Library/Frameworks/Accelerate.framework/Accelerate")

        // The default oneAPI installer puts the library under a versioned prefix outside the loader search path.
        Vendor.OneMkl -> listOf(
            "libmkl_rt.so.3",
            "libmkl_rt.so.2",
            "libmkl_rt.so",
            "$USER_HOME/intel/oneapi/mkl/latest/lib/libmkl_rt.so.3",
            "/opt/intel/oneapi/mkl/latest/lib/libmkl_rt.so.3",
        )

        // Serial builds come first; two sonames cover AMD AOCL 5 (libblis.so.5) and distro BLIS (libblis.so.4).
        Vendor.Aocl -> listOf(
            "libblis.so.5",
            "libblis.so.4",
            "libblis.so",
            "libblis-mt.so.5",
            "libblis-mt.so.4",
            "libblis-mt.so",
        )

        Vendor.ArmPl -> listOf("libarmpl_lp64.so", "libarmpl.so", "libarmpl_lp64_mp.so")

        Vendor.OpenBlas -> listOf("libopenblas.so.0", "libopenblas.so")
    }

/**
 * Windows uses DLL names; explicit Unix bindings retain the declared candidate paths. Accelerate is offered
 * only on macOS: an iOS process can load the same framework path, but no evidence covers it there.
 */
private fun Vendor.candidatesFor(operatingSystem: OperatingSystem): List<String> = when {
    this == Vendor.Accelerate && operatingSystem != OperatingSystem.MacOs -> emptyList()

    operatingSystem == OperatingSystem.Windows -> when (this) {
        Vendor.OneMkl -> listOf("mkl_rt.3.dll", "mkl_rt.2.dll", "mkl_rt.dll")

        Vendor.Aocl -> listOf(
            "libblis.dll",
            "AOCL-LibBlis-Win-dll.dll",
            "libblis-mt.dll",
            "AOCL-LibBlis-Win-MT-dll.dll",
            "aocl.dll",
        )

        Vendor.ArmPl -> listOf("armpl_lp64.dll", "armpl_lp64_mp.dll")

        Vendor.OpenBlas -> listOf("libopenblas.dll", "openblas.dll")

        Vendor.Accelerate -> emptyList()
    }

    else -> unixCandidates
}

/** Candidate paths with [USER_HOME] replaced by [home], or dropped when there is no home directory. */
internal fun Vendor.resolvedCandidates(
    home: String?,
    operatingSystem: OperatingSystem = hostPlatform().operatingSystem,
): List<String> = candidatesFor(operatingSystem).mapNotNull { candidate ->
    when {
        USER_HOME !in candidate -> candidate
        home.isNullOrEmpty() -> null
        else -> candidate.replace(USER_HOME, home.trimEnd('/'))
    }
}

/** Windows probes only absolute PATH entries so the working directory cannot supply a vendor DLL. */
internal fun Vendor.loadCandidates(home: String?, operatingSystem: OperatingSystem, searchPath: String?): List<String> {
    val names = resolvedCandidates(home, operatingSystem)
    if (operatingSystem != OperatingSystem.Windows) return names
    val directories = searchPath.orEmpty().split(';').map { it.trim().trim('"').replace('\\', '/') }
        .filter { it.isWindowsAbsolutePath() }.distinct()
    return names.flatMap { name -> directories.map { "${it.trimEnd('/')}/$name" } }
}

/** Drive rooted and UNC paths are independent of the current directory and the current drive. */
internal fun String.isWindowsAbsolutePath(): Boolean =
    (length >= 3 && this[0].isLetter() && this[1] == ':' && this[2] == '/') ||
        (startsWith("//") && split('/').filter { it.isNotEmpty() }.size >= 2)
