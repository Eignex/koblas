# Engine selection

Koblas exposes a shared engine through `koblas`, initialized from launch settings or else the `owned` engine.
Most applications need no setup. The `owned` engine routes between owned SIMD and scalar kernels under measured
cutoffs and never looks up a host library; a vendor library is loaded only when launch settings or an explicit
factory ask for one.

## Startup selection

Configure the engine during startup, before library calls or concurrent work begin:

```kotlin
import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.koblas

fun main() {
    koblas = KoblasEngine.scalar
}
```

Launch settings accept the names below via `-Dkoblas.engine=<name>` on JVM or `KOBLAS_ENGINE=<name>` in the
environment (JVM property takes precedence). Java applications can call `Koblas.setDefault(KoblasEngine.getScalar())`.

| Name | Selection |
|---|---|
| `owned` | Owned SIMD and scalar kernels under platform tuning, with no host library lookup. Default. |
| `auto` | Platform tuning with the first available compatible vendor above internal cutoffs. |
| `scalar` | Portable Kotlin, without SIMD or host library lookup. |
| `simd` | Owned JVM Vector API kernels with portable fallbacks (JDK 25+ with Vector API module and C2 compilation). |
| `accelerate`, `onemkl`, `openblas`, `aocl`, `armpl` | The named vendor for every exported operation, with portable fallback for missing exports. |

Names ignore case and surrounding whitespace; unknown or unavailable selections fail when resolved. The initial
default is constructed from launch settings before any programmatic assignment, so launch settings must be valid
even when overridden. Reads and writes of `koblas` are unsynchronized; callers own startup order and safe
publication.

## Enabling acceleration

On desktop JDK 25+, enable SIMD and optional native calls with:

```text
--add-modules=jdk.incubator.vector
--enable-native-access=ALL-UNNAMED
```

On the module path, use `--enable-native-access=com.eignex.koblas`. The default `owned` engine needs the
Vector API module and C2 compilation for SIMD; native access is needed for `auto` and named vendors.
If HotSpot runs without C2 (for example with `-Xint` or `-XX:TieredStopAtLevel=1`), owned kernels are scalar
and explicit SIMD selection is unavailable.

Host libraries must be compatible LP64 builds (32-bit BLAS indices) discoverable by the system loader. Windows
DLLs and their dependencies need an absolute directory on `PATH`; Linux oneMKL is also searched under
`~/intel/oneapi/mkl/latest` and `/opt/intel/oneapi/mkl/latest`.

With `auto`, selection keeps the first compatible host library in platform order and hands it calls above
internal measured cutoffs; smaller calls and missing exports stay on owned SIMD/scalar kernels. JDK 17–24,
Android and iOS automatically use portable Kotlin. See the [benchmark reference](koblas-bench/REFERENCE.md)
for tuning and measurement details.

## Explicit engines

Calls through an explicit `KoblasEngine` instance are independent of `koblas`:

- `KoblasEngine.scalar`: portable Kotlin engine.
- `KoblasEngine.simd`: owned JVM Vector API engine, or `null` when unavailable.
- `KoblasEngine.vendor(vendor)`: named vendor with portable fallback, or `null` when unavailable.
- `KoblasEngine.exactVendor(vendor)`: named vendor without portable fallback (throws on unexported routines), or `null` when unavailable.
- `KoblasEngine.select(name)`: resolves the same names as launch settings and throws when unknown or unavailable.
