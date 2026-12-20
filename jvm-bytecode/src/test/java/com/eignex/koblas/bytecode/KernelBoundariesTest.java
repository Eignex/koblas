package com.eignex.koblas.bytecode;

import java.lang.classfile.ClassFile;
import java.lang.classfile.CodeBuilder;
import java.lang.constant.ClassDesc;
import java.lang.constant.DynamicCallSiteDesc;
import java.lang.constant.DynamicConstantDesc;
import java.lang.constant.MethodHandleDesc;
import java.lang.constant.MethodTypeDesc;
import java.util.function.Consumer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static java.lang.constant.ConstantDescs.*;
import static java.lang.constant.DirectMethodHandleDesc.Kind.STATIC;
import static org.junit.jupiter.api.Assertions.*;

public class KernelBoundariesTest {
    private static final ClassDesc LEAF = ClassDesc.of("com.eignex.koblas.internal.kernels.scalar.ScalarVectorKernels");
    private static final ClassDesc DOUBLES = CD_double.arrayType();
    private static final ClassDesc VECTOR = ClassDesc.of("jdk.incubator.vector.DoubleVector");
    private static final ClassDesc VECTOR_HELPER = ClassDesc.of("com.eignex.koblas.internal.VectorHelper");
    private static final ClassDesc SCHEDULE = ClassDesc.of("com.eignex.koblas.internal.scheduling.WindowFixture");

    @ParameterizedTest
    @ValueSource(strings = {"com.eignex.koblas.KoblasEngine", "com.eignex.koblas.internal.host.HostBlas"})
    void schedulesRejectEngineAndHostDeclarations(String name) {
        ClassDesc forbidden = ClassDesc.of(name);
        byte[] declaration = ClassFile.of().build(SCHEDULE, builder -> builder
            .withFlags(ClassFile.ACC_PUBLIC | ClassFile.ACC_ABSTRACT)
            .withMethod("product", MethodTypeDesc.of(CD_void, forbidden),
                ClassFile.ACC_PUBLIC | ClassFile.ACC_ABSTRACT, method -> {}));
        assertEquals(1, KernelBoundaries.violations(declaration).size());
    }

    @ParameterizedTest
    @ValueSource(strings = {"com.eignex.koblas.KoblasEngine", "com.eignex.koblas.internal.host.HostBlas"})
    void schedulesRejectEngineAndHostFields(String name) {
        ClassDesc forbidden = ClassDesc.of(name);
        byte[] holder = ClassFile.of().build(SCHEDULE, builder -> builder
            .withFlags(ClassFile.ACC_PUBLIC)
            .withField("ref", forbidden, ClassFile.ACC_PRIVATE));
        assertEquals(1, KernelBoundaries.violations(holder).size());
    }

    @ParameterizedTest
    @ValueSource(strings = {"com.eignex.koblas.KoblasEngine", "com.eignex.koblas.internal.host.HostBlas"})
    void schedulesRejectEngineAndHostCallsAndMethodHandles(String name) {
        ClassDesc forbidden = ClassDesc.of(name);
        ClassDesc helper = ClassDesc.of("external.Preparation");
        byte[] call = fixture(SCHEDULE, code -> code.aconst_null()
            .invokestatic(helper, "prepare", MethodTypeDesc.of(CD_void, forbidden)).return_());
        var handle = MethodHandleDesc.ofMethod(STATIC, helper, "prepare", MethodTypeDesc.of(CD_void, forbidden));
        byte[] mh = fixture(SCHEDULE, code -> code.ldc(handle).pop().return_());
        assertEquals(1, KernelBoundaries.violations(call).size());
        assertEquals(1, KernelBoundaries.violations(mh).size());
    }

    @Test
    void schedulesRejectDynamicEngineBoundaries() {
        ClassDesc engine = ClassDesc.of("com.eignex.koblas.KoblasEngine");
        ClassDesc factory = ClassDesc.of("external.Bootstrap");
        var bootstrap = MethodHandleDesc.ofMethod(STATIC, factory, "bootstrap", MethodTypeDesc.of(CD_Object));
        var dynamic = DynamicConstantDesc.ofNamed(bootstrap, "engine", engine);
        byte[] caller = fixture(SCHEDULE, code -> code.ldc(dynamic).pop().return_());
        assertEquals(1, KernelBoundaries.violations(caller).size());
    }

    @Test
    void schedulesMayCallPrimitiveKernelRoles() {
        ClassDesc kernels = ClassDesc.of("com.eignex.koblas.internal.kernels.KernelSet");
        byte[] caller = fixture(SCHEDULE, code -> code
            .getstatic(LEAF, "INSTANCE", LEAF).aconst_null().iconst_0().dconst_1().iconst_0().iconst_1()
            .invokevirtual(LEAF, "scale", MethodTypeDesc.of(CD_void, DOUBLES, CD_int, CD_double, CD_int, CD_int))
            .aconst_null().invokevirtual(kernels, "getPanels",
                MethodTypeDesc.of(ClassDesc.of("com.eignex.koblas.internal.kernels.PanelKernels"))).pop().return_());
        assertTrue(KernelBoundaries.violations(caller).isEmpty());
    }

    @Test
    void rejectsProjectCallsReturningVectorCarriers() {
        byte[] caller = fixture(ClassDesc.of("com.eignex.koblas.internal.jvm25.simd.Caller"), code -> code
            .invokestatic(VECTOR_HELPER, "load", MethodTypeDesc.of(VECTOR)).pop().return_());
        assertEquals(1, KernelBoundaries.violations(caller).size());
    }

    @Test
    void rejectsProjectCallsAcceptingVectorCarriers() {
        byte[] caller = fixture(ClassDesc.of("com.eignex.koblas.internal.jvm25.simd.Caller"), code -> code
            .aconst_null().invokestatic(VECTOR_HELPER, "store", MethodTypeDesc.of(CD_void, VECTOR)).return_());
        assertEquals(1, KernelBoundaries.violations(caller).size());
    }

    @Test
    void rejectsVectorCarriersInMethodHandlesAndDynamicBootstraps() {
        var handle = MethodHandleDesc.ofMethod(STATIC, VECTOR_HELPER, "fma", MethodTypeDesc.of(VECTOR, VECTOR));
        var bootstrap = MethodHandleDesc.ofMethod(STATIC, ClassDesc.of("java.lang.invoke.LambdaMetafactory"),
            "metafactory", MethodTypeDesc.of(CD_CallSite));
        var site = DynamicCallSiteDesc.of(bootstrap, "apply", MethodTypeDesc.of(CD_Object), handle);
        byte[] caller = fixture(ClassDesc.of("com.eignex.koblas.internal.jvm25.simd.Caller"), code -> code
            .invokedynamic(site).pop().return_());
        assertEquals(1, KernelBoundaries.violations(caller).size());
    }

    @Test
    void permitsJdkVectorApiCalls() {
        byte[] caller = fixture(ClassDesc.of("com.eignex.koblas.internal.jvm25.simd.Caller"), code -> code
            .aconst_null().invokestatic(VECTOR, "zero", MethodTypeDesc.of(VECTOR,
                ClassDesc.of("jdk.incubator.vector.VectorSpecies"))).pop().return_());
        assertTrue(KernelBoundaries.violations(caller).isEmpty());
    }

    @ParameterizedTest
    @ValueSource(strings = {
        "com.eignex.koblas.internal.kernels.HelperKt",
        "com.eignex.koblas.internal.scheduling.HelperKt",
        "com.eignex.koblas.internal.operations.HelperKt",
    })
    void rejectsErasedFunctionCallbacksInArithmetic(String owner) {
        ClassDesc helper = ClassDesc.of(owner);
        ClassDesc fn = ClassDesc.of("kotlin.jvm.functions.Function1");
        byte[] caller = fixture(ClassDesc.of("com.eignex.koblas.internal.Caller"), code -> code
            .aconst_null().invokestatic(helper, "run", MethodTypeDesc.of(CD_void, fn)).return_());
        assertEquals(1, KernelBoundaries.violations(caller).size());
    }

    @Test
    void permitsStartupFactoriesOutsideArithmetic() {
        ClassDesc selection = ClassDesc.of("com.eignex.koblas.internal.engine.EngineSelectionKt");
        ClassDesc fn = ClassDesc.of("kotlin.jvm.functions.Function0");
        byte[] caller = fixture(ClassDesc.of("com.eignex.koblas.internal.Caller"), code -> code
            .aconst_null().invokestatic(selection, "engineFromSetting", MethodTypeDesc.of(CD_Object, fn)).pop().return_());
        assertTrue(KernelBoundaries.violations(caller).isEmpty());
    }

    private static byte[] fixture(ClassDesc owner, Consumer<CodeBuilder> body) {
        return ClassFile.of().build(owner, builder -> builder
            .withFlags(ClassFile.ACC_PUBLIC)
            .withMethodBody("run", MethodTypeDesc.of(CD_void), ClassFile.ACC_PUBLIC | ClassFile.ACC_STATIC, body));
    }
}
