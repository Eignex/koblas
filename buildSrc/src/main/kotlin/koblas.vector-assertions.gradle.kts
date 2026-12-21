import org.gradle.api.tasks.testing.Test
import org.gradle.jvm.toolchain.JavaLanguageVersion
import org.gradle.jvm.toolchain.JavaLauncher
import org.gradle.process.ExecOperations
import org.jetbrains.kotlin.gradle.tasks.KotlinJvmCompile
import javax.inject.Inject

plugins {
    id("java-base")
}

val desktopJavaVersion = JavaLanguageVersion.of(25)
val desktopJavaCompiler = javaToolchains.compilerFor { languageVersion.set(desktopJavaVersion) }
val desktopJavaLauncher = javaToolchains.launcherFor { languageVersion.set(desktopJavaVersion) }

// Keep JDK 25 bytecode tool classes off the Gradle daemon's classpath when it runs on an older JDK.
val vectorAssertionsTestRuntime = configurations.create("vectorAssertionsTestRuntime") {
    isCanBeConsumed = false
    isCanBeResolved = true
    attributes {
        attribute(Category.CATEGORY_ATTRIBUTE, objects.named(Category.LIBRARY))
        attribute(Usage.USAGE_ATTRIBUTE, objects.named(Usage.JAVA_RUNTIME))
    }
}
dependencies {
    add(vectorAssertionsTestRuntime.name, "org.junit.jupiter:junit-jupiter:6.1.3")
    add(vectorAssertionsTestRuntime.name, "org.junit.platform:junit-platform-launcher:6.1.3")
}

val compileVectorAssertions = tasks.register<JavaCompile>("compileVectorAssertions") {
    javaCompiler.set(desktopJavaCompiler)
    options.release.set(25)
    source(layout.projectDirectory.dir("src/vectorAssertions/java"))
    classpath = files()
    destinationDirectory.set(layout.buildDirectory.dir("classes/vectorAssertions"))
}

val compileVectorAssertionsTest = tasks.register<JavaCompile>("compileVectorAssertionsTest") {
    javaCompiler.set(desktopJavaCompiler)
    options.release.set(25)
    source(layout.projectDirectory.dir("src/vectorAssertionsTest/java"))
    classpath = files(
        compileVectorAssertions.map { it.destinationDirectory },
        vectorAssertionsTestRuntime,
        configurations.named("jvmCompileClasspath"),
    )
    destinationDirectory.set(layout.buildDirectory.dir("classes/vectorAssertionsTest"))
}

val testVectorAssertions = tasks.register<Test>("testVectorAssertions") {
    group = "verification"
    description = "Runs the VectorAssertions bytecode pass unit tests."
    javaLauncher.set(desktopJavaLauncher)
    useJUnitPlatform()
    testClassesDirs = files(compileVectorAssertionsTest.map { it.destinationDirectory })
    classpath = files(
        compileVectorAssertions.map { it.destinationDirectory },
        compileVectorAssertionsTest.map { it.destinationDirectory },
        vectorAssertionsTestRuntime,
        configurations.named("jvmCompileClasspath"),
    )
}
tasks.named("check") { dependsOn(testVectorAssertions) }

class RetainJvmAssertions : Action<Task> {
    override fun execute(task: Task) {
        val suppressed = (task as KotlinJvmCompile).compilerOptions.freeCompilerArgs.get().filter {
            it.substringBefore('=') in setOf("-Xno-param-assertions", "-Xno-call-assertions", "-Xno-receiver-assertions") &&
                it.substringAfter('=', "true") != "false"
        }
        check(suppressed.isEmpty()) {
            "${task.path} must retain ordinary null assertions: $suppressed; use the local Vector assertion policy"
        }
    }
}

abstract class JvmAssertionPolicy @Inject constructor(private val execution: ExecOperations) : Action<Task> {
    lateinit var launcher: Provider<JavaLauncher>
    lateinit var toolClasspath: FileCollection
    override fun execute(task: Task) {
        execution.javaexec {
            executable = launcher.get().executablePath.asFile.absolutePath
            classpath = toolClasspath
            mainClass.set("com.eignex.koblas.bytecode.VectorAssertions")
            jvmArgs("--add-modules=jdk.incubator.vector")
            args((task as Jar).archiveFile.get().asFile.absolutePath)
        }
    }
}

tasks.withType<KotlinJvmCompile>().matching {
    it.name == "compileKotlinJvm" || it.name == "compileJava25KotlinJvm"
}.configureEach {
    doFirst(RetainJvmAssertions())
}

val vectorAssertionAction = objects.newInstance<JvmAssertionPolicy>().apply {
    launcher = desktopJavaLauncher
    toolClasspath = files(
        compileVectorAssertions.map { it.destinationDirectory },
        configurations.named("jvmCompileClasspath"),
    )
}
tasks.named<Jar>("jvmJar") {
    dependsOn(compileVectorAssertions)
    inputs.files(vectorAssertionAction.toolClasspath).withPropertyName("vectorAssertionTool")
        .withNormalizer(ClasspathNormalizer::class)
    inputs.property("localVectorAssertions", true)
    inputs.property("vectorAssertionJava", desktopJavaLauncher.map { "${it.metadata.vendor} ${it.metadata.javaRuntimeVersion}" })
    doLast(vectorAssertionAction)
}
