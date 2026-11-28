import java.io.File
import java.security.MessageDigest
import javax.inject.Inject
import org.gradle.api.DefaultTask
import org.gradle.api.GradleException
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.FileSystemOperations
import org.gradle.api.provider.Property
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputFiles
import org.gradle.api.tasks.Internal
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import org.gradle.process.ExecOperations

plugins {
    `java-library`
    `maven-publish`
    signing
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
    withSourcesJar()
    withJavadocJar()
}

abstract class CargoBinaryTask
@Inject
constructor(
    private val exec: ExecOperations,
    private val files: FileSystemOperations,
) : DefaultTask() {
    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val workspaceSources: ConfigurableFileCollection

    @get:Internal abstract val workspaceDirectory: DirectoryProperty
    @get:Internal abstract val cargoTargetDirectory: DirectoryProperty

    @get:Input abstract val cargo: Property<String>
    @get:Input abstract val targetTriple: Property<String>
    @get:Input abstract val resourceSubdir: Property<String>
    @get:Input abstract val binaryName: Property<String>

    @get:OutputDirectory abstract val outputDirectory: DirectoryProperty

    @TaskAction
    fun buildBinary() {
        val workspace = workspaceDirectory.get().asFile
        val targetDir = cargoTargetDirectory.get().asFile
        val triple = targetTriple.get()
        val exeName = if (triple.contains("windows")) "${binaryName.get()}.exe" else binaryName.get()

        exec.exec {
            workingDir = workspace
            executable = cargo.get()
            args(
                "build",
                "--release",
                "--locked",
                "-p",
                "r8x-cli",
                "--target",
                triple,
            )
            environment("CARGO_TARGET_DIR", targetDir.absolutePath)
        }

        val built = targetDir.resolve("$triple/release/$exeName")
        if (!built.isFile) {
            throw GradleException("cargo did not produce $built")
        }

        val outRoot = outputDirectory.get().asFile
        files.delete { delete(outRoot) }
        val destDir = outRoot.resolve(resourceSubdir.get())
        destDir.mkdirs()

        val destBinary = destDir.resolve(exeName)
        built.copyTo(destBinary, overwrite = true)

        val sha256 = sha256Hex(destBinary)
        destDir.resolve("$exeName.sha256").writeText("$sha256\n", Charsets.UTF_8)
    }

    private fun sha256Hex(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                digest.update(buf, 0, n)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}

val r8xWorkspace = rootProject.projectDir.parentFile

val cargoBuildHost =
    tasks.register<CargoBinaryTask>("cargoBuildHost") {
        workspaceDirectory.set(r8xWorkspace)
        cargoTargetDirectory.set(r8xWorkspace.resolve("target"))
        workspaceSources.from(
            r8xWorkspace.resolve("Cargo.toml"),
            r8xWorkspace.resolve("Cargo.lock"),
            fileTree(r8xWorkspace.resolve("crates")) {
                include("*/Cargo.toml", "*/src/**")
            },
        )
        cargo.convention(
            providers
                .gradleProperty("r8x.cargo")
                .orElse(providers.environmentVariable("CARGO"))
                .orElse("cargo")
        )
        targetTriple.set("x86_64-unknown-linux-gnu")
        resourceSubdir.set("dev/ujhhgtg/r8x/native/linux-x86_64")
        binaryName.set("r8x")
        outputDirectory.set(layout.buildDirectory.dir("generated/cargo"))
    }

sourceSets.main {
    resources.srcDir(cargoBuildHost)
}

tasks.named<Jar>("sourcesJar") {
    exclude("dev/ujhhgtg/r8x/native/**")
}

publishing {
    publications {
        create<MavenPublication>("maven") {
            from(components["java"])
            pom {
                name.set("r8x natives (Linux x86_64)")
                description.set(
                    "Linux x86_64 native executable for r8x, loaded by dev.ujhhgtg.r8x:gradle-plugin."
                )
            }
        }
    }
}
