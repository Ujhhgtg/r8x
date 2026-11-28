package dev.ujhhgtg.r8x.gradle

import com.android.build.gradle.internal.tasks.R8Task
import com.android.utils.FileUtils
import org.gradle.api.Action
import org.gradle.api.GradleException
import org.gradle.api.Task
import org.gradle.api.file.RegularFile
import org.gradle.api.provider.Provider
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.nio.charset.StandardCharsets
import java.util.concurrent.ConcurrentHashMap

internal object R8xTimingRegistry {
    private val starts = ConcurrentHashMap<String, Long>()

    fun markStart(taskPath: String) {
        starts[taskPath] = System.nanoTime()
    }

    fun takeElapsedMillis(taskPath: String): Long? {
        val started = starts.remove(taskPath) ?: return null
        return (System.nanoTime() - started) / 1_000_000L
    }
}

internal fun cleanTaskOutputs(task: Task) {
    for (file in task.outputs.files) {
        if (file.isDirectory) {
            FileUtils.deleteDirectoryContents(file)
        } else {
            FileUtils.deletePath(file)
        }
    }
}

internal class R8xUpstreamBannerAction(
    private val taskPath: String,
) : Action<Task> {
    override fun execute(task: Task) {
        task.logger.warn(
            "[r8x] FALLBACK TO UPSTREAM R8 enabled via -Pr8x.useUpstreamR8=true for $taskPath (excluded from r8x benchmarks)"
        )
    }
}

internal class R8xCaptureAction(
    private val captureFilePath: String,
    private val aaptRulesFile: Provider<RegularFile>,
) : Action<Task> {
    override fun execute(task: Task) {
        val r8Task = task as R8Task
        val extraAaptRules = aaptRulesFile.orNull?.asFile
        val json = R8xRequestSerializer.buildRequestJson(r8Task, extraAaptRules)
        val outFile = File(captureFilePath)
        outFile.parentFile?.mkdirs()
        outFile.writeText(json, StandardCharsets.UTF_8)
        task.logger.lifecycle("[r8x] CAPTURED_REQUEST task=${task.path} file=${outFile.absolutePath}")
    }
}

internal class R8xTimingStartAction : Action<Task> {
    override fun execute(task: Task) {
        R8xTimingRegistry.markStart(task.path)
    }
}

internal class R8xTimingEndAction(
    private val engineLabel: String,
) : Action<Task> {
    override fun execute(task: Task) {
        val elapsedMs = R8xTimingRegistry.takeElapsedMillis(task.path) ?: -1L
        task.logger.lifecycle("[r8x] TIMING task=${task.path} engine=$engineLabel elapsed_ms=$elapsedMs")
        if (task is R8Task) {
            val dexDir = task.outputDex.orNull?.asFile
            if (dexDir != null && dexDir.isDirectory) {
                val dexFiles =
                    dexDir.walkTopDown().filter { it.isFile && it.extension.equals("dex", ignoreCase = true) }.toList()
                val totalBytes = dexFiles.sumOf { it.length() }
                task.logger.lifecycle(
                    "[r8x] DEX_SUMMARY task=${task.path} files=${dexFiles.size} bytes=$totalBytes"
                )
            }
        }
    }
}

internal class R8xMinifyAction(
    private val explicitBinaryPath: String?,
    private val r8xRootDirPath: String?,
    private val autoBuild: Boolean,
    private val gradleUserHomePath: String,
    private val aaptRulesFile: Provider<RegularFile>,
    private val captureFilePath: String?,
) : Action<Task> {
    override fun execute(task: Task) {
        val r8Task = task as R8Task
        if (r8Task.resourceShrinkingParams.enabled.get() &&
            !r8Task.resourceShrinkingParams.featureLinkedResourcesInputFiles.isEmpty
        ) {
            throw GradleException("r8x does not receive dynamic-feature code roots; use -Pr8x.useUpstreamR8=true for feature resource shrinking")
        }
        cleanTaskOutputs(r8Task)

        val extraAaptRules = aaptRulesFile.orNull?.asFile
        val requestJson = R8xRequestSerializer.buildRequestJson(r8Task, extraAaptRules)

        val requestFile = File(r8Task.temporaryDir, "r8x-request.json")
        requestFile.parentFile?.mkdirs()
        requestFile.writeText(requestJson, StandardCharsets.UTF_8)

        if (captureFilePath != null) {
            val captureFile = File(captureFilePath)
            captureFile.parentFile?.mkdirs()
            captureFile.writeText(requestJson, StandardCharsets.UTF_8)
            r8Task.logger.lifecycle(
                "[r8x] CAPTURED_REQUEST task=${r8Task.path} file=${captureFile.absolutePath}"
            )
        }

        val binary = resolveBinary(r8Task)
        val r8xStartNs = System.nanoTime()
        val exitCode = invokeR8xBinary(r8Task, binary, requestFile)
        val r8xMs = (System.nanoTime() - r8xStartNs) / 1_000_000L
        if (exitCode != 0) {
            cleanTaskOutputs(r8Task)
            throw GradleException(
                "[r8x] Compilation failed for ${r8Task.path} with exit code $exitCode " +
                    "(pass -Pr8x.useUpstreamR8=true to fall back to upstream R8)"
            )
        }

        try {
            if (r8Task.resourceShrinkingParams.enabled.get()) {
                r8Task.resourceShrinkingParams.saveOutputBuiltArtifactsMetadata()
            }

            ensureAuxiliaryOutputs(r8Task)
        } catch (t: Throwable) {
            cleanTaskOutputs(r8Task)
            throw t
        }

        r8Task.logger.lifecycle(
            "[r8x] PHASE_TIMING task=${r8Task.path} r8x_ms=$r8xMs"
        )
    }

    private fun resolveBinary(task: R8Task): File {
        if (explicitBinaryPath != null) {
            val binary = File(explicitBinaryPath)
            if (binary.isFile && binary.canExecute()) {
                return binary
            }
            throw GradleException(
                "[r8x] Explicit binary not found or not executable at ${binary.absolutePath}"
            )
        }

        if (r8xRootDirPath != null) {
            return resolveOrBuildFromWorkspace(task, File(r8xRootDirPath))
        }

        return R8xNativeBinary.extractBundled(File(gradleUserHomePath))
    }

    private fun resolveOrBuildFromWorkspace(task: R8Task, rootDir: File): File {
        val binary = File(rootDir, "target/release/${R8xNativeBinary.executableName()}")
        if (binary.isFile && binary.canExecute()) {
            return binary
        }
        if (!autoBuild) {
            throw GradleException(
                "[r8x] Binary not found or not executable at ${binary.absolutePath} (and r8x.autoBuild=false)"
            )
        }
        if (!rootDir.isDirectory) {
            throw GradleException(
                "[r8x] Cannot auto-build r8x: workspace directory missing at ${rootDir.absolutePath}"
            )
        }

        task.logger.lifecycle("[r8x] Building native binary in ${rootDir.absolutePath}...")
        val pb = ProcessBuilder("cargo", "build", "--release", "-p", "r8x-cli")
        pb.directory(rootDir)
        pb.redirectErrorStream(true)
        val proc = pb.start()
        BufferedReader(InputStreamReader(proc.inputStream, StandardCharsets.UTF_8)).use { reader ->
            reader.lineSequence().forEach { line -> task.logger.lifecycle("[r8x:cargo] $line") }
        }
        val rc = proc.waitFor()
        if (rc != 0) {
            throw GradleException("[r8x] cargo build --release -p r8x-cli failed with exit code $rc")
        }
        if (!binary.isFile || !binary.canExecute()) {
            throw GradleException(
                "[r8x] cargo build succeeded, but binary is still missing at ${binary.absolutePath}"
            )
        }
        return binary
    }

    private fun invokeR8xBinary(task: R8Task, binary: File, requestFile: File): Int {
        val pb = ProcessBuilder(binary.absolutePath, "--request", requestFile.absolutePath)
        pb.redirectErrorStream(true)
        val proc = pb.start()
        BufferedReader(InputStreamReader(proc.inputStream, StandardCharsets.UTF_8)).use { reader ->
            reader.lineSequence().forEach { line ->
                when {
                    line.startsWith("[r8x:error]") -> task.logger.error(line)
                    line.startsWith("[r8x:warn]") -> task.logger.warn(line)
                    else -> task.logger.lifecycle(line)
                }
            }
        }
        return proc.waitFor()
    }

    private fun ensureAuxiliaryOutputs(task: R8Task) {
        touchIfAbsent(task.mappingPartitionFile.orNull?.asFile, "")
        touchIfAbsent(task.proguardSeedsOutput.orNull?.asFile, "")
        touchIfAbsent(task.proguardUsageOutput.orNull?.asFile, "")
        touchIfAbsent(task.proguardConfigurationOutput.orNull?.asFile, "")
        touchIfAbsent(task.missingKeepRulesOutput.orNull?.asFile, "")
        touchIfAbsent(task.r8Metadata.orNull?.asFile, "{}\n")
        if (task.enableR8ConfigurationAnalyzerReport.orNull == true) {
            touchIfAbsent(task.r8ConfigurationAnalyzerDataOutput.orNull?.asFile, "")
            touchIfAbsent(task.r8ConfigurationAnalyzerReportOutput.orNull?.asFile, "")
        }
    }

    private fun touchIfAbsent(file: File?, content: String) {
        if (file != null && !file.exists()) {
            file.parentFile?.mkdirs()
            file.writeText(content, StandardCharsets.UTF_8)
        }
    }
}
