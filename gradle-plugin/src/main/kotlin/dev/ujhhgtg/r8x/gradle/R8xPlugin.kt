package dev.ujhhgtg.r8x.gradle

import com.android.build.gradle.internal.res.LinkApplicationAndroidResourcesTask
import com.android.build.gradle.internal.tasks.R8Task
import org.gradle.api.Action
import org.gradle.api.Plugin
import org.gradle.api.Project
import org.gradle.api.file.RegularFile
import org.gradle.api.provider.Provider
import org.gradle.api.tasks.PathSensitivity
import java.io.File

/**
 * Gradle plugin that replaces Android's `R8Task` execution with the native `r8x` binary.
 *
 * Can be applied either directly to Android application/library modules or to the root project
 * (in which case it configures all Android application subprojects).
 *
 * Properties:
 * - `-Pr8x.enabled=true|false` toggles `r8x` (defaults to `true`).
 * - `-Pr8x.useUpstreamR8=true` forces upstream R8 with a fallback banner.
 * - `-Pr8x.variants=Release,LocalRelease` optionally restricts interception to matching variant names.
 * - `-Pr8x.binary=/path/to/r8x` overrides the `r8x` executable path instead of using the bundled binary.
 * - `-Pr8x.rootDir=/path/to/r8x` uses a local `r8x` Cargo workspace (with optional `-Pr8x.autoBuild=true`).
 * - `-Pr8x.captureRequest=true` dumps deterministic `CompileRequest` JSON files.
 * - `-Pr8x.captureDir=/path/to/dir` overrides where captured request JSON files are written.
 * - `-Pr8x.timing=true|false` logs task elapsed time and emitted DEX byte totals.
 */
class R8xPlugin : Plugin<Project> {
    override fun apply(target: Project) {
        val config = PluginConfig.from(target)

        configureWhenAndroidApplied(target, config)
        if (target.path == ":") {
            target.gradle.beforeProject(
                Action<Project> {
                    if (this != target) {
                        configureWhenAndroidApplied(this, config)
                    }
                }
            )
        }
    }

    private fun configureWhenAndroidApplied(project: Project, config: PluginConfig) {
        project.plugins.withId("com.android.application") {
            configureAndroidProject(project, config)
        }
        project.plugins.withId("com.android.library") {
            configureAndroidProject(project, config)
        }
    }

    private fun configureAndroidProject(project: Project, config: PluginConfig) {
        val extra = project.extensions.extraProperties
        if (extra.has(CONFIGURED_MARKER)) {
            return
        }
        extra.set(CONFIGURED_MARKER, true)

        val projectSlug =
            project.path.removePrefix(":").replace(':', '-').ifEmpty { project.name }

        project.tasks.withType(R8Task::class.java).configureEach {
            val task = this
            val variantCap = extractVariantName(task.name) ?: return@configureEach
            if (variantCap.endsWith("AndroidTest") || variantCap.endsWith("UnitTest")) {
                return@configureEach
            }
            if (config.allowedVariants != null && variantCap.lowercase() !in config.allowedVariants) {
                return@configureEach
            }

            val variantLower = variantCap.replaceFirstChar { it.lowercase() }
            val captureFilePath =
                File(config.captureDir, "$projectSlug-$variantLower.request.json").absolutePath

            val processResourcesName = "process${variantCap}Resources"
            val aaptRulesProvider: Provider<RegularFile> =
                if (project.tasks.names.contains(processResourcesName)) {
                    project.tasks
                        .named(processResourcesName, LinkApplicationAndroidResourcesTask::class.java)
                        .flatMap { it.proguardOutputFile }
                } else {
                    project.objects.fileProperty()
                }

            task.inputs.property("r8xEngine", if (config.r8xActive) "r8x" else "upstream_r8")

            if (config.r8xActive || config.captureRequest) {
                task.inputs
                    .file(aaptRulesProvider)
                    .optional()
                    .withPropertyName("r8xAaptRules")
                    .withPathSensitivity(PathSensitivity.NAME_ONLY)
            }

            if (config.r8xActive) {
                registerBinaryInput(task, config)
                task.actions.clear()
                if (config.timing) {
                    task.doFirst(R8xTimingStartAction())
                }
                task.doLast(
                    R8xMinifyAction(
                        explicitBinaryPath = config.explicitBinaryPath,
                        r8xRootDirPath = config.explicitRootDirPath,
                        autoBuild = config.autoBuild,
                        gradleUserHomePath = config.gradleUserHomePath,
                        aaptRulesFile = aaptRulesProvider,
                        captureFilePath = if (config.captureRequest) captureFilePath else null,
                    )
                )
                if (config.timing) {
                    task.doLast(R8xTimingEndAction(engineLabel = "r8x"))
                }
            } else {
                if (config.useUpstreamR8) {
                    task.doFirst(R8xUpstreamBannerAction(task.path))
                }
                if (config.captureRequest) {
                    task.doFirst(R8xCaptureAction(captureFilePath, aaptRulesProvider))
                }
                if (config.timing) {
                    task.doFirst(R8xTimingStartAction())
                    task.doLast(R8xTimingEndAction(engineLabel = "upstream_r8"))
                }
            }
        }
    }

    private fun registerBinaryInput(task: R8Task, config: PluginConfig) {
        val explicitBinary = config.explicitBinaryPath
        if (explicitBinary != null) {
            task.inputs
                .file(explicitBinary)
                .optional()
                .withPropertyName("r8xBinary")
                .withPathSensitivity(PathSensitivity.NAME_ONLY)
            return
        }
        val explicitRoot = config.explicitRootDirPath
        if (explicitRoot != null) {
            val localBinary = File(explicitRoot, "target/release/${R8xNativeBinary.executableName()}")
            task.inputs
                .file(localBinary)
                .optional()
                .withPropertyName("r8xBinary")
                .withPathSensitivity(PathSensitivity.NAME_ONLY)
            return
        }
        val bundled = R8xNativeBinary.bundledInfo()
        if (bundled != null) {
            task.inputs.property("r8xBundledBinarySha256", bundled.sha256)
        }
    }

    private fun extractVariantName(taskName: String): String? {
        if (!taskName.startsWith("minify") || !taskName.endsWith("WithR8")) {
            return null
        }
        val variant = taskName.removePrefix("minify").removeSuffix("WithR8")
        return variant.takeIf { it.isNotEmpty() }
    }

    private data class PluginConfig(
        val r8xActive: Boolean,
        val useUpstreamR8: Boolean,
        val captureRequest: Boolean,
        val timing: Boolean,
        val explicitBinaryPath: String?,
        val explicitRootDirPath: String?,
        val autoBuild: Boolean,
        val captureDir: String,
        val gradleUserHomePath: String,
        val allowedVariants: Set<String>?,
    ) {
        companion object {
            fun from(target: Project): PluginConfig {
                val providers = target.providers
                val enabled =
                    providers.gradleProperty("r8x.enabled").map(String::toBoolean).orElse(true).get()
                val useUpstreamR8 =
                    providers.gradleProperty("r8x.useUpstreamR8").map(String::toBoolean).orElse(false).get()
                val captureRequest =
                    providers.gradleProperty("r8x.captureRequest").map(String::toBoolean).orElse(false).get()
                val explicitBinaryPath =
                    providers.gradleProperty("r8x.binary").orNull?.takeIf(String::isNotBlank)
                val explicitRootDirPath =
                    providers.gradleProperty("r8x.rootDir").orNull?.takeIf(String::isNotBlank)
                val autoBuild =
                    providers.gradleProperty("r8x.autoBuild").map(String::toBoolean).orElse(true).get()
                val defaultCaptureDir =
                    target.layout.buildDirectory
                        .dir("r8x/captured-requests")
                        .get()
                        .asFile
                        .absolutePath
                val captureDir =
                    providers.gradleProperty("r8x.captureDir").orElse(defaultCaptureDir).get()
                val timing =
                    providers
                        .gradleProperty("r8x.timing")
                        .map(String::toBoolean)
                        .orElse(enabled || useUpstreamR8 || captureRequest)
                        .get()
                val allowedVariants =
                    providers
                        .gradleProperty("r8x.variants")
                        .orNull
                        ?.split(',')
                        ?.map { it.trim().lowercase() }
                        ?.filter { it.isNotEmpty() }
                        ?.toSet()
                        ?.takeIf { it.isNotEmpty() }

                return PluginConfig(
                    r8xActive = enabled && !useUpstreamR8,
                    useUpstreamR8 = useUpstreamR8,
                    captureRequest = captureRequest,
                    timing = timing,
                    explicitBinaryPath = explicitBinaryPath,
                    explicitRootDirPath = explicitRootDirPath,
                    autoBuild = autoBuild,
                    captureDir = captureDir,
                    gradleUserHomePath = target.gradle.gradleUserHomeDir.absolutePath,
                    allowedVariants = allowedVariants,
                )
            }
        }
    }

    private companion object {
        const val CONFIGURED_MARKER = "dev.ujhhgtg.r8x.configured"
    }
}
