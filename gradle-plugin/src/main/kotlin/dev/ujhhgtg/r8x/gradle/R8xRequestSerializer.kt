package dev.ujhhgtg.r8x.gradle

import com.android.build.gradle.ProguardFiles
import com.android.build.gradle.internal.LoggerWrapper
import com.android.build.gradle.internal.tasks.R8Task
import com.android.build.gradle.internal.utils.LibraryArtifactType
import com.android.build.gradle.internal.utils.getFilteredFiles
import com.android.builder.dexing.KeepRuleFile
import com.android.builder.dexing.R8OutputType
import java.io.File
import java.nio.file.Files

internal object R8xRequestSerializer {
    private const val SCHEMA_VERSION = 1

    fun buildRequestJson(task: R8Task, extraAaptRulesFile: File?): String {
        val toolConfig = task.toolParameters.toToolConfig()

        val rawProgramClasses =
            if (task.shrinkingWithDynamicFeatures.get() && !task.hasAllAccessTransformers.get()) {
                listOf(task.baseJar.get().asFile)
            } else {
                task.classes.files.toList()
            }
        val programClasses = rawProgramClasses.filter { it.exists() }.map(::normPath)
        val referencedClasses = task.referencedClasses.files.filter { it.exists() }.map(::normPath)
        val bootClasspath = task.bootClasspath.files.filter { it.exists() }.map(::normPath)
        val resourcesJar = task.resourcesJar.orNull?.asFile?.takeIf { it.exists() }?.let(::normPath)

        val resolvedAaptRules =
            extraAaptRulesFile?.takeIf { it.isFile }
                ?: task.aaptProguardFiles.files.firstOrNull { it.isFile }

        val keepRuleFiles = collectReconciledKeepRules(task, resolvedAaptRules)
        val rsConfig =
            if (task.resourceShrinkingParams.enabled.get()) {
                task.resourceShrinkingParams.toConfig()
            } else {
                null
            }

        val w = JsonWriter()
        w.beginObject()

        w.property("schema_version", first = true) { w.writeInt(SCHEMA_VERSION) }
        w.property("task_path", first = false) { w.writeString(task.path) }
        w.property("project_path", first = false) { w.writeString(task.projectPath.get()) }
        w.property("variant_name", first = false) { w.writeString(task.variantName) }

        w.property("tool_config", first = false) {
            w.beginObject()
            w.property("min_sdk_version", first = true) { w.writeInt(toolConfig.minSdkVersion) }
            w.property("debuggable", first = false) { w.writeBoolean(toolConfig.debuggable) }
            w.property("full_mode", first = false) { w.writeBoolean(toolConfig.fullMode) }
            w.property("strict_full_mode_for_keep_rules", first = false) {
                w.writeBoolean(toolConfig.strictFullModeForKeepRules)
            }
            w.property("disable_tree_shaking", first = false) {
                w.writeBoolean(toolConfig.disableTreeShaking)
            }
            w.property("disable_minification", first = false) {
                w.writeBoolean(toolConfig.disableMinification)
            }
            w.property("disable_desugaring", first = false) {
                w.writeBoolean(toolConfig.disableDesugaring)
            }
            w.property("output_type", first = false) {
                w.writeString(
                    when (toolConfig.r8OutputType) {
                        R8OutputType.DEX -> "dex"
                        R8OutputType.CLASSES -> "classes"
                    }
                )
            }
            w.property("legacy_multi_dex", first = false) {
                w.writeBoolean(task.legacyMultiDexEnabled.get())
            }
            w.property("main_dex_list_disallowed", first = false) {
                w.writeBoolean(toolConfig.mainDexListDisallowed)
            }
            w.endObject(hadEntries = true)
        }

        w.property("inputs", first = false) {
            w.beginObject()
            w.property("program_classes", first = true) { w.writeStringList(programClasses) }
            w.property("referenced_classes", first = false) { w.writeStringList(referencedClasses) }
            w.property("boot_classpath", first = false) { w.writeStringList(bootClasspath) }
            w.property("resources_jar", first = false) { w.writeNullableString(resourcesJar) }
            w.property("keep_rule_files", first = false) {
                if (keepRuleFiles.isEmpty()) {
                    w.beginArray()
                    w.endArray(hadEntries = false)
                } else {
                    w.beginArray()
                    keepRuleFiles.forEachIndexed { idx, kf ->
                        w.arrayElement(idx == 0) { writeKeepRuleFile(w, kf) }
                    }
                    w.endArray(hadEntries = true)
                }
            }
            w.property("inline_proguard_configurations", first = false) {
                w.writeStringList(task.proguardConfigurations)
            }
            w.property("aapt_rules_file", first = false) {
                w.writeNullableString(resolvedAaptRules?.let(::normPath))
            }
            w.property("input_proguard_mapping", first = false) {
                val testedMapping =
                    if (task.testedMappingFile.isEmpty) {
                        null
                    } else {
                        task.testedMappingFile.singleFile.takeIf { it.isFile }?.let(::normPath)
                    }
                w.writeNullableString(testedMapping)
            }
            w.property("input_art_profile", first = false) {
                w.writeNullableString(
                    task.inputArtProfile.orNull?.asFile?.takeIf { it.isFile }?.let(::normPath)
                )
            }
            w.property("input_startup_profile", first = false) {
                w.writeNullableString(
                    task.inputProfileForDexStartupOptimization.orNull?.asFile?.takeIf { it.isFile }?.let(::normPath)
                )
            }
            w.property("resource_shrinking", first = false) {
                if (rsConfig == null) {
                    w.writeNullableString(null)
                } else {
                    w.beginObject()
                    w.property("enabled", first = true) { w.writeBoolean(true) }
                    w.property("optimized_shrinking", first = false) {
                        w.writeBoolean(rsConfig.optimizedShrinking)
                    }
                    w.property("non_final_res_ids", first = false) {
                        w.writeBoolean(rsConfig.nonFinalResIds)
                    }
                    w.property("linked_resources_files", first = false) {
                        w.writeStringList(rsConfig.linkedResourcesInputFiles.map(::normPath))
                    }
                    w.property("merged_not_compiled_res_dirs", first = false) {
                        w.writeStringList(rsConfig.mergedNotCompiledResourcesInputDirs.map(::normPath))
                    }
                    w.property("shrunk_resources_output_files", first = false) {
                        w.writeStringList(
                            rsConfig.shrinkOutput?.shrunkResourcesOutputFiles?.map(::normPath)
                                ?: emptyList()
                        )
                    }
                    w.property("log_file", first = false) {
                        w.writeNullableString(rsConfig.logFile?.let(::normPath))
                    }
                    w.endObject(hadEntries = true)
                }
            }
            w.endObject(hadEntries = true)
        }

        w.property("outputs", first = false) {
            w.beginObject()
            w.property("output_dex_dir", first = true) {
                w.writeNullableString(task.outputDex.orNull?.asFile?.let(::normPath))
            }
            w.property("output_classes_jar", first = false) {
                w.writeNullableString(task.outputClasses.orNull?.asFile?.let(::normPath))
            }
            w.property("output_resources_jar", first = false) {
                w.writeString(normPath(task.outputResources.get().asFile))
            }
            w.property("mapping_file", first = false) {
                w.writeString(normPath(task.mappingFile.get().asFile))
            }
            w.property("mapping_partition_file", first = false) {
                w.writeNullableString(task.mappingPartitionFile.orNull?.asFile?.let(::normPath))
            }
            w.property("seeds_file", first = false) {
                w.writeNullableString(task.proguardSeedsOutput.orNull?.asFile?.let(::normPath))
            }
            w.property("usage_file", first = false) {
                w.writeNullableString(task.proguardUsageOutput.orNull?.asFile?.let(::normPath))
            }
            w.property("configuration_file", first = false) {
                w.writeNullableString(
                    task.proguardConfigurationOutput.orNull?.asFile?.let(::normPath)
                )
            }
            w.property("missing_keep_rules_file", first = false) {
                w.writeNullableString(task.missingKeepRulesOutput.orNull?.asFile?.let(::normPath))
            }
            w.property("r8_metadata_file", first = false) {
                w.writeNullableString(task.r8Metadata.orNull?.asFile?.let(::normPath))
            }
            w.property("output_art_profile", first = false) {
                w.writeNullableString(task.outputArtProfile.orNull?.asFile?.let(::normPath))
            }
            w.endObject(hadEntries = true)
        }

        w.endObject(hadEntries = true)
        return w.finish()
    }

    private fun collectReconciledKeepRules(
        task: R8Task,
        resolvedAaptRules: File?,
    ): List<KeepRuleFile> {
        val logger = LoggerWrapper.getLogger(R8xRequestSerializer::class.java)
        val fromConfigurations =
            getFilteredFiles(
                task.ignoreFromInKeepRules.get(),
                task.ignoreFromAllExternalDependenciesInKeepRules.get(),
                task.libraryKeepRules,
                task.configurationFiles,
                logger,
                LibraryArtifactType.KEEP_RULES,
            ).sortedBy { normPath(it.file.toFile()) }

        val aaptKeepRules =
            task.aaptProguardFiles.asFileTree.files
                .sortedBy(::normPath)
                .map { KeepRuleFile.GeneratedOrigin("AAPT2 generated keep rules", normPath(it)) }

        val generatedKeepRules =
            task.generatedProguardFile.asFileTree.files
                .sortedBy(::normPath)
                .map { KeepRuleFile.GeneratedOrigin("Generated ProGuard rules", normPath(it)) }

        val featureKeepRules =
            task.featureProguardFiles.asFileTree.files
                .sortedBy(::normPath)
                .map { KeepRuleFile.GeneratedOrigin("Feature ProGuard rules", normPath(it)) }

        val keepRulesTree =
            if (task.componentType.orNull?.isAar == true) {
                task.aarKeepRulesFiles.asFileTree
            } else {
                task.keepRulesFiles.asFileTree
            }
        val projectKeepRules =
            keepRulesTree.files
                .sortedBy(::normPath)
                .map {
                    KeepRuleFile.LocalProjectOrigin(
                        buildId = task.buildId.get(),
                        projectPath = task.localProjectPath.get(),
                        filePath = normPath(it),
                    )
                }

        val combined =
            fromConfigurations + aaptKeepRules + generatedKeepRules + featureKeepRules + projectKeepRules

        val failOnMissing = task.failOnMissingProguardFiles.get()
        val isBaseModule = task.componentType.get().isBaseModule
        val extractedDefaultDir = task.extractedDefaultProguardFile
        val defaultFiles =
            if (isBaseModule) {
                ProguardFiles.KNOWN_FILE_NAMES.map { name ->
                    ProguardFiles.getDefaultProguardFile(name, task.projectLayout.buildDirectory)
                        .toPath()
                        .toAbsolutePath()
                        .normalize()
                }
            } else {
                emptyList()
            }

        val reconciled = mutableListOf<KeepRuleFile>()
        val seenPaths = HashSet<String>()

        for (kf in combined) {
            val normFile = kf.file.toAbsolutePath().normalize()
            val mapped =
                if (isBaseModule && defaultFiles.contains(normFile) && extractedDefaultDir.isPresent) {
                    KeepRuleFile.AgpInternalOrigin(
                        extractedDefaultDir.get().asFile.toPath()
                            .resolve(normFile.fileName.toString())
                            .toAbsolutePath()
                            .normalize()
                    )
                } else if (Files.isRegularFile(normFile)) {
                    kf
                } else if (Files.isDirectory(normFile)) {
                    if (failOnMissing) {
                        throw RuntimeException("Directories as proguard configuration are not supported: $normFile")
                    } else {
                        logger.warning("Directories as proguard configuration are not supported: $normFile")
                        null
                    }
                } else {
                    if (failOnMissing) {
                        throw RuntimeException("Supplied proguard configuration does not exist: $normFile")
                    } else {
                        logger.warning("Supplied proguard configuration does not exist: $normFile")
                        null
                    }
                }

            if (mapped != null) {
                val pathStr = mapped.file.toAbsolutePath().normalize().toString()
                if (seenPaths.add(pathStr)) {
                    reconciled.add(mapped)
                }
            }
        }

        if (resolvedAaptRules != null && resolvedAaptRules.isFile) {
            val aaptPath = normPath(resolvedAaptRules)
            if (seenPaths.add(aaptPath)) {
                reconciled.add(
                    KeepRuleFile.GeneratedOrigin(
                        "AAPT2 generated keep rules (r8x explicit injection)",
                        aaptPath,
                    )
                )
            }
        }

        return reconciled
    }

    private fun writeKeepRuleFile(w: JsonWriter, kf: KeepRuleFile) {
        val filePath = kf.file.toString()
        val (kind, label) =
            when (kf) {
                is KeepRuleFile.AgpInternalOrigin ->
                    "agp_internal" to "AGP default rules ($filePath)"
                is KeepRuleFile.MavenOrigin ->
                    "maven" to "${kf.displayName} ($filePath)"
                is KeepRuleFile.LocalProjectOrigin ->
                    "local_project" to "Local project ${kf.buildId}:${kf.projectPath} ($filePath)"
                is KeepRuleFile.GeneratedOrigin ->
                    "generated" to "${kf.origin} ($filePath)"
                is KeepRuleFile.WithoutOrigin ->
                    "without_origin" to filePath
            }
        w.beginObject()
        w.property("path", first = true) { w.writeString(normPath(kf.file.toFile())) }
        w.property("origin_kind", first = false) { w.writeString(kind) }
        w.property("origin_label", first = false) { w.writeString(label) }
        w.endObject(hadEntries = true)
    }

    private fun normPath(file: File): String =
        file.toPath().toAbsolutePath().normalize().toString()
}
