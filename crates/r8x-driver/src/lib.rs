//! Compilation driver, `rayon` pool orchestration, request validation, and Phase-1/M1 pipeline.

mod resource_roots;

use anyhow::{Context, Result, bail};
use r8x_artifacts::{
    extract_service_providers, format_proguard_mapping, shrink_android_resources, write_lines_file,
    write_mapping_partition_zip, write_proguard_mapping, write_proguard_mapping_and_partition,
    write_proguard_mapping_with_min_api, write_r8_metadata, write_shrunk_resources_jar_with_adapt,
};
use r8x_classfile::{
    ClassSkeleton, ClasspathRole, inspect_classpath, load_classpath_classes,
    skeleton::parse_class_skeleton_with_options,
};
use r8x_dex::{PartitionLimits, emit_dex_files_with_options};
use r8x_ir::{
    ExternalHierarchy, ShakeOptions, apply_keep_attributes_with_options, apply_pc2pc_mappings,
    art_profile::{ArtProfile, residual_art_profile},
    desugar_program_with_min_sdk, lower_shaken_program, obfuscate_program_with_mapping,
    optimize_program, optimize_program_with_mode, shake::LoadedSkeleton,
    shake_program_with_options,
};
use r8x_proguard::{
    AssumeKind, RuleSet, parse_rules_from_inputs_with_mode, parse_rules_str_with_origin,
};
use r8x_protocol::{CompileOutputs, CompileRequest, Diagnostic, DiagnosticLevel, ValidationReport};
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use serde::Serialize;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

/// Driver execution parameters.
#[derive(Clone, Copy, Debug, Default)]
pub struct DriverOptions {
    /// Worker thread count (`None` uses all available host CPU threads via `rayon`).
    pub threads: Option<usize>,
    /// Override per-DEX table ID limit (default `None` uses DEX `039` 65,536 limit).
    pub max_ids_per_dex: Option<usize>,
}

/// Phase-1 skeleton & reference scan benchmark report.
#[derive(Clone, Debug, Serialize)]
pub struct Phase1BenchReport {
    pub task_path: String,
    pub program_classes: usize,
    pub referenced_classes: usize,
    pub boot_classes: usize,
    pub total_fields: usize,
    pub total_methods: usize,
    pub total_bootstrap_methods: usize,
    pub load_ms: u128,
    pub parse_ms: u128,
    pub total_ms: u128,
}

/// Summary report returned by `--check-rules`.
#[derive(Clone, Debug, Serialize)]
pub struct RuleCheckReport {
    pub source: String,
    pub keep_rules: usize,
    pub if_rules: usize,
    pub assume_no_side_effects: usize,
    pub assume_values: usize,
    pub keep_attributes: usize,
    pub dont_warn: usize,
    pub dont_note: usize,
    pub allow_access_modification: bool,
}

/// Build a dedicated `rayon` thread pool (`0` threads means all available host cores).
fn build_thread_pool(threads: Option<usize>) -> Result<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.unwrap_or(0))
        .thread_name(|idx| format!("r8x-worker-{idx}"))
        .build()
        .context("failed to initialize rayon worker pool")
}

/// Load and validate a `CompileRequest` JSON file, optionally inspecting all JAR/dir class counts.
pub fn validate_request_file(
    request_path: &Path,
    inspect_archives: bool,
    options: DriverOptions,
) -> Result<ValidationReport> {
    let request = CompileRequest::from_file(request_path)?;
    let mut report = match request.validate() {
        Ok(report) => report,
        Err(errors) => {
            let joined = errors.join("; ");
            bail!(
                "{}",
                Diagnostic {
                    level: DiagnosticLevel::Error,
                    origin: Some(request.task_path),
                    line: None,
                    message: format!("invalid compile request: {joined}"),
                }
            );
        }
    };

    if inspect_archives {
        let pool = build_thread_pool(options.threads)?;
        let (prog, (refr, boot)) = pool.install(|| {
            rayon::join(
                || inspect_classpath(&request.inputs.program_classes),
                || {
                    rayon::join(
                        || inspect_classpath(&request.inputs.referenced_classes),
                        || inspect_classpath(&request.inputs.boot_classpath),
                    )
                },
            )
        });
        let prog = prog?;
        let refr = refr?;
        let boot = boot?;
        report.program_class_count = Some(prog.class_count);
        report.referenced_class_count = Some(refr.class_count);
        report.boot_class_count = Some(boot.class_count);
        report.ignored_mr_jar_or_module_info_count =
            Some(prog.ignored_count + refr.ignored_count + boot.ignored_count);
    }

    Ok(report)
}

/// Benchmark Phase-1 archive loading, skeleton parsing, and bytecode reference scanning across a request.
pub fn phase1_bench(request_path: &Path, options: DriverOptions) -> Result<Phase1BenchReport> {
    let request = CompileRequest::from_file(request_path)?;
    if let Err(errors) = request.validate() {
        bail!("invalid compile request: {}", errors.join("; "));
    }

    let pool = build_thread_pool(options.threads)?;
    pool.install(|| {
        let t0 = Instant::now();
        let loaded = load_classpath_classes(
            &request.inputs.program_classes,
            &request.inputs.referenced_classes,
            &request.inputs.boot_classpath,
        )?;
        let t_load = t0.elapsed();

        let skeletons: Vec<Result<ClassSkeleton>> = loaded
            .par_iter()
            .map(|item| {
                parse_class_skeleton_with_options(
                    &item.bytes,
                    item.role == ClasspathRole::Program,
                )
                .with_context(|| format!("failed parsing classfile {}", item.internal_name))
            })
            .collect();
        let t_total = t0.elapsed();

        let mut program_classes = 0usize;
        let mut referenced_classes = 0usize;
        let mut boot_classes = 0usize;
        let mut total_fields = 0usize;
        let mut total_methods = 0usize;
        let mut total_bootstrap_methods = 0usize;

        for (item, skel_res) in loaded.iter().zip(skeletons.into_iter()) {
            let skel = skel_res?;
            match item.role {
                ClasspathRole::Program => program_classes += 1,
                ClasspathRole::Referenced => referenced_classes += 1,
                ClasspathRole::Boot => boot_classes += 1,
            }
            total_fields += skel.fields.len();
            total_methods += skel.methods.len();
            total_bootstrap_methods += skel.bootstrap_methods.len();
        }

        let parse_ms = t_total.saturating_sub(t_load).as_millis();
        Ok(Phase1BenchReport {
            task_path: request.task_path,
            program_classes,
            referenced_classes,
            boot_classes,
            total_fields,
            total_methods,
            total_bootstrap_methods,
            load_ms: t_load.as_millis(),
            parse_ms,
            total_ms: t_total.as_millis(),
        })
    })
}

/// Execute the full M1 compilation pipeline (`Phase 1 -> Phase 2 -> Phase 3 -> Phase 4`).
pub fn compile(request_path: &Path, options: DriverOptions) -> Result<()> {
    let request = CompileRequest::from_file(request_path)?;
    if let Err(errors) = request.validate() {
        bail!(
            "{}",
            Diagnostic {
                level: DiagnosticLevel::Error,
                origin: Some(request.task_path),
                line: None,
                message: format!("invalid compile request: {}", errors.join("; ")),
            }
        );
    }

    let pool = build_thread_pool(options.threads)?;
    let res = pool.install(|| compile_inner(&request, options));
    if let Err(err) = res {
        clean_partial_outputs(&request.outputs);
        if let Some(config) = request.inputs.resource_shrinking.as_ref().filter(|config| config.enabled) {
            for path in config.shrunk_resources_output_files.iter().chain(&config.log_file) {
                let _ = fs::remove_file(path);
            }
        }
        bail!(
            "{}",
            Diagnostic {
                level: DiagnosticLevel::Error,
                origin: Some(request.task_path),
                line: None,
                message: format!("{err:#}"),
            }
        );
    }
    Ok(())
}

fn collect_request_rule_files(request: &CompileRequest) -> Vec<r8x_protocol::KeepRuleFile> {
    let mut rule_files = request.inputs.keep_rule_files.clone();
    if let Some(aapt) = &request.inputs.aapt_rules_file
        && aapt.is_file()
        && !rule_files.iter().any(|kr| &kr.path == aapt)
    {
        rule_files.push(r8x_protocol::KeepRuleFile {
            path: aapt.clone(),
            origin_kind: r8x_protocol::KeepRuleOriginKind::Generated,
            origin_label: "aapt_rules.txt".to_owned(),
        });
    }
    rule_files
}

fn parse_request_rules(request: &CompileRequest) -> Result<RuleSet> {
    let rule_files = collect_request_rule_files(request);
    parse_rules_from_inputs_with_mode(
        &rule_files,
        &request.inputs.inline_proguard_configurations,
        request.tool_config.full_mode,
    )
}

fn write_merged_configuration(request: &CompileRequest, out_path: &Path) -> Result<()> {
    let mut buf = String::from("# Generated by r8x\n");
    for kr in collect_request_rule_files(request) {
        let content = fs::read_to_string(&kr.path)
            .with_context(|| format!("failed to read keep rule file {}", kr.path.display()))?;
        let _ = writeln!(
            buf,
            "# The proguard configuration file for the following section is {}",
            kr.path.display()
        );
        buf.push_str(&content);
        if !buf.ends_with('\n') {
            buf.push('\n');
        }
        let _ = writeln!(buf, "# End of content from {}", kr.path.display());
    }
    for (idx, snippet) in request
        .inputs
        .inline_proguard_configurations
        .iter()
        .enumerate()
    {
        let _ = writeln!(buf, "# inline#{idx}");
        buf.push_str(snippet);
        if !buf.ends_with('\n') {
            buf.push('\n');
        }
    }
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create dir for {}", out_path.display()))?;
    }
    fs::write(out_path, buf)
        .with_context(|| format!("failed writing configuration file {}", out_path.display()))?;
    Ok(())
}

/// Validate and parse either a `.json` `CompileRequest` or a standalone ProGuard `.pro`/`.txt` rule file.
pub fn check_rules(path: &Path) -> Result<RuleCheckReport> {
    let rules = if path.extension().is_some_and(|e| e == "json") {
        let request = CompileRequest::from_file(path)?;
        parse_request_rules(&request)?
    } else {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read rule file {}", path.display()))?;
        parse_rules_str_with_origin(&text, &path.display().to_string())?
    };

    let assume_no_side_effects = rules
        .assume_rules
        .iter()
        .filter(|r| r.kind == AssumeKind::NoSideEffects)
        .count();
    let assume_values = rules
        .assume_rules
        .iter()
        .filter(|r| r.kind == AssumeKind::Values)
        .count();

    Ok(RuleCheckReport {
        source: path.display().to_string(),
        keep_rules: rules.keep_rules.len(),
        if_rules: rules.if_rules.len(),
        assume_no_side_effects,
        assume_values,
        keep_attributes: rules.keep_attributes.items.len(),
        dont_warn: rules.dont_warn.items.len(),
        dont_note: rules.dont_note.items.len(),
        allow_access_modification: rules.allow_access_modification,
    })
}

fn compile_inner(request: &CompileRequest, options: DriverOptions) -> Result<()> {
    if request.tool_config.legacy_multi_dex && request.tool_config.min_sdk_version < 21 {
        bail!(
            "legacy_multi_dex with min_sdk_version={} (< 21) requires main-dex-list partitioning, which is unsupported",
            request.tool_config.min_sdk_version
        );
    }
    let t_total = Instant::now();
    let t_phase = Instant::now();
    let loaded = load_classpath_classes(
        &request.inputs.program_classes,
        &request.inputs.referenced_classes,
        &request.inputs.boot_classpath,
    )?;
    let load_ms = t_phase.elapsed().as_millis();

    let t_phase = Instant::now();
    let skel_results: Vec<Result<ClassSkeleton>> = loaded
        .par_iter()
        .map(|item| {
            parse_class_skeleton_with_options(&item.bytes, item.role == ClasspathRole::Program)
                .with_context(|| format!("failed parsing classfile {}", item.internal_name))
        })
        .collect();

    let mut skeletons = Vec::with_capacity(skel_results.len());
    for res in skel_results {
        skeletons.push(res?);
    }
    let parse_ms = t_phase.elapsed().as_millis();

    let loaded_skels: Vec<LoadedSkeleton<'_>> = loaded
        .iter()
        .zip(skeletons.iter())
        .map(|(item, skel)| LoadedSkeleton {
            role: item.role,
            skeleton: skel,
        })
        .collect();
    let raw_bytes: Vec<&[u8]> = loaded.iter().map(|item| item.bytes.as_slice()).collect();

    let mut rules = parse_request_rules(request)?;
    rules.dont_shrink |= request.tool_config.disable_tree_shaking;
    rules.dont_obfuscate |= request.tool_config.disable_minification;
    if request.tool_config.debuggable {
        // Mirror R8 `--debug`: disable destructive optimizations/inlining and obfuscation, and
        // preserve `SourceFile` + `LineNumberTable` so debuggers and stack traces stay intact.
        rules.dont_optimize = true;
        rules.dont_obfuscate = true;
        for attr in ["SourceFile", "LineNumberTable"] {
            if !rules.keeps_attribute(attr) {
                rules.keep_attributes.items.push(r8x_proguard::PatternItem {
                    negated: false,
                    pattern: attr.to_owned(),
                });
            }
        }
    }
    let service_providers = extract_service_providers(
        request.inputs.resources_jar.as_deref(),
        &request.inputs.program_classes,
    )?;

    let all_program_classes: FxHashSet<String> = loaded_skels
        .iter()
        .filter(|s| s.role == ClasspathRole::Program)
        .map(|s| s.skeleton.this_class.clone())
        .collect();
    let total_program_classes = all_program_classes.len();
    let ext_hierarchy = ExternalHierarchy::from_skeletons(&loaded_skels);

    let collect_diagnostics = request.outputs.seeds_file.is_some()
        || request.outputs.usage_file.is_some()
        || request.outputs.missing_keep_rules_file.is_some();

    let t_phase = Instant::now();
    let mut shaken = shake_program_with_options(
        &loaded_skels,
        &rules,
        &service_providers,
        ShakeOptions {
            full_mode: request.tool_config.full_mode,
            strict_full_mode_for_keep_rules: request.tool_config.strict_full_mode_for_keep_rules,
            disable_tree_shaking: request.tool_config.disable_tree_shaking || rules.dont_shrink,
            collect_diagnostics,
        },
    );
    let shake_seeds = std::mem::take(&mut shaken.seeds);
    let shake_usage = std::mem::take(&mut shaken.usage);
    let shake_missing = std::mem::take(&mut shaken.missing_classes);
    let shake_ms = t_phase.elapsed().as_millis();

    let t_phase = Instant::now();
    let mut program = lower_shaken_program(&loaded_skels, &raw_bytes, &shaken)?;
    let lower_ms = t_phase.elapsed().as_millis();
    drop(loaded_skels);
    drop(raw_bytes);
    drop(shaken);
    drop(service_providers);
    drop(skeletons);
    drop(loaded);

    let t_phase = Instant::now();
    let art_input = request.inputs.input_art_profile.as_ref()
        .filter(|_| request.outputs.output_art_profile.is_some());
    let art_text = art_input.map(|path| fs::read_to_string(path)
        .with_context(|| format!("failed reading ART profile {}", path.display()))).transpose()?;
    let art_profile = art_text.as_deref().map(|txt| {
        let (profile, warnings) = ArtProfile::parse_lenient(txt);
        for w in warnings.iter().take(10) {
            eprintln!("[r8x:warn] skipping ART profile entry: {w}");
        }
        profile
    });
    if let Some(profile) = &art_profile {
        profile.mark(&mut program);
    }
    if !request.tool_config.disable_desugaring {
        desugar_program_with_min_sdk(
            &mut program,
            &ext_hierarchy,
            request.tool_config.min_sdk_version,
        )?;
        if let Some(profile) = &art_profile {
            profile.mark(&mut program);
        }
    }
    drop(art_profile);
    drop(art_text);
    let desugar_ms = t_phase.elapsed().as_millis();

    let _ = optimize_program;
    let t_phase = Instant::now();
    let shrink_config = request.inputs.resource_shrinking.as_ref().filter(|config| config.enabled);
    optimize_program_with_mode(
        &mut program,
        &rules,
        &ext_hierarchy,
        request.tool_config.full_mode,
    );
    let android_roots = shrink_config.map(|config| {
        let mut roots = if config.non_final_res_ids {
            resource_roots::symbolic_resource_roots(&program)
        } else {
            Default::default()
        };
        resource_roots::add_code_roots(&mut roots, &program);
        roots
    });
    let opt_ms = t_phase.elapsed().as_millis();

    let t_phase = Instant::now();
    let enable_pc2pc =
        request.tool_config.full_mode && !rules.dont_obfuscate && !request.tool_config.debuggable;
    let keep_line_numbers = rules.keeps_attribute("LineNumberTable");
    let keep_source_file = rules.keeps_attribute("SourceFile");
    let has_rename_source_file = rules.rename_source_file.is_some();

    if !rules.check_discard.is_empty() {
        let mut violations: Vec<String> = Vec::new();
        for cls in &program.classes {
            let ann_dots: Vec<String> = cls
                .annotations
                .iter()
                .map(|a| r8x_proguard::descriptor_to_dot(&a.descriptor))
                .collect();
            for spec in &rules.check_discard {
                if r8x_proguard::matches_class_header(spec, cls.access_flags, &cls.name, &ann_dots)
                    .is_none()
                {
                    continue;
                }
                if spec.members.is_empty() {
                    violations.push(cls.name.replace('/', "."));
                } else {
                    for ms in &spec.members {
                        for f in &cls.fields {
                            let fanns: Vec<String> = f
                                .annotations
                                .iter()
                                .map(|a| r8x_proguard::descriptor_to_dot(&a.descriptor))
                                .collect();
                            if r8x_proguard::matches_member_spec(
                                ms,
                                false,
                                f.access_flags,
                                &f.name,
                                &f.descriptor,
                                &fanns,
                            )
                            .is_some()
                            {
                                violations.push(format!("{}.{}", cls.name.replace('/', "."), f.name));
                            }
                        }
                        for m in &cls.methods {
                            let manns: Vec<String> = m
                                .annotations
                                .iter()
                                .map(|a| r8x_proguard::descriptor_to_dot(&a.descriptor))
                                .collect();
                            if r8x_proguard::matches_member_spec(
                                ms,
                                true,
                                m.access_flags,
                                &m.name,
                                &m.descriptor,
                                &manns,
                            )
                            .is_some()
                            {
                                violations.push(format!(
                                    "{}.{}{}",
                                    cls.name.replace('/', "."),
                                    m.name,
                                    m.descriptor
                                ));
                            }
                        }
                    }
                }
            }
        }
        if !violations.is_empty() {
            bail!(
                "Discard checks failed: {} item(s) were not discarded (e.g. {})",
                violations.len(),
                violations[0]
            );
        }
    }

    let input_mapping_path = request
        .inputs
        .input_proguard_mapping
        .as_deref()
        .or(rules.apply_mapping.as_deref());
    let input_mapping_text = match input_mapping_path {
        Some(path) => Some(
            fs::read_to_string(path)
                .with_context(|| format!("failed to read input mapping {}", path.display()))?,
        ),
        None => None,
    };

    let (mut mapping_report, class_rename_map) = obfuscate_program_with_mapping(
        &mut program,
        &rules,
        &ext_hierarchy,
        request.tool_config.full_mode,
        &all_program_classes,
        input_mapping_text.as_deref(),
    );
    let remapped_program_classes: FxHashSet<String> = all_program_classes
        .into_iter()
        .map(|c| class_rename_map.get(&c).cloned().unwrap_or(c))
        .collect();
    apply_keep_attributes_with_options(
        &mut program,
        &rules,
        &remapped_program_classes,
        request.tool_config.full_mode,
        enable_pc2pc,
    );
    if !keep_line_numbers && !enable_pc2pc {
        for cm in &mut mapping_report.classes {
            for mm in &mut cm.methods {
                mm.non_inlined_line_ranges.clear();
                mm.pc_line_ranges.clear();
                mm.mapped_lines.clear();
            }
        }
    }
    drop(remapped_program_classes);
    drop(ext_hierarchy);
    let obf_ms = t_phase.elapsed().as_millis();

    let surviving_orig_classes: FxHashSet<String> = mapping_report
        .classes
        .iter()
        .map(|c| c.orig_name.clone())
        .collect();

    let limits = match options.max_ids_per_dex {
        Some(m) => PartitionLimits {
            max_types: m,
            max_fields: m,
            max_methods: m,
            max_protos: m,
        },
        None => PartitionLimits::default(),
    };
    let t_phase = Instant::now();
    let (mut dex_files, pc2pc_maps) = emit_dex_files_with_options(
        &program,
        limits,
        enable_pc2pc,
        request.tool_config.min_sdk_version,
    )?;
    if !pc2pc_maps.is_empty() {
        apply_pc2pc_mappings(&mut mapping_report, &pc2pc_maps);
    }
    let min_api = Some(request.tool_config.min_sdk_version);
    if enable_pc2pc && !keep_source_file && !has_rename_source_file {
        let (_preview_txt, map_id) = format_proguard_mapping(&mapping_report, min_api);
        let map_sf = format!("r8-map-id-{map_id}");
        for cls in &mut program.classes {
            cls.source_file = Some(map_sf.clone());
        }
        (dex_files, _) = emit_dex_files_with_options(
            &program,
            limits,
            enable_pc2pc,
            request.tool_config.min_sdk_version,
        )?;
    }
    let art_rules = request.outputs.output_art_profile.as_ref().map(|_| residual_art_profile(&program));
    drop(program);

    let dex_dir = request
        .outputs
        .output_dex_dir
        .as_deref()
        .context("outputs.output_dex_dir missing")?;
    clean_partial_outputs(&request.outputs);
    fs::create_dir_all(dex_dir)
        .with_context(|| format!("failed to create dex output dir {}", dex_dir.display()))?;

    let (dex_write_res, (res_res, map_res)) = rayon::join(
        || -> Result<()> {
            dex_files
                .par_iter()
                .enumerate()
                .try_for_each(|(idx, bytes)| {
                    let file_name = if idx == 0 {
                        "classes.dex".to_owned()
                    } else {
                        format!("classes{}.dex", idx + 1)
                    };
                    let dest = dex_dir.join(file_name);
                    fs::write(&dest, bytes)
                        .with_context(|| format!("failed writing {}", dest.display()))
                })
        },
        || {
            rayon::join(
                || -> Result<(u128, u128)> {
                    let t_res = Instant::now();
                    write_shrunk_resources_jar_with_adapt(
                        request.inputs.resources_jar.as_deref(),
                        &request.inputs.program_classes,
                        &surviving_orig_classes,
                        &class_rename_map,
                        &rules.adapt_resource_file_names,
                        &rules.adapt_resource_file_contents,
                        &request.outputs.output_resources_jar,
                    )?;
                    let jar_ms = t_res.elapsed().as_millis();
                    let t_android_res = Instant::now();
                    if let (Some(config), Some(roots)) = (shrink_config, &android_roots) {
                        shrink_android_resources(config, roots)?;
                    }
                    Ok((jar_ms, t_android_res.elapsed().as_millis()))
                },
                || -> Result<u128> {
                    let t_map = Instant::now();
                    let _ = (
                        write_proguard_mapping,
                        write_proguard_mapping_with_min_api,
                        write_mapping_partition_zip,
                    );
                    write_proguard_mapping_and_partition(
                        &mapping_report,
                        min_api,
                        &request.outputs.mapping_file,
                        request.outputs.mapping_partition_file.as_deref(),
                    )?;
                    if let Some(seeds_path) = &request.outputs.seeds_file {
                        write_lines_file(&shake_seeds, seeds_path)?;
                    }
                    if let Some(usage_path) = &request.outputs.usage_file {
                        write_lines_file(&shake_usage, usage_path)?;
                    }
                    if let Some(cfg_path) = &request.outputs.configuration_file {
                        write_merged_configuration(request, cfg_path)?;
                    }
                    if let Some(missing_path) = &request.outputs.missing_keep_rules_file {
                        write_lines_file(&shake_missing, missing_path)?;
                    }
                    if let Some(meta_path) = &request.outputs.r8_metadata_file {
                        write_r8_metadata(
                            request,
                            &rules,
                            &dex_files,
                            surviving_orig_classes.len(),
                            total_program_classes,
                            meta_path,
                        )?;
                    }
                    if let (Some(path), Some(rules)) = (&request.outputs.output_art_profile, &art_rules) {
                        write_lines_file(rules, path)?;
                    }
                    Ok(t_map.elapsed().as_millis())
                },
            )
        },
    );
    dex_write_res?;
    let dex_ms = t_phase.elapsed().as_millis();
    let (res_ms, android_res_ms) = res_res?;
    let map_ms = map_res?;

    eprintln!(
        "[r8x:timing] load={load_ms}ms parse={parse_ms}ms shake={shake_ms}ms \
         lower={lower_ms}ms desugar={desugar_ms}ms opt={opt_ms}ms obf={obf_ms}ms \
         dex={dex_ms}ms res={res_ms}ms android_res={android_res_ms}ms map={map_ms}ms total={}ms",
        t_total.elapsed().as_millis()
    );
    Ok(())
}

fn clean_partial_outputs(outputs: &CompileOutputs) {
    if let Some(dex_dir) = &outputs.output_dex_dir
        && dex_dir.is_dir()
        && let Ok(entries) = fs::read_dir(dex_dir)
    {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "dex") {
                let _ = fs::remove_file(path);
            }
        }
    }
    let _ = fs::remove_file(&outputs.output_resources_jar);
    let _ = fs::remove_file(&outputs.mapping_file);
    for opt in [
        &outputs.mapping_partition_file,
        &outputs.seeds_file,
        &outputs.usage_file,
        &outputs.configuration_file,
        &outputs.missing_keep_rules_file,
        &outputs.r8_metadata_file,
        &outputs.output_art_profile,
    ] {
        if let Some(path) = opt {
            let _ = fs::remove_file(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use r8x_protocol::{
        CompileInputs, KeepRuleFile, KeepRuleOriginKind, OutputType, SCHEMA_VERSION, ToolConfig,
    };

    #[test]
    fn write_merged_configuration_roundtrips_with_check_rules() {
        let dir = std::env::temp_dir().join(format!("r8x-driver-cfg-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let main_pro = dir.join("main.pro");
        fs::write(&main_pro, "-keep class com.example.Main { *; }\n").unwrap();
        let aapt_pro = dir.join("aapt_rules.txt");
        fs::write(&aapt_pro, "-keep class com.example.View { <init>(android.content.Context); }").unwrap();
        let merged_cfg = dir.join("out/configuration.txt");

        let req = CompileRequest {
            schema_version: SCHEMA_VERSION,
            task_path: ":test:minify".to_owned(),
            project_path: ":test".to_owned(),
            variant_name: "release".to_owned(),
            tool_config: ToolConfig {
                min_sdk_version: 29,
                debuggable: false,
                full_mode: true,
                strict_full_mode_for_keep_rules: true,
                disable_tree_shaking: false,
                disable_minification: false,
                disable_desugaring: false,
                output_type: OutputType::Dex,
                legacy_multi_dex: false,
                main_dex_list_disallowed: true,
            },
            inputs: CompileInputs {
                program_classes: Vec::new(),
                referenced_classes: Vec::new(),
                boot_classpath: Vec::new(),
                resources_jar: None,
                keep_rule_files: vec![KeepRuleFile {
                    path: main_pro,
                    origin_kind: KeepRuleOriginKind::LocalProject,
                    origin_label: "main.pro".to_owned(),
                }],
                inline_proguard_configurations: vec![
                    "-if @com.example.Ann class ** -keep class <1> { *; }".to_owned(),
                ],
                aapt_rules_file: Some(aapt_pro),
                input_proguard_mapping: None,
                input_art_profile: None,
                input_startup_profile: None,
                resource_shrinking: None,
            },
            outputs: CompileOutputs {
                output_dex_dir: Some(dir.join("dex")),
                output_classes_jar: None,
                output_resources_jar: dir.join("res.jar"),
                mapping_file: dir.join("mapping.txt"),
                mapping_partition_file: None,
                seeds_file: None,
                usage_file: None,
                configuration_file: Some(merged_cfg.clone()),
                missing_keep_rules_file: None,
                r8_metadata_file: None,
                output_art_profile: None,
            },
        };

        write_merged_configuration(&req, &merged_cfg).unwrap();
        let report = check_rules(&merged_cfg).unwrap();
        assert_eq!(report.keep_rules, 2);
        assert_eq!(report.if_rules, 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
