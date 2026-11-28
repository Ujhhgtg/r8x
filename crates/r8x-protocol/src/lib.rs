//! Typed request/response and diagnostic contracts shared between Gradle (`R8xPlugin`) and `r8x`.

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Current wire schema version for `CompileRequest` JSON payloads.
pub const SCHEMA_VERSION: u32 = 1;

/// Full compilation invocation serialized by `R8xRequestSerializer` and consumed by `r8x`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompileRequest {
    pub schema_version: u32,
    pub task_path: String,
    pub project_path: String,
    pub variant_name: String,
    pub tool_config: ToolConfig,
    pub inputs: CompileInputs,
    pub outputs: CompileOutputs,
}

/// Core R8 / Android tool flags matching AGP `ToolConfig` + `legacyMultiDex`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolConfig {
    pub min_sdk_version: u32,
    pub debuggable: bool,
    pub full_mode: bool,
    pub strict_full_mode_for_keep_rules: bool,
    pub disable_tree_shaking: bool,
    pub disable_minification: bool,
    pub disable_desugaring: bool,
    pub output_type: OutputType,
    pub legacy_multi_dex: bool,
    pub main_dex_list_disallowed: bool,
}

/// Output artifact mode requested by AGP.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OutputType {
    Dex,
    Classes,
}

/// Input archives, keep rule files, profiles, and resource shrinking inputs.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompileInputs {
    pub program_classes: Vec<PathBuf>,
    pub referenced_classes: Vec<PathBuf>,
    pub boot_classpath: Vec<PathBuf>,
    pub resources_jar: Option<PathBuf>,
    pub keep_rule_files: Vec<KeepRuleFile>,
    pub inline_proguard_configurations: Vec<String>,
    pub aapt_rules_file: Option<PathBuf>,
    pub input_proguard_mapping: Option<PathBuf>,
    pub input_art_profile: Option<PathBuf>,
    pub input_startup_profile: Option<PathBuf>,
    pub resource_shrinking: Option<ResourceShrinkingInfo>,
}

/// ProGuard/R8 keep rule file annotated with its AGP provenance.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct KeepRuleFile {
    pub path: PathBuf,
    pub origin_kind: KeepRuleOriginKind,
    pub origin_label: String,
}

/// Origin category for a ProGuard keep rule file.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum KeepRuleOriginKind {
    AgpInternal,
    Maven,
    LocalProject,
    Generated,
    WithoutOrigin,
}

/// AGP resource shrinking parameters captured from `R8ResourceShrinkingParameters`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResourceShrinkingInfo {
    pub enabled: bool,
    pub optimized_shrinking: bool,
    pub non_final_res_ids: bool,
    pub linked_resources_files: Vec<PathBuf>,
    pub merged_not_compiled_res_dirs: Vec<PathBuf>,
    pub shrunk_resources_output_files: Vec<PathBuf>,
    pub log_file: Option<PathBuf>,
}

/// Declared AGP output paths for `R8Task`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompileOutputs {
    pub output_dex_dir: Option<PathBuf>,
    pub output_classes_jar: Option<PathBuf>,
    pub output_resources_jar: PathBuf,
    pub mapping_file: PathBuf,
    pub mapping_partition_file: Option<PathBuf>,
    pub seeds_file: Option<PathBuf>,
    pub usage_file: Option<PathBuf>,
    pub configuration_file: Option<PathBuf>,
    pub missing_keep_rules_file: Option<PathBuf>,
    pub r8_metadata_file: Option<PathBuf>,
    pub output_art_profile: Option<PathBuf>,
}

/// Diagnostic severity emitted by `r8x` to Gradle / CLI stderr.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticLevel {
    Error,
    Warn,
    Note,
}

/// Structured compiler diagnostic with optional source origin and line number.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Diagnostic {
    pub level: DiagnosticLevel,
    pub origin: Option<String>,
    pub line: Option<u32>,
    pub message: String,
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let tag = match self.level {
            DiagnosticLevel::Error => "error",
            DiagnosticLevel::Warn => "warn",
            DiagnosticLevel::Note => "note",
        };
        match (&self.origin, self.line) {
            (Some(origin), Some(line)) => write!(f, "[r8x:{tag}] {origin}:{line}: {}", self.message),
            (Some(origin), None) => write!(f, "[r8x:{tag}] {origin}: {}", self.message),
            (None, _) => write!(f, "[r8x:{tag}] {}", self.message),
        }
    }
}

/// Summary metrics computed by validating (and optionally inspecting) a `CompileRequest`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ValidationReport {
    pub task_path: String,
    pub variant_name: String,
    pub min_sdk_version: u32,
    pub full_mode: bool,
    pub program_entry_count: usize,
    pub program_total_bytes: u64,
    pub referenced_entry_count: usize,
    pub referenced_total_bytes: u64,
    pub boot_entry_count: usize,
    pub boot_total_bytes: u64,
    pub keep_rule_file_count: usize,
    pub inline_rule_count: usize,
    pub has_aapt_rules: bool,
    pub resource_shrinking_enabled: bool,
    pub has_art_profile: bool,
    pub program_class_count: Option<usize>,
    pub referenced_class_count: Option<usize>,
    pub boot_class_count: Option<usize>,
    pub ignored_mr_jar_or_module_info_count: Option<usize>,
}

impl CompileRequest {
    /// Load a JSON-serialized `CompileRequest` from disk.
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let content = fs::read(path)
            .map_err(|err| anyhow::anyhow!("failed to read compile request {}: {err}", path.display()))?;
        let req: Self = serde_json::from_slice(&content)
            .map_err(|err| anyhow::anyhow!("failed to parse compile request {}: {err}", path.display()))?;
        Ok(req)
    }

    /// Validate schema compatibility, V1 constraints, and existence of declared inputs on disk.
    pub fn validate(&self) -> Result<ValidationReport, Vec<String>> {
        let mut errors = Vec::new();

        if self.schema_version != SCHEMA_VERSION {
            errors.push(format!(
                "unsupported schema_version {} (expected {})",
                self.schema_version, SCHEMA_VERSION
            ));
        }

        if self.tool_config.output_type != OutputType::Dex {
            errors.push(format!(
                "V1 only supports output_type = dex, got {:?}",
                self.tool_config.output_type
            ));
        }

        if self.outputs.output_dex_dir.is_none() {
            errors.push("outputs.output_dex_dir must be set for dex output".to_owned());
        }

        if self.inputs.program_classes.is_empty() {
            errors.push("inputs.program_classes must not be empty".to_owned());
        }

        if self.inputs.boot_classpath.is_empty() {
            errors.push("inputs.boot_classpath must not be empty".to_owned());
        }

        let program_total_bytes = check_classpath_entries(
            "inputs.program_classes",
            &self.inputs.program_classes,
            &mut errors,
        );
        let referenced_total_bytes = check_classpath_entries(
            "inputs.referenced_classes",
            &self.inputs.referenced_classes,
            &mut errors,
        );
        let boot_total_bytes = check_classpath_entries(
            "inputs.boot_classpath",
            &self.inputs.boot_classpath,
            &mut errors,
        );

        if let Some(res_jar) = &self.inputs.resources_jar
            && !res_jar.exists()
        {
            errors.push(format!(
                "inputs.resources_jar does not exist: {}",
                res_jar.display()
            ));
        }

        for kr in &self.inputs.keep_rule_files {
            if !kr.path.is_file() {
                errors.push(format!(
                    "keep rule file missing ({}): {}",
                    kr.origin_label,
                    kr.path.display()
                ));
            }
        }

        if let Some(aapt_rules) = &self.inputs.aapt_rules_file
            && !aapt_rules.is_file()
        {
            errors.push(format!(
                "inputs.aapt_rules_file does not exist: {}",
                aapt_rules.display()
            ));
        }

        if let Some(mapping) = &self.inputs.input_proguard_mapping
            && !mapping.is_file()
        {
            errors.push(format!(
                "inputs.input_proguard_mapping does not exist: {}",
                mapping.display()
            ));
        }

        if let Some(art_profile) = &self.inputs.input_art_profile
            && !art_profile.is_file()
        {
            errors.push(format!(
                "inputs.input_art_profile does not exist: {}",
                art_profile.display()
            ));
        }
        if let (Some(input), Some(output)) = (&self.inputs.input_art_profile, &self.outputs.output_art_profile)
            && path_key(input) == path_key(output)
        {
            errors.push("output_art_profile must not overwrite input_art_profile".to_owned());
        }

        if let Some(startup_profile) = &self.inputs.input_startup_profile
            && !startup_profile.is_file()
        {
            errors.push(format!(
                "inputs.input_startup_profile does not exist: {}",
                startup_profile.display()
            ));
        }

        let mut resource_shrinking_enabled = false;
        if let Some(rs) = &self.inputs.resource_shrinking
            && rs.enabled
        {
            resource_shrinking_enabled = true;
            if rs.linked_resources_files.is_empty() {
                errors.push(
                    "inputs.resource_shrinking.linked_resources_files must not be empty when enabled"
                        .to_owned(),
                );
            }
            for f in &rs.linked_resources_files {
                if !f.is_file() {
                    errors.push(format!(
                        "resource_shrinking.linked_resources_files missing: {}",
                        f.display()
                    ));
                }
            }
            if rs.linked_resources_files.len() != rs.shrunk_resources_output_files.len() {
                errors.push("resource_shrinking requires one shrunk_resources_output_file per linked_resources_file".to_owned());
            }
            let mut occupied: std::collections::HashSet<_> = rs.linked_resources_files.iter()
                .chain(&self.inputs.program_classes)
                .chain(&self.inputs.referenced_classes)
                .chain(&self.inputs.boot_classpath)
                .chain(&self.inputs.resources_jar)
                .chain(&self.inputs.input_art_profile)
                .chain(&self.inputs.input_startup_profile)
                .chain(&self.inputs.input_proguard_mapping)
                .chain(&self.inputs.aapt_rules_file)
                .chain(self.inputs.keep_rule_files.iter().map(|rule| &rule.path))
                .chain([&self.outputs.mapping_file, &self.outputs.output_resources_jar])
                .chain(&self.outputs.mapping_partition_file)
                .chain(&self.outputs.output_art_profile)
                .chain(&self.outputs.seeds_file)
                .chain(&self.outputs.usage_file)
                .chain(&self.outputs.configuration_file)
                .chain(&self.outputs.r8_metadata_file)
                .chain(&self.outputs.missing_keep_rules_file)
                .map(|path| path_key(path)).collect();
            for path in rs.shrunk_resources_output_files.iter().chain(&rs.log_file) {
                if !occupied.insert(path_key(path)) {
                    errors.push(format!("resource_shrinking output collides with an input or output: {}", path.display()));
                }
            }
        }

        if errors.is_empty() {
            Ok(ValidationReport {
                task_path: self.task_path.clone(),
                variant_name: self.variant_name.clone(),
                min_sdk_version: self.tool_config.min_sdk_version,
                full_mode: self.tool_config.full_mode,
                program_entry_count: self.inputs.program_classes.len(),
                program_total_bytes,
                referenced_entry_count: self.inputs.referenced_classes.len(),
                referenced_total_bytes,
                boot_entry_count: self.inputs.boot_classpath.len(),
                boot_total_bytes,
                keep_rule_file_count: self.inputs.keep_rule_files.len(),
                inline_rule_count: self.inputs.inline_proguard_configurations.len(),
                has_aapt_rules: self.inputs.aapt_rules_file.is_some(),
                resource_shrinking_enabled,
                has_art_profile: self.inputs.input_art_profile.is_some(),
                program_class_count: None,
                referenced_class_count: None,
                boot_class_count: None,
                ignored_mr_jar_or_module_info_count: None,
            })
        } else {
            Err(errors)
        }
    }
}

fn path_key(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| {
        match (path.parent(), path.file_name()) {
            (Some(parent), Some(name)) if !parent.as_os_str().is_empty() => path_key(parent).join(name),
            _ => std::path::absolute(path).unwrap_or_else(|_| path.to_owned()),
        }
    })
}

fn check_classpath_entries(field: &str, entries: &[PathBuf], errors: &mut Vec<String>) -> u64 {
    let mut total_bytes = 0u64;
    for path in entries {
        match fs::metadata(path) {
            Ok(meta) => {
                if meta.is_file() {
                    total_bytes += meta.len();
                } else if !meta.is_dir() {
                    errors.push(format!(
                        "{field} entry is neither file nor directory: {}",
                        path.display()
                    ));
                }
            }
            Err(err) => {
                errors.push(format!("{field} entry missing ({err}): {}", path.display()));
            }
        }
    }
    total_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_request(existing_file: &Path, existing_dir: &Path) -> CompileRequest {
        CompileRequest {
            schema_version: SCHEMA_VERSION,
            task_path: ":app:minifyLocalReleaseWithR8".to_owned(),
            project_path: ":app".to_owned(),
            variant_name: "localRelease".to_owned(),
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
                main_dex_list_disallowed: false,
            },
            inputs: CompileInputs {
                program_classes: vec![existing_file.to_path_buf()],
                referenced_classes: vec![],
                boot_classpath: vec![existing_file.to_path_buf()],
                resources_jar: Some(existing_file.to_path_buf()),
                keep_rule_files: vec![KeepRuleFile {
                    path: existing_file.to_path_buf(),
                    origin_kind: KeepRuleOriginKind::LocalProject,
                    origin_label: ":app rules".to_owned(),
                }],
                inline_proguard_configurations: vec!["-dontwarn foo.**".to_owned()],
                aapt_rules_file: Some(existing_file.to_path_buf()),
                input_proguard_mapping: None,
                input_art_profile: None,
                input_startup_profile: None,
                resource_shrinking: Some(ResourceShrinkingInfo {
                    enabled: true,
                    optimized_shrinking: true,
                    non_final_res_ids: true,
                    linked_resources_files: vec![existing_file.to_path_buf()],
                    merged_not_compiled_res_dirs: vec![existing_dir.to_path_buf()],
                    shrunk_resources_output_files: vec![existing_dir.join("out.ap_")],
                    log_file: None,
                }),
            },
            outputs: CompileOutputs {
                output_dex_dir: Some(existing_dir.to_path_buf()),
                output_classes_jar: None,
                output_resources_jar: existing_dir.join("base.jar"),
                mapping_file: existing_dir.join("mapping.txt"),
                mapping_partition_file: None,
                seeds_file: None,
                usage_file: None,
                configuration_file: None,
                missing_keep_rules_file: None,
                r8_metadata_file: None,
                output_art_profile: None,
            },
        }
    }

    #[test]
    fn json_round_trip_and_validate_succeeds() {
        let dir = std::env::temp_dir().join("r8x-protocol-test-ok");
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("dummy.bin");
        fs::write(&file, b"hello").unwrap();

        let req = sample_request(&file, &dir);
        let json = serde_json::to_string_pretty(&req).unwrap();
        let parsed: CompileRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(req, parsed);

        let report = parsed.validate().unwrap();
        assert_eq!(report.program_entry_count, 1);
        assert_eq!(report.program_total_bytes, 5);
        assert!(report.has_aapt_rules);
        assert!(report.resource_shrinking_enabled);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_reports_schema_and_missing_files() {
        let dir = std::env::temp_dir().join("r8x-protocol-test-err");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let missing = dir.join("does-not-exist.jar");

        let mut req = sample_request(&missing, &dir);
        req.schema_version = 99;
        req.tool_config.output_type = OutputType::Classes;
        req.outputs.output_dex_dir = None;

        let errs = req.validate().unwrap_err();
        assert!(errs.iter().any(|e| e.contains("schema_version")));
        assert!(errs.iter().any(|e| e.contains("output_type")));
        assert!(errs.iter().any(|e| e.contains("output_dex_dir")));
        assert!(errs.iter().any(|e| e.contains("inputs.program_classes")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_unpaired_or_overlapping_resource_outputs() {
        let dir = std::env::temp_dir().join(format!("r8x-protocol-res-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let input = dir.join("linked.ap_");
        fs::write(&input, b"input").unwrap();
        let mut req = sample_request(&input, &dir);
        req.inputs.resource_shrinking.as_mut().unwrap().shrunk_resources_output_files.clear();
        assert!(req.validate().unwrap_err().iter().any(|msg| msg.contains("one shrunk")));
        req.inputs.resource_shrinking.as_mut().unwrap().shrunk_resources_output_files.push(input);
        assert!(req.validate().unwrap_err().iter().any(|msg| msg.contains("collides")));
        fs::remove_dir_all(dir).unwrap();
    }
}
