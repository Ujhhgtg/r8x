//! Optional R8/ProGuard drop-in outputs: `mapping.prt`, `r8-metadata.dat`,
//! `baseline-prof.txt`, `seeds.txt`, `usage.txt`, and `missing_rules.txt`.

use crate::mapping::format_sorted_class_blocks;
use crate::sha256::sha256_hex;
use anyhow::{Context, Result};
use flate2::Compression;
use flate2::write::DeflateEncoder;
use r8x_ir::{ClassMapping, MappingReport};
use r8x_proguard::RuleSet;
use r8x_protocol::CompileRequest;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use serde::Serialize;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

fn ensure_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    Ok(())
}

/// Emit partitioned Retrace mapping ZIP (`mapping.prt`) compatible with R8
/// `ObfuscatedTypeNameAsKeyMetadata` (`METADATA` + one entry per obfuscated class name).
pub fn write_mapping_partition_zip(report: &MappingReport, output: &Path) -> Result<()> {
    let blocks = format_sorted_class_blocks(report);
    write_mapping_partition_zip_from_blocks(&blocks, output)
}

/// Parallel DEFLATE ZIP writer reusing pre-formatted class mapping blocks.
pub(crate) fn write_mapping_partition_zip_from_blocks(
    blocks: &[(&ClassMapping, String)],
    output: &Path,
) -> Result<()> {
    ensure_parent(output)?;

    let mut order: Vec<usize> = (0..blocks.len()).collect();
    order.sort_unstable_by_key(|&i| blocks[i].0.obf_name.as_str());

    let mut seen: FxHashSet<&str> =
        FxHashSet::with_capacity_and_hasher(blocks.len(), Default::default());
    let mut entries: Vec<(String, &[u8])> = Vec::with_capacity(blocks.len() + 1);
    entries.push(("METADATA".to_owned(), b"\x00\x002.2".as_slice()));
    for idx in order {
        let (cls, text) = &blocks[idx];
        if !seen.insert(cls.obf_name.as_str()) {
            continue;
        }
        entries.push((cls.obf_name.replace('/', "."), text.as_bytes()));
    }

    // Standard non-ZIP64 format handles up to 65,534 entries and <4 GiB archives; fall back to
    // `ZipWriter` only if limits would be exceeded.
    let total_uncomp: u64 = entries.iter().map(|(_, b)| b.len() as u64).sum();
    if entries.len() >= u16::MAX as usize || total_uncomp > (u32::MAX as u64) / 2 {
        let file = File::create(output)
            .with_context(|| format!("failed to create partition map {}", output.display()))?;
        let mut zw = ZipWriter::new(BufWriter::with_capacity(1 << 20, file));
        let opts = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Deflated)
            .compression_level(Some(1));
        for (name, data) in entries {
            zw.start_file(name, opts)?;
            zw.write_all(data)?;
        }
        zw.finish()?;
        return Ok(());
    }

    struct CompressedEntry {
        name: String,
        crc32: u32,
        uncomp_size: u32,
        comp: Vec<u8>,
    }

    let compressed: Vec<CompressedEntry> = entries
        .into_par_iter()
        .map(|(name, data)| {
            let crc32 = crc32fast::hash(data);
            let mut enc = DeflateEncoder::new(Vec::with_capacity(data.len() / 4 + 32), Compression::fast());
            let _ = enc.write_all(data);
            let comp = enc.finish().unwrap_or_default();
            CompressedEntry {
                name,
                crc32,
                uncomp_size: data.len() as u32,
                comp,
            }
        })
        .collect();

    let file = File::create(output)
        .with_context(|| format!("failed to create partition map {}", output.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    let mut offsets: Vec<u32> = Vec::with_capacity(compressed.len());
    let mut offset: u64 = 0;

    for e in &compressed {
        offsets.push(offset as u32);
        let name_bytes = e.name.as_bytes();
        let mut lfh = [0u8; 30];
        lfh[0..4].copy_from_slice(&0x0403_4b50u32.to_le_bytes());
        lfh[4..6].copy_from_slice(&20u16.to_le_bytes()); // version needed 2.0
        lfh[6..8].copy_from_slice(&0x0800u16.to_le_bytes()); // UTF-8
        lfh[8..10].copy_from_slice(&8u16.to_le_bytes()); // DEFLATE
        lfh[10..12].copy_from_slice(&0u16.to_le_bytes());
        lfh[12..14].copy_from_slice(&0x0021u16.to_le_bytes());
        lfh[14..18].copy_from_slice(&e.crc32.to_le_bytes());
        lfh[18..22].copy_from_slice(&(e.comp.len() as u32).to_le_bytes());
        lfh[22..26].copy_from_slice(&e.uncomp_size.to_le_bytes());
        lfh[26..28].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        w.write_all(&lfh)?;
        w.write_all(name_bytes)?;
        w.write_all(&e.comp)?;
        offset += 30 + name_bytes.len() as u64 + e.comp.len() as u64;
    }

    let cd_offset = offset as u32;
    let mut cd_size: u64 = 0;
    for (e, &lfh_off) in compressed.iter().zip(&offsets) {
        let name_bytes = e.name.as_bytes();
        let mut cdh = [0u8; 46];
        cdh[0..4].copy_from_slice(&0x0201_4b50u32.to_le_bytes());
        cdh[4..6].copy_from_slice(&20u16.to_le_bytes());
        cdh[6..8].copy_from_slice(&20u16.to_le_bytes());
        cdh[8..10].copy_from_slice(&0x0800u16.to_le_bytes());
        cdh[10..12].copy_from_slice(&8u16.to_le_bytes());
        cdh[12..14].copy_from_slice(&0u16.to_le_bytes());
        cdh[14..16].copy_from_slice(&0x0021u16.to_le_bytes());
        cdh[16..20].copy_from_slice(&e.crc32.to_le_bytes());
        cdh[20..24].copy_from_slice(&(e.comp.len() as u32).to_le_bytes());
        cdh[24..28].copy_from_slice(&e.uncomp_size.to_le_bytes());
        cdh[28..30].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        cdh[42..46].copy_from_slice(&lfh_off.to_le_bytes());
        w.write_all(&cdh)?;
        w.write_all(name_bytes)?;
        cd_size += 46 + name_bytes.len() as u64;
    }

    let count = compressed.len() as u16;
    let mut eocd = [0u8; 22];
    eocd[0..4].copy_from_slice(&0x0605_4b50u32.to_le_bytes());
    eocd[8..10].copy_from_slice(&count.to_le_bytes());
    eocd[10..12].copy_from_slice(&count.to_le_bytes());
    eocd[12..16].copy_from_slice(&(cd_size as u32).to_le_bytes());
    eocd[16..20].copy_from_slice(&cd_offset.to_le_bytes());
    w.write_all(&eocd)?;
    w.flush()?;
    Ok(())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct R8MetadataFile {
    options: R8MetadataOptions,
    dex_files: Vec<R8MetadataDexFile>,
    stats: R8MetadataStats,
    version: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct R8MetadataOptions {
    keep_attributes: R8KeepAttrsMeta,
    is_access_modification_enabled: bool,
    is_flatten_package_hierarchy_enabled: bool,
    is_obfuscation_enabled: bool,
    is_optimizations_enabled: bool,
    is_pro_guard_compatibility_mode_enabled: bool,
    is_repackage_classes_enabled: bool,
    is_shrinking_enabled: bool,
    min_api_level: String,
    is_debug_mode_enabled: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct R8KeepAttrsMeta {
    is_annotation_default_kept: bool,
    is_enclosing_method_kept: bool,
    is_exceptions_kept: bool,
    is_inner_classes_kept: bool,
    is_method_parameters_kept: bool,
    is_runtime_visible_annotations_kept: bool,
    is_runtime_visible_parameter_annotations_kept: bool,
    is_signature_kept: bool,
    is_source_file_kept: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct R8MetadataDexFile {
    checksum: String,
    size_in_bytes: usize,
    startup: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct R8MetadataStats {
    surviving_classes: usize,
    total_program_classes: usize,
}

/// Emit `r8-metadata.dat` JSON summarizing compiler flags, attributes, and DEX file SHA-256 digests.
pub fn write_r8_metadata(
    request: &CompileRequest,
    rules: &RuleSet,
    dex_files: &[Vec<u8>],
    surviving_classes: usize,
    total_program_classes: usize,
    output: &Path,
) -> Result<()> {
    ensure_parent(output)?;
    let repackage_enabled = rules.repackage_classes.is_some()
        || (request.tool_config.full_mode
            && rules.allow_access_modification
            && rules.flatten_package_hierarchy.is_none());
    let meta = R8MetadataFile {
        options: R8MetadataOptions {
            keep_attributes: R8KeepAttrsMeta {
                is_annotation_default_kept: rules.keeps_attribute("AnnotationDefault"),
                is_enclosing_method_kept: rules.keeps_attribute("EnclosingMethod"),
                is_exceptions_kept: rules.keeps_attribute("Exceptions"),
                is_inner_classes_kept: rules.keeps_attribute("InnerClasses"),
                is_method_parameters_kept: rules.keeps_attribute("MethodParameters"),
                is_runtime_visible_annotations_kept: rules
                    .keeps_attribute("RuntimeVisibleAnnotations"),
                is_runtime_visible_parameter_annotations_kept: rules
                    .keeps_attribute("RuntimeVisibleParameterAnnotations"),
                is_signature_kept: rules.keeps_attribute("Signature"),
                is_source_file_kept: rules.keeps_attribute("SourceFile"),
            },
            is_access_modification_enabled: rules.allow_access_modification,
            is_flatten_package_hierarchy_enabled: rules.flatten_package_hierarchy.is_some(),
            is_obfuscation_enabled: !rules.dont_obfuscate,
            is_optimizations_enabled: !rules.dont_optimize,
            is_pro_guard_compatibility_mode_enabled: !request.tool_config.full_mode,
            is_repackage_classes_enabled: repackage_enabled,
            is_shrinking_enabled: !request.tool_config.disable_tree_shaking && !rules.dont_shrink,
            min_api_level: request.tool_config.min_sdk_version.to_string(),
            is_debug_mode_enabled: request.tool_config.debuggable,
        },
        dex_files: dex_files
            .iter()
            .map(|bytes| R8MetadataDexFile {
                checksum: sha256_hex(bytes),
                size_in_bytes: bytes.len(),
                startup: false,
            })
            .collect(),
        stats: R8MetadataStats {
            surviving_classes,
            total_program_classes,
        },
        version: format!("r8x-{}", env!("CARGO_PKG_VERSION")),
    };
    let json = serde_json::to_string_pretty(&meta)?;
    fs::write(output, format!("{json}\n"))
        .with_context(|| format!("failed writing {}", output.display()))?;
    Ok(())
}

/// Emit text list files (`seeds.txt`, `usage.txt`, `missing_rules.txt`).
pub fn write_lines_file(lines: &[String], output: &Path) -> Result<()> {
    ensure_parent(output)?;
    let file =
        File::create(output).with_context(|| format!("failed creating {}", output.display()))?;
    let mut w = BufWriter::new(file);
    for line in lines {
        writeln!(w, "{line}")?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use r8x_ir::{ClassMapping, FieldMapping, MethodMapping};
    use zip::ZipArchive;

    #[test]
    fn writes_mapping_partition_zip() {
        let dir = std::env::temp_dir().join(format!("r8x-outputs-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let report = MappingReport {
            classes: vec![ClassMapping {
                synthesized: false,
                orig_name: "p/Main".to_owned(),
                obf_name: "a/a".to_owned(),
                orig_source_file: Some("Main.java".to_owned()),
                fields: vec![FieldMapping {
                    synthesized: false,
                    orig_name: "x".to_owned(),
                    obf_name: "a".to_owned(),
                    orig_descriptor: "I".to_owned(),
                }],
                methods: vec![MethodMapping {
                    synthesized: false,
                    outline: false,
                    orig_name: "foo".to_owned(),
                    obf_name: "b".to_owned(),
                    orig_descriptor: "(Lp/Main;)V".to_owned(),
                    non_inlined_line_ranges: Vec::new(),
                    mapped_lines: Vec::new(),
                    pc_line_ranges: Vec::new(),
                }],
            }],
        };

        let prt = dir.join("mapping.prt");
        write_mapping_partition_zip(&report, &prt).unwrap();
        let mut za = ZipArchive::new(File::open(&prt).unwrap()).unwrap();
        assert_eq!(za.len(), 2);
        let mut meta_bytes = Vec::new();
        {
            use std::io::Read as _;
            za.by_name("METADATA").unwrap().read_to_end(&mut meta_bytes).unwrap();
        }
        assert_eq!(meta_bytes, b"\x00\x002.2");

        let _ = fs::remove_dir_all(&dir);
    }
}
