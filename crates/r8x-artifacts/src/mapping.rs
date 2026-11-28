//! Standard ProGuard / Retrace `mapping.txt` emitter (R8 mapping v2.2 with `pg_map_id`,
//! `synthesized`/`outline` metadata, and monotonic range ordering).

use crate::outputs::write_mapping_partition_zip_from_blocks;
use crate::sha256::Sha256Hasher;
use anyhow::{Context, Result};
use r8x_ir::{ClassMapping, MappingReport, MappedLineRange, MethodMapping, parse_method_descriptor};
use rayon::prelude::*;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

fn write_method_markers(method: &MethodMapping, out: &mut String) {
    if method.synthesized {
        out.push_str("      # {\"id\":\"com.android.tools.r8.synthesized\"}\n");
    }
    if method.outline {
        out.push_str("      # {\"id\":\"com.android.tools.r8.outline\"}\n");
    }
}

/// Format all classes in `report` sorted by `orig_name` in parallel.
pub(crate) fn format_sorted_class_blocks(report: &MappingReport) -> Vec<(&ClassMapping, String)> {
    let mut classes: Vec<&ClassMapping> = report.classes.iter().collect();
    classes.sort_unstable_by_key(|c| c.orig_name.as_str());
    classes
        .into_par_iter()
        .map(|cls| {
            let est = 128 + cls.fields.len() * 48 + cls.methods.len() * 128;
            let mut block = String::with_capacity(est);
            format_class_mapping_block(cls, &mut block);
            (cls, block)
        })
        .collect()
}

/// Format a sorted ProGuard/Retrace v2.2 `mapping.txt` string and return `(text, pg_map_id)`.
pub fn format_proguard_mapping(report: &MappingReport, min_api: Option<u32>) -> (String, String) {
    let blocks = format_sorted_class_blocks(report);
    let mut hasher = Sha256Hasher::new();
    let mut body_len = 0usize;
    for (_, blk) in &blocks {
        hasher.update(blk.as_bytes());
        body_len += blk.len();
    }
    let map_id = hasher.finalize_hex();
    let mut out = String::with_capacity(body_len + 256);
    write_mapping_header(&mut out, min_api, &map_id);
    for (_, blk) in &blocks {
        out.push_str(blk);
    }
    (out, map_id)
}

fn write_mapping_header(out: &mut String, min_api: Option<u32>, map_id: &str) {
    let _ = writeln!(out, "# compiler: r8x");
    let _ = writeln!(out, "# compiler_version: {}", env!("CARGO_PKG_VERSION"));
    if let Some(api) = min_api {
        let _ = writeln!(out, "# min_api: {api}");
    }
    let _ = writeln!(out, "# {{\"id\":\"com.android.tools.r8.mapping\",\"version\":\"2.2\"}}");
    let _ = writeln!(out, "# pg_map_id: {map_id}");
    let _ = writeln!(out, "# pg_map_hash: SHA-256 {map_id}");
}

#[inline]
fn write_dot_name(internal: &str, out: &mut String) {
    if !internal.as_bytes().contains(&b'/') {
        out.push_str(internal);
        return;
    }
    for (i, part) in internal.split('/').enumerate() {
        if i != 0 {
            out.push('.');
        }
        out.push_str(part);
    }
}

#[inline]
fn write_desc_to_java(desc: &str, out: &mut String) {
    let dims = desc.bytes().take_while(|&b| b == b'[').count();
    let base = &desc[dims..];
    match base {
        "V" => out.push_str("void"),
        "Z" => out.push_str("boolean"),
        "B" => out.push_str("byte"),
        "C" => out.push_str("char"),
        "S" => out.push_str("short"),
        "I" => out.push_str("int"),
        "J" => out.push_str("long"),
        "F" => out.push_str("float"),
        "D" => out.push_str("double"),
        _ => {
            let inner = base
                .strip_prefix('L')
                .and_then(|s| s.strip_suffix(';'))
                .unwrap_or(base);
            write_dot_name(inner, out);
        }
    }
    for _ in 0..dims {
        out.push_str("[]");
    }
}

#[inline]
fn write_method_params(params: &[&str], out: &mut String) {
    for (i, p) in params.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        write_desc_to_java(p, out);
    }
}

/// Format one class block of `mapping.txt` (used by both `mapping.txt` and `mapping.prt`).
pub(crate) fn format_class_mapping_block(cls: &ClassMapping, out: &mut String) {
    write_dot_name(&cls.orig_name, out);
    out.push_str(" -> ");
    write_dot_name(&cls.obf_name, out);
    out.push_str(":\n");

    if let Some(sf) = &cls.orig_source_file
        && !sf.is_empty()
        && sf != "SourceFile"
        && sf != &default_java_source_file(&cls.orig_name)
    {
        out.push_str("# {\"id\":\"sourceFile\",\"fileName\":\"");
        write_escaped_json_str(sf, out);
        out.push_str("\"}\n");
    } else if cls.synthesized {
        out.push_str("# {\"id\":\"sourceFile\",\"fileName\":\"R8$$SyntheticClass\"}\n");
    }
    if cls.synthesized {
        out.push_str("# {\"id\":\"com.android.tools.r8.synthesized\"}\n");
    }

    for f in &cls.fields {
        out.push_str("    ");
        write_desc_to_java(&f.orig_descriptor, out);
        out.push(' ');
        out.push_str(&f.orig_name);
        out.push_str(" -> ");
        out.push_str(&f.obf_name);
        out.push('\n');
        if f.synthesized {
            out.push_str("      # {\"id\":\"com.android.tools.r8.synthesized\"}\n");
        }
    }

    let mut sig_buf = String::new();
    for m in &cls.methods {
        let Some((params, ret)) = parse_method_descriptor(&m.orig_descriptor) else {
            continue;
        };
        sig_buf.clear();
        write_desc_to_java(ret, &mut sig_buf);
        sig_buf.push(' ');
        sig_buf.push_str(&m.orig_name);
        sig_buf.push('(');
        write_method_params(&params, &mut sig_buf);
        sig_buf.push(')');

        if m.non_inlined_line_ranges.is_empty()
            && m.pc_line_ranges.is_empty()
            && m.mapped_lines.is_empty()
        {
            out.push_str("    ");
            out.push_str(&sig_buf);
            out.push_str(" -> ");
            out.push_str(&m.obf_name);
            out.push('\n');
            write_method_markers(m, out);
            continue;
        }

        enum MethodRange<'a> {
            NonInlined(u32, u32),
            PcLine(u32, u32, u32),
            Inline(&'a MappedLineRange),
        }
        impl MethodRange<'_> {
            #[inline]
            fn sort_key(&self) -> (u32, u32, u8) {
                match self {
                    Self::NonInlined(s, e) => (*s, *e, 0),
                    Self::PcLine(s, e, _) => (*s, *e, 1),
                    Self::Inline(r) => (r.mapped_start, r.mapped_end, 2),
                }
            }
        }

        let mut items: Vec<MethodRange<'_>> = Vec::with_capacity(
            m.non_inlined_line_ranges.len() + m.pc_line_ranges.len() + m.mapped_lines.len(),
        );
        for &(s, e) in &m.non_inlined_line_ranges {
            items.push(MethodRange::NonInlined(s, e));
        }
        for &(s, e, orig_line) in &m.pc_line_ranges {
            items.push(MethodRange::PcLine(s, e, orig_line));
        }
        for r in &m.mapped_lines {
            items.push(MethodRange::Inline(r));
        }
        items.sort_unstable_by_key(MethodRange::sort_key);

        for (index, item) in items.into_iter().enumerate() {
            match item {
                MethodRange::NonInlined(s, e) => {
                    let _ = writeln!(out, "    {s}:{e}:{sig_buf}:{s}:{e} -> {}", m.obf_name);
                }
                MethodRange::PcLine(s, e, orig_line) => {
                    let _ = writeln!(
                        out,
                        "    {s}:{e}:{sig_buf}:{orig_line}:{orig_line} -> {}",
                        m.obf_name
                    );
                }
                MethodRange::Inline(range) => {
                    let last_idx = range.frames.len().saturating_sub(1);
                    for (fi, frame) in range.frames.iter().enumerate() {
                        let is_outer = fi == last_idx;
                        if !is_outer && frame.synthesized {
                            continue;
                        }
                        let Some((fp, fr)) = parse_method_descriptor(&frame.orig_descriptor) else {
                            continue;
                        };
                        let _ = write!(out, "    {}:{}:", range.mapped_start, range.mapped_end);
                        write_desc_to_java(fr, out);
                        out.push(' ');
                        if is_outer && frame.orig_class == cls.orig_name {
                            out.push_str(&frame.orig_method);
                        } else {
                            write_dot_name(&frame.orig_class, out);
                            out.push('.');
                            out.push_str(&frame.orig_method);
                        }
                        out.push('(');
                        write_method_params(&fp, out);
                        let _ = write!(out, "):{}", frame.orig_line);
                        if !is_outer {
                            let _ = write!(out, ":{}", frame.orig_line);
                        }
                        out.push_str(" -> ");
                        out.push_str(&m.obf_name);
                        out.push('\n');
                    }
                    if let Some(site) = &range.outline_callsite {
                        out.push_str("      # {\"id\":\"com.android.tools.r8.outlineCallsite\",\"positions\":{");
                        for (op_index, position) in site.positions.iter().enumerate() {
                            if op_index != 0 {
                                out.push(',');
                            }
                            let _ = write!(out, "\"{}\":{position}", op_index + 1);
                        }
                        out.push_str("},\"outline\":\"");
                        write_escaped_json_str(&site.outline, out);
                        out.push_str("\"}\n");
                    }
                }
            }
            if index == 0 {
                write_method_markers(m, out);
            }
        }
    }
}

/// Emit a ProGuard/Retrace-compatible `mapping.txt` covering all surviving classes, fields,
/// methods, non-inlined line ranges, and nested inline caller frames.
pub fn write_proguard_mapping(report: &MappingReport, output: &Path) -> Result<()> {
    write_proguard_mapping_with_min_api(report, None, output).map(|_| ())
}

/// Emit `mapping.txt` (optionally including `# min_api`) and return the SHA-256 `pg_map_id`.
pub fn write_proguard_mapping_with_min_api(
    report: &MappingReport,
    min_api: Option<u32>,
    output: &Path,
) -> Result<String> {
    write_proguard_mapping_and_partition(report, min_api, output, None)
}

/// Format every class block once in parallel, then concurrently write `mapping.txt` (streaming
/// SHA-256 + buffered write) and optional `mapping.prt` (parallel DEFLATE ZIP).
pub fn write_proguard_mapping_and_partition(
    report: &MappingReport,
    min_api: Option<u32>,
    mapping_output: &Path,
    partition_output: Option<&Path>,
) -> Result<String> {
    let blocks = format_sorted_class_blocks(report);
    let (map_res, prt_res) = rayon::join(
        || -> Result<String> {
            if let Some(parent) = mapping_output.parent() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("failed to create directory {}", parent.display()))?;
            }
            let mut hasher = Sha256Hasher::new();
            for (_, blk) in &blocks {
                hasher.update(blk.as_bytes());
            }
            let map_id = hasher.finalize_hex();
            let mut header = String::with_capacity(256);
            write_mapping_header(&mut header, min_api, &map_id);
            let file = File::create(mapping_output)
                .with_context(|| format!("failed to create mapping file {}", mapping_output.display()))?;
            let mut w = BufWriter::with_capacity(1 << 20, file);
            w.write_all(header.as_bytes())?;
            for (_, blk) in &blocks {
                w.write_all(blk.as_bytes())?;
            }
            w.flush()?;
            Ok(map_id)
        },
        || -> Result<()> {
            if let Some(prt_path) = partition_output {
                write_mapping_partition_zip_from_blocks(&blocks, prt_path)?;
            }
            Ok(())
        },
    );
    prt_res?;
    map_res
}

fn default_java_source_file(orig_internal: &str) -> String {
    let simple = orig_internal.rsplit_once('/').map_or(orig_internal, |(_, s)| s);
    let outer = simple.split_once('$').map_or(simple, |(o, _)| o);
    format!("{outer}.java")
}

fn write_escaped_json_str(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use r8x_ir::{FieldMapping, InlineFrame, MethodMapping};

    #[test]
    fn emits_proguard_mapping_with_fields_methods_and_nested_inline_frames() {
        let dir = std::env::temp_dir().join("r8x_mapping_test");
        let _ = fs::remove_dir_all(&dir);
        let out_file = dir.join("mapping.txt");

        let report = MappingReport {
            classes: vec![ClassMapping {
                synthesized: false,
                orig_name: "test/Main".to_owned(),
                obf_name: "o/a".to_owned(),
                orig_source_file: None,
                fields: vec![FieldMapping {
                    synthesized: false,
                    orig_name: "count".to_owned(),
                    obf_name: "a".to_owned(),
                    orig_descriptor: "I".to_owned(),
                }],
                methods: vec![
                    MethodMapping {
                        synthesized: false,
                        outline: false,
                        orig_name: "noLines".to_owned(),
                        obf_name: "b".to_owned(),
                        orig_descriptor: "(Ljava/lang/String;)[I".to_owned(),
                        non_inlined_line_ranges: Vec::new(),
                        mapped_lines: Vec::new(),
                        pc_line_ranges: Vec::new(),
                    },
                    MethodMapping {
                        synthesized: false,
                        outline: false,
                        orig_name: "main".to_owned(),
                        obf_name: "main".to_owned(),
                        orig_descriptor: "([Ljava/lang/String;)V".to_owned(),
                        non_inlined_line_ranges: vec![(38, 42)],
                        mapped_lines: vec![MappedLineRange {
                            outline_callsite: None,
                            mapped_start: 46,
                            mapped_end: 46,
                            frames: vec![
                                InlineFrame {
                                    synthesized: false,
                                    orig_class: "test/Leaf".to_owned(),
                                    orig_method: "leaf".to_owned(),
                                    orig_descriptor: "()V".to_owned(),
                                    orig_line: 12,
                                },
                                InlineFrame {
                                    synthesized: false,
                                    orig_class: "test/Mid".to_owned(),
                                    orig_method: "mid".to_owned(),
                                    orig_descriptor: "()V".to_owned(),
                                    orig_line: 25,
                                },
                                InlineFrame {
                                    synthesized: false,
                                    orig_class: "test/Main".to_owned(),
                                    orig_method: "main".to_owned(),
                                    orig_descriptor: "([Ljava/lang/String;)V".to_owned(),
                                    orig_line: 40,
                                },
                            ],
                        }],
                        pc_line_ranges: Vec::new(),
                    },
                ],
            }],
        };

        write_proguard_mapping(&report, &out_file).unwrap();
        let txt = fs::read_to_string(&out_file).unwrap();
        assert!(txt.contains("# {\"id\":\"com.android.tools.r8.mapping\",\"version\":\"2.2\"}\n"));
        assert!(txt.contains("# pg_map_id: "));
        assert!(txt.contains("# pg_map_hash: SHA-256 "));
        assert!(txt.contains("test.Main -> o.a:\n"));
        assert!(txt.contains("    int count -> a\n"));
        assert!(txt.contains("    int[] noLines(java.lang.String) -> b\n"));
        assert!(txt.contains("    38:42:void main(java.lang.String[]):38:42 -> main\n"));
        assert!(txt.contains("    46:46:void test.Leaf.leaf():12:12 -> main\n"));
        assert!(txt.contains("    46:46:void test.Mid.mid():25:25 -> main\n"));
        assert!(txt.contains("    46:46:void main(java.lang.String[]):40 -> main\n"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn emits_r8_v2_source_file_comment_and_pc_line_ranges() {
        let dir = std::env::temp_dir().join("r8x_mapping_v2_test");
        let _ = fs::remove_dir_all(&dir);
        let out_file = dir.join("mapping.txt");

        let report = MappingReport {
            classes: vec![
                ClassMapping {
                    synthesized: false,
                    orig_name: "test/MainKt".to_owned(),
                    obf_name: "a".to_owned(),
                    orig_source_file: Some("Main.kt".to_owned()),
                    fields: Vec::new(),
                    methods: vec![MethodMapping {
                        synthesized: false,
                        outline: false,
                        orig_name: "run".to_owned(),
                        obf_name: "a".to_owned(),
                        orig_descriptor: "()V".to_owned(),
                        non_inlined_line_ranges: Vec::new(),
                        mapped_lines: Vec::new(),
                        pc_line_ranges: vec![(1, 8, 115), (9, 13, 114)],
                    }],
                },
                ClassMapping {
                    synthesized: false,
                    orig_name: "test/DefaultJava$Inner".to_owned(),
                    obf_name: "b".to_owned(),
                    orig_source_file: Some("DefaultJava.java".to_owned()),
                    fields: Vec::new(),
                    methods: Vec::new(),
                },
            ],
        };

        write_proguard_mapping(&report, &out_file).unwrap();
        let txt = fs::read_to_string(&out_file).unwrap();
        assert!(txt.contains("test.MainKt -> a:\n# {\"id\":\"sourceFile\",\"fileName\":\"Main.kt\"}\n"));
        assert!(txt.contains("    1:8:void run():115:115 -> a\n"));
        assert!(txt.contains("    9:13:void run():114:114 -> a\n"));
        assert!(txt.contains("test.DefaultJava$Inner -> b:\n"));
        assert!(!txt.contains("DefaultJava.java"));
        let _ = fs::remove_dir_all(&dir);
    }
}
