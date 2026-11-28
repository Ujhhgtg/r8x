//! Java resource (`base.jar`), `META-INF/services/*` rewriting/pruning, `.kotlin_module`, and Zygisk/Xposed pass-through.

use anyhow::{Context, Result};
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

const SERVICES_PREFIX: &str = "META-INF/services/";

fn is_service_entry(norm: &str) -> bool {
    norm.strip_prefix(SERVICES_PREFIX)
        .is_some_and(|svc_dot| !svc_dot.is_empty() && !svc_dot.contains('/'))
}

fn is_kotlin_module_entry(norm: &str) -> bool {
    norm.starts_with("META-INF/") && norm.ends_with(".kotlin_module")
}

fn is_program_fallback_resource_entry(norm: &str) -> bool {
    let is_skipped_meta = norm.eq_ignore_ascii_case("META-INF/MANIFEST.MF")
        || norm.starts_with("META-INF/proguard/")
        || norm.starts_with("META-INF/com.android.tools/")
        || norm.starts_with("META-INF/versions/")
        || (norm.starts_with("META-INF/")
            && (norm.ends_with(".SF")
                || norm.ends_with(".RSA")
                || norm.ends_with(".DSA")
                || norm.ends_with(".EC")));
    !is_skipped_meta
}

/// Extract `(service_internal, vec![impl_internal, ...])` pairs from `resources_jar` (or `program_jars` when absent).
pub fn extract_service_providers(
    resources_jar: Option<&Path>,
    program_jars: &[PathBuf],
) -> Result<Vec<(String, Vec<String>)>> {
    let mut services: FxHashMap<String, Vec<String>> = FxHashMap::default();

    let mut add_entry = |entry_name: &str, bytes: &[u8]| -> Result<()> {
        let norm = entry_name.trim_start_matches('/');
        if let Some(svc_dot) = norm.strip_prefix(SERVICES_PREFIX)
            && !svc_dot.is_empty()
            && !svc_dot.contains('/')
        {
            let svc_internal = svc_dot.replace('.', "/");
            let text = String::from_utf8_lossy(bytes);
            let providers = services.entry(svc_internal).or_default();
            for line in parse_service_provider_lines(&text) {
                let internal = line.replace('.', "/");
                if !providers.contains(&internal) {
                    providers.push(internal);
                }
            }
        }
        Ok(())
    };

    if let Some(rjar) = resources_jar
        && rjar.is_file()
    {
        visit_archive_filtered_entries(rjar, is_service_entry, &mut add_entry)?;
    } else {
        for p in program_jars {
            if p.is_file() {
                visit_archive_filtered_entries(p, is_service_entry, &mut add_entry)?;
            } else if p.is_dir() {
                visit_dir_filtered_entries(p, p, is_service_entry, &mut add_entry)?;
            }
        }
    }

    let mut out: Vec<(String, Vec<String>)> = services.into_iter().collect();
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// Emit shrunk & rewritten `base.jar`:
/// - `META-INF/services/*`: filter out non-surviving implementations, rename through `class_rename_map`, drop empty services.
/// - `META-INF/*.kotlin_module`: prune and remap from `program_jars` (deduplicated first-wins).
/// - When `input_resources_jar` is present (AGP's merged & filtered Java resources), copy all other
///   resources solely from `input_resources_jar` so `packaging.resources.excludes` are respected;
///   fall back to `program_jars` only when `input_resources_jar` is absent.
pub fn write_shrunk_resources_jar(
    input_resources_jar: Option<&Path>,
    program_jars: &[PathBuf],
    surviving_classes: &FxHashSet<String>,
    class_rename_map: &FxHashMap<String, String>,
    output: &Path,
) -> Result<()> {
    let empty = r8x_proguard::PatternList::default();
    write_shrunk_resources_jar_with_adapt(
        input_resources_jar,
        program_jars,
        surviving_classes,
        class_rename_map,
        &empty,
        &empty,
        output,
    )
}

/// Emit shrunk & rewritten `base.jar`, additionally honoring `-adaptresourcefilenames` and
/// `-adaptresourcefilecontents` filters.
pub fn write_shrunk_resources_jar_with_adapt(
    input_resources_jar: Option<&Path>,
    program_jars: &[PathBuf],
    surviving_classes: &FxHashSet<String>,
    class_rename_map: &FxHashMap<String, String>,
    adapt_file_names: &r8x_proguard::PatternList,
    adapt_file_contents: &r8x_proguard::PatternList,
    output: &Path,
) -> Result<()> {
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }

    let file = File::create(output)
        .with_context(|| format!("failed to create resources jar {}", output.display()))?;
    let mut zw = ZipWriter::new(file);
    let mut written: FxHashSet<String> = FxHashSet::default();
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    let mut merged_services: FxHashMap<String, Vec<String>> = FxHashMap::default();
    let collect_service = |name: &str, bytes: &[u8], merged: &mut FxHashMap<String, Vec<String>>| {
        let norm = name.trim_start_matches('/');
        if let Some(svc_dot) = norm.strip_prefix(SERVICES_PREFIX)
            && !svc_dot.is_empty()
            && !svc_dot.contains('/')
        {
            let text = String::from_utf8_lossy(bytes);
            let entry = merged.entry(svc_dot.to_owned()).or_default();
            for line in parse_service_provider_lines(&text) {
                if !entry.contains(&line) {
                    entry.push(line);
                }
            }
            return true;
        }
        false
    };

    let has_input_resources_jar = input_resources_jar.is_some_and(Path::is_file);
    if let Some(src) = input_resources_jar
        && src.is_file()
    {
        visit_archive_non_class_entries(src, &mut |name, bytes| {
            if collect_service(name, bytes, &mut merged_services) {
                return Ok(());
            }
            write_processed_resource_entry(
                name,
                bytes,
                surviving_classes,
                class_rename_map,
                adapt_file_names,
                adapt_file_contents,
                &mut written,
                &mut zw,
                opts,
            )
        })?;
    }

    let prog_filter: fn(&str) -> bool = if has_input_resources_jar {
        is_kotlin_module_entry
    } else {
        is_program_fallback_resource_entry
    };

    for prog in program_jars {
        let mut handle = |name: &str, bytes: &[u8]| -> Result<()> {
            let norm = name.trim_start_matches('/');
            if !has_input_resources_jar && collect_service(norm, bytes, &mut merged_services) {
                return Ok(());
            }
            write_processed_resource_entry(
                norm,
                bytes,
                surviving_classes,
                class_rename_map,
                adapt_file_names,
                adapt_file_contents,
                &mut written,
                &mut zw,
                opts,
            )?;
            Ok(())
        };
        if prog.is_file() {
            visit_archive_filtered_entries(prog, prog_filter, &mut handle)?;
        } else if prog.is_dir() {
            visit_dir_filtered_entries(prog, prog, prog_filter, &mut handle)?;
        }
    }

    let mut svc_keys: Vec<String> = merged_services.keys().cloned().collect();
    svc_keys.sort();
    for svc_dot in svc_keys {
        if let Some(lines) = merged_services.get(&svc_dot) {
            let joined = format!("{}\n", lines.join("\n"));
            let path = format!("{SERVICES_PREFIX}{svc_dot}");
            write_processed_resource_entry(
                &path,
                joined.as_bytes(),
                surviving_classes,
                class_rename_map,
                adapt_file_names,
                adapt_file_contents,
                &mut written,
                &mut zw,
                opts,
            )?;
        }
    }

    zw.finish()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_processed_resource_entry(
    raw_name: &str,
    bytes: &[u8],
    surviving_classes: &FxHashSet<String>,
    class_rename_map: &FxHashMap<String, String>,
    adapt_file_names: &r8x_proguard::PatternList,
    adapt_file_contents: &r8x_proguard::PatternList,
    written: &mut FxHashSet<String>,
    zw: &mut ZipWriter<File>,
    opts: SimpleFileOptions,
) -> Result<()> {
    let name = raw_name.trim_start_matches('/');
    if name.is_empty() || name.ends_with(".class") {
        return Ok(());
    }

    if let Some(svc_dot) = name.strip_prefix(SERVICES_PREFIX)
        && !svc_dot.is_empty()
        && !svc_dot.contains('/')
    {
        let text = String::from_utf8_lossy(bytes);
        let mut kept = Vec::new();
        for impl_dot in parse_service_provider_lines(&text) {
            let impl_internal = impl_dot.replace('.', "/");
            if surviving_classes.contains(&impl_internal) {
                let mapped_dot = class_rename_map
                    .get(&impl_internal)
                    .map(|m| m.replace('/', "."))
                    .unwrap_or(impl_dot);
                if !kept.contains(&mapped_dot) {
                    kept.push(mapped_dot);
                }
            }
        }
        if kept.is_empty() {
            return Ok(());
        }
        let svc_internal = svc_dot.replace('.', "/");
        let mapped_svc_dot = class_rename_map
            .get(&svc_internal)
            .map(|m| m.replace('/', "."))
            .unwrap_or_else(|| svc_dot.to_owned());
        let out_name = format!("{SERVICES_PREFIX}{mapped_svc_dot}");
        if written.insert(out_name.clone()) {
            zw.start_file(out_name, opts)?;
            let body = format!("{}\n", kept.join("\n"));
            zw.write_all(body.as_bytes())?;
        }
        return Ok(());
    }

    if name.starts_with("META-INF/") && name.ends_with(".kotlin_module") {
        let Some(rebuilt) = rewrite_kotlin_module(bytes, surviving_classes, class_rename_map)
        else {
            return Ok(());
        };
        if written.insert(name.to_owned()) {
            zw.start_file(name, opts)?;
            zw.write_all(&rebuilt)?;
        }
        return Ok(());
    }

    let out_name = if !adapt_file_names.is_empty()
        && r8x_proguard::matches_plain_pattern_list(adapt_file_names, name)
    {
        adapt_resource_filename(name, class_rename_map)
    } else {
        name.to_owned()
    };
    let adapted_bytes;
    let out_bytes: &[u8] = if !adapt_file_contents.is_empty()
        && r8x_proguard::matches_plain_pattern_list(adapt_file_contents, name)
        && let Ok(text) = std::str::from_utf8(bytes)
    {
        adapted_bytes = adapt_resource_text_contents(text, class_rename_map).into_bytes();
        &adapted_bytes
    } else {
        bytes
    };

    if written.insert(out_name.clone()) {
        zw.start_file(out_name, opts)?;
        zw.write_all(out_bytes)?;
    }
    Ok(())
}

fn adapt_resource_filename(name: &str, class_rename_map: &FxHashMap<String, String>) -> String {
    if let Some((stem, ext)) = name.rsplit_once('.')
        && !ext.contains('/')
        && let Some(obf) = class_rename_map.get(stem)
    {
        return format!("{obf}.{ext}");
    }
    if let Some(obf) = class_rename_map.get(name) {
        return obf.clone();
    }
    name.to_owned()
}

fn adapt_resource_text_contents(
    text: &str,
    class_rename_map: &FxHashMap<String, String>,
) -> String {
    let mut dot_map: FxHashMap<String, String> = FxHashMap::default();
    for (orig, obf) in class_rename_map {
        if orig != obf {
            dot_map.insert(orig.replace('/', "."), obf.replace('/', "."));
        }
    }
    if dot_map.is_empty() {
        return text.to_owned();
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'_' | b'$' | b'.' | b'/'))
            {
                i += 1;
            }
            let tok = &text[start..i];
            if let Some(obf) = dot_map.get(tok) {
                out.push_str(obf);
            } else if let Some(obf) = class_rename_map.get(tok) {
                out.push_str(obf);
            } else {
                out.push_str(tok);
            }
        } else {
            let ch = text[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn parse_service_provider_lines(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let stripped = line.split('#').next().unwrap_or("").trim();
        if !stripped.is_empty() {
            out.push(stripped.to_owned());
        }
    }
    out
}

/// Prune and remap a Kotlin compiler `.kotlin_module` file from surviving facade/part classes.
///
/// Returns `None` if zero surviving classes remain in the module (so dead `.kotlin_module` files
/// are removed, matching R8 `KotlinModuleSynthesizer`).
fn rewrite_kotlin_module(
    bytes: &[u8],
    surviving_classes: &FxHashSet<String>,
    class_rename_map: &FxHashMap<String, String>,
) -> Option<Vec<u8>> {
    if surviving_classes.is_empty() || bytes.is_empty() {
        return None;
    }

    let (hdr, pb) = split_kotlin_module_header(bytes);
    let mod_fields = decode_pb_fields(pb).ok()?;

    let mut jvm_package_names: Vec<String> = Vec::new();
    let mut raw_package_parts: Vec<&[u8]> = Vec::new();
    let mut raw_extra_fields: Vec<(u32, PbVal<'_>)> = Vec::new();

    for (fn_num, val) in mod_fields {
        match (fn_num, val) {
            (1, PbVal::Bytes(sub)) => raw_package_parts.push(sub),
            (3, PbVal::Bytes(b)) => {
                jvm_package_names.push(String::from_utf8_lossy(b).into_owned());
            }
            // Drop field 2 (metadata_parts) unless recreated; preserve annotations/flags (4, 5, 16, ...)
            // if the module survives.
            (2 | 3, _) => {}
            (other, v) => raw_extra_fields.push((other, v)),
        }
    }

    if raw_package_parts.is_empty() {
        return None;
    }

    #[derive(Default)]
    struct TargetPkgBucket {
        single_facades: Vec<String>,
        multi_parts: Vec<(String, Option<String>, String)>, // (part_pkg_dot, part_short, facade_short)
    }

    let mut buckets: std::collections::BTreeMap<String, TargetPkgBucket> =
        std::collections::BTreeMap::new();
    let mut seen_single: FxHashSet<(String, String)> = FxHashSet::default();
    let mut seen_multi: FxHashSet<(String, Option<String>, String, String)> = FxHashSet::default();

    let to_internal = |pkg_dot: &str, short: &str| -> String {
        if pkg_dot.is_empty() {
            short.to_owned()
        } else {
            format!("{}/{short}", pkg_dot.replace('.', "/"))
        }
    };
    let split_internal = |internal: &str| -> (String, String) {
        match internal.rsplit_once('/') {
            Some((p, s)) => (p.replace('/', "."), s.to_owned()),
            None => (String::new(), internal.to_owned()),
        }
    };

    for pp_bytes in raw_package_parts {
        let Ok(pp_fields) = decode_pb_fields(pp_bytes) else {
            continue;
        };
        let mut pkg_fq = String::new();
        let mut shorts: Vec<String> = Vec::new();
        let mut facade_ids: Vec<u32> = Vec::new();
        let mut facade_shorts: Vec<String> = Vec::new();
        let mut jvm_shorts: Vec<String> = Vec::new();
        let mut jvm_pkg_ids: Vec<u32> = Vec::new();
        let mut jvm_facade_ids: Vec<u32> = Vec::new();

        for (pfn, pv) in pp_fields {
            match (pfn, pv) {
                (1, PbVal::Bytes(b)) => pkg_fq = String::from_utf8_lossy(b).into_owned(),
                (2, PbVal::Bytes(b)) => shorts.push(String::from_utf8_lossy(b).into_owned()),
                (3, PbVal::Varint(v)) => facade_ids.push(v as u32),
                (3, PbVal::Bytes(b)) => read_packed_varints(b, &mut facade_ids),
                (4, PbVal::Bytes(b)) => facade_shorts.push(String::from_utf8_lossy(b).into_owned()),
                (5, PbVal::Bytes(b)) => jvm_shorts.push(String::from_utf8_lossy(b).into_owned()),
                (6, PbVal::Varint(v)) => jvm_pkg_ids.push(v as u32),
                (6, PbVal::Bytes(b)) => read_packed_varints(b, &mut jvm_pkg_ids),
                (7, PbVal::Varint(v)) => jvm_facade_ids.push(v as u32),
                (7, PbVal::Bytes(b)) => read_packed_varints(b, &mut jvm_facade_ids),
                _ => {}
            }
        }

        for (idx, short) in shorts.into_iter().enumerate() {
            let fid = facade_ids.get(idx).copied().unwrap_or(0);
            let orig_internal = to_internal(&pkg_fq, &short);
            if !surviving_classes.contains(&orig_internal) {
                continue;
            }
            let obf_internal = class_rename_map
                .get(&orig_internal)
                .map(String::as_str)
                .unwrap_or(&orig_internal);
            let (new_pkg, new_short) = split_internal(obf_internal);
            if fid > 0
                && let Some(facade_short) = facade_shorts.get((fid - 1) as usize)
            {
                let orig_facade = to_internal(&pkg_fq, facade_short);
                if !surviving_classes.contains(&orig_facade) {
                    continue;
                }
                let obf_facade = class_rename_map
                    .get(&orig_facade)
                    .map(String::as_str)
                    .unwrap_or(&orig_facade);
                let (fac_pkg, fac_short) = split_internal(obf_facade);
                let diff_pkg = (new_pkg != fac_pkg).then_some(new_pkg);
                if seen_multi.insert((
                    fac_pkg.clone(),
                    diff_pkg.clone(),
                    new_short.clone(),
                    fac_short.clone(),
                )) {
                    buckets
                        .entry(fac_pkg)
                        .or_default()
                        .multi_parts
                        .push((new_short, diff_pkg, fac_short));
                }
            } else if seen_single.insert((new_pkg.clone(), new_short.clone())) {
                buckets.entry(new_pkg).or_default().single_facades.push(new_short);
            }
        }

        for (idx, short) in jvm_shorts.into_iter().enumerate() {
            let Some(&pid) = jvm_pkg_ids.get(idx) else {
                continue;
            };
            let Some(jvm_pkg) = jvm_package_names.get(pid as usize) else {
                continue;
            };
            let orig_internal = to_internal(jvm_pkg, &short);
            if !surviving_classes.contains(&orig_internal) {
                continue;
            }
            let obf_internal = class_rename_map
                .get(&orig_internal)
                .map(String::as_str)
                .unwrap_or(&orig_internal);
            let (new_pkg, new_short) = split_internal(obf_internal);
            let fid = jvm_facade_ids.get(idx).copied().unwrap_or(0);
            if fid > 0
                && let Some(facade_short) = facade_shorts.get((fid - 1) as usize)
            {
                let orig_facade = to_internal(&pkg_fq, facade_short);
                if !surviving_classes.contains(&orig_facade) {
                    continue;
                }
                let obf_facade = class_rename_map
                    .get(&orig_facade)
                    .map(String::as_str)
                    .unwrap_or(&orig_facade);
                let (fac_pkg, fac_short) = split_internal(obf_facade);
                let diff_pkg = (new_pkg != fac_pkg).then_some(new_pkg);
                if seen_multi.insert((
                    fac_pkg.clone(),
                    diff_pkg.clone(),
                    new_short.clone(),
                    fac_short.clone(),
                )) {
                    buckets
                        .entry(fac_pkg)
                        .or_default()
                        .multi_parts
                        .push((new_short, diff_pkg, fac_short));
                }
            } else if seen_single.insert((new_pkg.clone(), new_short.clone())) {
                buckets.entry(new_pkg).or_default().single_facades.push(new_short);
            }
        }
    }

    if buckets.is_empty() {
        return None;
    }

    let mut out_jvm_pkgs: Vec<String> = Vec::new();
    let mut out_jvm_pkg_map: FxHashMap<String, u32> = FxHashMap::default();
    let mut pb_out: Vec<u8> = Vec::new();

    for (pkg_fq, mut bucket) in buckets {
        bucket.single_facades.sort();
        bucket.multi_parts.sort();

        let mut pp_buf = Vec::new();
        write_pb_bytes(&mut pp_buf, 1, pkg_fq.as_bytes());

        let mut same_pkg_parts: Vec<(String, String)> = Vec::new();
        let mut diff_pkg_parts: Vec<(String, String, String)> = Vec::new();
        for (part_short, diff_pkg, fac_short) in bucket.multi_parts {
            match diff_pkg {
                Some(dp) => diff_pkg_parts.push((part_short, dp, fac_short)),
                None => same_pkg_parts.push((part_short, fac_short)),
            }
        }

        let mut out_facades: Vec<String> = Vec::new();
        let mut out_facade_map: FxHashMap<String, u32> = FxHashMap::default();
        let mut intern_facade = |f: &str| -> u32 {
            if let Some(&id) = out_facade_map.get(f) {
                id
            } else {
                out_facades.push(f.to_owned());
                let id = out_facades.len() as u32;
                out_facade_map.insert(f.to_owned(), id);
                id
            }
        };

        let mut field3_ids: Vec<u32> = Vec::with_capacity(same_pkg_parts.len());
        for (part_short, fac_short) in &same_pkg_parts {
            write_pb_bytes(&mut pp_buf, 2, part_short.as_bytes());
            field3_ids.push(intern_facade(fac_short));
        }
        for single in &bucket.single_facades {
            write_pb_bytes(&mut pp_buf, 2, single.as_bytes());
        }
        if !field3_ids.is_empty() {
            write_pb_packed_varints(&mut pp_buf, 3, &field3_ids);
        }

        let mut field6_pkg_ids: Vec<u32> = Vec::with_capacity(diff_pkg_parts.len());
        let mut field7_fac_ids: Vec<u32> = Vec::with_capacity(diff_pkg_parts.len());
        for (part_short, diff_pkg, fac_short) in &diff_pkg_parts {
            let pid = if let Some(&id) = out_jvm_pkg_map.get(diff_pkg) {
                id
            } else {
                let id = out_jvm_pkgs.len() as u32;
                out_jvm_pkgs.push(diff_pkg.clone());
                out_jvm_pkg_map.insert(diff_pkg.clone(), id);
                id
            };
            field6_pkg_ids.push(pid);
            field7_fac_ids.push(intern_facade(fac_short));
            let _ = part_short;
        }
        for fac in &out_facades {
            write_pb_bytes(&mut pp_buf, 4, fac.as_bytes());
        }
        for (part_short, _, _) in &diff_pkg_parts {
            write_pb_bytes(&mut pp_buf, 5, part_short.as_bytes());
        }
        if !field6_pkg_ids.is_empty() {
            write_pb_packed_varints(&mut pp_buf, 6, &field6_pkg_ids);
            write_pb_packed_varints(&mut pp_buf, 7, &field7_fac_ids);
        }

        write_pb_bytes(&mut pb_out, 1, &pp_buf);
    }

    for jvm_pkg in out_jvm_pkgs {
        write_pb_bytes(&mut pb_out, 3, jvm_pkg.as_bytes());
    }
    for (fn_num, val) in raw_extra_fields {
        match val {
            PbVal::Varint(v) => {
                write_pb_varint(&mut pb_out, (u64::from(fn_num)) << 3);
                write_pb_varint(&mut pb_out, v);
            }
            PbVal::Bytes(b) => write_pb_bytes(&mut pb_out, fn_num, b),
        }
    }

    let mut out = Vec::with_capacity(hdr.len() + pb_out.len());
    out.extend_from_slice(hdr);
    out.extend_from_slice(&pb_out);
    Some(out)
}

enum PbVal<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
}

fn split_kotlin_module_header(bytes: &[u8]) -> (&[u8], &[u8]) {
    if bytes.len() >= 8 {
        let vlen = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        if (1..=8).contains(&vlen) {
            let after_ver = 4 + 4 * vlen;
            if after_ver + 4 <= bytes.len() {
                let version_sane = (0..vlen).all(|k| {
                    let off = 4 + k * 4;
                    u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                        < 1000
                });
                let elen = u32::from_be_bytes([
                    bytes[after_ver],
                    bytes[after_ver + 1],
                    bytes[after_ver + 2],
                    bytes[after_ver + 3],
                ]) as usize;
                if version_sane && elen <= 64 {
                    let hdr_end = after_ver + 4 + 4 * elen;
                    if hdr_end <= bytes.len() {
                        return (&bytes[..hdr_end], &bytes[hdr_end..]);
                    }
                }
            }
        }
    }
    (&[], bytes)
}

fn read_pb_varint(buf: &[u8], i: &mut usize) -> Result<u64, ()> {
    let mut shift = 0u32;
    let mut val = 0u64;
    while *i < buf.len() && shift < 64 {
        let b = buf[*i];
        *i += 1;
        val |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
    Err(())
}

fn decode_pb_fields(buf: &[u8]) -> Result<Vec<(u32, PbVal<'_>)>, ()> {
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < buf.len() {
        let tag = read_pb_varint(buf, &mut i)?;
        let fn_num = (tag >> 3) as u32;
        if fn_num == 0 {
            return Err(());
        }
        match tag & 7 {
            0 => {
                let v = read_pb_varint(buf, &mut i)?;
                out.push((fn_num, PbVal::Varint(v)));
            }
            2 => {
                let len = read_pb_varint(buf, &mut i)? as usize;
                if i.checked_add(len).is_none_or(|end| end > buf.len()) {
                    return Err(());
                }
                out.push((fn_num, PbVal::Bytes(&buf[i..i + len])));
                i += len;
            }
            _ => return Err(()),
        }
    }
    Ok(out)
}

fn read_packed_varints(buf: &[u8], out: &mut Vec<u32>) {
    let mut i = 0usize;
    while i < buf.len() {
        let Ok(v) = read_pb_varint(buf, &mut i) else {
            break;
        };
        out.push(v as u32);
    }
}

fn write_pb_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            buf.push(b);
            break;
        }
        buf.push(b | 0x80);
    }
}

fn write_pb_bytes(buf: &mut Vec<u8>, field_num: u32, data: &[u8]) {
    write_pb_varint(buf, (u64::from(field_num) << 3) | 2);
    write_pb_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn write_pb_packed_varints(buf: &mut Vec<u8>, field_num: u32, vals: &[u32]) {
    let mut tmp = Vec::with_capacity(vals.len());
    for &v in vals {
        write_pb_varint(&mut tmp, u64::from(v));
    }
    write_pb_bytes(buf, field_num, &tmp);
}

fn visit_archive_non_class_entries(
    path: &Path,
    cb: &mut impl FnMut(&str, &[u8]) -> Result<()>,
) -> Result<()> {
    visit_archive_filtered_entries(path, |_| true, cb)
}

fn visit_archive_filtered_entries(
    path: &Path,
    predicate: impl Fn(&str) -> bool,
    cb: &mut impl FnMut(&str, &[u8]) -> Result<()>,
) -> Result<()> {
    let file =
        File::open(path).with_context(|| format!("failed to open archive {}", path.display()))?;
    let mut archive = ZipArchive::new(file)
        .with_context(|| format!("failed to parse zip archive {}", path.display()))?;
    for idx in 0..archive.len() {
        let mut entry = archive.by_index(idx)?;
        if entry.is_dir() {
            continue;
        }
        let name = entry.name().to_owned();
        let norm = name.trim_start_matches('/');
        if norm.ends_with(".class") || !predicate(norm) {
            continue;
        }
        let mut bytes = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut bytes)?;
        cb(norm, &bytes)?;
    }
    Ok(())
}

fn visit_dir_filtered_entries(
    root: &Path,
    dir: &Path,
    predicate: impl Fn(&str) -> bool + Copy,
    cb: &mut impl FnMut(&str, &[u8]) -> Result<()>,
) -> Result<()> {
    for entry in
        fs::read_dir(dir).with_context(|| format!("failed to read directory {}", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            visit_dir_filtered_entries(root, &path, predicate, cb)?;
        } else if let Some(rel) = path.strip_prefix(root).ok().and_then(|p| p.to_str()) {
            let rel_slash = rel.replace('\\', "/");
            let norm = rel_slash.trim_start_matches('/');
            if norm.ends_with(".class") || !predicate(norm) {
                continue;
            }
            let bytes = fs::read(&path)?;
            cb(norm, &bytes)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_services_drops_dead_and_propagates_kotlin_module_and_xposed() {
        let dir = std::env::temp_dir().join("r8x-artifacts-res-test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let res_in = dir.join("in_res.jar");
        let prog_in = dir.join("prog.jar");
        let res_out = dir.join("base.jar");

        {
            let mut zw = ZipWriter::new(File::create(&res_in).unwrap());
            let opts = SimpleFileOptions::default();
            zw.start_file("META-INF/services/com.example.LiveSvc", opts).unwrap();
            zw.write_all(b"# comment\ncom.example.LiveImpl\ncom.example.DeadImpl\n")
                .unwrap();
            zw.start_file("META-INF/services/com.example.DeadSvc", opts).unwrap();
            zw.write_all(b"com.example.DeadOnly\n").unwrap();
            zw.start_file("META-INF/xposed/module.prop", opts).unwrap();
            zw.write_all(b"id=wekit\n").unwrap();
            zw.start_file("action.sh", opts).unwrap();
            zw.write_all(b"#!/system/bin/sh\necho ok\n").unwrap();
            zw.finish().unwrap();
        }
        {
            let mut zw = ZipWriter::new(File::create(&prog_in).unwrap());
            let opts = SimpleFileOptions::default();
            zw.start_file("META-INF/app.kotlin_module", opts).unwrap();
            // Kotlin module binary header (version [2, 0, 0], extra []) + PackageParts("com.example", ["LiveKt", "DeadKt"]).
            let mut pp = Vec::new();
            write_pb_bytes(&mut pp, 1, b"com.example");
            write_pb_bytes(&mut pp, 2, b"LiveKt");
            write_pb_bytes(&mut pp, 2, b"DeadKt");
            let mut kmod = Vec::new();
            for w in [3u32, 2, 0, 0, 0] {
                kmod.extend_from_slice(&w.to_be_bytes());
            }
            write_pb_bytes(&mut kmod, 1, &pp);
            zw.write_all(&kmod).unwrap();
            zw.finish().unwrap();
        }

        let extracted =
            extract_service_providers(Some(&res_in), std::slice::from_ref(&prog_in)).unwrap();
        assert_eq!(extracted.len(), 2);

        let mut surviving = FxHashSet::default();
        surviving.insert("com/example/LiveSvc".to_owned());
        surviving.insert("com/example/LiveImpl".to_owned());
        surviving.insert("com/example/LiveKt".to_owned());

        let mut renames = FxHashMap::default();
        renames.insert("com/example/LiveSvc".to_owned(), "a/b".to_owned());
        renames.insert("com/example/LiveImpl".to_owned(), "a/c".to_owned());
        renames.insert("com/example/LiveKt".to_owned(), "a/d".to_owned());

        write_shrunk_resources_jar(
            Some(&res_in),
            std::slice::from_ref(&prog_in),
            &surviving,
            &renames,
            &res_out,
        )
        .unwrap();

        let mut zf = ZipArchive::new(File::open(&res_out).unwrap()).unwrap();
        let names: Vec<String> = (0..zf.len())
            .map(|i| zf.by_index(i).unwrap().name().to_owned())
            .collect();
        assert!(names.contains(&"META-INF/services/a.b".to_owned()), "got: {names:?}");
        assert!(!names.contains(&"META-INF/services/com.example.DeadSvc".to_owned()));
        assert!(names.contains(&"META-INF/app.kotlin_module".to_owned()));
        assert!(names.contains(&"META-INF/xposed/module.prop".to_owned()));
        assert!(names.contains(&"action.sh".to_owned()));

        let mut kmod_out = Vec::new();
        zf.by_name("META-INF/app.kotlin_module")
            .unwrap()
            .read_to_end(&mut kmod_out)
            .unwrap();
        let (_, pb) = split_kotlin_module_header(&kmod_out);
        let pb_str = String::from_utf8_lossy(pb);
        assert!(pb_str.contains('d'), "surviving facade must be remapped: {pb_str:?}");
        assert!(!pb_str.contains("DeadKt"), "dead facade must be pruned: {pb_str:?}");

        let mut svc_txt = String::new();
        zf.by_name("META-INF/services/a.b")
            .unwrap()
            .read_to_string(&mut svc_txt)
            .unwrap();
        assert_eq!(svc_txt.trim(), "a.c");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn input_resources_jar_prevents_program_jar_resources_from_bypassing_excludes() {
        let dir = std::env::temp_dir().join("r8x-artifacts-res-excludes-test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let res_in = dir.join("in_res.jar");
        let prog_in = dir.join("prog.jar");
        let res_out = dir.join("base.jar");

        {
            let mut zw = ZipWriter::new(File::create(&res_in).unwrap());
            let opts = SimpleFileOptions::default();
            zw.start_file("META-INF/services/com.example.KeptSvc", opts).unwrap();
            zw.write_all(b"com.example.KeptImpl\n").unwrap();
            zw.start_file("kept.properties", opts).unwrap();
            zw.write_all(b"ok=1\n").unwrap();
            zw.finish().unwrap();
        }
        {
            let mut zw = ZipWriter::new(File::create(&prog_in).unwrap());
            let opts = SimpleFileOptions::default();
            zw.start_file("frameworks/android/android-35.apk", opts).unwrap();
            zw.write_all(b"fake-framework").unwrap();
            zw.start_file("kotlin/kotlin.kotlin_builtins", opts).unwrap();
            zw.write_all(b"builtins").unwrap();
            zw.start_file("DebugProbesKt.bin", opts).unwrap();
            zw.write_all(b"bin").unwrap();
            zw.start_file("META-INF/LICENSE.txt", opts).unwrap();
            zw.write_all(b"license").unwrap();
            zw.start_file("META-INF/maven/org.example/lib/pom.xml", opts).unwrap();
            zw.write_all(b"<project/>").unwrap();
            zw.start_file("META-INF/services/com.example.ExcludedSvc", opts).unwrap();
            zw.write_all(b"com.example.ExcludedImpl\n").unwrap();
            zw.start_file("META-INF/app.kotlin_module", opts).unwrap();
            let mut pp = Vec::new();
            write_pb_bytes(&mut pp, 1, b"com.example");
            write_pb_bytes(&mut pp, 2, b"LiveKt");
            let mut kmod = Vec::new();
            for w in [3u32, 2, 0, 0, 0] {
                kmod.extend_from_slice(&w.to_be_bytes());
            }
            write_pb_bytes(&mut kmod, 1, &pp);
            zw.write_all(&kmod).unwrap();
            zw.finish().unwrap();
        }

        let extracted =
            extract_service_providers(Some(&res_in), std::slice::from_ref(&prog_in)).unwrap();
        assert_eq!(extracted.len(), 1, "excluded service must not be read from program_jars: {extracted:?}");
        assert_eq!(extracted[0].0, "com/example/KeptSvc");

        let mut surviving = FxHashSet::default();
        surviving.insert("com/example/KeptSvc".to_owned());
        surviving.insert("com/example/KeptImpl".to_owned());
        surviving.insert("com/example/ExcludedSvc".to_owned());
        surviving.insert("com/example/ExcludedImpl".to_owned());
        surviving.insert("com/example/LiveKt".to_owned());

        write_shrunk_resources_jar(
            Some(&res_in),
            std::slice::from_ref(&prog_in),
            &surviving,
            &FxHashMap::default(),
            &res_out,
        )
        .unwrap();

        let mut zf = ZipArchive::new(File::open(&res_out).unwrap()).unwrap();
        let names: Vec<String> = (0..zf.len())
            .map(|i| zf.by_index(i).unwrap().name().to_owned())
            .collect();
        assert!(names.contains(&"kept.properties".to_owned()), "got: {names:?}");
        assert!(names.contains(&"META-INF/services/com.example.KeptSvc".to_owned()), "got: {names:?}");
        assert!(names.contains(&"META-INF/app.kotlin_module".to_owned()), "got: {names:?}");
        assert!(!names.iter().any(|n| n.starts_with("frameworks/")), "got: {names:?}");
        assert!(!names.iter().any(|n| n.starts_with("kotlin/")), "got: {names:?}");
        assert!(!names.contains(&"DebugProbesKt.bin".to_owned()), "got: {names:?}");
        assert!(!names.contains(&"META-INF/LICENSE.txt".to_owned()), "got: {names:?}");
        assert!(!names.iter().any(|n| n.starts_with("META-INF/maven/")), "got: {names:?}");
        assert!(
            !names.contains(&"META-INF/services/com.example.ExcludedSvc".to_owned()),
            "got: {names:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn falls_back_to_program_jars_when_input_resources_jar_is_absent() {
        let dir = std::env::temp_dir().join("r8x-artifacts-res-fallback-test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let prog_in = dir.join("prog.jar");
        let res_out = dir.join("base.jar");

        {
            let mut zw = ZipWriter::new(File::create(&prog_in).unwrap());
            let opts = SimpleFileOptions::default();
            zw.start_file("META-INF/MANIFEST.MF", opts).unwrap();
            zw.write_all(b"Manifest-Version: 1.0\n").unwrap();
            zw.start_file("META-INF/services/com.example.FallbackSvc", opts).unwrap();
            zw.write_all(b"com.example.FallbackImpl\n").unwrap();
            zw.start_file("assets/config.json", opts).unwrap();
            zw.write_all(b"{}\n").unwrap();
            zw.finish().unwrap();
        }

        let extracted = extract_service_providers(None, std::slice::from_ref(&prog_in)).unwrap();
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].0, "com/example/FallbackSvc");

        let mut surviving = FxHashSet::default();
        surviving.insert("com/example/FallbackSvc".to_owned());
        surviving.insert("com/example/FallbackImpl".to_owned());

        write_shrunk_resources_jar(
            None,
            std::slice::from_ref(&prog_in),
            &surviving,
            &FxHashMap::default(),
            &res_out,
        )
        .unwrap();

        let mut zf = ZipArchive::new(File::open(&res_out).unwrap()).unwrap();
        let names: Vec<String> = (0..zf.len())
            .map(|i| zf.by_index(i).unwrap().name().to_owned())
            .collect();
        assert!(names.contains(&"assets/config.json".to_owned()), "got: {names:?}");
        assert!(
            names.contains(&"META-INF/services/com.example.FallbackSvc".to_owned()),
            "got: {names:?}"
        );
        assert!(!names.contains(&"META-INF/MANIFEST.MF".to_owned()), "got: {names:?}");

        let _ = fs::remove_dir_all(&dir);
    }
}
