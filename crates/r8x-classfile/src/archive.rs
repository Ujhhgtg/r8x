//! Memory-mapped JAR/directory scanning with MR-JAR, `module-info.class`, and precedence filtering.

use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::{self, File};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use zip::ZipArchive;

/// Input precedence role matching R8/AGP resolution order (`Program > Referenced > Boot`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClasspathRole {
    Program,
    Referenced,
    Boot,
}

/// Raw bytes for one deduplicated JVM classfile loaded from an archive or directory.
#[derive(Clone, Debug)]
pub struct LoadedClassBytes {
    /// JVM internal name without `.class` (e.g. `dev/ujhhgtg/wekit/MainActivity`).
    pub internal_name: String,
    pub bytes: Vec<u8>,
    pub role: ClasspathRole,
    pub source_index: usize,
}

/// Summary statistics from inspecting a classpath list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArchiveStats {
    pub class_count: usize,
    pub ignored_count: usize,
}

/// Returns `true` if a ZIP/directory class entry should be skipped on Android.
///
/// Android ART/DEX builds ignore Java 9+ multi-release overrides (`META-INF/versions/**`)
/// and module descriptors (`module-info.class`).
pub fn should_ignore_class_entry(entry_name: &str) -> bool {
    let normalized = entry_name.trim_start_matches('/');
    if !normalized.ends_with(".class") {
        return false;
    }
    if normalized.starts_with("META-INF/versions/") {
        return true;
    }
    normalized == "module-info.class" || normalized.ends_with("/module-info.class")
}

/// Inspect a list of JAR/directory classpath entries in parallel using `memmap2` + `rayon`.
pub fn inspect_classpath(paths: &[PathBuf]) -> Result<ArchiveStats> {
    let per_entry: Vec<Result<ArchiveStats>> = paths
        .par_iter()
        .map(|path| inspect_single_entry(path))
        .collect();

    let mut total = ArchiveStats::default();
    for res in per_entry {
        let stats = res?;
        total.class_count += stats.class_count;
        total.ignored_count += stats.ignored_count;
    }
    Ok(total)
}

/// Load and deduplicate all `.class` files across Program, Referenced, and Boot classpaths in parallel.
///
/// Precedence is deterministic: `Program > Referenced > Boot`, and within each role earlier
/// entries win on duplicate internal names.
pub fn load_classpath_classes(
    program: &[PathBuf],
    referenced: &[PathBuf],
    boot: &[PathBuf],
) -> Result<Vec<LoadedClassBytes>> {
    let mut sources: Vec<(ClasspathRole, usize, &Path)> =
        Vec::with_capacity(program.len() + referenced.len() + boot.len());
    for (idx, p) in program.iter().enumerate() {
        sources.push((ClasspathRole::Program, idx, p.as_path()));
    }
    for (idx, p) in referenced.iter().enumerate() {
        sources.push((ClasspathRole::Referenced, idx, p.as_path()));
    }
    for (idx, p) in boot.iter().enumerate() {
        sources.push((ClasspathRole::Boot, idx, p.as_path()));
    }

    let per_source: Vec<Result<Vec<LoadedClassBytes>>> = sources
        .par_iter()
        .map(|&(role, source_index, path)| load_single_source(role, source_index, path))
        .collect();

    let mut seen_program: FxHashMap<String, &Path> = FxHashMap::default();
    let mut seen: FxHashSet<String> = FxHashSet::default();
    let mut out = Vec::new();
    for (src_pos, res) in per_source.into_iter().enumerate() {
        let src_path = sources[src_pos].2;
        let mut entries = res?;
        // Ensure deterministic order within each archive/directory before deduplicating.
        entries.sort_by(|a, b| a.internal_name.cmp(&b.internal_name));
        for entry in entries {
            if entry.role == ClasspathRole::Program {
                if let Some(&prev_path) = seen_program.get(&entry.internal_name) {
                    bail!(
                        "Duplicate program class `{}` is defined multiple times: {} and {}",
                        entry.internal_name.replace('/', "."),
                        prev_path.display(),
                        src_path.display()
                    );
                }
                seen_program.insert(entry.internal_name.clone(), src_path);
            }
            if seen.insert(entry.internal_name.clone()) {
                out.push(entry);
            }
        }
    }
    Ok(out)
}

fn load_single_source(
    role: ClasspathRole,
    source_index: usize,
    path: &Path,
) -> Result<Vec<LoadedClassBytes>> {
    let meta = fs::metadata(path)
        .with_context(|| format!("failed to stat classpath entry {}", path.display()))?;
    if meta.is_dir() {
        let mut classes = Vec::new();
        load_directory_classes(role, source_index, path, path, &mut classes)?;
        return Ok(classes);
    }

    let file =
        File::open(path).with_context(|| format!("failed to open archive {}", path.display()))?;
    // SAFETY: `file` is opened read-only for the duration of this function and not mutated externally.
    let mmap = unsafe { Mmap::map(&file) }
        .with_context(|| format!("failed to mmap archive {}", path.display()))?;
    let mut archive = ZipArchive::new(Cursor::new(&mmap[..]))
        .with_context(|| format!("failed to parse zip archive {}", path.display()))?;
    if role == ClasspathRole::Program {
        check_duplicate_program_entries_in_zip(&mmap, path)?;
    }

    let mut classes = Vec::new();
    for idx in 0..archive.len() {
        let mut entry = archive.by_index(idx)?;
        if entry.is_dir() {
            continue;
        }
        let name = entry.name();
        if !name.ends_with(".class") || should_ignore_class_entry(name) {
            continue;
        }
        let internal_name = name
            .trim_start_matches('/')
            .strip_suffix(".class")
            .unwrap()
            .to_owned();
        let mut bytes = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut bytes)?;
        classes.push(LoadedClassBytes {
            internal_name,
            bytes,
            role,
            source_index,
        });
    }
    Ok(classes)
}

/// Scan the raw ZIP Central Directory so byte-for-byte duplicate `.class` entry names within a single
/// program archive cannot silently overwrite earlier entries in `zip::ZipArchive`'s name-keyed `IndexMap`.
fn check_duplicate_program_entries_in_zip(data: &[u8], path: &Path) -> Result<()> {
    let Some(eocd_pos) = find_zip_eocd(data) else {
        return Ok(());
    };
    let read_u16 = |off: usize| -> u16 { u16::from_le_bytes([data[off], data[off + 1]]) };
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
    };
    let read_u64 = |off: usize| -> u64 {
        u64::from_le_bytes([
            data[off],
            data[off + 1],
            data[off + 2],
            data[off + 3],
            data[off + 4],
            data[off + 5],
            data[off + 6],
            data[off + 7],
        ])
    };

    let mut cd_entries = u64::from(read_u16(eocd_pos + 10));
    let mut cd_size = u64::from(read_u32(eocd_pos + 12));
    let mut cd_offset = u64::from(read_u32(eocd_pos + 16));

    if (cd_entries == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF)
        && eocd_pos >= 20
        && &data[eocd_pos - 20..eocd_pos - 16] == b"PK\x06\x07"
    {
        let eocd64_off = usize::try_from(read_u64(eocd_pos - 12)).unwrap_or(usize::MAX);
        if eocd64_off.saturating_add(56) <= data.len()
            && &data[eocd64_off..eocd64_off + 4] == b"PK\x06\x06"
        {
            cd_entries = read_u64(eocd64_off + 32);
            cd_size = read_u64(eocd64_off + 40);
            cd_offset = read_u64(eocd64_off + 48);
        }
    }

    let Ok(mut cursor) = usize::try_from(cd_offset) else {
        return Ok(());
    };
    let Ok(cd_size_usize) = usize::try_from(cd_size) else {
        return Ok(());
    };
    let cd_end = cursor.saturating_add(cd_size_usize).min(data.len());
    let mut seen: FxHashSet<String> = FxHashSet::default();

    for _ in 0..cd_entries {
        if cursor.saturating_add(46) > cd_end || &data[cursor..cursor + 4] != b"PK\x01\x02" {
            break;
        }
        let name_len = usize::from(read_u16(cursor + 28));
        let extra_len = usize::from(read_u16(cursor + 30));
        let comment_len = usize::from(read_u16(cursor + 32));
        let name_start = cursor + 46;
        let Some(name_end) = name_start.checked_add(name_len) else {
            break;
        };
        let Some(next) = name_end.checked_add(extra_len).and_then(|v| v.checked_add(comment_len))
        else {
            break;
        };
        if next > cd_end {
            break;
        }
        let name = String::from_utf8_lossy(&data[name_start..name_end]);
        if !name.ends_with('/') && name.ends_with(".class") && !should_ignore_class_entry(&name) {
            let internal_name = name
                .trim_start_matches('/')
                .strip_suffix(".class")
                .unwrap();
            if !seen.insert(internal_name.to_owned()) {
                bail!(
                    "Duplicate program class `{}` is defined multiple times in {}",
                    internal_name.replace('/', "."),
                    path.display()
                );
            }
        }
        cursor = next;
    }

    Ok(())
}

fn find_zip_eocd(data: &[u8]) -> Option<usize> {
    if data.len() < 22 {
        return None;
    }
    let max_start = data.len() - 22;
    let min_start = data.len().saturating_sub(22 + 65_535);
    for pos in (min_start..=max_start).rev() {
        if &data[pos..pos + 4] == b"PK\x05\x06" {
            let comment_len = usize::from(u16::from_le_bytes([data[pos + 20], data[pos + 21]]));
            if pos + 22 + comment_len == data.len() {
                return Some(pos);
            }
        }
    }
    None
}

fn load_directory_classes(
    role: ClasspathRole,
    source_index: usize,
    root: &Path,
    dir: &Path,
    out: &mut Vec<LoadedClassBytes>,
) -> Result<()> {
    for entry in
        fs::read_dir(dir).with_context(|| format!("failed to read directory {}", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            load_directory_classes(role, source_index, root, &path, out)?;
        } else if let Some(rel) = path.strip_prefix(root).ok().and_then(|p| p.to_str()) {
            let rel_slash = rel.replace('\\', "/");
            if !rel_slash.ends_with(".class") || should_ignore_class_entry(&rel_slash) {
                continue;
            }
            let internal_name = rel_slash
                .trim_start_matches('/')
                .strip_suffix(".class")
                .unwrap()
                .to_owned();
            let bytes = fs::read(&path)?;
            out.push(LoadedClassBytes {
                internal_name,
                bytes,
                role,
                source_index,
            });
        }
    }
    Ok(())
}

fn inspect_single_entry(path: &Path) -> Result<ArchiveStats> {
    let meta = fs::metadata(path)
        .with_context(|| format!("failed to stat classpath entry {}", path.display()))?;
    if meta.is_dir() {
        return inspect_directory(path, path);
    }

    let file =
        File::open(path).with_context(|| format!("failed to open archive {}", path.display()))?;
    // SAFETY: `file` is opened read-only for the duration of this scope and not mutated externally.
    let mmap = unsafe { Mmap::map(&file) }
        .with_context(|| format!("failed to mmap archive {}", path.display()))?;
    let archive = ZipArchive::new(Cursor::new(&mmap[..]))
        .with_context(|| format!("failed to parse zip archive {}", path.display()))?;

    let mut stats = ArchiveStats::default();
    for name in archive.file_names() {
        if !name.ends_with(".class") {
            continue;
        }
        if should_ignore_class_entry(name) {
            stats.ignored_count += 1;
        } else {
            stats.class_count += 1;
        }
    }
    Ok(stats)
}

fn inspect_directory(root: &Path, dir: &Path) -> Result<ArchiveStats> {
    let mut stats = ArchiveStats::default();
    for entry in
        fs::read_dir(dir).with_context(|| format!("failed to read directory {}", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            let sub = inspect_directory(root, &path)?;
            stats.class_count += sub.class_count;
            stats.ignored_count += sub.ignored_count;
        } else if let Some(rel) = path.strip_prefix(root).ok().and_then(|p| p.to_str()) {
            let rel_slash = rel.replace('\\', "/");
            if !rel_slash.ends_with(".class") {
                continue;
            }
            if should_ignore_class_entry(&rel_slash) {
                stats.ignored_count += 1;
            } else {
                stats.class_count += 1;
            }
        }
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn filters_mr_jar_and_module_info_entries() {
        assert!(should_ignore_class_entry("module-info.class"));
        assert!(should_ignore_class_entry("/module-info.class"));
        assert!(should_ignore_class_entry("META-INF/versions/9/module-info.class"));
        assert!(should_ignore_class_entry("META-INF/versions/21/org/example/Foo.class"));
        assert!(should_ignore_class_entry("some/pkg/module-info.class"));

        assert!(!should_ignore_class_entry("dev/ujhhgtg/wekit/MainActivity.class"));
        assert!(!should_ignore_class_entry("META-INF/services/io.ktor.client.HttpClientEngineContainer"));
        assert!(!should_ignore_class_entry("dev/ujhhgtg/wekit/ModuleInfoHelper.class"));
    }

    #[test]
    fn inspects_and_loads_with_role_precedence() {
        let dir = std::env::temp_dir().join("r8x-classfile-test-zip");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let prog_jar = dir.join("prog.jar");
        let boot_jar = dir.join("boot.jar");

        {
            let f = File::create(&prog_jar).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("com/example/App.class", opts).unwrap();
            zw.write_all(b"prog-app").unwrap();
            zw.start_file("module-info.class", opts).unwrap();
            zw.write_all(b"mod").unwrap();
            zw.start_file("META-INF/versions/21/com/example/App.class", opts)
                .unwrap();
            zw.write_all(b"mr").unwrap();
            zw.finish().unwrap();
        }
        {
            let f = File::create(&boot_jar).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("com/example/App.class", opts).unwrap();
            zw.write_all(b"boot-app").unwrap();
            zw.start_file("java/lang/Object.class", opts).unwrap();
            zw.write_all(b"boot-obj").unwrap();
            zw.finish().unwrap();
        }

        let stats = inspect_classpath(&[prog_jar.clone()]).unwrap();
        assert_eq!(
            stats,
            ArchiveStats {
                class_count: 1,
                ignored_count: 2
            }
        );

        let loaded = load_classpath_classes(&[prog_jar], &[], &[boot_jar]).unwrap();
        assert_eq!(loaded.len(), 2);
        let app = loaded.iter().find(|c| c.internal_name == "com/example/App").unwrap();
        assert_eq!(app.role, ClasspathRole::Program);
        assert_eq!(app.bytes, b"prog-app");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_duplicate_program_classes_across_and_within_jars() {
        let dir = std::env::temp_dir().join("r8x-classfile-test-dup");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let jar_a = dir.join("a.jar");
        let jar_b = dir.join("b.jar");
        let dup_jar = dir.join("same.jar");
        let identical_dup_jar = dir.join("identical.jar");

        for (p, payload) in [(&jar_a, b"one".as_slice()), (&jar_b, b"two".as_slice())] {
            let f = File::create(p).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("p/Dup.class", opts).unwrap();
            zw.write_all(payload).unwrap();
            zw.finish().unwrap();
        }
        {
            let f = File::create(&dup_jar).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("p/Dup.class", opts).unwrap();
            zw.write_all(b"v1").unwrap();
            zw.start_file("/p/Dup.class", opts).unwrap();
            zw.write_all(b"v2").unwrap();
            zw.finish().unwrap();
        }
        fs::write(
            &identical_dup_jar,
            build_raw_store_zip(&[("p/Dup.class", b"v1"), ("p/Dup.class", b"v2")]),
        )
        .unwrap();

        let err_cross = load_classpath_classes(&[jar_a, jar_b], &[], &[]).unwrap_err();
        let msg_cross = format!("{err_cross:#}");
        assert!(msg_cross.contains("Duplicate program class") && msg_cross.contains("p.Dup"), "got: {msg_cross}");

        let err_same = load_classpath_classes(&[dup_jar], &[], &[]).unwrap_err();
        let msg_same = format!("{err_same:#}");
        assert!(msg_same.contains("Duplicate program class") && msg_same.contains("p.Dup"), "got: {msg_same}");

        let err_identical = load_classpath_classes(&[identical_dup_jar], &[], &[]).unwrap_err();
        let msg_identical = format!("{err_identical:#}");
        assert!(
            msg_identical.contains("Duplicate program class") && msg_identical.contains("p.Dup"),
            "got: {msg_identical}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn crc32_ieee(bytes: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        !crc
    }

    fn build_raw_store_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data) in entries {
            let local_off = out.len() as u32;
            let crc = crc32_ieee(data);
            let sz = data.len() as u32;
            let name_bytes = name.as_bytes();
            let nlen = name_bytes.len() as u16;

            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20u16.to_le_bytes()); // version needed
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // STORE
            out.extend_from_slice(&0u16.to_le_bytes()); // time
            out.extend_from_slice(&0u16.to_le_bytes()); // date
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&sz.to_le_bytes());
            out.extend_from_slice(&sz.to_le_bytes());
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(data);

            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&20u16.to_le_bytes()); // version made by
            cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
            cd.extend_from_slice(&0u16.to_le_bytes()); // flags
            cd.extend_from_slice(&0u16.to_le_bytes()); // STORE
            cd.extend_from_slice(&0u16.to_le_bytes()); // time
            cd.extend_from_slice(&0u16.to_le_bytes()); // date
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&nlen.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // extra len
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk start
            cd.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            cd.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }
        let cd_off = out.len() as u32;
        let cd_sz = cd.len() as u32;
        let count = entries.len() as u16;
        out.extend_from_slice(&cd);
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_sz.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }
}
