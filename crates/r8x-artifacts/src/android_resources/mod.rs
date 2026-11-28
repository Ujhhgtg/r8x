mod binary;
mod proto;

use anyhow::{Context, Result, ensure};
use r8x_protocol::ResourceShrinkingInfo;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use zip::{ZipArchive, ZipWriter};

#[derive(Default)]
pub struct AndroidResourceRoots {
    pub ids: FxHashSet<u32>,
    pub names: FxHashSet<(String, String)>,
    pub dynamic_strings: FxHashSet<String>,
    pub has_dynamic_lookup: bool,
    pub keep_all: bool,
}

#[derive(Debug)]
struct Unsupported(&'static str);

impl fmt::Display for Unsupported {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(self.0)
    }
}

impl std::error::Error for Unsupported {}

#[derive(Default, Clone)]
struct References {
    ids: Vec<u32>,
    names: Vec<(String, String)>,
}

impl References {
    fn text(&mut self, text: &str) {
        for (offset, mark) in text.match_indices(['@', '?']) {
            let rest = text[offset + 1..].trim_start_matches(['+', '*']);
            let token = rest.split(|ch: char| {
                !ch.is_ascii_alphanumeric() && !matches!(ch, '_' | ':' | '.' | '-' | '/')
            }).next().unwrap_or_default();
            if let Some(id) = token.strip_prefix("0x").and_then(|hex| u32::from_str_radix(hex, 16).ok()) {
                self.ids.push(id);
            } else if let Some((kind, name)) = parse_name(token) {
                self.names.push((kind.to_owned(), name.to_owned()));
            } else if mark == "?" && !token.is_empty() {
                self.names.push(("attr".to_owned(), token.rsplit(':').next().unwrap().to_owned()));
            }
        }
        for (_, rest) in text.match_indices("android_res/").map(|(offset, prefix)| (offset, &text[offset + prefix.len()..])) {
            if let Some((folder, path)) = rest.split_once('/')
                && let kind = folder.split('-').next().unwrap_or(folder)
                && !kind.is_empty()
                && kind.bytes().all(|ch| ch.is_ascii_alphanumeric() || ch == b'_')
            {
                let name = path.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_').next().unwrap_or_default();
                if !name.is_empty() {
                    self.names.push((kind.to_owned(), name.to_owned()));
                }
            }
        }
    }
}

fn parse_name(raw: &str) -> Option<(&str, &str)> {
    let (qualified, name) = raw.trim_start_matches(['@', '?', '+', '*']).split_once('/')?;
    let kind = qualified.rsplit(':').next()?;
    (!kind.is_empty() && !name.is_empty()).then_some((kind, name))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FileKind { Other, ProtoXml, BinaryXml }

#[derive(Default)]
struct Entry {
    refs: References,
    files: Vec<(String, FileKind)>,
    public: bool,
}

type Files = FxHashMap<String, (Vec<u32>, FileKind)>;

#[derive(Default)]
struct Graph {
    entries: FxHashMap<u32, References>,
    names: FxHashMap<(String, String), Vec<u32>>,
    symbols: BTreeSet<(u32, String)>,
    roots: References,
}

impl Graph {
    fn entry(&mut self, id: u32, package: &str, kind: &str, name: &str, entry: Entry, files: &mut Files) {
        let refs = self.entries.entry(id).or_default();
        refs.ids.extend(entry.refs.ids);
        refs.names.extend(entry.refs.names);
        if self.symbols.insert((id, format!("{package}:{kind}/{name}"))) {
            self.names.entry((kind.to_owned(), name.replace('.', "_"))).or_default().push(id);
        }
        if entry.public {
            self.roots.ids.push(id);
        }
        for (path, file_kind) in entry.files {
            let (owners, known_kind) = files.entry(path).or_insert_with(|| (Vec::new(), file_kind));
            owners.push(id);
            if file_kind != FileKind::Other { *known_kind = file_kind; }
        }
    }

    fn live(&self, roots: &AndroidResourceRoots, tools: &Tools) -> FxHashSet<u32> {
        let mut queue = VecDeque::from(self.roots.ids.clone());
        queue.extend(&roots.ids);
        if roots.keep_all && !tools.strict { queue.extend(self.entries.keys()); }
        let mut discarded = FxHashSet::default();
        for (id, name) in &self.symbols {
            if tools.keep.iter().any(|pat| tools_match(pat, name)) { queue.push_back(*id); }
            if tools.discard.iter().any(|pat| tools_match(pat, name)) { discarded.insert(*id); }
        }
        let enqueue_names = |queue: &mut VecDeque<u32>, names: &[(String, String)]| {
            for (kind, name) in names {
                if let Some(ids) = self.names.get(&(kind.clone(), name.replace('.', "_"))) {
                    queue.extend(ids);
                }
            }
        };
        for (kind, name) in &roots.names {
            if kind == "*" || name == "*" {
                if !tools.strict {
                    for ((candidate_kind, candidate_name), ids) in &self.names {
                        if (kind == "*" || kind == candidate_kind)
                            && (name == "*" || name.replace('.', "_") == *candidate_name)
                        {
                            queue.extend(ids);
                        }
                    }
                }
            } else {
                enqueue_names(&mut queue, &[(kind.clone(), name.clone())]);
            }
        }
        if roots.has_dynamic_lookup && !tools.strict {
            enqueue_dynamic_strings(&self.names, &roots.dynamic_strings, &mut queue);
        }
        enqueue_names(&mut queue, &self.roots.names);
        let mut live = FxHashSet::default();
        while let Some(id) = queue.pop_front() {
            if let Some(refs) = self.entries.get(&id)
                && !discarded.contains(&id) && live.insert(id)
            {
                queue.extend(&refs.ids);
                enqueue_names(&mut queue, &refs.names);
            }
        }
        live
    }
}

#[derive(Default)]
struct Tools {
    strict: bool,
    keep: BTreeSet<String>,
    discard: BTreeSet<String>,
}

impl Tools {
    fn read(&mut self, xml: &str) -> Result<()> {
        const TOOLS: &str = "http://schemas.android.com/tools";
        if !xml.contains(TOOLS) { return Ok(()); }
        let doc = roxmltree::Document::parse(xml)?;
        for node in doc.descendants().filter(|node| node.is_element()) {
            for attr in node.attributes().filter(|attr| attr.namespace() == Some(TOOLS)) {
                match attr.name() {
                    "shrinkMode" => self.strict |= attr.value() == "strict",
                    "keep" | "discard" => {
                        let patterns = if attr.name() == "keep" { &mut self.keep } else { &mut self.discard };
                        for name in attr.value().split(',').map(str::trim).filter(|name| !name.is_empty()) {
                            patterns.insert(name.trim_start_matches('@').trim_start_matches('+').to_owned());
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn from_dirs(dirs: &[PathBuf]) -> Result<Self> {
        let mut tools = Self::default();
        for dir in dirs.iter().filter(|dir| dir.is_dir()) {
            for sub in fs::read_dir(dir)? {
                let sub = sub?;
                let is_raw = sub.file_name().to_string_lossy().split('-').next() == Some("raw");
                if !is_raw || !sub.file_type()?.is_dir() { continue; }
                for file in fs::read_dir(sub.path())? {
                    let path = file?.path();
                    if path.extension().is_some_and(|extension| extension == "xml") {
                        tools.read(&fs::read_to_string(&path)?).with_context(|| format!("reading {}", path.display()))?;
                    }
                }
            }
        }
        Ok(tools)
    }
}

fn glob_match(pattern: &[u8], text: &[u8]) -> bool {
    let (mut pos, mut index, mut star, mut retry) = (0, 0, None, 0);
    while index < text.len() {
        if pattern.get(pos).is_some_and(|ch| *ch == b'?' || (*ch != b'*' && *ch == text[index])) {
            pos += 1;
            index += 1;
        } else if pattern.get(pos) == Some(&b'*') {
            star = Some(pos + 1);
            pos += 1;
            retry = index;
        } else if let Some(after) = star {
            retry += 1;
            index = retry;
            pos = after;
        } else {
            return false;
        }
    }
    pattern[pos..].iter().all(|ch| *ch == b'*')
}

fn format_to_glob(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if bytes.get(i + 1) == Some(&b'%') {
                out.push('%');
                i += 2;
                continue;
            }
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j].is_ascii_digit() || matches!(bytes[j], b'.' | b'$' | b'#' | b'+' | b'-' | b' ')) {
                j += 1;
            }
            if j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                if !out.ends_with('*') {
                    out.push('*');
                }
                i = j + 1;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn enqueue_dynamic_strings(
    entries_by_name: &FxHashMap<(String, String), Vec<u32>>,
    dynamic_strings: &FxHashSet<String>,
    queue: &mut VecDeque<u32>,
) {
    let mut by_bare_name: FxHashMap<&str, Vec<u32>> = FxHashMap::default();
    for ((_, name), ids) in entries_by_name {
        by_bare_name.entry(name.as_str()).or_default().extend(ids);
    }

    let mut patterns: Vec<(Option<String>, String)> = Vec::new();
    let mut prefixes: Vec<(Option<String>, String)> = Vec::new();

    for raw in dynamic_strings {
        let trimmed = raw
            .strip_prefix("file:///android_res/")
            .unwrap_or(raw.as_str())
            .trim_start_matches(['@', '+']);
        let without_pkg = if trimmed.contains("://") {
            trimmed
        } else {
            trimmed.split_once(':').map_or(trimmed, |(_, rest)| rest)
        };
        let (kind, entry) = if let Some((folder, file)) = without_pkg.split_once('/') {
            let kind = folder.split('-').next().unwrap_or(folder);
            if kind.is_empty() || !kind.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                continue;
            }
            let stem = file.rsplit_once('.').map_or(file, |(s, _)| s);
            (Some(kind), stem)
        } else {
            (None, without_pkg)
        };
        if entry.is_empty() {
            continue;
        }
        if entry.contains('%') {
            let glob = format_to_glob(&entry.replace('.', "_"));
            if glob.contains('*') && glob.bytes().any(|b| b.is_ascii_alphanumeric() || b == b'_') {
                patterns.push((kind.map(str::to_owned), glob));
            }
            continue;
        }
        let norm = entry.replace('.', "_");
        if let Some(k) = kind {
            if let Some(ids) = entries_by_name.get(&(k.to_owned(), norm.clone())) {
                queue.extend(ids);
            }
        } else if let Some(ids) = by_bare_name.get(norm.as_str()) {
            queue.extend(ids);
        }
        if norm.ends_with('_') && norm.strip_suffix('_').is_some_and(|s| !s.is_empty()) {
            prefixes.push((kind.map(str::to_owned), norm));
        }
    }

    if !patterns.is_empty() || !prefixes.is_empty() {
        for ((cand_kind, cand_name), ids) in entries_by_name {
            let matched = patterns.iter().any(|(k, pat)| {
                k.as_ref().is_none_or(|kind| kind == cand_kind)
                    && glob_match(pat.as_bytes(), cand_name.as_bytes())
            }) || prefixes.iter().any(|(k, pref)| {
                k.as_ref().is_none_or(|kind| kind == cand_kind) && cand_name.starts_with(pref)
            });
            if matched {
                queue.extend(ids);
            }
        }
    }
}

fn tools_match(pattern: &str, symbol: &str) -> bool {
    let name = if pattern.contains(':') { symbol } else { symbol.split_once(':').unwrap().1 };
    glob_match(pattern.as_bytes(), name.as_bytes())
}

enum Table {
    Proto(proto::Table),
    Binary(binary::Table),
}

struct Pack {
    table: Table,
    files: Files,
}

fn bytes(archive: &mut ZipArchive<File>, name: &str) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    archive.by_name(name).with_context(|| format!("missing {name}"))?.read_to_end(&mut data)?;
    Ok(data)
}

impl Pack {
    fn read(path: &Path, graph: &mut Graph, tools: &mut Tools) -> Result<Self> {
        let mut archive = ZipArchive::new(File::open(path)?)?;
        let mut files = Files::default();
        let table = match (archive.index_for_name("resources.pb"), archive.index_for_name("resources.arsc")) {
            (Some(_), None) => Table::Proto(proto::Table::parse(&bytes(&mut archive, "resources.pb")?, graph, &mut files)?),
            (None, Some(_)) => Table::Binary(binary::Table::parse(bytes(&mut archive, "resources.arsc")?, graph, &mut files)?),
            _ => anyhow::bail!("expected exactly one of resources.pb and resources.arsc"),
        };
        let manifest = bytes(&mut archive, "AndroidManifest.xml")?;
        let parse_xml = |data: &[u8], kind, refs: &mut References| -> Result<()> {
            if data.starts_with(&[3, 0]) { binary::xml(data, refs) }
            else if std::str::from_utf8(data).is_ok_and(|text| text.trim_start_matches('\u{feff}').trim_start().starts_with('<')) {
                refs.text(std::str::from_utf8(data)?);
                Ok(())
            } else if kind == FileKind::BinaryXml { anyhow::bail!("invalid binary XML") }
            else { proto::xml(data, refs) }
        };
        parse_xml(&manifest, if matches!(table, Table::Proto(_)) {FileKind::ProtoXml} else {FileKind::BinaryXml}, &mut graph.roots)
            .context("AndroidManifest.xml")?;
        let names: Vec<_> = archive.file_names().map(str::to_owned).collect();
        for name in names {
            let owned = files.get(&name);
            let kind = owned.map(|(_, kind)| *kind).unwrap_or(FileKind::Other);
            let is_text = ["xml","html","htm","css","js","json","svg"].iter().any(|ext| name.ends_with(&format!(".{ext}")));
            if kind == FileKind::Other && (!(name.starts_with("res/") || name.starts_with("assets/")) || !is_text) { continue; }
            let data = bytes(&mut archive, &name)?;
            let mut refs = References::default();
            if kind != FileKind::Other {
                parse_xml(&data, kind, &mut refs).with_context(|| name.clone())?;
            } else if let Ok(text) = std::str::from_utf8(&data) {
                if name.starts_with("res/raw") && name.ends_with(".xml") {
                    tools.read(text).with_context(|| name.clone())?;
                }
                refs.text(text);
            } else if name.ends_with(".xml") && data.starts_with(&[3,0]) {
                binary::xml(&data, &mut refs).with_context(|| name.clone())?;
            }
            if let Some((owners, _)) = owned {
                for id in owners {
                    let edges = graph.entries.entry(*id).or_default();
                    edges.ids.extend(&refs.ids);
                    edges.names.extend(refs.names.iter().cloned());
                }
            } else {
                graph.roots.ids.extend(refs.ids);
                graph.roots.names.extend(refs.names);
            }
        }
        Ok(Self { table, files })
    }

    fn write(self, input: &Path, output: &Path, live: &FxHashSet<u32>) -> Result<()> {
        let (table_name, table_data) = match self.table {
            Table::Proto(table) => ("resources.pb", table.emit(live)?),
            Table::Binary(table) => ("resources.arsc", table.emit(live)?),
        };
        let mut archive = ZipArchive::new(File::open(input)?)?;
        let mut writer = ZipWriter::new(File::create(output)?);
        for index in 0..archive.len() {
            let entry = archive.by_index(index)?;
            if self.files.get(entry.name()).is_some_and(|(owners, _)| owners.iter().all(|id| !live.contains(id))) { continue; }
            if entry.name() == table_name {
                writer.start_file(table_name, entry.options().with_alignment(4))?;
                writer.write_all(&table_data)?;
            } else { writer.raw_copy_file(entry)?; }
        }
        writer.finish()?;
        Ok(())
    }
}

pub fn shrink_android_resources(config: &ResourceShrinkingInfo, roots: &AndroidResourceRoots) -> Result<()> {
    if !config.enabled { return Ok(()); }
    let inputs = &config.linked_resources_files;
    let outputs = &config.shrunk_resources_output_files;
    ensure!(!inputs.is_empty() && inputs.len() == outputs.len(), "resource shrinking requires one output for each linked archive");
    let mut paths: BTreeSet<PathBuf> = inputs.iter().map(fs::canonicalize).collect::<std::io::Result<_>>()?;
    for path in outputs.iter().chain(&config.log_file) {
        let parent = path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        let normalized = if path.exists() { path.canonicalize()? } else { parent.canonicalize()?.join(path.file_name().context("missing output name")?) };
        ensure!(paths.insert(normalized), "resource outputs must not alias inputs or one another: {}", path.display());
    }

    let mut tools = Tools::from_dirs(&config.merged_not_compiled_res_dirs)?;
    let mut graph = Graph::default();
    let mut packs = Vec::new();
    let mut log = String::new();
    for path in inputs {
        let pack = Pack::read(path, &mut graph, &mut tools).with_context(|| format!("reading linked resources {}", path.display()));
        match pack {
            Ok(pack) => packs.push(pack),
            Err(error) if error.chain().any(|cause| cause.downcast_ref::<Unsupported>().is_some()) => {
                log = format!("Retained all linked resources: {error:#}\n");
                eprintln!("[r8x:warn] {}", log.trim_end());
                break;
            }
            Err(error) => return Err(error),
        }
    }
    if log.is_empty() {
        let live = graph.live(roots, &tools);
        log = format!("Kept {} of {} Android resource IDs.\n", live.len(), graph.entries.len());
        if roots.keep_all {
            log.push_str(if tools.strict { "tools:shrinkMode=strict: ignored unbounded dynamic lookup fallback.\n" } else { "Unbounded dynamic lookup: kept all resources except explicit tools:discard.\n" });
        } else if roots.has_dynamic_lookup {
            log.push_str(if tools.strict { "tools:shrinkMode=strict: ignored dynamic string lookup heuristics.\n" } else { "Dynamic lookup: retained name/prefix/format string matches.\n" });
        }
        for (id, name) in &graph.symbols {
            if !live.contains(id) { log.push_str(&format!("removed 0x{id:08x} {name}\n")); }
        }
        for ((pack, input), output) in packs.into_iter().zip(inputs).zip(outputs) {
            if live.len() == graph.entries.len() { fs::copy(input, output)?; }
            else { pack.write(input, output, &live).with_context(|| format!("writing {}", output.display()))?; }
        }
    } else {
        for (input, output) in inputs.iter().zip(outputs) { fs::copy(input, output)?; }
    }
    if let Some(path) = &config.log_file { fs::write(path, log)?; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use r8x_symbols::proto::{Message, Wire};
    use zip::write::SimpleFileOptions;

    fn pb_id(v: u32) -> Message {
        Message {
            fields: vec![(1, Wire::Var(u64::from(v)))],
        }
    }

    fn pb_ref(id: u32, name: &str) -> Message {
        let mut fields = Vec::new();
        if id != 0 {
            fields.push((2, Wire::Var(u64::from(id))));
        }
        if !name.is_empty() {
            fields.push((3, Wire::Bytes(name.as_bytes().to_vec())));
        }
        Message { fields }
    }

    fn pb_file_entry(id: u32, name: &str, path: &str, kind: u64, ref_ids: &[u32]) -> Message {
        let mut item_fields = vec![(
            5,
            Wire::Bytes(
                Message {
                    fields: vec![
                        (1, Wire::Bytes(path.as_bytes().to_vec())),
                        (2, Wire::Var(kind)),
                    ],
                }
                .encode(),
            ),
        )];
        for &rid in ref_ids {
            item_fields.push((1, Wire::Bytes(pb_ref(rid, "").encode())));
        }
        let val = Message {
            fields: vec![(4, Wire::Bytes(Message { fields: item_fields }.encode()))],
        };
        let cfg = Message {
            fields: vec![(2, Wire::Bytes(val.encode()))],
        };
        Message {
            fields: vec![
                (1, Wire::Bytes(pb_id(id).encode())),
                (2, Wire::Bytes(name.as_bytes().to_vec())),
                (6, Wire::Bytes(cfg.encode())),
            ],
        }
    }

    fn pb_str_entry(id: u32, name: &str, value: &str) -> Message {
        let str_msg = Message {
            fields: vec![(1, Wire::Bytes(value.as_bytes().to_vec()))],
        };
        let item = Message {
            fields: vec![(2, Wire::Bytes(str_msg.encode()))],
        };
        let val = Message {
            fields: vec![(4, Wire::Bytes(item.encode()))],
        };
        let cfg = Message {
            fields: vec![(2, Wire::Bytes(val.encode()))],
        };
        Message {
            fields: vec![
                (1, Wire::Bytes(pb_id(id).encode())),
                (2, Wire::Bytes(name.as_bytes().to_vec())),
                (6, Wire::Bytes(cfg.encode())),
            ],
        }
    }

    fn pb_xml_node(name: &str, attrs: Vec<(&str, &str, u32)>, children: Vec<Message>) -> Message {
        let mut elem_fields = vec![(3, Wire::Bytes(name.as_bytes().to_vec()))];
        for (k, v, ref_id) in attrs {
            let mut af = vec![
                (2, Wire::Bytes(k.as_bytes().to_vec())),
                (3, Wire::Bytes(v.as_bytes().to_vec())),
            ];
            if ref_id != 0 {
                af.push((
                    6,
                    Wire::Bytes(
                        Message {
                            fields: vec![(1, Wire::Bytes(pb_ref(ref_id, "").encode()))],
                        }
                        .encode(),
                    ),
                ));
            }
            elem_fields.push((4, Wire::Bytes(Message { fields: af }.encode())));
        }
        for child in children {
            elem_fields.push((5, Wire::Bytes(child.encode())));
        }
        Message {
            fields: vec![(1, Wire::Bytes(Message { fields: elem_fields }.encode()))],
        }
    }

    fn write_ap(path: &Path, entries: &[(&str, &[u8])]) {
        let mut zw = ZipWriter::new(File::create(path).unwrap());
        let opts = SimpleFileOptions::default();
        for (name, bytes) in entries {
            zw.start_file(*name, opts).unwrap();
            zw.write_all(bytes).unwrap();
        }
        zw.finish().unwrap();
    }

    #[test]
    fn proto_shrinker_nulls_dead_entries_preserves_ids_and_respects_tools_rules() {
        let dir = std::env::temp_dir().join(format!("r8x-res-proto-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let raw_dir = dir.join("res/raw");
        fs::create_dir_all(&raw_dir).unwrap();
        fs::write(
            raw_dir.join("keep_rules.xml"),
            r#"<resources xmlns:tools="http://schemas.android.com/tools"
                tools:keep="@layout/kept_by_tools,@drawable/from_xml"
                tools:discard="@string/discarded"
                tools:shrinkMode="strict" />"#,
        )
        .unwrap();

        // Types: 1=layout (1=main, 2=kept_by_tools, 3=dead_layout), 2=drawable (1=live_icon, 2=dead_icon),
        //        3=string (1=title, 2=discarded), 4=id (1=btn_ok)
        let layout_type = Message {
            fields: vec![
                (1, Wire::Bytes(pb_id(1).encode())),
                (2, Wire::Bytes(b"layout".to_vec())),
                (3, Wire::Bytes(pb_file_entry(0, "main", "res/layout/main.xml", 3, &[0x7f020000]).encode())),
                (3, Wire::Bytes(pb_file_entry(1, "kept_by_tools", "res/layout/kept_by_tools.xml", 3, &[]).encode())),
                (3, Wire::Bytes(pb_file_entry(2, "dead_layout", "res/layout/dead_layout.xml", 3, &[0x7f020001]).encode())),
            ],
        };
        let drawable_type = Message {
            fields: vec![
                (1, Wire::Bytes(pb_id(2).encode())),
                (2, Wire::Bytes(b"drawable".to_vec())),
                (3, Wire::Bytes(pb_file_entry(0, "live_icon", "res/drawable/live_icon.png", 1, &[]).encode())),
                (3, Wire::Bytes(pb_file_entry(1, "dead_icon", "res/drawable/dead_icon.png", 1, &[]).encode())),
            ],
        };
        let string_type = Message {
            fields: vec![
                (1, Wire::Bytes(pb_id(3).encode())),
                (2, Wire::Bytes(b"string".to_vec())),
                (3, Wire::Bytes(pb_str_entry(0, "title", "Hello").encode())),
                (3, Wire::Bytes(pb_str_entry(1, "discarded", "DropMe").encode())),
            ],
        };
        let id_type = Message {
            fields: vec![
                (1, Wire::Bytes(pb_id(4).encode())),
                (2, Wire::Bytes(b"id".to_vec())),
                (3, Wire::Bytes(pb_str_entry(0, "btn_ok", "").encode())),
            ],
        };
        let pkg = Message {
            fields: vec![
                (1, Wire::Bytes(pb_id(0x7f).encode())),
                (2, Wire::Bytes(b"demo.app".to_vec())),
                (3, Wire::Bytes(layout_type.encode())),
                (3, Wire::Bytes(drawable_type.encode())),
                (3, Wire::Bytes(string_type.encode())),
                (3, Wire::Bytes(id_type.encode())),
            ],
        };
        let table = Message {
            fields: vec![(2, Wire::Bytes(pkg.encode()))],
        };
        let manifest = pb_xml_node("manifest", vec![("label", "@string/title", 0x7f030000)], vec![]);
        let main_xml = pb_xml_node(
            "ConstraintLayout",
            vec![("constraint_referenced_ids", "btn_ok", 0)],
            vec![],
        );
        let dead_xml = pb_xml_node("FrameLayout", vec![], vec![]);

        let linked = dir.join("linked.ap_");
        let shrunk = dir.join("shrunk.ap_");
        let log_file = dir.join("resources.txt");
        write_ap(
            &linked,
            &[
                ("resources.pb", &table.encode()),
                ("AndroidManifest.xml", &manifest.encode()),
                ("res/layout/main.xml", &main_xml.encode()),
                ("res/layout/kept_by_tools.xml", &dead_xml.encode()),
                ("res/layout/dead_layout.xml", &dead_xml.encode()),
                ("res/drawable/live_icon.png", b"PNG1"),
                ("res/drawable/dead_icon.png", b"PNG2"),
            ],
        );

        let cfg = ResourceShrinkingInfo {
            enabled: true,
            optimized_shrinking: true,
            non_final_res_ids: true,
            linked_resources_files: vec![linked],
            merged_not_compiled_res_dirs: vec![dir.join("res")],
            shrunk_resources_output_files: vec![shrunk.clone()],
            log_file: Some(log_file.clone()),
        };
        let mut roots = AndroidResourceRoots {
            keep_all: true,
            ..Default::default()
        };
        roots.ids.insert(0x7f010000); // main layout
        roots.names.insert(("string".to_owned(), "discarded".to_owned())); // overridden by strict+tools:discard

        shrink_android_resources(&cfg, &roots).unwrap();

        let mut zf = ZipArchive::new(File::open(&shrunk).unwrap()).unwrap();
        let names: FxHashSet<String> = (0..zf.len()).map(|i| zf.by_index(i).unwrap().name().to_owned()).collect();
        assert!(names.contains("res/layout/main.xml"));
        assert!(names.contains("res/layout/kept_by_tools.xml"));
        assert!(names.contains("res/drawable/live_icon.png"));
        assert!(!names.contains("res/layout/dead_layout.xml"));
        assert!(!names.contains("res/drawable/dead_icon.png"));

        // Dead entries stay as empty shells in resources.pb (entry_id preserved, config_value stripped).
        let mut pb = Vec::new();
        zf.by_name("resources.pb").unwrap().read_to_end(&mut pb).unwrap();
        let shrunk_tbl = Message::decode(&pb).unwrap();
        let pkg_msg = Message::decode(shrunk_tbl.bytes(2).unwrap()).unwrap();
        let layout_msg = Message::decode(&pkg_msg.fields.iter().filter(|(t, _)| *t == 3).map(|(_, w)| match w { Wire::Bytes(b) => b.as_slice(), _ => unreachable!() }).next().unwrap()).unwrap();
        let layout_entries: Vec<Message> = layout_msg.fields.iter().filter(|(t, _)| *t == 3).map(|(_, w)| match w { Wire::Bytes(b) => Message::decode(b).unwrap(), _ => unreachable!() }).collect();
        assert_eq!(layout_entries.len(), 3, "dead Entry shells must be retained for ID alignment");
        assert!(layout_entries[0].bytes(6).is_some(), "live main keeps config_value");
        assert!(layout_entries[2].bytes(6).is_none(), "dead_layout config_value stripped");
        assert_eq!(std::str::from_utf8(layout_entries[2].bytes(2).unwrap()).unwrap(), "dead_layout");

        let log = fs::read_to_string(&log_file).unwrap();
        assert!(log.contains("removed 0x7f010002 demo.app:layout/dead_layout"), "{log}");
        assert!(log.contains("removed 0x7f020001 demo.app:drawable/dead_icon"), "{log}");
        assert!(log.contains("removed 0x7f030001 demo.app:string/discarded"), "{log}");
        let _ = fs::remove_dir_all(&dir);
    }

    fn bin_chunk(kind: u16, header_extra: &[u8], payload: &[u8]) -> Vec<u8> {
        let header_size = 8 + header_extra.len();
        let mut buf = Vec::with_capacity(header_size + payload.len());
        buf.extend_from_slice(&kind.to_le_bytes());
        buf.extend_from_slice(&(header_size as u16).to_le_bytes());
        buf.extend_from_slice(&((header_size + payload.len()) as u32).to_le_bytes());
        buf.extend_from_slice(header_extra);
        buf.extend_from_slice(payload);
        buf
    }

    fn bin_string_pool(strings: &[&str]) -> Vec<u8> {
        let mut offsets = Vec::new();
        let mut str_bytes = Vec::new();
        for s in strings {
            offsets.extend_from_slice(&(str_bytes.len() as u32).to_le_bytes());
            str_bytes.push(s.chars().count() as u8);
            str_bytes.push(s.len() as u8);
            str_bytes.extend_from_slice(s.as_bytes());
            str_bytes.push(0);
        }
        while str_bytes.len() % 4 != 0 {
            str_bytes.push(0);
        }
        let header_size = 28u32;
        let strings_start = header_size + (strings.len() * 4) as u32;
        let mut hdr_extra = Vec::new();
        hdr_extra.extend_from_slice(&(strings.len() as u32).to_le_bytes()); // stringCount
        hdr_extra.extend_from_slice(&0u32.to_le_bytes()); // styleCount
        hdr_extra.extend_from_slice(&(1u32 << 8).to_le_bytes()); // UTF8_FLAG
        hdr_extra.extend_from_slice(&strings_start.to_le_bytes());
        hdr_extra.extend_from_slice(&0u32.to_le_bytes()); // stylesStart
        let mut payload = offsets;
        payload.extend_from_slice(&str_bytes);
        bin_chunk(0x0001, &hdr_extra, &payload)
    }

    #[test]
    fn binary_shrinker_handles_arsc_sparse_offset16_compact_and_axml() {
        let dir = std::env::temp_dir().join(format!("r8x-res-bin-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Global string pool: 0 -> res/drawable/kept.png, 1 -> res/drawable/dead.png
        let global_pool = bin_string_pool(&["res/drawable/kept.png", "res/drawable/dead.png"]);
        let type_pool = bin_string_pool(&["drawable", "color"]);
        let key_pool = bin_string_pool(&["kept", "dead", "live_color", "dead_color"]);

        // Type 1 (drawable, standard u32 offsets): entry 0 (kept -> global 0), entry 1 (dead -> global 1)
        let mut t1_entries = Vec::new();
        let mut t1_offs = Vec::new();
        for (eid, g_idx) in [(0u32, 0u32), (1u32, 1u32)] {
            t1_offs.extend_from_slice(&(t1_entries.len() as u32).to_le_bytes());
            t1_entries.extend_from_slice(&8u16.to_le_bytes()); // size
            t1_entries.extend_from_slice(&0u16.to_le_bytes()); // flags
            t1_entries.extend_from_slice(&eid.to_le_bytes()); // key idx
            t1_entries.extend_from_slice(&8u16.to_le_bytes()); // Res_value size
            t1_entries.push(0); // res0
            t1_entries.push(0x03); // TYPE_STRING
            t1_entries.extend_from_slice(&g_idx.to_le_bytes());
        }
        let t1_hdr_size = 20u32;
        let t1_entries_start = t1_hdr_size + 8;
        let mut t1_extra = Vec::new();
        t1_extra.push(1); // id
        t1_extra.push(0); // flags
        t1_extra.extend_from_slice(&0u16.to_le_bytes()); // reserved
        t1_extra.extend_from_slice(&2u32.to_le_bytes()); // entryCount
        t1_extra.extend_from_slice(&t1_entries_start.to_le_bytes());
        let mut t1_payload = t1_offs;
        t1_payload.extend_from_slice(&t1_entries);
        let t1 = bin_chunk(0x0201, &t1_extra, &t1_payload);

        // Type 2 (color, FLAG_SPARSE + FLAG_COMPACT): entry 2 (kept, key=2, TYPE_INT_COLOR_ARGB8=0x1c), entry 5 (dead, key=3)
        let mut t2_entries = Vec::new();
        let mut t2_offs = Vec::new();
        for (eid, key_idx, color) in [(2u16, 2u16, 0xff11_2233u32), (5u16, 3u16, 0xff44_5566u32)] {
            t2_offs.extend_from_slice(&eid.to_le_bytes());
            t2_offs.extend_from_slice(&((t2_entries.len() / 4) as u16).to_le_bytes());
            t2_entries.extend_from_slice(&key_idx.to_le_bytes());
            t2_entries.extend_from_slice(&(0x0008u16 | (0x1cu16 << 8)).to_le_bytes()); // FLAG_COMPACT
            t2_entries.extend_from_slice(&color.to_le_bytes());
        }
        let mut t2_extra = Vec::new();
        t2_extra.push(2); // id
        t2_extra.push(0x01); // FLAG_SPARSE
        t2_extra.extend_from_slice(&0u16.to_le_bytes());
        t2_extra.extend_from_slice(&2u32.to_le_bytes()); // entryCount
        t2_extra.extend_from_slice(&(20u32 + 8).to_le_bytes());
        let mut t2_payload = t2_offs;
        t2_payload.extend_from_slice(&t2_entries);
        let t2 = bin_chunk(0x0201, &t2_extra, &t2_payload);

        let pkg_hdr_size = 284usize;
        let type_strings_off = pkg_hdr_size as u32;
        let key_strings_off = type_strings_off + type_pool.len() as u32;
        let mut pkg_extra = Vec::new();
        pkg_extra.extend_from_slice(&0x7fu32.to_le_bytes());
        let mut name_buf = [0u8; 256];
        for (i, u) in "demo.bin".encode_utf16().enumerate() {
            name_buf[i * 2..i * 2 + 2].copy_from_slice(&u.to_le_bytes());
        }
        pkg_extra.extend_from_slice(&name_buf);
        pkg_extra.extend_from_slice(&type_strings_off.to_le_bytes());
        pkg_extra.extend_from_slice(&0u32.to_le_bytes());
        pkg_extra.extend_from_slice(&key_strings_off.to_le_bytes());
        pkg_extra.extend_from_slice(&0u32.to_le_bytes());
        let mut pkg_payload = Vec::new();
        pkg_payload.extend_from_slice(&type_pool);
        pkg_payload.extend_from_slice(&key_pool);
        pkg_payload.extend_from_slice(&t1);
        pkg_payload.extend_from_slice(&t2);
        let pkg = bin_chunk(0x0200, &pkg_extra, &pkg_payload);

        let mut table_payload = global_pool;
        table_payload.extend_from_slice(&pkg);
        let table = bin_chunk(0x0002, &1u32.to_le_bytes(), &table_payload);

        // Binary AndroidManifest.xml referencing @drawable/kept (0x7f010000) via an attribute + sparse color 0x7f020002
        let xml_pool = bin_string_pool(&["manifest", "application", "icon", "themeColor"]);
        let res_map_payload: Vec<u8> = [0u32, 0, 0x0101_0002, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let res_map = bin_chunk(0x0180, &[], &res_map_payload);
        let mut start_elem = Vec::new();
        start_elem.extend_from_slice(&(-1i32).to_le_bytes()); // ns
        start_elem.extend_from_slice(&1i32.to_le_bytes()); // name = "application"
        start_elem.extend_from_slice(&20u16.to_le_bytes()); // attrStart
        start_elem.extend_from_slice(&20u16.to_le_bytes()); // attrSize
        start_elem.extend_from_slice(&2u16.to_le_bytes()); // attrCount
        start_elem.extend_from_slice(&[0u8; 6]); // id/class/style idx
        for (name_idx, data) in [(2i32, 0x7f01_0000u32), (3i32, 0x7f02_0002u32)] {
            start_elem.extend_from_slice(&(-1i32).to_le_bytes());
            start_elem.extend_from_slice(&name_idx.to_le_bytes());
            start_elem.extend_from_slice(&(-1i32).to_le_bytes()); // rawValue
            start_elem.extend_from_slice(&8u16.to_le_bytes());
            start_elem.push(0);
            start_elem.push(0x01); // TYPE_REFERENCE
            start_elem.extend_from_slice(&data.to_le_bytes());
        }
        let start_chunk = bin_chunk(0x0102, &[1u8, 0, 0, 0, 0xff, 0xff, 0xff, 0xff], &start_elem);
        let mut xml_payload = xml_pool;
        xml_payload.extend_from_slice(&res_map);
        xml_payload.extend_from_slice(&start_chunk);
        let manifest = bin_chunk(0x0003, &[], &xml_payload);

        let linked = dir.join("linked_bin.ap_");
        let shrunk = dir.join("shrunk_bin.ap_");
        write_ap(
            &linked,
            &[
                ("resources.arsc", &table),
                ("AndroidManifest.xml", &manifest),
                ("res/drawable/kept.png", b"OK"),
                ("res/drawable/dead.png", b"DEAD"),
            ],
        );

        let cfg = ResourceShrinkingInfo {
            enabled: true,
            optimized_shrinking: true,
            non_final_res_ids: true,
            linked_resources_files: vec![linked],
            merged_not_compiled_res_dirs: vec![],
            shrunk_resources_output_files: vec![shrunk.clone()],
            log_file: None,
        };
        shrink_android_resources(&cfg, &AndroidResourceRoots::default()).unwrap();

        let mut zf = ZipArchive::new(File::open(&shrunk).unwrap()).unwrap();
        let names: FxHashSet<String> = (0..zf.len()).map(|i| zf.by_index(i).unwrap().name().to_owned()).collect();
        assert!(names.contains("res/drawable/kept.png"));
        assert!(!names.contains("res/drawable/dead.png"));

        // Reparse shrunk resources.arsc and check entry 0x7f010001 and sparse 0x7f020005 were removed cleanly.
        let mut arsc = Vec::new();
        zf.by_name("resources.arsc").unwrap().read_to_end(&mut arsc).unwrap();
        let mut g2 = Graph::default();
        let mut f2 = Files::default();
        binary::Table::parse(arsc, &mut g2, &mut f2).unwrap();
        assert!(g2.entries.contains_key(&0x7f010000));
        assert!(!g2.entries.contains_key(&0x7f010001));
        assert!(g2.entries.contains_key(&0x7f020002));
        assert!(!g2.entries.contains_key(&0x7f020005));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unsupported_dynamic_package_falls_back_by_retaining_all_resources() {
        let dir = std::env::temp_dir().join(format!("r8x-res-unsup-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let pkg = Message {
            fields: vec![
                (1, Wire::Bytes(pb_id(0).encode())),
                (2, Wire::Bytes(b"shared.lib".to_vec())),
            ],
        };
        let table = Message {
            fields: vec![(2, Wire::Bytes(pkg.encode()))],
        };
        let linked = dir.join("linked.ap_");
        let shrunk = dir.join("shrunk.ap_");
        let log = dir.join("res.txt");
        write_ap(&linked, &[("resources.pb", &table.encode())]);
        let cfg = ResourceShrinkingInfo {
            enabled: true,
            optimized_shrinking: true,
            non_final_res_ids: true,
            linked_resources_files: vec![linked.clone()],
            merged_not_compiled_res_dirs: vec![],
            shrunk_resources_output_files: vec![shrunk.clone()],
            log_file: Some(log.clone()),
        };
        shrink_android_resources(&cfg, &AndroidResourceRoots::default()).unwrap();
        assert_eq!(fs::read(&linked).unwrap(), fs::read(&shrunk).unwrap());
        assert!(fs::read_to_string(&log).unwrap().contains("Retained all linked resources"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dynamic_lookup_keeps_matching_strings_prefixes_and_formats_while_removing_unused() {
        let dir = std::env::temp_dir().join(format!("r8x-res-dyn-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let string_type = Message {
            fields: vec![
                (1, Wire::Bytes(pb_id(1).encode())),
                (2, Wire::Bytes(b"string".to_vec())),
                (3, Wire::Bytes(pb_str_entry(0, "kept_dyn", "A").encode())),
                (3, Wire::Bytes(pb_str_entry(1, "fmt_one", "B").encode())),
                (3, Wire::Bytes(pb_str_entry(2, "pref_alpha", "C").encode())),
                (3, Wire::Bytes(pb_str_entry(3, "totally_unused", "D").encode())),
            ],
        };
        let pkg = Message {
            fields: vec![
                (1, Wire::Bytes(pb_id(0x7f).encode())),
                (2, Wire::Bytes(b"demo.dyn".to_vec())),
                (3, Wire::Bytes(string_type.encode())),
            ],
        };
        let table = Message {
            fields: vec![(2, Wire::Bytes(pkg.encode()))],
        };
        let manifest = pb_xml_node("manifest", vec![], vec![]);
        let linked = dir.join("linked.ap_");
        let shrunk = dir.join("shrunk.ap_");
        let log = dir.join("res.txt");
        write_ap(
            &linked,
            &[
                ("resources.pb", &table.encode()),
                ("AndroidManifest.xml", &manifest.encode()),
            ],
        );

        let cfg = ResourceShrinkingInfo {
            enabled: true,
            optimized_shrinking: true,
            non_final_res_ids: true,
            linked_resources_files: vec![linked],
            merged_not_compiled_res_dirs: vec![],
            shrunk_resources_output_files: vec![shrunk],
            log_file: Some(log.clone()),
        };
        let mut roots = AndroidResourceRoots {
            has_dynamic_lookup: true,
            ..Default::default()
        };
        roots.dynamic_strings.insert("kept_dyn".into());
        roots.dynamic_strings.insert("fmt_%s".into());
        roots.dynamic_strings.insert("pref_".into());
        roots.dynamic_strings.insert("%s".into());

        shrink_android_resources(&cfg, &roots).unwrap();
        let text = fs::read_to_string(&log).unwrap();
        assert!(text.contains("Kept 3 of 4 Android resource IDs."), "{text}");
        assert!(text.contains("removed 0x7f010003 demo.dyn:string/totally_unused"), "{text}");
        let _ = fs::remove_dir_all(&dir);
    }
}
