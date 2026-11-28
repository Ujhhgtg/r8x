use super::{Entry, FileKind, Files, Graph, References, Unsupported, parse_name};
use anyhow::{Context, Result, ensure};
use r8x_symbols::proto::{Message, Wire};
use rustc_hash::FxHashSet;

fn decode(bytes: &[u8]) -> Result<Message> {
    Message::decode(bytes).context("invalid AAPT2 protobuf")
}

fn subs(message: &Message, tag: u32) -> impl Iterator<Item = Result<Message>> + '_ {
    message.fields.iter().filter(move |(number, _)| *number == tag).map(move |(_, value)| {
        let Wire::Bytes(bytes) = value else { anyhow::bail!("invalid message in field {tag}"); };
        decode(bytes)
    })
}

fn text(message: &Message, tag: u32) -> Result<&str> {
    Ok(std::str::from_utf8(message.bytes(tag).unwrap_or_default())?)
}

fn id(message: &Message, max: u32) -> Result<u32> {
    let bytes = message.bytes(1).ok_or(Unsupported("resource with no assigned ID"))?;
    let value = u32::try_from(decode(bytes)?.var(1).unwrap_or_default())?;
    ensure!(value <= max, "AAPT2 resource ID component out of range");
    Ok(value)
}

fn known(message: &Message, last: u32) -> Result<()> {
    if message.fields.iter().any(|(number, _)| *number > last) {
        return Err(Unsupported("unknown AAPT2 protobuf fields").into());
    }
    Ok(())
}

fn reference(message: &Message, refs: &mut References) -> Result<()> {
    known(message, 7)?;
    if let Some(id) = message.var(2) {
        let id = u32::try_from(id)?;
        refs.ids.push(id);
        if message.bytes(5).map(decode).transpose()?.is_some_and(|dynamic| dynamic.var(1) == Some(1)) {
            refs.ids.push(id & 0xffffff);
        }
    }
    if let Some((kind, name)) = parse_name(text(message, 3)?) {
        refs.names.push((kind.to_owned(), name.to_owned()));
    }
    Ok(())
}

fn item(message: &Message, entry: &mut Entry) -> Result<()> {
    known(message, 10)?;
    for reference_msg in subs(message, 1) { reference(&reference_msg?, &mut entry.refs)?; }
    for field in 2..=4 {
        for string in subs(message, field) { entry.refs.text(text(&string?, 1)?); }
    }
    for file in subs(message, 5) {
        let file = file?;
        let kind = match file.var(2).unwrap_or(0) {
            0 | 1 => FileKind::Other,
            2 => FileKind::BinaryXml,
            3 => FileKind::ProtoXml,
            _ => return Err(Unsupported("unknown resource file encoding").into()),
        };
        entry.files.push((text(&file, 1)?.to_owned(), kind));
    }
    Ok(())
}

fn compound(message: &Message, entry: &mut Entry) -> Result<()> {
    known(message, 9)?;
    for field in 1..=6 {
        for value in subs(message, field) {
            let value = value?;
            if field == 6 {
                entry.refs.text(text(&value, 1)?);
                for styled in subs(&value, 2) { entry.refs.text(text(&styled?, 1)?); }
                continue;
            }
            if field == 2 {
                for parent in subs(&value, 1) { reference(&parent?, &mut entry.refs)?; }
            }
            let entry_field = match field { 1 => 4, 2 => 3, _ => 1 };
            for element in subs(&value, entry_field) {
                let element = element?;
                if field <= 3 {
                    for key in subs(&element, 3) { reference(&key?, &mut entry.refs)?; }
                }
                if matches!(field, 2 | 4 | 5) {
                    for value in subs(&element, if field == 4 { 3 } else { 4 }) { item(&value?, entry)?; }
                }
            }
        }
    }
    Ok(())
}

fn entry_tags(message: &Message, last: u32) -> Result<()> {
    known(message, last)
}

fn parse_constraint_ids(value: &str, refs: &mut References) {
    for part in value.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        refs.names.push(("id".to_owned(), part.to_owned()));
    }
}

pub(super) struct Table(Message);

impl Table {
    pub(super) fn parse(data: &[u8], graph: &mut Graph, files: &mut Files) -> Result<Self> {
        let table = decode(data)?;
        known(&table, 5)?;
        for pkg in subs(&table, 2) {
            let pkg = pkg?;
            known(&pkg, 3)?;
            let package_id = id(&pkg, 255)?;
            if package_id == 0 {
                return Err(Unsupported("runtime-assigned resource package ID").into());
            }
            let package_name = text(&pkg, 2)?;
            for kind in subs(&pkg, 3) {
                let kind = kind?;
                known(&kind, 3)?;
                let type_id = id(&kind, 255)?;
                ensure!(type_id != 0, "invalid resource type ID 0");
                let type_name = text(&kind, 2)?;
                for symbol in subs(&kind, 3) {
                    let symbol = symbol?;
                    entry_tags(&symbol, 9)?;
                    let rid = package_id << 24 | type_id << 16 | id(&symbol, 65535)?;
                    let visibility = symbol.bytes(3).map(decode).transpose()?;
                    let mut entry = Entry {
                        public: symbol.bytes(5).is_some()
                            || symbol.bytes(7).is_some()
                            || visibility.is_some_and(|vis| vis.var(1) == Some(2)),
                        ..Default::default()
                    };
                    for field in [6, 8, 9] {
                        for config in subs(&symbol, field) {
                            let config = config?;
                            known(&config, 4)?;
                            for value in subs(&config, 2) {
                                let value = value?;
                                known(&value, 5)?;
                                for message in subs(&value, 4) {
                                    item(&message?, &mut entry)?;
                                }
                                for message in subs(&value, 5) {
                                    compound(&message?, &mut entry)?;
                                }
                            }
                        }
                    }
                    graph.entry(rid, package_name, type_name, text(&symbol, 2)?, entry, files);
                }
            }
        }
        Ok(Self(table))
    }

    pub(super) fn emit(mut self, live: &FxHashSet<u32>) -> Result<Vec<u8>> {
        for (field, pkg_bytes) in &mut self.0.fields {
            if *field != 2 {
                continue;
            }
            let Wire::Bytes(pkg_bytes) = pkg_bytes else {
                anyhow::bail!("invalid resource package");
            };
            let mut pkg = decode(pkg_bytes)?;
            let package_id = id(&pkg, 255)?;
            for (field, type_bytes) in &mut pkg.fields {
                if *field != 3 {
                    continue;
                }
                let Wire::Bytes(type_bytes) = type_bytes else {
                    anyhow::bail!("invalid resource type");
                };
                let mut kind = decode(type_bytes)?;
                let prefix = package_id << 24 | id(&kind, 255)? << 16;
                for (field, wire) in &mut kind.fields {
                    if *field != 3 {
                        continue;
                    }
                    let Wire::Bytes(entry_bytes) = wire else {
                        anyhow::bail!("invalid resource entry");
                    };
                    let mut entry = decode(entry_bytes)?;
                    let rid = prefix | id(&entry, 65535)?;
                    if !live.contains(&rid) {
                        // Mirror R8 `ResourceTableUtil.nullOutEntriesWithIds`: keep entry_id & name
                        // slots intact for `aapt2 convert` ID stability while stripping values.
                        entry.fields.retain(|(tag, _)| !matches!(*tag, 5 | 6 | 8 | 9));
                        *entry_bytes = entry.encode();
                    }
                }
                *type_bytes = kind.encode();
            }
            *pkg_bytes = pkg.encode();
        }
        Ok(self.0.encode())
    }
}

pub(super) fn xml(bytes: &[u8], refs: &mut References) -> Result<()> {
    let mut pending = vec![(decode(bytes)?, false)];
    while let Some((node, in_raw_path_res_id)) = pending.pop() {
        known(&node, 3)?;
        if let Some(data) = node.bytes(2) {
            let text_val = std::str::from_utf8(data)?;
            refs.text(text_val);
            if in_raw_path_res_id {
                let trimmed = text_val.trim();
                if !trimmed.is_empty() {
                    refs.names.push(("raw".to_owned(), trimmed.to_owned()));
                }
            }
            continue;
        }
        let element = decode(node.bytes(1).context("missing XML element")?)?;
        known(&element, 7)?;
        let raw_path_child = text(&element, 3)? == "rawPathResId";
        for attr in subs(&element, 4) {
            let attr = attr?;
            known(&attr, 6)?;
            if let Some(id) = attr.var(5).filter(|id| *id != 0) {
                refs.ids.push(u32::try_from(id)?);
            } else if text(&attr, 1)?.starts_with("http://schemas.android.com/apk/res") {
                refs.names
                    .push(("attr".to_owned(), text(&attr, 2)?.to_owned()));
            }
            let attr_val = text(&attr, 3)?;
            refs.text(attr_val);
            if text(&attr, 2)? == "constraint_referenced_ids" {
                parse_constraint_ids(attr_val, refs);
            }
            if let Some(value) = attr.bytes(6) {
                let mut entry = Entry::default();
                item(&decode(value)?, &mut entry)?;
                refs.ids.extend(entry.refs.ids);
                refs.names.extend(entry.refs.names);
            }
        }
        for child in subs(&element, 5) {
            pending.push((child?, raw_path_child));
        }
    }
    Ok(())
}
