use super::{Entry, FileKind, Files, Graph, References, Unsupported};
use anyhow::{Context, Result, ensure};
use rustc_hash::FxHashSet;

const RES_STRING_POOL_TYPE: u16 = 0x0001;
const RES_TABLE_TYPE: u16 = 0x0002;
const RES_XML_TYPE: u16 = 0x0003;
const RES_XML_START_ELEMENT_TYPE: u16 = 0x0102;
const RES_XML_END_ELEMENT_TYPE: u16 = 0x0103;
const RES_XML_CDATA_TYPE: u16 = 0x0104;
const RES_XML_RESOURCE_MAP_TYPE: u16 = 0x0180;
const RES_TABLE_PACKAGE_TYPE: u16 = 0x0200;
const RES_TABLE_TYPE_TYPE: u16 = 0x0201;
const RES_TABLE_OVERLAYABLE_TYPE: u16 = 0x0204;
const RES_TABLE_OVERLAYABLE_POLICY_TYPE: u16 = 0x0205;

const FLAG_COMPLEX: u16 = 0x0001;
const FLAG_PUBLIC: u16 = 0x0002;
const FLAG_COMPACT: u16 = 0x0008;
const FLAG_SPARSE: u8 = 0x01;
const FLAG_OFFSET16: u8 = 0x02;

const TYPE_REFERENCE: u8 = 0x01;
const TYPE_ATTRIBUTE: u8 = 0x02;
const TYPE_STRING: u8 = 0x03;
const TYPE_DYNAMIC_REFERENCE: u8 = 0x07;
const TYPE_DYNAMIC_ATTRIBUTE: u8 = 0x08;

#[derive(Clone, Copy)]
struct ChunkHeader {
    kind: u16,
    header_size: usize,
    size: usize,
}

fn u16_le(data: &[u8], off: usize) -> Result<u16> {
    let bytes = data
        .get(off..off + 2)
        .context("unexpected EOF reading u16")?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn u32_le(data: &[u8], off: usize) -> Result<u32> {
    let bytes = data
        .get(off..off + 4)
        .context("unexpected EOF reading u32")?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn i32_le(data: &[u8], off: usize) -> Result<i32> {
    Ok(u32_le(data, off)? as i32)
}

fn chunk_header(data: &[u8], off: usize, limit: usize) -> Result<ChunkHeader> {
    ensure!(off + 8 <= limit, "truncated Android resource chunk header");
    let kind = u16_le(data, off)?;
    let header_size = usize::from(u16_le(data, off + 2)?);
    let size = usize::try_from(u32_le(data, off + 4)?)?;
    ensure!(
        header_size >= 8 && size >= header_size && off + size <= limit,
        "invalid Android resource chunk bounds (kind=0x{kind:04x}, header={header_size}, size={size})"
    );
    Ok(ChunkHeader {
        kind,
        header_size,
        size,
    })
}

fn utf8_len(data: &[u8], off: &mut usize) -> Result<usize> {
    let first = *data.get(*off).context("truncated UTF-8 string pool length")?;
    *off += 1;
    if first & 0x80 != 0 {
        let second = *data.get(*off).context("truncated UTF-8 string pool length")?;
        *off += 1;
        Ok((usize::from(first & 0x7f) << 8) | usize::from(second))
    } else {
        Ok(usize::from(first))
    }
}

fn utf16_len(data: &[u8], off: &mut usize) -> Result<usize> {
    let first = u16_le(data, *off)?;
    *off += 2;
    if first & 0x8000 != 0 {
        let second = u16_le(data, *off)?;
        *off += 2;
        Ok((usize::from(first & 0x7fff) << 16) | usize::from(second))
    } else {
        Ok(usize::from(first))
    }
}

struct StringPool(Vec<String>);

impl StringPool {
    fn parse(chunk: &[u8]) -> Result<Self> {
        let hdr = chunk_header(chunk, 0, chunk.len())?;
        ensure!(
            hdr.kind == RES_STRING_POOL_TYPE && hdr.header_size >= 28,
            "invalid binary string pool header"
        );
        let string_count = usize::try_from(u32_le(chunk, 8)?)?;
        let _style_count = usize::try_from(u32_le(chunk, 12)?)?;
        let flags = u32_le(chunk, 16)?;
        let utf8 = (flags & (1 << 8)) != 0;
        let strings_start = usize::try_from(u32_le(chunk, 20)?)?;
        ensure!(
            strings_start <= chunk.len() && hdr.header_size + string_count * 4 <= chunk.len(),
            "string pool offsets out of bounds"
        );
        let mut strings = Vec::with_capacity(string_count);
        for i in 0..string_count {
            let rel = usize::try_from(u32_le(chunk, hdr.header_size + i * 4)?)?;
            let mut cursor = strings_start + rel;
            let text = if utf8 {
                let _char_len = utf8_len(chunk, &mut cursor)?;
                let byte_len = utf8_len(chunk, &mut cursor)?;
                let slice = chunk
                    .get(cursor..cursor + byte_len)
                    .context("UTF-8 string pool entry out of bounds")?;
                String::from_utf8_lossy(slice).into_owned()
            } else {
                let unit_len = utf16_len(chunk, &mut cursor)?;
                let byte_len = unit_len.checked_mul(2).context("UTF-16 string overflow")?;
                let slice = chunk
                    .get(cursor..cursor + byte_len)
                    .context("UTF-16 string pool entry out of bounds")?;
                let units: Vec<u16> = slice
                    .chunks_exact(2)
                    .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                    .collect();
                String::from_utf16_lossy(&units)
            };
            strings.push(text);
        }
        Ok(Self(strings))
    }

    fn get(&self, idx: usize) -> Option<&str> {
        self.0.get(idx).map(String::as_str)
    }

    fn get_signed(&self, idx: i32) -> Option<&str> {
        usize::try_from(idx).ok().and_then(|u| self.get(u))
    }
}

fn push_res_value(data_type: u8, data: u32, refs: &mut References) {
    match data_type {
        TYPE_REFERENCE | TYPE_ATTRIBUTE => {
            if data != 0 {
                refs.ids.push(data);
            }
        }
        TYPE_DYNAMIC_REFERENCE | TYPE_DYNAMIC_ATTRIBUTE => {
            if data != 0 {
                refs.ids.push(data);
                refs.ids.push(data & 0x00ff_ffff);
            }
        }
        _ => {}
    }
}

fn inspect_res_value(data_type: u8, data: u32, pool: &StringPool, entry: &mut Entry) {
    match data_type {
        TYPE_REFERENCE | TYPE_ATTRIBUTE => {
            if data != 0 {
                entry.refs.ids.push(data);
            }
        }
        TYPE_DYNAMIC_REFERENCE | TYPE_DYNAMIC_ATTRIBUTE => {
            if data != 0 {
                entry.refs.ids.push(data);
                entry.refs.ids.push(data & 0x00ff_ffff);
            }
        }
        TYPE_STRING => {
            if let Some(text) = pool.get(usize::try_from(data).unwrap_or(usize::MAX)) {
                entry.refs.text(text);
                if text.starts_with("res/") {
                    let kind = if text.ends_with(".xml") && !text.starts_with("res/raw") {
                        FileKind::BinaryXml
                    } else {
                        FileKind::Other
                    };
                    entry.files.push((text.to_owned(), kind));
                }
            }
        }
        _ => {}
    }
}

fn push_constraint_ids(value: &str, refs: &mut References) {
    for part in value.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        refs.names.push(("id".to_owned(), part.to_owned()));
    }
}

pub(super) fn xml(data: &[u8], refs: &mut References) -> Result<()> {
    let root = chunk_header(data, 0, data.len())?;
    ensure!(root.kind == RES_XML_TYPE, "invalid binary XML root chunk");
    let mut off = root.header_size;
    let mut pool = StringPool(Vec::new());
    let mut res_map: Vec<u32> = Vec::new();
    let mut in_raw_path_res_id = false;

    while off < root.size {
        let hdr = chunk_header(data, off, root.size)?;
        let chunk = &data[off..off + hdr.size];
        match hdr.kind {
            RES_STRING_POOL_TYPE => {
                pool = StringPool::parse(chunk)?;
            }
            RES_XML_RESOURCE_MAP_TYPE => {
                let body = &chunk[hdr.header_size..];
                res_map = body
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
            }
            RES_XML_START_ELEMENT_TYPE => {
                ensure!(
                    chunk.len() >= hdr.header_size + 20,
                    "truncated binary XML start element"
                );
                let ext = hdr.header_size;
                let elem_name_idx = i32_le(chunk, ext + 4)?;
                in_raw_path_res_id = pool.get_signed(elem_name_idx) == Some("rawPathResId");
                let attr_start = usize::from(u16_le(chunk, ext + 8)?);
                let attr_size = usize::from(u16_le(chunk, ext + 10)?);
                let attr_count = usize::from(u16_le(chunk, ext + 12)?);
                ensure!(
                    attr_size >= 20 || attr_count == 0,
                    "invalid binary XML attribute size"
                );
                let attrs_base = ext + attr_start;
                for i in 0..attr_count {
                    let aoff = attrs_base + i * attr_size;
                    ensure!(aoff + 20 <= chunk.len(), "truncated binary XML attribute");
                    let ns_idx = i32_le(chunk, aoff)?;
                    let name_idx = i32_le(chunk, aoff + 4)?;
                    let raw_idx = i32_le(chunk, aoff + 8)?;
                    let val_type = chunk[aoff + 15];
                    let val_data = u32_le(chunk, aoff + 16)?;

                    if let Ok(idx) = usize::try_from(name_idx)
                        && let Some(&mapped_id) = res_map.get(idx)
                        && mapped_id != 0
                    {
                        refs.ids.push(mapped_id);
                    } else if let Some(ns) = pool.get_signed(ns_idx)
                        && ns.starts_with("http://schemas.android.com/apk/res")
                        && let Some(attr_name) = pool.get_signed(name_idx)
                    {
                        refs.names.push(("attr".to_owned(), attr_name.to_owned()));
                    }

                    let attr_name = pool.get_signed(name_idx);
                    if let Some(raw) = pool.get_signed(raw_idx) {
                        refs.text(raw);
                        if attr_name == Some("constraint_referenced_ids") {
                            push_constraint_ids(raw, refs);
                        }
                    }

                    if val_type == TYPE_STRING {
                        if let Some(text) = pool.get(usize::try_from(val_data).unwrap_or(usize::MAX))
                        {
                            refs.text(text);
                            if attr_name == Some("constraint_referenced_ids") {
                                push_constraint_ids(text, refs);
                            }
                        }
                    } else {
                        push_res_value(val_type, val_data, refs);
                    }
                }
            }
            RES_XML_END_ELEMENT_TYPE => {
                in_raw_path_res_id = false;
            }
            RES_XML_CDATA_TYPE => {
                ensure!(chunk.len() >= hdr.header_size + 12, "truncated binary XML CDATA");
                let text_idx = i32_le(chunk, hdr.header_size)?;
                if let Some(text) = pool.get_signed(text_idx) {
                    refs.text(text);
                    if in_raw_path_res_id {
                        let trimmed = text.trim();
                        if !trimmed.is_empty() {
                            refs.names.push(("raw".to_owned(), trimmed.to_owned()));
                        }
                    }
                }
            }
            _ => {}
        }
        off += hdr.size;
    }
    Ok(())
}

struct TypeChunkPatch {
    offset_in_pkg: usize,
    size: usize,
    package_id: u32,
    type_id: u32,
    header_size: usize,
    flags: u8,
    entry_count: usize,
    entries_start: usize,
}

struct PackagePatch {
    offset_in_table: usize,
    size: usize,
    types: Vec<TypeChunkPatch>,
}

pub(super) struct Table {
    data: Vec<u8>,
    table_header_size: usize,
    packages: Vec<PackagePatch>,
}

impl Table {
    pub(super) fn parse(data: Vec<u8>, graph: &mut Graph, files: &mut Files) -> Result<Self> {
        let root = chunk_header(&data, 0, data.len())?;
        ensure!(
            root.kind == RES_TABLE_TYPE && root.header_size >= 12,
            "invalid resources.arsc table header"
        );
        let mut global_pool = StringPool(Vec::new());
        let mut packages = Vec::new();
        let mut off = root.header_size;
        while off < root.size {
            let hdr = chunk_header(&data, off, root.size)?;
            let chunk = &data[off..off + hdr.size];
            match hdr.kind {
                RES_STRING_POOL_TYPE => {
                    global_pool = StringPool::parse(chunk)?;
                }
                RES_TABLE_PACKAGE_TYPE => {
                    ensure!(hdr.header_size >= 284, "truncated ResTable_package header");
                    let package_id = u32_le(chunk, 8)?;
                    if package_id == 0 {
                        return Err(Unsupported("runtime-assigned resource package ID").into());
                    }
                    let mut name_units = Vec::new();
                    for i in 0..128 {
                        let unit = u16_le(chunk, 12 + i * 2)?;
                        if unit == 0 {
                            break;
                        }
                        name_units.push(unit);
                    }
                    let package_name = String::from_utf16_lossy(&name_units);
                    let type_strings_off = usize::try_from(u32_le(chunk, 268)?)?;
                    let key_strings_off = usize::try_from(u32_le(chunk, 276)?)?;
                    let type_id_offset = if hdr.header_size >= 288 {
                        u32_le(chunk, 284)?
                    } else {
                        0
                    };
                    let type_strings = if type_strings_off != 0 {
                        let th = chunk_header(chunk, type_strings_off, chunk.len())?;
                        StringPool::parse(&chunk[type_strings_off..type_strings_off + th.size])?
                    } else {
                        StringPool(Vec::new())
                    };
                    let key_strings = if key_strings_off != 0 {
                        let kh = chunk_header(chunk, key_strings_off, chunk.len())?;
                        StringPool::parse(&chunk[key_strings_off..key_strings_off + kh.size])?
                    } else {
                        StringPool(Vec::new())
                    };

                    let mut type_patches = Vec::new();
                    let mut sub_off = hdr.header_size;
                    while sub_off < hdr.size {
                        let sub = chunk_header(chunk, sub_off, chunk.len())?;
                        let sub_chunk = &chunk[sub_off..sub_off + sub.size];
                        if sub.kind == RES_TABLE_TYPE_TYPE {
                            ensure!(sub.header_size >= 20, "truncated ResTable_type header");
                            let type_id = u32::from(sub_chunk[8]);
                            ensure!(type_id != 0, "invalid resource type ID 0");
                            let flags = sub_chunk[9];
                            let entry_count = usize::try_from(u32_le(sub_chunk, 12)?)?;
                            let entries_start = usize::try_from(u32_le(sub_chunk, 16)?)?;
                            let type_pool_idx = usize::try_from(
                                type_id
                                    .checked_sub(1 + type_id_offset)
                                    .context("resource type ID underflows package typeIdOffset")?,
                            )?;
                            let type_name = type_strings
                                .get(type_pool_idx)
                                .context("missing type name in typeStrings pool")?;
                            ensure!(
                                entries_start <= sub_chunk.len(),
                                "ResTable_type entriesStart out of bounds"
                            );

                            let sparse = (flags & FLAG_SPARSE) != 0;
                            let offset16 = (flags & FLAG_OFFSET16) != 0;
                            let offsets_off = sub.header_size;
                            for i in 0..entry_count {
                                let (entry_id, entry_rel_off) = if sparse {
                                    let p = offsets_off + i * 4;
                                    ensure!(p + 4 <= sub_chunk.len(), "truncated sparse offset");
                                    let eid = u32::from(u16_le(sub_chunk, p)?);
                                    let rel16 = u16_le(sub_chunk, p + 2)?;
                                    (eid, usize::from(rel16) * 4)
                                } else if offset16 {
                                    let p = offsets_off + i * 2;
                                    ensure!(p + 2 <= sub_chunk.len(), "truncated offset16 entry");
                                    let rel16 = u16_le(sub_chunk, p)?;
                                    if rel16 == 0xffff {
                                        continue;
                                    }
                                    (u32::try_from(i)?, usize::from(rel16) * 4)
                                } else {
                                    let p = offsets_off + i * 4;
                                    ensure!(p + 4 <= sub_chunk.len(), "truncated entry offset");
                                    let rel32 = u32_le(sub_chunk, p)?;
                                    if rel32 == 0xffff_ffff {
                                        continue;
                                    }
                                    (u32::try_from(i)?, usize::try_from(rel32)?)
                                };

                                let entry_off = entries_start + entry_rel_off;
                                ensure!(entry_off + 8 <= sub_chunk.len(), "truncated ResTable_entry");
                                let word0 = u16_le(sub_chunk, entry_off)?;
                                let entry_flags = u16_le(sub_chunk, entry_off + 2)?;
                                let (key_idx, entry) = if (entry_flags & FLAG_COMPACT) != 0 {
                                    let key_idx = usize::from(word0);
                                    let data_type = (entry_flags >> 8) as u8;
                                    let data_val = u32_le(sub_chunk, entry_off + 4)?;
                                    let mut entry = Entry {
                                        public: (entry_flags & FLAG_PUBLIC) != 0,
                                        ..Default::default()
                                    };
                                    inspect_res_value(data_type, data_val, &global_pool, &mut entry);
                                    (key_idx, entry)
                                } else {
                                    let esize = usize::from(word0);
                                    ensure!(
                                        esize >= 8 && entry_off + esize <= sub_chunk.len(),
                                        "invalid ResTable_entry size"
                                    );
                                    let key_idx = usize::try_from(u32_le(sub_chunk, entry_off + 4)?)?;
                                    let mut entry = Entry {
                                        public: (entry_flags & FLAG_PUBLIC) != 0,
                                        ..Default::default()
                                    };
                                    if (entry_flags & FLAG_COMPLEX) != 0 {
                                        ensure!(
                                            esize >= 16 && entry_off + 16 <= sub_chunk.len(),
                                            "truncated ResTable_map_entry"
                                        );
                                        let parent = u32_le(sub_chunk, entry_off + 8)?;
                                        if parent != 0 {
                                            entry.refs.ids.push(parent);
                                        }
                                        let count = usize::try_from(u32_le(sub_chunk, entry_off + 12)?)?;
                                        let mut moff = entry_off + esize;
                                        for _ in 0..count {
                                            ensure!(
                                                moff + 12 <= sub_chunk.len(),
                                                "truncated ResTable_map"
                                            );
                                            let map_name = u32_le(sub_chunk, moff)?;
                                            if map_name >> 24 != 0 && (map_name & 0x00ff_0000) != 0
                                            {
                                                entry.refs.ids.push(map_name);
                                            }
                                            let vtype = sub_chunk[moff + 7];
                                            let vdata = u32_le(sub_chunk, moff + 8)?;
                                            inspect_res_value(vtype, vdata, &global_pool, &mut entry);
                                            let val_size = usize::from(u16_le(sub_chunk, moff + 4)?).max(8);
                                            moff += 4 + val_size;
                                        }
                                    } else {
                                        let voff = entry_off + esize;
                                        ensure!(
                                            voff + 8 <= sub_chunk.len(),
                                            "truncated Res_value"
                                        );
                                        let vtype = sub_chunk[voff + 3];
                                        let vdata = u32_le(sub_chunk, voff + 4)?;
                                        inspect_res_value(vtype, vdata, &global_pool, &mut entry);
                                    }
                                    (key_idx, entry)
                                };

                                let key_name = key_strings
                                    .get(key_idx)
                                    .context("missing resource key in keyStrings pool")?;
                                let rid = (package_id << 24) | (type_id << 16) | entry_id;
                                graph.entry(rid, &package_name, type_name, key_name, entry, files);
                            }

                            type_patches.push(TypeChunkPatch {
                                offset_in_pkg: sub_off,
                                size: sub.size,
                                package_id,
                                type_id,
                                header_size: sub.header_size,
                                flags,
                                entry_count,
                                entries_start,
                            });
                        } else if sub.kind == RES_TABLE_OVERLAYABLE_TYPE {
                            let mut ov_off = sub.header_size;
                            while ov_off < sub.size {
                                let pol = chunk_header(sub_chunk, ov_off, sub.size)?;
                                if pol.kind == RES_TABLE_OVERLAYABLE_POLICY_TYPE
                                    && pol.header_size >= 16
                                {
                                    let pol_chunk = &sub_chunk[ov_off..ov_off + pol.size];
                                    let count = usize::try_from(u32_le(pol_chunk, 12)?)?;
                                    let ids_off = pol.header_size;
                                    for i in 0..count {
                                        let pos = ids_off + i * 4;
                                        if pos + 4 <= pol_chunk.len() {
                                            let rid = u32_le(pol_chunk, pos)?;
                                            if rid >> 24 != 0 && (rid & 0x00ff_0000) != 0 {
                                                graph.roots.ids.push(rid);
                                            }
                                        }
                                    }
                                }
                                ov_off += pol.size;
                            }
                        }
                        sub_off += sub.size;
                    }

                    packages.push(PackagePatch {
                        offset_in_table: off,
                        size: hdr.size,
                        types: type_patches,
                    });
                }
                _ => {}
            }
            off += hdr.size;
        }
        Ok(Self {
            data,
            table_header_size: root.header_size,
            packages,
        })
    }

    pub(super) fn emit(self, live: &FxHashSet<u32>) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.data.len());
        out.extend_from_slice(&self.data[..self.table_header_size]);
        let mut cursor = self.table_header_size;
        for pkg in &self.packages {
            if pkg.offset_in_table > cursor {
                out.extend_from_slice(&self.data[cursor..pkg.offset_in_table]);
            }
            let pkg_bytes = &self.data[pkg.offset_in_table..pkg.offset_in_table + pkg.size];
            let pkg_hdr_size = usize::from(u16_le(pkg_bytes, 2)?);
            let pkg_out_start = out.len();
            out.extend_from_slice(&pkg_bytes[..pkg_hdr_size]);
            let mut pcursor = pkg_hdr_size;
            for t in &pkg.types {
                if t.offset_in_pkg > pcursor {
                    out.extend_from_slice(&pkg_bytes[pcursor..t.offset_in_pkg]);
                }
                emit_type_chunk(
                    &pkg_bytes[t.offset_in_pkg..t.offset_in_pkg + t.size],
                    t,
                    live,
                    &mut out,
                )?;
                pcursor = t.offset_in_pkg + t.size;
            }
            if pcursor < pkg_bytes.len() {
                out.extend_from_slice(&pkg_bytes[pcursor..]);
            }
            let new_pkg_size = u32::try_from(out.len() - pkg_out_start)?;
            out[pkg_out_start + 4..pkg_out_start + 8].copy_from_slice(&new_pkg_size.to_le_bytes());
            cursor = pkg.offset_in_table + pkg.size;
        }
        if cursor < self.data.len() {
            out.extend_from_slice(&self.data[cursor..]);
        }
        let new_table_size = u32::try_from(out.len())?;
        out[4..8].copy_from_slice(&new_table_size.to_le_bytes());
        Ok(out)
    }
}

fn entry_byte_len(chunk: &[u8], entry_off: usize) -> Result<usize> {
    let word0 = u16_le(chunk, entry_off)?;
    let entry_flags = u16_le(chunk, entry_off + 2)?;
    if (entry_flags & FLAG_COMPACT) != 0 {
        return Ok(8);
    }
    let esize = usize::from(word0);
    if (entry_flags & FLAG_COMPLEX) != 0 {
        let count = usize::try_from(u32_le(chunk, entry_off + 12)?)?;
        let mut moff = entry_off + esize;
        for _ in 0..count {
            let val_size = usize::from(u16_le(chunk, moff + 4)?).max(8);
            moff += 4 + val_size;
        }
        Ok(moff - entry_off)
    } else {
        let val_size = usize::from(u16_le(chunk, entry_off + esize)?).max(8);
        Ok(esize + val_size)
    }
}

fn emit_type_chunk(
    chunk: &[u8],
    meta: &TypeChunkPatch,
    live: &FxHashSet<u32>,
    out: &mut Vec<u8>,
) -> Result<()> {
    let prefix = (meta.package_id << 24) | (meta.type_id << 16);
    let sparse = (meta.flags & FLAG_SPARSE) != 0;
    let offset16 = (meta.flags & FLAG_OFFSET16) != 0;

    let mut offsets_buf = Vec::new();
    let mut entries_buf = Vec::new();
    let mut kept_sparse_count = 0u32;

    for i in 0..meta.entry_count {
        let (entry_id, raw_off_opt) = if sparse {
            let p = meta.header_size + i * 4;
            let eid = u32::from(u16_le(chunk, p)?);
            let rel16 = u16_le(chunk, p + 2)?;
            (eid, Some(usize::from(rel16) * 4))
        } else if offset16 {
            let p = meta.header_size + i * 2;
            let rel16 = u16_le(chunk, p)?;
            let rel = if rel16 == 0xffff {
                None
            } else {
                Some(usize::from(rel16) * 4)
            };
            (u32::try_from(i)?, rel)
        } else {
            let p = meta.header_size + i * 4;
            let rel32 = u32_le(chunk, p)?;
            let rel = if rel32 == 0xffff_ffff {
                None
            } else {
                Some(usize::try_from(rel32)?)
            };
            (u32::try_from(i)?, rel)
        };

        let rid = prefix | entry_id;
        let is_live = raw_off_opt.is_some() && live.contains(&rid);
        if !is_live {
            if !sparse {
                if offset16 {
                    offsets_buf.extend_from_slice(&0xffffu16.to_le_bytes());
                } else {
                    offsets_buf.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
                }
            }
            continue;
        }

        while entries_buf.len() % 4 != 0 {
            entries_buf.push(0);
        }
        let new_rel = entries_buf.len();
        let old_off = meta.entries_start + raw_off_opt.unwrap();
        let len = entry_byte_len(chunk, old_off)?;
        entries_buf.extend_from_slice(&chunk[old_off..old_off + len]);

        if sparse {
            let eid16 = u16::try_from(entry_id)?;
            let off16 = u16::try_from(new_rel / 4)?;
            offsets_buf.extend_from_slice(&eid16.to_le_bytes());
            offsets_buf.extend_from_slice(&off16.to_le_bytes());
            kept_sparse_count += 1;
        } else if offset16 {
            let off16 = u16::try_from(new_rel / 4)?;
            offsets_buf.extend_from_slice(&off16.to_le_bytes());
        } else {
            let off32 = u32::try_from(new_rel)?;
            offsets_buf.extend_from_slice(&off32.to_le_bytes());
        }
    }

    if sparse && kept_sparse_count == 0 {
        // An empty `FLAG_SPARSE` ResTable_type chunk (`entryCount == 0`) crashes `aapt2` with
        // SIGSEGV; omit the empty config chunk completely.
        return Ok(());
    }

    while entries_buf.len() % 4 != 0 {
        entries_buf.push(0);
    }

    let type_start = out.len();
    out.extend_from_slice(&chunk[..meta.header_size]);
    out.extend_from_slice(&offsets_buf);
    while (out.len() - type_start) % 4 != 0 {
        out.push(0);
    }
    let new_entries_start = u32::try_from(out.len() - type_start)?;
    out.extend_from_slice(&entries_buf);
    while (out.len() - type_start) % 4 != 0 {
        out.push(0);
    }

    let new_size = u32::try_from(out.len() - type_start)?;
    out[type_start + 4..type_start + 8].copy_from_slice(&new_size.to_le_bytes());
    if sparse {
        out[type_start + 12..type_start + 16].copy_from_slice(&kept_sparse_count.to_le_bytes());
    }
    out[type_start + 16..type_start + 20].copy_from_slice(&new_entries_start.to_le_bytes());
    Ok(())
}
