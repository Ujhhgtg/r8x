use r8x_symbols::proto::{Message, Wire, read_varint, write_varint};
use rustc_hash::{FxHashMap, FxHashSet};

const PREDEFINED: &[&str] = &[
    "Any", "Nothing", "Unit", "Throwable", "Number", "Byte", "Double", "Float", "Int", "Long",
    "Short", "Boolean", "Char", "CharSequence", "String", "Comparable", "Enum", "Array", "ByteArray",
    "DoubleArray", "FloatArray", "IntArray", "LongArray", "ShortArray", "BooleanArray", "CharArray",
    "Cloneable", "Annotation", "collections/Iterable", "collections/MutableIterable",
    "collections/Collection", "collections/MutableCollection", "collections/List",
    "collections/MutableList", "collections/Set", "collections/MutableSet", "collections/Map",
    "collections/MutableMap", "collections/Map.Entry", "collections/MutableMap.MutableEntry",
    "collections/Iterator", "collections/MutableIterator", "collections/ListIterator",
    "collections/MutableListIterator",
];

pub(super) fn unpack(value: &Wire) -> Option<Vec<u64>> {
    match value {
        Wire::Var(value) => Some(vec![*value]),
        Wire::Bytes(bytes) => {
            let mut bytes = bytes.as_slice();
            let mut values = Vec::new();
            while !bytes.is_empty() {
                values.push(read_varint(&mut bytes)?);
            }
            Some(values)
        }
        _ => None,
    }
}

fn repeated_var(message: &Message, number: u32) -> Option<Vec<u64>> {
    let mut values = Vec::new();
    for (_, wire) in message.fields.iter().filter(|(tag, _)| *tag == number) {
        values.extend(unpack(wire)?);
    }
    Some(values)
}

pub(super) fn decode_data(strings: &[String]) -> Option<Vec<u8>> {
    let marker = strings.first()?.chars().next();
    let raw = marker == Some('\0');
    let mut chars = strings.iter().flat_map(|string| string.chars());
    if raw || marker == Some('\u{ffff}') {
        chars.next();
    }
    if raw {
        return chars.map(|ch| u8::try_from(u32::from(ch)).ok()).collect();
    }
    let mut output = Vec::new();
    let mut buffer = 0u16;
    let mut bits = 0;
    for ch in chars {
        let byte = u8::try_from(u32::from(ch)).ok()?;
        if byte >= 128 {
            return None;
        }
        buffer |= u16::from(byte.wrapping_sub(1) & 127) << bits;
        bits += 7;
        if bits >= 8 {
            output.push(buffer as u8);
            buffer >>= 8;
            bits -= 8;
        }
    }
    Some(output)
}

pub(super) fn encode_data(bytes: &[u8]) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut chunk = String::from('\0');
    let mut length = 2;
    for &byte in bytes {
        let width = if (1..128).contains(&byte) { 1 } else { 2 };
        if length + width > 65535 {
            chunks.push(std::mem::take(&mut chunk));
            length = 0;
        }
        chunk.push(char::from(byte));
        length += width;
    }
    chunks.push(chunk);
    chunks
}

pub(super) struct Names {
    pub raw: Vec<String>,
    pub table: Message,
    logical: Vec<String>,
    locals: FxHashSet<u64>,
    extra: FxHashMap<(String, bool), u64>,
    original_len: usize,
    expanded_records: Vec<Message>,
    other_table_fields: Vec<(u32, Wire)>,
    pub retired: FxHashSet<u64>,
    pub scrubbed: bool,
}

impl Names {
    pub fn read(table: Message, mut raw: Vec<String>) -> Option<Self> {
        let mut logical = Vec::new();
        let mut locals: FxHashSet<u64> = repeated_var(&table, 5)?.into_iter().collect();
        let mut expanded_records = Vec::new();
        let mut other_table_fields = Vec::new();
        for (tag, wire) in &table.fields {
            if *tag != 1 {
                if *tag != 5 {
                    other_table_fields.push((*tag, wire.clone()));
                }
                continue;
            }
            let Wire::Bytes(bytes) = wire else { return None };
            let record = Message::decode(bytes)?;
            let range = usize::try_from(record.var(1).unwrap_or(1)).ok()?;
            let end = logical.len().checked_add(range)?;
            if range == 0 || end > raw.len().max(1_000_000) {
                return None;
            }
            let mut unit_record = record.clone();
            unit_record.fields.retain(|(field_tag, _)| *field_tag != 1);
            let predefined = record.var(2).and_then(|index| PREDEFINED.get(index as usize));
            let literal = if let Some(bytes) = record.bytes(6) {
                Some(std::str::from_utf8(bytes).ok()?.to_owned())
            } else {
                predefined.map(|short| format!("kotlin/{short}"))
            };
            let substring = repeated_var(&record, 4)?;
            let replace = repeated_var(&record, 5)?;
            while logical.len() < end {
                let mut text = literal.as_ref().or_else(|| raw.get(logical.len()))?.clone();
                if let [begin, end, ..] = substring.as_slice() {
                    let units: Vec<_> = text.encode_utf16().collect();
                    if let Some(slice) = units.get(*begin as usize..*end as usize) {
                        text = String::from_utf16(slice).ok()?;
                    }
                }
                if let [from, to, ..] = replace.as_slice() {
                    let units: Vec<_> = text.encode_utf16().map(|unit| {
                        if unit == *from as u16 { *to as u16 } else { unit }
                    }).collect();
                    text = String::from_utf16(&units).ok()?;
                }
                match record.var(3).unwrap_or(0) {
                    0 => {}
                    1 => text = text.replace('$', "."),
                    2 => {
                        let mut chars = text.chars();
                        if chars.next().is_some() && chars.next_back().is_some() {
                            text = chars.as_str().replace('$', ".");
                        } else {
                            text = text.replace('$', ".");
                        }
                    }
                    _ => return None,
                }
                logical.push(text);
                expanded_records.push(unit_record.clone());
            }
        }
        if raw.len() > logical.len() || locals.iter().any(|index| *index >= logical.len() as u64) {
            return None;
        }
        raw.resize(logical.len(), String::new());
        locals.shrink_to_fit();
        Some(Self {
            raw,
            table,
            original_len: logical.len(),
            logical,
            locals,
            extra: FxHashMap::default(),
            expanded_records,
            other_table_fields,
            retired: FxHashSet::default(),
            scrubbed: false,
        })
    }

    pub fn get(&self, index: u64) -> Option<&str> {
        self.logical.get(usize::try_from(index).ok()?).map(String::as_str)
    }

    pub fn retire(&mut self, index: u64) {
        self.retired.insert(index);
    }

    pub fn remap(&mut self, index: u64, text: String) -> Option<u64> {
        if self.get(index)? == text {
            Some(index)
        } else {
            self.retire(index);
            Some(self.intern(text, self.locals.contains(&index)))
        }
    }

    pub fn intern(&mut self, text: String, local: bool) -> u64 {
        let key = (text, local);
        if let Some(&index) = self.extra.get(&key) {
            return index;
        }
        let index = self.logical.len() as u64;
        self.raw.push(key.0.clone());
        self.logical.push(key.0.clone());
        self.extra.insert(key, index);
        if local {
            self.locals.insert(index);
        }
        index
    }

    pub fn scrub_unreferenced(&mut self, still_referenced: &FxHashSet<u64>) {
        for &index in &self.retired {
            let Ok(idx) = usize::try_from(index) else { continue };
            if idx < self.original_len && !still_referenced.contains(&index) {
                if !self.raw[idx].is_empty()
                    || !self.expanded_records[idx].fields.is_empty()
                    || self.locals.contains(&index)
                {
                    self.raw[idx].clear();
                    self.expanded_records[idx] = Message::default();
                    self.locals.remove(&index);
                    self.scrubbed = true;
                }
            }
        }
    }

    pub fn finish(&mut self) {
        if self.scrubbed {
            self.table.fields = std::mem::take(&mut self.other_table_fields);
            let appended = self.logical.len() - self.original_len;
            let empty_rec = Message::default();
            let all_records = self
                .expanded_records
                .iter()
                .chain(std::iter::repeat_n(&empty_rec, appended));
            let mut pending_rec: Option<&Message> = None;
            let mut pending_count: u64 = 0;
            let flush = |fields: &mut Vec<(u32, Wire)>, rec: Option<&Message>, count: u64| {
                let Some(base) = rec else { return };
                let mut msg = base.clone();
                if count != 1 {
                    msg.fields.insert(0, (1, Wire::Var(count)));
                }
                fields.push((1, Wire::Bytes(msg.encode())));
            };
            for rec in all_records {
                if pending_rec == Some(rec) {
                    pending_count += 1;
                } else {
                    flush(&mut self.table.fields, pending_rec, pending_count);
                    pending_rec = Some(rec);
                    pending_count = 1;
                }
            }
            flush(&mut self.table.fields, pending_rec, pending_count);
            if !self.locals.is_empty() {
                let mut sorted: Vec<u64> = self.locals.iter().copied().collect();
                sorted.sort_unstable();
                let mut packed = Vec::new();
                for index in sorted {
                    write_varint(&mut packed, index);
                }
                self.table.fields.push((5, Wire::Bytes(packed)));
            }
            return;
        }
        let count = self.logical.len() - self.original_len;
        if count != 0 {
            let mut record = Message::default();
            if count != 1 {
                record.set_var(1, count as u64);
            }
            self.table.fields.push((1, Wire::Bytes(record.encode())));
            let mut packed = Vec::new();
            for index in self.original_len as u64..self.logical.len() as u64 {
                if self.locals.contains(&index) {
                    write_varint(&mut packed, index);
                }
            }
            if !packed.is_empty() {
                self.table.fields.push((5, Wire::Bytes(packed)));
            }
        }
    }
}

pub(super) fn default_descriptor(class_id: &str) -> String {
    if let Some(short) = class_id.strip_prefix("kotlin/") {
        let (base, array) = short.strip_suffix("Array").map_or((short, false), |base| (base, true));
        if let Some(code) = match base {
            "Boolean" => Some("Z"), "Char" => Some("C"), "Byte" => Some("B"),
            "Short" => Some("S"), "Int" => Some("I"), "Float" => Some("F"),
            "Long" => Some("J"), "Double" => Some("D"), _ => None,
        } {
            return if array { format!("[{code}") } else { code.to_owned() };
        }
        match short {
            "Unit" => return "V".into(),
            "Any" => return "Ljava/lang/Object;".into(),
            "Nothing" => return "Ljava/lang/Void;".into(),
            "Annotation" => return "Ljava/lang/annotation/Annotation;".into(),
            "String" | "CharSequence" | "Throwable" | "Cloneable" | "Number" | "Comparable" | "Enum" =>
                return format!("Ljava/lang/{short};"),
            _ => {}
        }
        if let Some(collection) = short.strip_prefix("collections/") {
            let collection = collection.strip_prefix("Mutable").unwrap_or(collection);
            match collection {
                "Iterable" => return "Ljava/lang/Iterable;".into(),
                "Map.Entry" | "Map.MutableEntry" => return "Ljava/util/Map$Entry;".into(),
                "Iterator" | "Collection" | "List" | "Set" | "Map" | "ListIterator" =>
                    return format!("Ljava/util/{collection};"),
                _ => {}
            }
        }
        if let Some(arity) = short.strip_prefix("Function").and_then(|num| num.parse::<u8>().ok())
            && arity <= 22
        {
            return format!("Lkotlin/jvm/functions/Function{arity};");
        }
        if let Some(arity) = short.strip_prefix("reflect/KFunction").and_then(|num| num.parse::<u8>().ok())
            && arity <= 22
        {
            return "Lkotlin/reflect/KFunction;".into();
        }
        if let Some(base) = short.strip_suffix(".Companion")
            && matches!(base, "Char" | "Byte" | "Short" | "Int" | "Float" | "Long" | "Double" | "String" | "Enum")
        {
            return format!("Lkotlin/jvm/internal/{base}CompanionObject;");
        }
    }
    format!("L{};", class_id.replace('.', "$"))
}
