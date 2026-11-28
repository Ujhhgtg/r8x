//! Canonical DEX `039` table builder, topological class_def sorter, and binary writer.

use crate::codegen::{DexIndexResolver, EncodedMethodCode, encode_method_code};
use crate::debug::{
    PC2PC_MAX_PC, build_pc2pc_spans_with_base, encode_debug_info, encode_pc2pc_debug_info_with_base,
};
use crate::leb128::{uleb128_size, write_sleb128, write_uleb128};
use crate::partition::{PartitionLimits, partition_program};
use crate::regalloc::allocate_registers;
use adler2::Adler32;
use anyhow::Result;
use r8x_ir::{
    AnnotationValue, ConstValue, DexInvokeKind, IrClass, IrInsn, IrProgram, MethodHandleKind,
    MethodHandleRef, RawAnnotation, class_internal_to_descriptor, internal_to_descriptor,
    parse_method_descriptor, polymorphic_erased_descriptor,
};
use r8x_symbols::mutf8;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use sha1::{Digest, Sha1};

const ACC_STATIC: u16 = 0x0008;
const ACC_PRIVATE: u16 = 0x0002;
const ACC_SYNCHRONIZED: u16 = 0x0020;
const ACC_NATIVE: u16 = 0x0100;
const ACC_SUPER: u16 = 0x0020;
const DEX_ACC_CONSTRUCTOR: u32 = 0x10000;
const DEX_ACC_DECLARED_SYNCHRONIZED: u32 = 0x20000;

/// Per-method PC-to-PC line span mapping `(prog_class_idx, method_idx, spans)`.
pub type Pc2PcMethodMap = (usize, usize, Vec<(u32, u32, u32)>);

/// Map Android `min_sdk_version` to the matching DEX format header per R8 `DexVersion.getDexVersion`.
pub fn dex_version_for_min_sdk(min_sdk: u32) -> &'static [u8; 8] {
    match min_sdk {
        ..=23 => b"dex\n035\0",
        24..=25 => b"dex\n037\0",
        26..=27 => b"dex\n038\0",
        _ => b"dex\n039\0",
    }
}

/// Partition `program` and emit one or more valid DEX byte buffers (`classes.dex`, `classes2.dex`, ...).
pub fn emit_dex_files(program: &IrProgram, limits: PartitionLimits) -> Result<Vec<Vec<u8>>> {
    let (dex_files, _) = emit_dex_files_with_pc2pc(program, limits, false)?;
    Ok(dex_files)
}

/// Partition `program` and emit DEX byte buffers, optionally sharing `pc2pc` debug tables
/// and returning exact per-method `(prog_class_idx, method_idx, (start_pc1, end_pc1, ir_line))` maps.
pub fn emit_dex_files_with_pc2pc(
    program: &IrProgram,
    limits: PartitionLimits,
    enable_pc2pc: bool,
) -> Result<(Vec<Vec<u8>>, Vec<Pc2PcMethodMap>)> {
    emit_dex_files_with_options(program, limits, enable_pc2pc, 29)
}

/// Partition `program` and emit DEX byte buffers sized and versioned for `min_sdk`.
pub fn emit_dex_files_with_options(
    program: &IrProgram,
    limits: PartitionLimits,
    enable_pc2pc: bool,
    min_sdk: u32,
) -> Result<(Vec<Vec<u8>>, Vec<Pc2PcMethodMap>)> {
    let prog_idx_by_name: FxHashMap<&str, usize> = program
        .classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.as_str(), i))
        .collect();
    let shards = partition_program(program, limits)?;
    let shard_results: Vec<Result<(Vec<u8>, Vec<Pc2PcMethodMap>)>> = shards
        .into_par_iter()
        .map(|shard| emit_single_dex_inner(&shard, Some(&prog_idx_by_name), enable_pc2pc, min_sdk))
        .collect();
    let mut dex_files = Vec::with_capacity(shard_results.len());
    let mut pc2pc_maps = Vec::new();
    for res in shard_results {
        let (bytes, maps) = res?;
        dex_files.push(bytes);
        pc2pc_maps.extend(maps);
    }
    pc2pc_maps.sort_unstable_by_key(|(ci, mi, _)| (*ci, *mi));
    Ok((dex_files, pc2pc_maps))
}

struct FrozenTables {
    strings: Vec<String>,
    str_map: FxHashMap<String, u32>,
    types: Vec<u32>, // string_idx
    type_map: FxHashMap<String, u16>,
    protos: Vec<ProtoEntry>,
    proto_map: FxHashMap<String, u16>,
    fields: Vec<FieldEntry>,
    field_map: FxHashMap<String, FxHashMap<String, Vec<(String, u16)>>>,
    methods: Vec<MethodEntry>,
    method_map: FxHashMap<String, FxHashMap<String, Vec<(String, u16)>>>,
    method_handles: Vec<MethodHandleEntry>,
    method_handle_map: FxHashMap<MethodHandleRef, u16>,
}

#[derive(Clone, PartialEq, Eq)]
struct MethodHandleEntry {
    mh_type: u16,
    member_idx: u16,
}

impl FrozenTables {
    #[inline]
    fn field_idx(&self, owner: &str, name: &str, desc: &str) -> u16 {
        self.field_map[owner][name]
            .iter()
            .find(|(d, _)| d == desc)
            .expect("missing field in FrozenTables")
            .1
    }

    #[inline]
    fn method_idx(&self, owner: &str, name: &str, desc: &str) -> u16 {
        self.method_map[owner][name]
            .iter()
            .find(|(d, _)| d == desc)
            .expect("missing method in FrozenTables")
            .1
    }
}

#[derive(Clone, PartialEq, Eq)]
struct ProtoEntry {
    shorty_idx: u32,
    return_type_idx: u32,
    param_type_idxs: Vec<u16>,
}

#[derive(Clone, PartialEq, Eq)]
struct FieldEntry {
    class_idx: u16,
    type_idx: u16,
    name_idx: u32,
}

#[derive(Clone, PartialEq, Eq)]
struct MethodEntry {
    class_idx: u16,
    proto_idx: u16,
    name_idx: u32,
}

struct TableCollector<'a> {
    strings: FxHashSet<std::borrow::Cow<'a, str>>,
    types: FxHashSet<std::borrow::Cow<'a, str>>,
    protos: FxHashSet<&'a str>,
    fields: FxHashSet<(&'a str, &'a str, &'a str)>,
    methods: FxHashSet<(&'a str, &'a str, &'a str)>,
    method_handles: FxHashSet<&'a MethodHandleRef>,
}

impl<'a> TableCollector<'a> {
    fn new() -> Self {
        Self {
            strings: FxHashSet::default(),
            types: FxHashSet::default(),
            protos: FxHashSet::default(),
            fields: FxHashSet::default(),
            methods: FxHashSet::default(),
            method_handles: FxHashSet::default(),
        }
    }

    #[inline]
    fn intern_string(&mut self, s: &'a str) {
        self.strings.insert(std::borrow::Cow::Borrowed(s));
    }

    #[inline]
    fn intern_string_owned(&mut self, s: String) {
        if !self.strings.contains(s.as_str()) {
            self.strings.insert(std::borrow::Cow::Owned(s));
        }
    }

    #[inline]
    fn intern_type(&mut self, desc: &'a str) {
        self.intern_string(desc);
        self.types.insert(std::borrow::Cow::Borrowed(desc));
    }

    #[inline]
    fn intern_type_owned(&mut self, desc: String) {
        if !self.types.contains(desc.as_str()) {
            if !self.strings.contains(desc.as_str()) {
                self.strings.insert(std::borrow::Cow::Owned(desc.clone()));
            }
            self.types.insert(std::borrow::Cow::Owned(desc));
        }
    }

    #[inline]
    fn intern_proto(&mut self, desc: &'a str) {
        if self.protos.insert(desc) {
            let shorty = compute_shorty(desc);
            self.intern_string_owned(shorty);
            if let Some((params, ret)) = parse_method_descriptor(desc) {
                self.intern_type(ret);
                for p in params {
                    self.intern_type(p);
                }
            }
        }
    }

    #[inline]
    fn intern_field(&mut self, owner_internal: &'a str, name: &'a str, desc: &'a str) {
        if self.fields.insert((owner_internal, name, desc)) {
            self.intern_type_owned(class_internal_to_descriptor(owner_internal));
            self.intern_string(name);
            self.intern_type(desc);
        }
    }

    #[inline]
    fn intern_method(&mut self, owner_internal: &'a str, name: &'a str, desc: &'a str) {
        if self.methods.insert((owner_internal, name, desc)) {
            self.intern_type_owned(class_internal_to_descriptor(owner_internal));
            self.intern_string(name);
            self.intern_proto(desc);
        }
    }

    #[inline]
    fn intern_method_handle(&mut self, mh: &'a MethodHandleRef) {
        if self.method_handles.insert(mh) {
            match mh.kind {
                MethodHandleKind::GetField
                | MethodHandleKind::GetStatic
                | MethodHandleKind::PutField
                | MethodHandleKind::PutStatic => {
                    self.intern_field(&mh.owner, &mh.name, &mh.descriptor);
                }
                _ => {
                    self.intern_method(&mh.owner, &mh.name, &mh.descriptor);
                }
            }
        }
    }

    fn intern_annotation(&mut self, ann: &'a RawAnnotation) {
        self.intern_type(&ann.descriptor);
        for elem in &ann.elements {
            self.intern_string(&elem.name);
            self.intern_annotation_value(&elem.value);
        }
    }

    fn intern_annotation_value(&mut self, val: &'a AnnotationValue) {
        match val {
            AnnotationValue::String(s) => self.intern_string(s),
            AnnotationValue::Class(desc) => self.intern_type_owned(internal_to_descriptor(desc)),
            AnnotationValue::Enum {
                type_desc,
                const_name,
            } => {
                self.intern_field(descriptor_to_internal(type_desc), const_name, type_desc);
            }
            AnnotationValue::Method {
                owner,
                name,
                descriptor,
            } => {
                self.intern_method(owner, name, descriptor);
            }
            AnnotationValue::Annotation(nested) => self.intern_annotation(nested),
            AnnotationValue::Array(items) => {
                for item in items {
                    self.intern_annotation_value(item);
                }
            }
            _ => {}
        }
    }

    fn freeze(self) -> FrozenTables {
        // 1. Sort strings in DEX UTF-16 code unit order.
        let mut strings: Vec<String> = self
            .strings
            .into_iter()
            .map(std::borrow::Cow::into_owned)
            .collect();
        strings.sort_unstable_by(|a, b| mutf8::utf16_cmp(a, b));
        let mut str_map = FxHashMap::with_capacity_and_hasher(strings.len(), Default::default());
        for (i, s) in strings.iter().enumerate() {
            str_map.insert(s.clone(), i as u32);
        }

        // 2. Sort type_ids by descriptor string_idx.
        let mut type_pairs: Vec<(u32, String)> = self
            .types
            .into_iter()
            .map(|d| (str_map[d.as_ref()], d.into_owned()))
            .collect();
        type_pairs.sort_unstable_by_key(|(sidx, _)| *sidx);
        let mut types = Vec::with_capacity(type_pairs.len());
        let mut type_map =
            FxHashMap::with_capacity_and_hasher(type_pairs.len(), Default::default());
        for (i, (sidx, desc)) in type_pairs.into_iter().enumerate() {
            types.push(sidx);
            type_map.insert(desc, i as u16);
        }

        // 3. Sort proto_ids by (return_type_idx, param_type_idxs).
        let mut proto_rows: Vec<(u32, Vec<u16>, u32, &str)> = self
            .protos
            .into_iter()
            .map(|desc| {
                let shorty = compute_shorty(desc);
                let shorty_idx = str_map[&shorty];
                let (params, ret) = parse_method_descriptor(desc).unwrap();
                let ret_idx = type_map[ret] as u32;
                let param_idxs: Vec<u16> = params.iter().map(|p| type_map[*p]).collect();
                (ret_idx, param_idxs, shorty_idx, desc)
            })
            .collect();
        proto_rows.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut protos = Vec::with_capacity(proto_rows.len());
        let mut proto_map =
            FxHashMap::with_capacity_and_hasher(proto_rows.len(), Default::default());
        for (i, (ret_idx, param_idxs, shorty_idx, desc)) in proto_rows.into_iter().enumerate() {
            protos.push(ProtoEntry {
                shorty_idx,
                return_type_idx: ret_idx,
                param_type_idxs: param_idxs,
            });
            proto_map.insert(desc, i as u16);
        }

        // 4. Sort field_ids by (class_idx, name_idx, type_idx).
        let mut field_rows: Vec<(u16, u32, u16, (&str, &str, &str))> = self
            .fields
            .into_iter()
            .map(|key| {
                let c_idx = type_map[&class_internal_to_descriptor(key.0)];
                let n_idx = str_map[key.1];
                let t_idx = type_map[key.2];
                (c_idx, n_idx, t_idx, key)
            })
            .collect();
        field_rows.sort_unstable_by_key(|r| (r.0, r.1, r.2));
        let mut fields = Vec::with_capacity(field_rows.len());
        let mut field_map: FxHashMap<String, FxHashMap<String, Vec<(String, u16)>>> =
            FxHashMap::default();
        for (i, (c_idx, n_idx, t_idx, key)) in field_rows.into_iter().enumerate() {
            fields.push(FieldEntry {
                class_idx: c_idx,
                type_idx: t_idx,
                name_idx: n_idx,
            });
            field_map
                .entry(key.0.to_owned())
                .or_default()
                .entry(key.1.to_owned())
                .or_default()
                .push((key.2.to_owned(), i as u16));
        }

        // 5. Sort method_ids by (class_idx, name_idx, proto_idx).
        let mut method_rows: Vec<(u16, u32, u16, (&str, &str, &str))> = self
            .methods
            .into_iter()
            .map(|key| {
                let c_idx = type_map[&class_internal_to_descriptor(key.0)];
                let n_idx = str_map[key.1];
                let p_idx = proto_map[key.2];
                (c_idx, n_idx, p_idx, key)
            })
            .collect();
        method_rows.sort_unstable_by_key(|r| (r.0, r.1, r.2));
        let mut methods = Vec::with_capacity(method_rows.len());
        let mut method_map: FxHashMap<String, FxHashMap<String, Vec<(String, u16)>>> =
            FxHashMap::default();
        for (i, (c_idx, n_idx, p_idx, key)) in method_rows.into_iter().enumerate() {
            methods.push(MethodEntry {
                class_idx: c_idx,
                proto_idx: p_idx,
                name_idx: n_idx,
            });
            method_map
                .entry(key.0.to_owned())
                .or_default()
                .entry(key.1.to_owned())
                .or_default()
                .push((key.2.to_owned(), i as u16));
        }

        // 6. Sort method_handles deterministically by (dex_mh_type, member_idx).
        let mut mh_rows: Vec<(u16, u16, &MethodHandleRef)> = self
            .method_handles
            .into_iter()
            .map(|mh| {
                let (mh_type, member_idx) = match mh.kind {
                    MethodHandleKind::GetStatic => (
                        0x00u16,
                        field_map[&mh.owner][&mh.name]
                            .iter()
                            .find(|(d, _)| d == &mh.descriptor)
                            .unwrap()
                            .1,
                    ),
                    MethodHandleKind::PutStatic => (
                        0x01u16,
                        field_map[&mh.owner][&mh.name]
                            .iter()
                            .find(|(d, _)| d == &mh.descriptor)
                            .unwrap()
                            .1,
                    ),
                    MethodHandleKind::GetField => (
                        0x02u16,
                        field_map[&mh.owner][&mh.name]
                            .iter()
                            .find(|(d, _)| d == &mh.descriptor)
                            .unwrap()
                            .1,
                    ),
                    MethodHandleKind::PutField => (
                        0x03u16,
                        field_map[&mh.owner][&mh.name]
                            .iter()
                            .find(|(d, _)| d == &mh.descriptor)
                            .unwrap()
                            .1,
                    ),
                    MethodHandleKind::InvokeStatic => (
                        0x04u16,
                        method_map[&mh.owner][&mh.name]
                            .iter()
                            .find(|(d, _)| d == &mh.descriptor)
                            .unwrap()
                            .1,
                    ),
                    MethodHandleKind::InvokeVirtual => (
                        0x05u16,
                        method_map[&mh.owner][&mh.name]
                            .iter()
                            .find(|(d, _)| d == &mh.descriptor)
                            .unwrap()
                            .1,
                    ),
                    MethodHandleKind::NewInvokeSpecial => (
                        0x06u16,
                        method_map[&mh.owner][&mh.name]
                            .iter()
                            .find(|(d, _)| d == &mh.descriptor)
                            .unwrap()
                            .1,
                    ),
                    MethodHandleKind::InvokeSpecial => (
                        if mh.name == "<init>" { 0x06u16 } else { 0x07u16 },
                        method_map[&mh.owner][&mh.name]
                            .iter()
                            .find(|(d, _)| d == &mh.descriptor)
                            .unwrap()
                            .1,
                    ),
                    MethodHandleKind::InvokeInterface => (
                        0x08u16,
                        method_map[&mh.owner][&mh.name]
                            .iter()
                            .find(|(d, _)| d == &mh.descriptor)
                            .unwrap()
                            .1,
                    ),
                };
                (mh_type, member_idx, mh)
            })
            .collect();
        mh_rows.sort_unstable_by_key(|r| (r.0, r.1));
        let mut method_handles = Vec::with_capacity(mh_rows.len());
        let mut method_handle_map: FxHashMap<MethodHandleRef, u16> = FxHashMap::default();
        for (i, (mh_type, member_idx, mh)) in mh_rows.into_iter().enumerate() {
            method_handles.push(MethodHandleEntry { mh_type, member_idx });
            method_handle_map.insert(mh.clone(), i as u16);
        }
        let owned_proto_map: FxHashMap<String, u16> = proto_map
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect();

        FrozenTables {
            strings,
            str_map,
            types,
            type_map,
            protos,
            proto_map: owned_proto_map,
            fields,
            field_map,
            methods,
            method_map,
            method_handles,
            method_handle_map,
        }
    }
}

struct ReadOnlyResolver<'a> {
    tables: &'a FrozenTables,
}

impl DexIndexResolver for ReadOnlyResolver<'_> {
    fn intern_string(&mut self, s: &str) -> u32 {
        self.tables.str_map[s]
    }
    fn intern_type(&mut self, desc: &str) -> u16 {
        self.tables.type_map[desc]
    }
    fn intern_proto(&mut self, desc: &str) -> u16 {
        self.tables.proto_map[desc]
    }
    fn intern_field(&mut self, owner_internal: &str, name: &str, desc: &str) -> u16 {
        self.tables.field_idx(owner_internal, name, desc)
    }
    fn intern_method(&mut self, owner_internal: &str, name: &str, desc: &str) -> u16 {
        self.tables.method_idx(owner_internal, name, desc)
    }
    fn intern_method_handle(&mut self, mh: &MethodHandleRef) -> u16 {
        self.tables.method_handle_map[mh]
    }
}

pub fn emit_single_dex(classes: &[&IrClass]) -> Result<Vec<u8>> {
    let (bytes, _) = emit_single_dex_inner(classes, None, false, 29)?;
    Ok(bytes)
}

fn emit_single_dex_inner(
    classes: &[&IrClass],
    prog_idx_by_name: Option<&FxHashMap<&str, usize>>,
    enable_pc2pc: bool,
    min_sdk: u32,
) -> Result<(Vec<u8>, Vec<Pc2PcMethodMap>)> {
    // 1. Collect all referenced symbols across the shard.
    let mut collector = TableCollector::new();
    let mut used_polymorphic = false;
    let mut used_const_mh_mt = false;
    for &cls in classes {
        collector.intern_type_owned(class_internal_to_descriptor(&cls.name));
        if let Some(sup) = &cls.super_name {
            collector.intern_type_owned(class_internal_to_descriptor(sup));
        }
        for iface in &cls.interfaces {
            collector.intern_type_owned(class_internal_to_descriptor(iface));
        }
        if let Some(sf) = &cls.source_file {
            collector.intern_string(sf);
        }
        for ann in &cls.annotations {
            collector.intern_annotation(ann);
        }
        for f in &cls.fields {
            collector.intern_field(&cls.name, &f.name, &f.descriptor);
            if let Some(ConstValue::String(s)) = &f.constant_value {
                collector.intern_string(s);
            }
            for ann in &f.annotations {
                collector.intern_annotation(ann);
            }
        }
        for m in &cls.methods {
            collector.intern_method(&cls.name, &m.name, &m.descriptor);
            for ann in &m.annotations {
                collector.intern_annotation(ann);
            }
            for param_anns in &m.parameter_annotations {
                for ann in param_anns {
                    collector.intern_annotation(ann);
                }
            }
            for blk in &m.blocks {
                for ch in &blk.catch_handlers {
                    if let Some(ct) = &ch.catch_type {
                        collector.intern_type_owned(class_internal_to_descriptor(ct));
                    }
                }
                for stmt in &blk.insns {
                    match &stmt.insn {
                        IrInsn::ConstString { value, .. } => collector.intern_string(value),
                        IrInsn::ConstClass { descriptor, .. }
                        | IrInsn::NewInstance {
                            class_desc: descriptor,
                            ..
                        }
                        | IrInsn::NewArray {
                            array_desc: descriptor,
                            ..
                        }
                        | IrInsn::CheckCast {
                            type_desc: descriptor,
                            ..
                        }
                        | IrInsn::InstanceOf {
                            type_desc: descriptor,
                            ..
                        } => collector.intern_type(descriptor),
                        IrInsn::GetStatic {
                            owner,
                            name,
                            descriptor,
                            ..
                        }
                        | IrInsn::PutStatic {
                            owner,
                            name,
                            descriptor,
                            ..
                        }
                        | IrInsn::GetField {
                            owner,
                            name,
                            descriptor,
                            ..
                        }
                        | IrInsn::PutField {
                            owner,
                            name,
                            descriptor,
                            ..
                        } => collector.intern_field(owner, name, descriptor),
                        IrInsn::ConstMethodType { descriptor, .. } => {
                            collector.intern_proto(descriptor);
                            used_const_mh_mt = true;
                        }
                        IrInsn::ConstMethodHandle { handle, .. } => {
                            collector.intern_method_handle(handle);
                            used_const_mh_mt = true;
                        }
                        IrInsn::Invoke {
                            kind,
                            owner,
                            name,
                            descriptor,
                            ..
                        } => {
                            if *kind == DexInvokeKind::Polymorphic {
                                let erased = polymorphic_erased_descriptor(owner, name)
                                    .unwrap_or(descriptor.as_str());
                                collector.intern_method(owner, name, erased);
                                collector.intern_proto(descriptor);
                                used_polymorphic = true;
                            } else {
                                collector.intern_method(owner, name, descriptor);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let tables = collector.freeze();

    // 2. Topologically sort class_defs (superclass and interfaces defined in this shard precede subclasses).
    let sorted_classes = topo_sort_classes(classes);

    // 3. Allocate registers and encode every method in parallel.
    let mut method_jobs: Vec<(usize, usize)> = Vec::new();
    for (ci, &cls) in sorted_classes.iter().enumerate() {
        for (mi, m) in cls.methods.iter().enumerate() {
            if !m.blocks.is_empty() {
                method_jobs.push((ci, mi));
            }
        }
    }
    let encoded_results: Vec<Result<((usize, usize), EncodedMethodCode)>> = method_jobs
        .par_iter()
        .map(|&(ci, mi)| {
            let m = &sorted_classes[ci].methods[mi];
            let alloc = allocate_registers(m);
            let mut resolver = ReadOnlyResolver { tables: &tables };
            let code = encode_method_code(m, &alloc, &mut resolver)?;
            Ok(((ci, mi), code))
        })
        .collect();

    let mut encoded_map: FxHashMap<(usize, usize), EncodedMethodCode> = FxHashMap::default();
    for res in encoded_results {
        let (key, code) = res?;
        encoded_map.insert(key, code);
    }

    // 4. Layout header + fixed ID tables + data section.
    let header_size = 0x70usize;
    let string_ids_off = if tables.strings.is_empty() { 0 } else { header_size };
    let type_ids_off = if tables.types.is_empty() {
        0
    } else {
        align4(header_size + tables.strings.len() * 4)
    };
    let proto_ids_off = if tables.protos.is_empty() {
        0
    } else {
        align4(
            if type_ids_off != 0 {
                type_ids_off + tables.types.len() * 4
            } else {
                header_size + tables.strings.len() * 4
            },
        )
    };
    let mut cursor = header_size + tables.strings.len() * 4;
    cursor = align4(cursor) + tables.types.len() * 4;
    cursor = align4(cursor) + tables.protos.len() * 12;
    let field_ids_off = if tables.fields.is_empty() { 0 } else { align4(cursor) };
    cursor = align4(cursor) + tables.fields.len() * 8;
    let method_ids_off = if tables.methods.is_empty() { 0 } else { align4(cursor) };
    cursor = align4(cursor) + tables.methods.len() * 8;
    let class_defs_off = if sorted_classes.is_empty() { 0 } else { align4(cursor) };
    cursor = align4(cursor) + sorted_classes.len() * 32;
    let data_off = align4(cursor);
    let est_size = data_off + tables.strings.len() * 32 + encoded_map.len() * 160;
    let mut out = Vec::with_capacity(est_size);
    out.resize(data_off, 0);

    // Write type_ids (4 bytes each), field_ids (8 bytes), method_ids (8 bytes) right away.
    if type_ids_off != 0 {
        for (i, &sidx) in tables.types.iter().enumerate() {
            write_u32_at(&mut out, type_ids_off + i * 4, sidx);
        }
    }
    if field_ids_off != 0 {
        for (i, f) in tables.fields.iter().enumerate() {
            let off = field_ids_off + i * 8;
            write_u16_at(&mut out, off, f.class_idx);
            write_u16_at(&mut out, off + 2, f.type_idx);
            write_u32_at(&mut out, off + 4, f.name_idx);
        }
    }
    if method_ids_off != 0 {
        for (i, m) in tables.methods.iter().enumerate() {
            let off = method_ids_off + i * 8;
            write_u16_at(&mut out, off, m.class_idx);
            write_u16_at(&mut out, off + 2, m.proto_idx);
            write_u32_at(&mut out, off + 4, m.name_idx);
        }
    }

    // Track map_list items: (type_code, size, offset).
    let mut map_items: Vec<(u16, u32, u32)> = Vec::new();
    map_items.push((0x0000, 1, 0)); // TYPE_HEADER_ITEM
    if !tables.strings.is_empty() {
        map_items.push((0x0001, tables.strings.len() as u32, string_ids_off as u32));
    }
    if !tables.types.is_empty() {
        map_items.push((0x0002, tables.types.len() as u32, type_ids_off as u32));
    }
    if !tables.protos.is_empty() {
        map_items.push((0x0003, tables.protos.len() as u32, proto_ids_off as u32));
    }
    if !tables.fields.is_empty() {
        map_items.push((0x0004, tables.fields.len() as u32, field_ids_off as u32));
    }
    if !tables.methods.is_empty() {
        map_items.push((0x0005, tables.methods.len() as u32, method_ids_off as u32));
    }
    if !sorted_classes.is_empty() {
        map_items.push((0x0006, sorted_classes.len() as u32, class_defs_off as u32));
    }

    // Data section 1: type_lists (proto params + class interfaces, deduplicated!).
    let mut type_list_cache: FxHashMap<Vec<u16>, u32> = FxHashMap::default();
    let mut type_list_count = 0u32;
    let mut type_list_section_off = 0u32;

    let mut write_type_list = |items: &[u16], buf: &mut Vec<u8>| -> u32 {
        if items.is_empty() {
            return 0;
        }
        if let Some(&off) = type_list_cache.get(items) {
            return off;
        }
        pad_align4(buf);
        let off = buf.len() as u32;
        if type_list_section_off == 0 {
            type_list_section_off = off;
        }
        type_list_count += 1;
        buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
        for &t in items {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        type_list_cache.insert(items.to_vec(), off);
        off
    };

    if proto_ids_off != 0 {
        for (i, p) in tables.protos.iter().enumerate() {
            let params_off = write_type_list(&p.param_type_idxs, &mut out);
            let off = proto_ids_off + i * 12;
            write_u32_at(&mut out, off, p.shorty_idx);
            write_u32_at(&mut out, off + 4, p.return_type_idx);
            write_u32_at(&mut out, off + 8, params_off);
        }
    }

    let mut class_ifaces_offs = Vec::with_capacity(sorted_classes.len());
    for &cls in &sorted_classes {
        let iface_idxs: Vec<u16> = cls
            .interfaces
            .iter()
            .map(|iface| tables.type_map[&class_internal_to_descriptor(iface)])
            .collect();
        class_ifaces_offs.push(write_type_list(&iface_idxs, &mut out));
    }
    if type_list_count > 0 {
        map_items.push((0x1001, type_list_count, type_list_section_off));
    }

    // Data section 2: string_data_items.
    let string_data_section_off = out.len() as u32;
    for (i, s) in tables.strings.iter().enumerate() {
        let item_off = out.len() as u32;
        write_u32_at(&mut out, string_ids_off + i * 4, item_off);
        if s.is_ascii() && !s.as_bytes().contains(&0) {
            write_uleb128(&mut out, s.len() as u32);
            out.extend_from_slice(s.as_bytes());
        } else {
            let encoded = mutf8::encode(s);
            write_uleb128(&mut out, encoded.utf16_len);
            out.extend_from_slice(&encoded.bytes);
        }
        out.push(0);
    }
    if !tables.strings.is_empty() {
        map_items.push((0x2002, tables.strings.len() as u32, string_data_section_off));
    }

    // Data section 3: debug_info_items (cost-optimal per-param-count pc2pc cutoff + exact byte dedup).
    let mut debug_offs: FxHashMap<(usize, usize), u32> = FxHashMap::default();
    let mut debug_count = 0u32;
    let mut debug_section_off = 0u32;
    let mut pc2pc_maps: Vec<Pc2PcMethodMap> = Vec::new();
    let mut pc2pc_assigned: FxHashSet<(usize, usize)> = FxHashSet::default();

    if enable_pc2pc {
        const OVERLOAD_PC2PC_STRIDE: u32 = 512;
        // Group eligible methods by `(param_count, line_start)`, tracking `(ci, mi, last_pc, normal_len)`.
        let mut by_param_count: std::collections::BTreeMap<(usize, u32), Vec<(usize, usize, u32, usize)>> =
            std::collections::BTreeMap::new();
        for (ci, &cls) in sorted_classes.iter().enumerate() {
            let mut oc_count_by_name: FxHashMap<&str, usize> = FxHashMap::default();
            let mut total_count_by_name: FxHashMap<&str, usize> = FxHashMap::default();
            let mut max_line_by_name: FxHashMap<&str, u32> = FxHashMap::default();
            for (mi, m) in cls.methods.iter().enumerate() {
                if m.keep_flags.contains(r8x_symbols::KeepFlags::OUTLINE) {
                    continue;
                }
                if encoded_map.get(&(ci, mi)).is_some_and(|c| !c.debug_entries.is_empty() && !c.insns.is_empty()) {
                    *total_count_by_name.entry(m.name.as_str()).or_insert(0) += 1;
                }
                if m.mapped_lines.iter().any(|range| range.outline_callsite.is_some()) {
                    *oc_count_by_name.entry(m.name.as_str()).or_insert(0) += 1;
                }
                if let Some(code) = encoded_map.get(&(ci, mi)) {
                    let m_max = code.debug_entries.iter().map(|&(_, l)| l).max().unwrap_or(0);
                    let entry = max_line_by_name.entry(m.name.as_str()).or_insert(0);
                    *entry = (*entry).max(m_max);
                }
            }
            let mut oc_next_base_by_name: FxHashMap<&str, u32> = FxHashMap::default();
            for (mi, m) in cls.methods.iter().enumerate() {
                if m.keep_flags.contains(r8x_symbols::KeepFlags::OUTLINE) {
                    continue;
                }
                let has_overloads =
                    total_count_by_name.get(m.name.as_str()).copied().unwrap_or(0) >= 2;
                let has_oc = m.mapped_lines.iter().any(|range| range.outline_callsite.is_some());
                if let Some(code) = encoded_map.get(&(ci, mi))
                    && !code.debug_entries.is_empty()
                    && !code.insns.is_empty()
                    && let last_pc = (code.insns.len() - 1) as u32
                    && last_pc <= PC2PC_MAX_PC
                    && let Some((params, _)) = parse_method_descriptor(&m.descriptor)
                {
                    let line_start = if has_overloads
                        || (has_oc
                            && oc_count_by_name.get(m.name.as_str()).copied().unwrap_or(0) >= 2)
                    {
                        if last_pc >= OVERLOAD_PC2PC_STRIDE {
                            continue;
                        }
                        let next_base = oc_next_base_by_name.entry(m.name.as_str()).or_insert_with(
                            || {
                                let max_ln =
                                    max_line_by_name.get(m.name.as_str()).copied().unwrap_or(0);
                                (max_ln / OVERLOAD_PC2PC_STRIDE + 1) * OVERLOAD_PC2PC_STRIDE + 1
                            },
                        );
                        let base = *next_base;
                        if base + OVERLOAD_PC2PC_STRIDE >= u32::from(u16::MAX) {
                            continue;
                        }
                        *next_base = base + OVERLOAD_PC2PC_STRIDE;
                        base
                    } else {
                        1
                    };
                    let param_count = params.len();
                    let normal_len = encode_debug_info(param_count, &code.debug_entries)
                        .map_or(0, |b| b.len());
                    by_param_count
                        .entry((param_count, line_start))
                        .or_default()
                        .push((ci, mi, last_pc, normal_len));
                }
            }
        }

        let mut assigned_with_off: Vec<(usize, usize, u32, u32)> = Vec::new();
        for ((param_count, line_start), methods) in by_param_count {
            let mut cost_by_pc: std::collections::BTreeMap<u32, usize> =
                std::collections::BTreeMap::new();
            for &(_, _, last_pc, normal_len) in &methods {
                *cost_by_pc.entry(last_pc).or_insert(0) += normal_len;
            }

            let mut prefix_normal_sum = 0usize;
            let mut best_saving = 0isize;
            let mut best_cutoff: Option<u32> = None;
            let header_overhead =
                2 + uleb128_size(line_start) + uleb128_size(param_count as u32) + param_count;
            for (pc, pc_normal_sum) in cost_by_pc {
                prefix_normal_sum += pc_normal_sum;
                let pc2pc_len = header_overhead + pc as usize;
                let saving = prefix_normal_sum as isize - pc2pc_len as isize;
                if saving > best_saving {
                    best_saving = saving;
                    best_cutoff = Some(pc);
                }
            }

            if let Some(cutoff) = best_cutoff {
                let dbg_bytes = encode_pc2pc_debug_info_with_base(param_count, cutoff, line_start);
                let off = out.len() as u32;
                if debug_section_off == 0 {
                    debug_section_off = off;
                }
                debug_count += 1;
                out.extend_from_slice(&dbg_bytes);
                for &(ci, mi, last_pc, _) in &methods {
                    if last_pc <= cutoff {
                        assigned_with_off.push((ci, mi, off, line_start));
                    }
                }
            }
        }

        assigned_with_off.sort_unstable_by_key(|&(ci, mi, _, _)| (ci, mi));
        for (ci, mi, off, line_start) in assigned_with_off {
            debug_offs.insert((ci, mi), off);
            pc2pc_assigned.insert((ci, mi));
            if let Some(name_map) = prog_idx_by_name
                && let Some(&prog_ci) = name_map.get(sorted_classes[ci].name.as_str())
            {
                let code = &encoded_map[&(ci, mi)];
                let spans =
                    build_pc2pc_spans_with_base(&code.debug_entries, code.insns.len() as u32, line_start);
                if !spans.is_empty() {
                    pc2pc_maps.push((prog_ci, mi, spans));
                }
            }
        }
        pc2pc_maps.sort_unstable_by_key(|&(prog_ci, mi, _)| (prog_ci, mi));
    }

    let mut exact_dbg_cache: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
    for (ci, &cls) in sorted_classes.iter().enumerate() {
        for (mi, m) in cls.methods.iter().enumerate() {
            if pc2pc_assigned.contains(&(ci, mi)) {
                continue;
            }
            if let Some(code) = encoded_map.get(&(ci, mi))
                && let Some((params, _)) = parse_method_descriptor(&m.descriptor)
                && let Some(dbg_bytes) = encode_debug_info(params.len(), &code.debug_entries)
            {
                let off = if let Some(&cached) = exact_dbg_cache.get(&dbg_bytes) {
                    cached
                } else {
                    let off = out.len() as u32;
                    if debug_section_off == 0 {
                        debug_section_off = off;
                    }
                    debug_count += 1;
                    out.extend_from_slice(&dbg_bytes);
                    exact_dbg_cache.insert(dbg_bytes, off);
                    off
                };
                debug_offs.insert((ci, mi), off);
            }
        }
    }
    if debug_count > 0 {
        map_items.push((0x2003, debug_count, debug_section_off));
    }

    // Data section 4: code_items (4-byte aligned, exact-byte deduplicated).
    let mut code_offs: FxHashMap<(usize, usize), u32> = FxHashMap::default();
    let mut code_item_dedup: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
    let mut tmp_code_buf: Vec<u8> = Vec::with_capacity(256);
    let mut code_count = 0u32;
    let mut code_section_off = 0u32;
    for (ci, &cls) in sorted_classes.iter().enumerate() {
        for (mi, _m) in cls.methods.iter().enumerate() {
            if let Some(code) = encoded_map.get(&(ci, mi)) {
                let dbg_off = debug_offs.get(&(ci, mi)).copied().unwrap_or(0);
                tmp_code_buf.clear();
                write_code_item(&mut tmp_code_buf, code, dbg_off);
                let off = if let Some(&existing_off) = code_item_dedup.get(&tmp_code_buf) {
                    existing_off
                } else {
                    pad_align4(&mut out);
                    let new_off = out.len() as u32;
                    if code_section_off == 0 {
                        code_section_off = new_off;
                    }
                    code_count += 1;
                    out.extend_from_slice(&tmp_code_buf);
                    code_item_dedup.insert(tmp_code_buf.clone(), new_off);
                    new_off
                };
                code_offs.insert((ci, mi), off);
            }
        }
    }
    if code_count > 0 {
        map_items.push((0x2001, code_count, code_section_off));
    }

    // Data section 5: encoded_arrays (static_values_off).
    let mut static_values_offs = vec![0u32; sorted_classes.len()];
    let mut encoded_array_count = 0u32;
    let mut encoded_array_section_off = 0u32;
    for (ci, &cls) in sorted_classes.iter().enumerate() {
        let mut static_fields: Vec<(u16, &r8x_ir::IrField)> = cls
            .fields
            .iter()
            .filter(|f| (f.access_flags & ACC_STATIC) != 0)
            .map(|f| (tables.field_idx(&cls.name, &f.name, &f.descriptor), f))
            .collect();
        static_fields.sort_unstable_by_key(|(fidx, _)| *fidx);

        if let Some(last_pos) = static_fields
            .iter()
            .rposition(|(_, f)| has_non_default_const(f.constant_value.as_ref()))
        {
            let off = out.len() as u32;
            if encoded_array_section_off == 0 {
                encoded_array_section_off = off;
            }
            encoded_array_count += 1;
            let count = last_pos + 1;
            write_uleb128(&mut out, count as u32);
            for &(_, f) in &static_fields[..count] {
                write_encoded_value(
                    &mut out,
                    &f.descriptor,
                    f.constant_value.as_ref(),
                    &tables.str_map,
                );
            }
            static_values_offs[ci] = off;
        }
    }
    if encoded_array_count > 0 {
        map_items.push((0x2005, encoded_array_count, encoded_array_section_off));
    }

    // Data section 5a: annotation_items (0x2004, byte-aligned).
    let mut ann_item_dedup: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
    let mut ann_item_count = 0u32;
    let mut ann_item_section_off = 0u32;

    let mut intern_ann = |ann: &RawAnnotation| -> (u16, u32) {
        let tidx = tables.type_map[&ann.descriptor];
        let mut buf = Vec::with_capacity(32);
        buf.push(ann.visibility as u8);
        write_encoded_annotation(&mut buf, ann, &tables);
        if let Some(&off) = ann_item_dedup.get(&buf) {
            return (tidx, off);
        }
        let off = out.len() as u32;
        if ann_item_section_off == 0 {
            ann_item_section_off = off;
        }
        ann_item_count += 1;
        out.extend_from_slice(&buf);
        ann_item_dedup.insert(buf, off);
        (tidx, off)
    };

    let mut class_ann_items: Vec<Vec<(u16, u32)>> = Vec::with_capacity(sorted_classes.len());
    let mut field_ann_items: Vec<Vec<(u16, Vec<(u16, u32)>)>> =
        Vec::with_capacity(sorted_classes.len());
    let mut method_ann_items: Vec<Vec<(u16, Vec<(u16, u32)>)>> =
        Vec::with_capacity(sorted_classes.len());
    let mut param_ann_items: Vec<Vec<(u16, Vec<Vec<(u16, u32)>>)>> =
        Vec::with_capacity(sorted_classes.len());

    for &cls in &sorted_classes {
        class_ann_items.push(cls.annotations.iter().map(&mut intern_ann).collect());

        let mut f_list = Vec::new();
        for f in &cls.fields {
            if !f.annotations.is_empty() {
                let fidx = tables.field_idx(&cls.name, &f.name, &f.descriptor);
                let items: Vec<(u16, u32)> = f.annotations.iter().map(&mut intern_ann).collect();
                f_list.push((fidx, items));
            }
        }
        field_ann_items.push(f_list);

        let mut m_list = Vec::new();
        let mut p_list = Vec::new();
        for m in &cls.methods {
            let midx = tables.method_idx(&cls.name, &m.name, &m.descriptor);
            if !m.annotations.is_empty() {
                let items: Vec<(u16, u32)> = m.annotations.iter().map(&mut intern_ann).collect();
                m_list.push((midx, items));
            }
            if m.parameter_annotations.iter().any(|p| !p.is_empty()) {
                let per_param: Vec<Vec<(u16, u32)>> = m
                    .parameter_annotations
                    .iter()
                    .map(|slot| slot.iter().map(&mut intern_ann).collect())
                    .collect();
                p_list.push((midx, per_param));
            }
        }
        method_ann_items.push(m_list);
        param_ann_items.push(p_list);
    }
    if ann_item_count > 0 {
        map_items.push((0x2004, ann_item_count, ann_item_section_off));
    }

    // Data section 5b: annotation_set_items (0x1003, 4-byte aligned).
    pad_align4(&mut out);
    let mut ann_set_dedup: FxHashMap<Vec<u32>, u32> = FxHashMap::default();
    let mut ann_set_count = 0u32;
    let mut ann_set_section_off = 0u32;

    let mut emit_ann_set = |mut items: Vec<(u16, u32)>| -> u32 {
        if items.is_empty() {
            return 0;
        }
        items.sort_unstable_by_key(|(tidx, _)| *tidx);
        items.dedup_by_key(|(tidx, _)| *tidx);
        let offs: Vec<u32> = items.into_iter().map(|(_, off)| off).collect();
        if let Some(&existing) = ann_set_dedup.get(&offs) {
            return existing;
        }
        pad_align4(&mut out);
        let off = out.len() as u32;
        if ann_set_section_off == 0 {
            ann_set_section_off = off;
        }
        ann_set_count += 1;
        out.extend_from_slice(&(offs.len() as u32).to_le_bytes());
        for o in &offs {
            out.extend_from_slice(&o.to_le_bytes());
        }
        ann_set_dedup.insert(offs, off);
        off
    };

    let mut class_ann_set_offs = Vec::with_capacity(sorted_classes.len());
    let mut field_ann_set_offs: Vec<Vec<(u16, u32)>> = Vec::with_capacity(sorted_classes.len());
    let mut method_ann_set_offs: Vec<Vec<(u16, u32)>> = Vec::with_capacity(sorted_classes.len());
    let mut param_ann_per_slot_offs: Vec<Vec<(u16, Vec<u32>)>> =
        Vec::with_capacity(sorted_classes.len());

    for ci in 0..sorted_classes.len() {
        class_ann_set_offs.push(emit_ann_set(std::mem::take(&mut class_ann_items[ci])));

        let f_dirs: Vec<(u16, u32)> = std::mem::take(&mut field_ann_items[ci])
            .into_iter()
            .map(|(fidx, items)| (fidx, emit_ann_set(items)))
            .collect();
        field_ann_set_offs.push(f_dirs);

        let m_dirs: Vec<(u16, u32)> = std::mem::take(&mut method_ann_items[ci])
            .into_iter()
            .map(|(midx, items)| (midx, emit_ann_set(items)))
            .collect();
        method_ann_set_offs.push(m_dirs);

        let p_slots: Vec<(u16, Vec<u32>)> = std::mem::take(&mut param_ann_items[ci])
            .into_iter()
            .map(|(midx, slots)| {
                let slot_offs: Vec<u32> = slots.into_iter().map(&mut emit_ann_set).collect();
                (midx, slot_offs)
            })
            .collect();
        param_ann_per_slot_offs.push(p_slots);
    }
    if ann_set_count > 0 {
        map_items.push((0x1003, ann_set_count, ann_set_section_off));
    }

    // Data section 5c: annotation_set_ref_lists (0x1002, 4-byte aligned).
    pad_align4(&mut out);
    let mut set_ref_dedup: FxHashMap<Vec<u32>, u32> = FxHashMap::default();
    let mut set_ref_count = 0u32;
    let mut set_ref_section_off = 0u32;
    let mut param_ann_ref_offs: Vec<Vec<(u16, u32)>> = Vec::with_capacity(sorted_classes.len());

    for p_slots in param_ann_per_slot_offs {
        let mut p_dirs = Vec::with_capacity(p_slots.len());
        for (midx, slot_offs) in p_slots {
            if let Some(&existing) = set_ref_dedup.get(&slot_offs) {
                p_dirs.push((midx, existing));
                continue;
            }
            pad_align4(&mut out);
            let off = out.len() as u32;
            if set_ref_section_off == 0 {
                set_ref_section_off = off;
            }
            set_ref_count += 1;
            out.extend_from_slice(&(slot_offs.len() as u32).to_le_bytes());
            for so in &slot_offs {
                out.extend_from_slice(&so.to_le_bytes());
            }
            set_ref_dedup.insert(slot_offs, off);
            p_dirs.push((midx, off));
        }
        param_ann_ref_offs.push(p_dirs);
    }
    if set_ref_count > 0 {
        map_items.push((0x1002, set_ref_count, set_ref_section_off));
    }

    // Data section 5d: annotations_directory_items (0x2006, 4-byte aligned).
    pad_align4(&mut out);
    let mut class_ann_dir_offs = vec![0u32; sorted_classes.len()];
    let mut ann_dir_count = 0u32;
    let mut ann_dir_section_off = 0u32;

    for ci in 0..sorted_classes.len() {
        let cls_off = class_ann_set_offs[ci];
        let mut f_dirs = std::mem::take(&mut field_ann_set_offs[ci]);
        let mut m_dirs = std::mem::take(&mut method_ann_set_offs[ci]);
        let mut p_dirs = std::mem::take(&mut param_ann_ref_offs[ci]);
        f_dirs.sort_unstable_by_key(|x| x.0);
        m_dirs.sort_unstable_by_key(|x| x.0);
        p_dirs.sort_unstable_by_key(|x| x.0);

        if cls_off != 0 || !f_dirs.is_empty() || !m_dirs.is_empty() || !p_dirs.is_empty() {
            pad_align4(&mut out);
            let off = out.len() as u32;
            if ann_dir_section_off == 0 {
                ann_dir_section_off = off;
            }
            ann_dir_count += 1;
            out.extend_from_slice(&cls_off.to_le_bytes());
            out.extend_from_slice(&(f_dirs.len() as u32).to_le_bytes());
            out.extend_from_slice(&(m_dirs.len() as u32).to_le_bytes());
            out.extend_from_slice(&(p_dirs.len() as u32).to_le_bytes());
            for (fidx, aoff) in &f_dirs {
                out.extend_from_slice(&(*fidx as u32).to_le_bytes());
                out.extend_from_slice(&aoff.to_le_bytes());
            }
            for (midx, aoff) in &m_dirs {
                out.extend_from_slice(&(*midx as u32).to_le_bytes());
                out.extend_from_slice(&aoff.to_le_bytes());
            }
            for (midx, roff) in &p_dirs {
                out.extend_from_slice(&(*midx as u32).to_le_bytes());
                out.extend_from_slice(&roff.to_le_bytes());
            }
            class_ann_dir_offs[ci] = off;
        }
    }
    if ann_dir_count > 0 {
        map_items.push((0x2006, ann_dir_count, ann_dir_section_off));
    }

    // Data section 6: class_data_items + finalize class_defs.
    let mut class_data_count = 0u32;
    let mut class_data_section_off = 0u32;
    for (ci, &cls) in sorted_classes.iter().enumerate() {
        let mut static_fields: Vec<(u16, u32)> = Vec::new();
        let mut instance_fields: Vec<(u16, u32)> = Vec::new();
        for f in &cls.fields {
            let fidx = tables.field_idx(&cls.name, &f.name, &f.descriptor);
            if (f.access_flags & ACC_STATIC) != 0 {
                static_fields.push((fidx, f.access_flags as u32));
            } else {
                instance_fields.push((fidx, f.access_flags as u32));
            }
        }
        static_fields.sort_unstable_by_key(|x| x.0);
        instance_fields.sort_unstable_by_key(|x| x.0);

        let mut direct_methods: Vec<(u16, u32, u32)> = Vec::new();
        let mut virtual_methods: Vec<(u16, u32, u32)> = Vec::new();
        for (mi, m) in cls.methods.iter().enumerate() {
            let midx = tables.method_idx(&cls.name, &m.name, &m.descriptor);
            let coff = code_offs.get(&(ci, mi)).copied().unwrap_or(0);
            let flags = dex_method_access_flags(m.access_flags, &m.name);
            let is_direct = (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) != 0
                || m.name == "<init>"
                || m.name == "<clinit>";
            if is_direct {
                direct_methods.push((midx, flags, coff));
            } else {
                virtual_methods.push((midx, flags, coff));
            }
        }
        direct_methods.sort_unstable_by_key(|x| x.0);
        virtual_methods.sort_unstable_by_key(|x| x.0);

        let class_data_off = if static_fields.is_empty()
            && instance_fields.is_empty()
            && direct_methods.is_empty()
            && virtual_methods.is_empty()
        {
            0
        } else {
            let off = out.len() as u32;
            if class_data_section_off == 0 {
                class_data_section_off = off;
            }
            class_data_count += 1;
            write_uleb128(&mut out, static_fields.len() as u32);
            write_uleb128(&mut out, instance_fields.len() as u32);
            write_uleb128(&mut out, direct_methods.len() as u32);
            write_uleb128(&mut out, virtual_methods.len() as u32);

            write_encoded_fields(&mut out, &static_fields);
            write_encoded_fields(&mut out, &instance_fields);
            write_encoded_methods(&mut out, &direct_methods);
            write_encoded_methods(&mut out, &virtual_methods);
            off
        };

        let def_off = class_defs_off + ci * 32;
        let class_idx = tables.type_map[&class_internal_to_descriptor(&cls.name)] as u32;
        let access_flags = (cls.access_flags & !ACC_SUPER) as u32;
        let super_idx = cls
            .super_name
            .as_deref()
            .map_or(0xffff_ffffu32, |s| tables.type_map[&class_internal_to_descriptor(s)] as u32);
        let source_file_idx = cls
            .source_file
            .as_deref()
            .map_or(0xffff_ffffu32, |sf| tables.str_map[sf]);

        write_u32_at(&mut out, def_off, class_idx);
        write_u32_at(&mut out, def_off + 4, access_flags);
        write_u32_at(&mut out, def_off + 8, super_idx);
        write_u32_at(&mut out, def_off + 12, class_ifaces_offs[ci]);
        write_u32_at(&mut out, def_off + 16, source_file_idx);
        write_u32_at(&mut out, def_off + 20, class_ann_dir_offs[ci]);
        write_u32_at(&mut out, def_off + 24, class_data_off);
        write_u32_at(&mut out, def_off + 28, static_values_offs[ci]);
    }
    if class_data_count > 0 {
        map_items.push((0x2000, class_data_count, class_data_section_off));
    }

    if !tables.method_handles.is_empty() {
        pad_align4(&mut out);
        let mh_off = out.len() as u32;
        for mh in &tables.method_handles {
            out.extend_from_slice(&mh.mh_type.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&mh.member_idx.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
        }
        map_items.push((0x0008, tables.method_handles.len() as u32, mh_off));
    }

    // Data section 7: map_list (4-byte aligned).
    pad_align4(&mut out);
    let map_off = out.len() as u32;
    map_items.push((0x1000, 1, map_off));
    map_items.sort_unstable_by_key(|item| item.2);

    out.extend_from_slice(&(map_items.len() as u32).to_le_bytes());
    for (type_code, size, off) in &map_items {
        out.extend_from_slice(&type_code.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }

    // 5. Finalize DEX header, SHA-1 signature, and Adler32 checksum.
    let file_size = out.len() as u32;
    let data_size = file_size - (data_off as u32);
    let effective_min_sdk = min_sdk.max(if used_const_mh_mt {
        28
    } else if used_polymorphic {
        26
    } else {
        0
    });
    out[0..8].copy_from_slice(dex_version_for_min_sdk(effective_min_sdk));
    write_u32_at(&mut out, 32, file_size);
    write_u32_at(&mut out, 36, header_size as u32);
    write_u32_at(&mut out, 40, 0x1234_5678);
    write_u32_at(&mut out, 44, 0);
    write_u32_at(&mut out, 48, 0);
    write_u32_at(&mut out, 52, map_off);
    write_u32_at(&mut out, 56, tables.strings.len() as u32);
    write_u32_at(&mut out, 60, string_ids_off as u32);
    write_u32_at(&mut out, 64, tables.types.len() as u32);
    write_u32_at(&mut out, 68, type_ids_off as u32);
    write_u32_at(&mut out, 72, tables.protos.len() as u32);
    write_u32_at(&mut out, 76, proto_ids_off as u32);
    write_u32_at(&mut out, 80, tables.fields.len() as u32);
    write_u32_at(&mut out, 84, field_ids_off as u32);
    write_u32_at(&mut out, 88, tables.methods.len() as u32);
    write_u32_at(&mut out, 92, method_ids_off as u32);
    write_u32_at(&mut out, 96, sorted_classes.len() as u32);
    write_u32_at(&mut out, 100, class_defs_off as u32);
    write_u32_at(&mut out, 104, data_size);
    write_u32_at(&mut out, 108, data_off as u32);

    let sha1 = Sha1::digest(&out[32..]);
    out[12..32].copy_from_slice(&sha1);

    let mut adler = Adler32::new();
    adler.write_slice(&out[12..]);
    write_u32_at(&mut out, 8, adler.checksum());

    Ok((out, pc2pc_maps))
}

fn write_code_item(out: &mut Vec<u8>, code: &EncodedMethodCode, debug_info_off: u32) {
    out.extend_from_slice(&code.registers_size.to_le_bytes());
    out.extend_from_slice(&code.ins_size.to_le_bytes());
    out.extend_from_slice(&code.outs_size.to_le_bytes());
    out.extend_from_slice(&(code.tries.len() as u16).to_le_bytes());
    out.extend_from_slice(&debug_info_off.to_le_bytes());
    out.extend_from_slice(&(code.insns.len() as u32).to_le_bytes());
    for &unit in &code.insns {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    if !code.tries.is_empty() {
        if code.insns.len() % 2 == 1 {
            out.extend_from_slice(&0u16.to_le_bytes());
        }
        // Build deduplicated encoded_catch_handler_list bytes first to know each handler_off.
        let mut unique_handlers: Vec<&Vec<(Option<u16>, u32)>> = Vec::new();
        let mut unique_handler_offs: Vec<u16> = Vec::new();
        let mut handler_offs: Vec<u16> = Vec::with_capacity(code.tries.len());
        let mut list_body = Vec::new();

        for tr in &code.tries {
            if let Some(existing_idx) = unique_handlers.iter().position(|h| *h == &tr.handlers) {
                handler_offs.push(unique_handler_offs[existing_idx]);
            } else {
                let off = list_body.len() as u16;
                unique_handler_offs.push(off);
                handler_offs.push(off);
                unique_handlers.push(&tr.handlers);
                write_encoded_catch_handler(&mut list_body, &tr.handlers);
            }
        }
        let mut list_header = Vec::new();
        write_uleb128(&mut list_header, unique_handlers.len() as u32);
        let shift = list_header.len() as u16;

        for (i, tr) in code.tries.iter().enumerate() {
            out.extend_from_slice(&tr.start_addr.to_le_bytes());
            out.extend_from_slice(&tr.insn_count.to_le_bytes());
            out.extend_from_slice(&(handler_offs[i] + shift).to_le_bytes());
        }
        out.extend_from_slice(&list_header);
        out.extend_from_slice(&list_body);
    }
}

fn write_encoded_catch_handler(out: &mut Vec<u8>, handlers: &[(Option<u16>, u32)]) {
    let mut typed = Vec::new();
    let mut catch_all = None;
    for &(tidx_opt, addr) in handlers {
        match tidx_opt {
            Some(tidx) => typed.push((tidx, addr)),
            None => {
                catch_all = Some(addr);
                break;
            }
        }
    }
    let size = if catch_all.is_some() {
        -(typed.len() as i32)
    } else {
        typed.len() as i32
    };
    write_sleb128(out, size);
    for (tidx, addr) in typed {
        write_uleb128(out, tidx as u32);
        write_uleb128(out, addr);
    }
    if let Some(addr) = catch_all {
        write_uleb128(out, addr);
    }
}

fn write_encoded_fields(out: &mut Vec<u8>, fields: &[(u16, u32)]) {
    let mut prev = 0u32;
    for &(fidx, flags) in fields {
        let diff = (fidx as u32) - prev;
        prev = fidx as u32;
        write_uleb128(out, diff);
        write_uleb128(out, flags);
    }
}

fn write_encoded_methods(out: &mut Vec<u8>, methods: &[(u16, u32, u32)]) {
    let mut prev = 0u32;
    for &(midx, flags, code_off) in methods {
        let diff = (midx as u32) - prev;
        prev = midx as u32;
        write_uleb128(out, diff);
        write_uleb128(out, flags);
        write_uleb128(out, code_off);
    }
}

fn dex_method_access_flags(jvm_flags: u16, name: &str) -> u32 {
    let mut flags = if (jvm_flags & ACC_NATIVE) != 0 {
        jvm_flags as u32
    } else {
        let mut f = (jvm_flags & !ACC_SYNCHRONIZED) as u32;
        if (jvm_flags & ACC_SYNCHRONIZED) != 0 {
            f |= DEX_ACC_DECLARED_SYNCHRONIZED;
        }
        f
    };
    if name == "<init>" || name == "<clinit>" {
        flags |= DEX_ACC_CONSTRUCTOR;
    }
    flags
}

fn has_non_default_const(cv: Option<&ConstValue>) -> bool {
    match cv {
        None => false,
        Some(ConstValue::Int(0)) => false,
        Some(ConstValue::Long(0)) => false,
        Some(ConstValue::Float(bits)) => *bits != 0,
        Some(ConstValue::Double(bits)) => *bits != 0,
        Some(_) => true,
    }
}

fn write_encoded_value(
    out: &mut Vec<u8>,
    field_desc: &str,
    cv: Option<&ConstValue>,
    str_map: &FxHashMap<String, u32>,
) {
    match (field_desc, cv) {
        ("Z", Some(ConstValue::Int(v))) => {
            let arg = if *v != 0 { 1u8 } else { 0u8 };
            out.push((arg << 5) | 0x1f);
        }
        ("Z", None) => out.push(0x1f),
        ("B", Some(ConstValue::Int(v))) => {
            out.push(0x00);
            out.push((*v as i8) as u8);
        }
        ("B", None) => {
            out.push(0x00);
            out.push(0);
        }
        ("S", Some(ConstValue::Int(v))) => {
            write_signed_value(out, 0x02, *v as i64, 2);
        }
        ("S", None) => {
            out.push(0x02);
            out.push(0);
        }
        ("C", Some(ConstValue::Int(v))) => {
            write_unsigned_value(out, 0x03, (*v as u16) as u64);
        }
        ("C", None) => {
            out.push(0x03);
            out.push(0);
        }
        ("I", Some(ConstValue::Int(v))) => {
            write_signed_value(out, 0x04, *v as i64, 4);
        }
        ("I", None) => {
            out.push(0x04);
            out.push(0);
        }
        ("J", Some(ConstValue::Long(v))) => {
            write_signed_value(out, 0x06, *v, 8);
        }
        ("J", None) => {
            out.push(0x06);
            out.push(0);
        }
        ("F", Some(ConstValue::Float(bits))) => {
            write_right_trimmed_float(out, 0x10, *bits as u64, 4);
        }
        ("F", None) => {
            out.push(0x10);
            out.push(0);
        }
        ("D", Some(ConstValue::Double(bits))) => {
            write_right_trimmed_float(out, 0x11, *bits, 8);
        }
        ("D", None) => {
            out.push(0x11);
            out.push(0);
        }
        (_, Some(ConstValue::String(s))) => {
            let sidx = str_map[s] as u64;
            write_unsigned_value(out, 0x17, sidx);
        }
        _ => out.push(0x1e), // VALUE_NULL
    }
}

fn descriptor_to_internal(desc: &str) -> &str {
    desc.strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(desc)
}

fn write_encoded_annotation(out: &mut Vec<u8>, ann: &RawAnnotation, tables: &FrozenTables) {
    let type_idx = tables.type_map[&ann.descriptor] as u32;
    write_uleb128(out, type_idx);
    let mut elems: Vec<(u32, &AnnotationValue)> = ann
        .elements
        .iter()
        .map(|e| (tables.str_map[&e.name], &e.value))
        .collect();
    elems.sort_by_key(|(nidx, _)| *nidx);
    elems.dedup_by_key(|(nidx, _)| *nidx);
    write_uleb128(out, elems.len() as u32);
    for (nidx, val) in elems {
        write_uleb128(out, nidx);
        write_annotation_value(out, val, tables);
    }
}

fn write_annotation_value(out: &mut Vec<u8>, val: &AnnotationValue, tables: &FrozenTables) {
    match val {
        AnnotationValue::Byte(v) => {
            out.push(0x00);
            out.push((*v as i8) as u8);
        }
        AnnotationValue::Short(v) => write_signed_value(out, 0x02, *v as i64, 2),
        AnnotationValue::Char(v) => write_unsigned_value(out, 0x03, (*v as u16) as u64),
        AnnotationValue::Int(v) => write_signed_value(out, 0x04, *v as i64, 4),
        AnnotationValue::Long(v) => write_signed_value(out, 0x06, *v, 8),
        AnnotationValue::Float(bits) => write_right_trimmed_float(out, 0x10, *bits as u64, 4),
        AnnotationValue::Double(bits) => write_right_trimmed_float(out, 0x11, *bits, 8),
        AnnotationValue::String(s) => {
            write_unsigned_value(out, 0x17, tables.str_map[s] as u64);
        }
        AnnotationValue::Class(desc) => {
            let tidx = tables.type_map[&internal_to_descriptor(desc)] as u64;
            write_unsigned_value(out, 0x18, tidx);
        }
        AnnotationValue::Method {
            owner,
            name,
            descriptor,
        } => {
            let midx = tables.method_idx(owner, name, descriptor) as u64;
            write_unsigned_value(out, 0x1a, midx);
        }
        AnnotationValue::Enum {
            type_desc,
            const_name,
        } => {
            let fidx =
                tables.field_idx(descriptor_to_internal(type_desc), const_name, type_desc) as u64;
            write_unsigned_value(out, 0x1b, fidx);
        }
        AnnotationValue::Array(items) => {
            out.push(0x1c);
            write_uleb128(out, items.len() as u32);
            for item in items {
                write_annotation_value(out, item, tables);
            }
        }
        AnnotationValue::Annotation(nested) => {
            out.push(0x1d);
            write_encoded_annotation(out, nested, tables);
        }
        AnnotationValue::Null => out.push(0x1e),
        AnnotationValue::Boolean(b) => {
            let arg = if *b { 1u8 } else { 0u8 };
            out.push((arg << 5) | 0x1f);
        }
    }
}

fn write_signed_value(out: &mut Vec<u8>, value_type: u8, val: i64, max_bytes: usize) {
    let raw = val.to_le_bytes();
    let mut len = max_bytes;
    while len > 1 {
        let sign_byte = if (raw[len - 2] & 0x80) != 0 { 0xff } else { 0x00 };
        if raw[len - 1] == sign_byte {
            len -= 1;
        } else {
            break;
        }
    }
    let arg = (len - 1) as u8;
    out.push((arg << 5) | value_type);
    out.extend_from_slice(&raw[..len]);
}

fn write_unsigned_value(out: &mut Vec<u8>, value_type: u8, val: u64) {
    let raw = val.to_le_bytes();
    let mut len = 8usize;
    while len > 1 && raw[len - 1] == 0 {
        len -= 1;
    }
    let arg = (len - 1) as u8;
    out.push((arg << 5) | value_type);
    out.extend_from_slice(&raw[..len]);
}

fn write_right_trimmed_float(out: &mut Vec<u8>, value_type: u8, bits: u64, width: usize) {
    let shifted = if width == 4 { bits << 32 } else { bits };
    let raw = shifted.to_le_bytes();
    let mut start = 0usize;
    while start < 7 && raw[start] == 0 {
        start += 1;
    }
    let len = 8 - start;
    let arg = (len - 1) as u8;
    out.push((arg << 5) | value_type);
    out.extend_from_slice(&raw[start..8]);
}

fn topo_sort_classes<'a>(classes: &[&'a IrClass]) -> Vec<&'a IrClass> {
    let mut name_to_pos: FxHashMap<&str, usize> =
        FxHashMap::with_capacity_and_hasher(classes.len(), Default::default());
    for (idx, &cls) in classes.iter().enumerate() {
        name_to_pos.insert(cls.name.as_str(), idx);
    }

    let mut state = vec![0u8; classes.len()]; // 0=unvisited, 1=visiting, 2=done
    let mut sorted = Vec::with_capacity(classes.len());

    fn visit<'a>(
        idx: usize,
        classes: &[&'a IrClass],
        name_to_pos: &FxHashMap<&str, usize>,
        state: &mut [u8],
        sorted: &mut Vec<&'a IrClass>,
    ) {
        if state[idx] != 0 {
            return;
        }
        state[idx] = 1;
        let cls = classes[idx];
        if let Some(sup) = &cls.super_name
            && let Some(&sidx) = name_to_pos.get(sup.as_str())
        {
            visit(sidx, classes, name_to_pos, state, sorted);
        }
        for iface in &cls.interfaces {
            if let Some(&iidx) = name_to_pos.get(iface.as_str()) {
                visit(iidx, classes, name_to_pos, state, sorted);
            }
        }
        state[idx] = 2;
        sorted.push(cls);
    }

    for idx in 0..classes.len() {
        visit(idx, classes, &name_to_pos, &mut state, &mut sorted);
    }
    sorted
}

fn compute_shorty(desc: &str) -> String {
    let (params, ret) = parse_method_descriptor(desc).unwrap();
    let mut s = String::with_capacity(1 + params.len());
    s.push(shorty_char(ret));
    for p in params {
        s.push(shorty_char(p));
    }
    s
}

fn shorty_char(desc: &str) -> char {
    match desc.as_bytes().first() {
        Some(b'L' | b'[') => 'L',
        Some(&b) => b as char,
        None => 'V',
    }
}

#[inline]
fn align4(n: usize) -> usize {
    (n + 3) & !3
}

#[inline]
fn pad_align4(buf: &mut Vec<u8>) {
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
}

#[inline]
fn write_u16_at(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u32_at(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use r8x_ir::{BasicBlock, BlockId, IrMethod, IrType, Stmt, Terminator, ValueId};
    use r8x_symbols::KeepFlags;

    #[test]
    fn emits_valid_dex_039_header_and_checksum() {
        let cls = IrClass {
            access_flags: 0x0021, // PUBLIC | SUPER (must clear ACC_SUPER in DEX)
            name: "com/example/Hello".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: Some("Hello.java".to_owned()),
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: 0x0009, // PUBLIC | STATIC
                name: "answer".to_owned(),
                descriptor: "()I".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: Some(4),
                        insn: IrInsn::ConstInt {
                            dst: ValueId(0),
                            value: 42,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(0)), Some(4)),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Int],
                ins_size: 0,
            }],
        };

        let prog = IrProgram { classes: vec![cls] };
        let dexes = emit_dex_files(&prog, PartitionLimits::default()).unwrap();
        assert_eq!(dexes.len(), 1);
        let dex = &dexes[0];
        assert_eq!(&dex[0..8], b"dex\n039\0");
        assert_eq!(u32::from_le_bytes(dex[32..36].try_into().unwrap()) as usize, dex.len());

        let mut adler = Adler32::new();
        adler.write_slice(&dex[12..]);
        assert_eq!(
            u32::from_le_bytes(dex[8..12].try_into().unwrap()),
            adler.checksum()
        );
    }

    #[test]
    fn write_code_item_deduplicates_try_handler_offsets_by_unique_index() {
        use crate::codegen::EncodedTry;

        let h0 = vec![(Some(0), 0x10), (None, 0x20)];
        let h1 = vec![(None, 0x30)];
        let h2 = vec![(Some(1), 0x40), (None, 0x50)];
        let code = EncodedMethodCode {
            registers_size: 2,
            ins_size: 0,
            outs_size: 0,
            insns: vec![0x000e; 12],
            tries: vec![
                EncodedTry { start_addr: 0, insn_count: 2, handlers: h0 },
                EncodedTry { start_addr: 2, insn_count: 2, handlers: h1.clone() },
                EncodedTry { start_addr: 4, insn_count: 2, handlers: h1.clone() },
                EncodedTry { start_addr: 6, insn_count: 2, handlers: h2.clone() },
                EncodedTry { start_addr: 8, insn_count: 2, handlers: h1 },
                EncodedTry { start_addr: 10, insn_count: 2, handlers: h2 },
            ],
            debug_entries: Vec::new(),
        };

        let mut buf = Vec::new();
        write_code_item(&mut buf, &code, 0);

        // 16-byte code_item header + 12 * 2 = 24 bytes of insns => try_items start at byte 40.
        let try_base = 16 + code.insns.len() * 2;
        let handler_offs: Vec<u16> = (0..6)
            .map(|i| {
                let off = try_base + i * 8 + 6;
                u16::from_le_bytes(buf[off..off + 2].try_into().unwrap())
            })
            .collect();

        assert_eq!(handler_offs[1], handler_offs[2]);
        assert_eq!(handler_offs[1], handler_offs[4]);
        assert_eq!(handler_offs[3], handler_offs[5]);
        assert_ne!(handler_offs[0], handler_offs[1]);
        assert_ne!(handler_offs[1], handler_offs[3]);
    }

    #[test]
    fn emits_annotations_directory_and_all_annotation_map_sections() {
        use r8x_ir::{AnnotationElement, AnnotationVisibility, IrField};

        let cls = IrClass {
            access_flags: 0x0001,
            name: "com/example/Annotated".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: vec![RawAnnotation {
                descriptor: "Ldalvik/annotation/InnerClass;".to_owned(),
                visibility: AnnotationVisibility::System,
                elements: vec![
                    AnnotationElement {
                        name: "name".to_owned(),
                        value: AnnotationValue::String("Annotated".to_owned()),
                    },
                    AnnotationElement {
                        name: "accessFlags".to_owned(),
                        value: AnnotationValue::Int(1),
                    },
                ],
            }],
            keep_flags: KeepFlags::REACHABLE,
            fields: vec![IrField {
                access_flags: 0x0001,
                name: "flag".to_owned(),
                descriptor: "I".to_owned(),
                constant_value: None,
                signature: None,
                annotations: vec![RawAnnotation {
                    descriptor: "Lcom/example/Tag;".to_owned(),
                    visibility: AnnotationVisibility::Runtime,
                    elements: vec![AnnotationElement {
                        name: "kind".to_owned(),
                        value: AnnotationValue::Enum {
                            type_desc: "Lcom/example/Kind;".to_owned(),
                            const_name: "FAST".to_owned(),
                        },
                    }],
                }],
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![IrMethod {
                access_flags: 0x0009,
                name: "call".to_owned(),
                descriptor: "(I)V".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: vec![RawAnnotation {
                    descriptor: "Lcom/example/Tag;".to_owned(),
                    visibility: AnnotationVisibility::Runtime,
                    elements: Vec::new(),
                }],
                annotation_default: None,
                parameter_annotations: vec![vec![RawAnnotation {
                    descriptor: "Lcom/example/ParamTag;".to_owned(),
                    visibility: AnnotationVisibility::Runtime,
                    elements: Vec::new(),
                }]],
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: Vec::new(),
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Int],
                ins_size: 1,
            }],
        };

        let prog = IrProgram { classes: vec![cls] };
        let dex = &emit_dex_files(&prog, PartitionLimits::default()).unwrap()[0];

        let class_defs_off = u32::from_le_bytes(dex[100..104].try_into().unwrap()) as usize;
        let annotations_off =
            u32::from_le_bytes(dex[class_defs_off + 20..class_defs_off + 24].try_into().unwrap());
        assert_ne!(annotations_off, 0);
        assert_eq!(annotations_off % 4, 0);

        let map_off = u32::from_le_bytes(dex[52..56].try_into().unwrap()) as usize;
        let map_len = u32::from_le_bytes(dex[map_off..map_off + 4].try_into().unwrap()) as usize;
        let mut type_codes = Vec::new();
        for i in 0..map_len {
            let base = map_off + 4 + i * 12;
            let code = u16::from_le_bytes(dex[base..base + 2].try_into().unwrap());
            let item_off = u32::from_le_bytes(dex[base + 8..base + 12].try_into().unwrap());
            if matches!(code, 0x1002 | 0x1003 | 0x2006) {
                assert_eq!(item_off % 4, 0, "map item 0x{code:04x} must be 4-byte aligned");
            }
            type_codes.push(code);
        }
        assert!(type_codes.contains(&0x1002));
        assert!(type_codes.contains(&0x1003));
        assert!(type_codes.contains(&0x2004));
        assert!(type_codes.contains(&0x2006));

        let mut adler = Adler32::new();
        adler.write_slice(&dex[12..]);
        assert_eq!(
            u32::from_le_bytes(dex[8..12].try_into().unwrap()),
            adler.checksum()
        );
    }

    #[test]
    fn single_letter_root_package_class_uses_class_descriptor_not_primitive() {
        use r8x_ir::IrField;

        let cls = IrClass {
            access_flags: 0x0011,
            name: "C".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: vec![IrField {
                access_flags: 0x0019,
                name: "INSTANCE".to_owned(),
                descriptor: "LC;".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![IrMethod {
                access_flags: 0x0001,
                name: "<init>".to_owned(),
                descriptor: "()V".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: Vec::new(),
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("LC;".to_owned())],
                ins_size: 1,
            }],
        };

        let prog = IrProgram { classes: vec![cls] };
        let dex = &emit_dex_files(&prog, PartitionLimits::default()).unwrap()[0];

        let read_u32 = |off: usize| u32::from_le_bytes(dex[off..off + 4].try_into().unwrap()) as usize;
        let read_u16 = |off: usize| u16::from_le_bytes(dex[off..off + 2].try_into().unwrap()) as usize;

        let str_ids_size = read_u32(56);
        let str_ids_off = read_u32(60);
        let mut strings = Vec::with_capacity(str_ids_size);
        for i in 0..str_ids_size {
            let mut pos = read_u32(str_ids_off + i * 4);
            // Skip uleb128 utf16 length.
            while dex[pos] & 0x80 != 0 {
                pos += 1;
            }
            pos += 1;
            let end = pos + dex[pos..].iter().position(|&b| b == 0).unwrap();
            strings.push(std::str::from_utf8(&dex[pos..end]).unwrap().to_owned());
        }

        let type_ids_size = read_u32(64);
        let type_ids_off = read_u32(68);
        let type_strs: Vec<String> = (0..type_ids_size)
            .map(|i| strings[read_u32(type_ids_off + i * 4)].clone())
            .collect();
        assert!(type_strs.iter().any(|s| s == "LC;"), "types={type_strs:?}");
        assert!(
            !type_strs.iter().any(|s| s == "C"),
            "primitive descriptor 'C' must not appear in {type_strs:?}"
        );

        let field_ids_off = read_u32(84);
        let f_class_idx = read_u16(field_ids_off);
        let f_type_idx = read_u16(field_ids_off + 2);
        assert_eq!(type_strs[f_class_idx], "LC;");
        assert_eq!(type_strs[f_type_idx], "LC;");

        let class_defs_off = read_u32(100);
        let c_idx = read_u32(class_defs_off);
        assert_eq!(type_strs[c_idx], "LC;");
    }

    #[test]
    fn dex_method_access_flags_preserves_native_synchronized_and_maps_declared_synchronized() {
        let non_native_sync = dex_method_access_flags(0x0021, "work");
        assert_eq!(non_native_sync, 0x20001);
        assert_eq!(non_native_sync & 0x0020, 0);
        assert_ne!(non_native_sync & DEX_ACC_DECLARED_SYNCHRONIZED, 0);

        let native_sync = dex_method_access_flags(0x0129, "nativeWork");
        assert_eq!(native_sync, 0x0129);
        assert_ne!(native_sync & 0x0020, 0);
        assert_eq!(native_sync & DEX_ACC_DECLARED_SYNCHRONIZED, 0);
    }

    #[test]
    fn pc2pc_shares_single_debug_info_item_and_records_exact_pc_spans() {
        use r8x_ir::{BasicBlock, BlockId, IrMethod, IrType, Stmt, Terminator, ValueId};

        let m1 = IrMethod {
            access_flags: 0x0009,
            name: "first".to_owned(),
            descriptor: "()I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: vec![Stmt {
                    line: Some(17),
                    insn: IrInsn::ConstInt {
                        dst: ValueId(0),
                        value: 7,
                    },
                }],
                terminator: Terminator::Return(Some(ValueId(0)), Some(18)),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int],
            ins_size: 0,
        };
        let m2 = IrMethod {
            access_flags: 0x0009,
            name: "second".to_owned(),
            descriptor: "()I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: vec![Stmt {
                    line: Some(99),
                    insn: IrInsn::ConstInt {
                        dst: ValueId(0),
                        value: 3,
                    },
                }],
                terminator: Terminator::Return(Some(ValueId(0)), Some(99)),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int],
            ins_size: 0,
        };

        let cls = IrClass {
            access_flags: 0x0001,
            name: "a".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: Some("SourceFile".to_owned()),
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![m1, m2],
        };

        let prog = IrProgram { classes: vec![cls] };
        let (dex_files, pc2pc_maps) =
            emit_dex_files_with_pc2pc(&prog, PartitionLimits::default(), true).unwrap();
        let dex = &dex_files[0];

        let map_off = u32::from_le_bytes(dex[52..56].try_into().unwrap()) as usize;
        let map_len = u32::from_le_bytes(dex[map_off..map_off + 4].try_into().unwrap()) as usize;
        let mut dbg_count = 0u32;
        for i in 0..map_len {
            let base = map_off + 4 + i * 12;
            let code = u16::from_le_bytes(dex[base..base + 2].try_into().unwrap());
            let size = u32::from_le_bytes(dex[base + 4..base + 8].try_into().unwrap());
            if code == 0x2003 {
                dbg_count = size;
            }
        }
        assert_eq!(dbg_count, 1, "both 0-arg methods should share 1 pc2pc debug_info_item");
        assert_eq!(pc2pc_maps.len(), 2);
        assert_eq!(pc2pc_maps[0], (0, 0, vec![(1, 1, 17), (2, 2, 18)]));
        assert_eq!(pc2pc_maps[1], (0, 1, vec![(1, 2, 99)]));
    }

    #[test]
    fn pc2pc_cutoff_falls_back_to_exact_debug_info_for_huge_outlier() {
        let mk_small = |name: &str, val: i32| IrMethod {
            access_flags: 0x0009,
            name: name.to_owned(),
            descriptor: "()I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: vec![Stmt {
                    line: Some(10 + val as u32),
                    insn: IrInsn::ConstInt {
                        dst: ValueId(0),
                        value: val,
                    },
                }],
                terminator: Terminator::Return(Some(ValueId(0)), Some(11 + val as u32)),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int],
            ins_size: 0,
        };

        // Outlier method: 120 instructions (last_pc > 119) -> single method pc2pc extension would cost
        // ~120 bytes just to save one ~6-byte normal debug table, so cost model excludes it from pc2pc.
        let mut huge_insns = Vec::new();
        let mut huge_types = vec![IrType::Int];
        huge_insns.push(Stmt {
            line: Some(500),
            insn: IrInsn::ConstInt {
                dst: ValueId(0),
                value: 1,
            },
        });
        for i in 1..120 {
            huge_types.push(IrType::Int);
            huge_insns.push(Stmt {
                line: None,
                insn: IrInsn::ConstInt {
                    dst: ValueId(i as u32),
                    value: i + 1000,
                },
            });
        }
        let m_huge = IrMethod {
            access_flags: 0x0009,
            name: "hugeOutlier".to_owned(),
            descriptor: "()I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: huge_insns,
                terminator: Terminator::Return(Some(ValueId(119)), Some(501)),
                catch_handlers: Vec::new(),
            }],
            value_types: huge_types,
            ins_size: 0,
        };

        let cls = IrClass {
            access_flags: 0x0001,
            name: "a".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: Some("SourceFile".to_owned()),
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![mk_small("s1", 10), mk_small("s2", 11), m_huge],
        };

        let prog = IrProgram { classes: vec![cls] };
        let (dex_files, pc2pc_maps) =
            emit_dex_files_with_pc2pc(&prog, PartitionLimits::default(), true).unwrap();
        let dex = &dex_files[0];
        let map_off = u32::from_le_bytes(dex[52..56].try_into().unwrap()) as usize;
        let map_len = u32::from_le_bytes(dex[map_off..map_off + 4].try_into().unwrap()) as usize;
        let mut dbg_count = 0u32;
        for i in 0..map_len {
            let base = map_off + 4 + i * 12;
            let code = u16::from_le_bytes(dex[base..base + 2].try_into().unwrap());
            let size = u32::from_le_bytes(dex[base + 4..base + 8].try_into().unwrap());
            if code == 0x2003 {
                dbg_count = size;
            }
        }
        assert_eq!(dbg_count, 2, "expected 1 shared pc2pc table + 1 exact outlier table");
        assert_eq!(pc2pc_maps.len(), 2, "only the 2 small methods should use pc2pc spans");
        assert_eq!(pc2pc_maps[0].1, 0);
        assert_eq!(pc2pc_maps[1].1, 1);
    }

    #[test]
    fn deduplicates_identical_code_items_in_dex() {
        let mk_m = |name: &str| IrMethod {
            access_flags: 0x0009,
            name: name.to_owned(),
            descriptor: "()I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: vec![Stmt {
                    line: Some(10),
                    insn: IrInsn::ConstInt {
                        dst: ValueId(0),
                        value: 42,
                    },
                }],
                terminator: Terminator::Return(Some(ValueId(0)), Some(10)),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int],
            ins_size: 0,
        };
        let cls = IrClass {
            access_flags: 0x0001,
            name: "p/Dup".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![mk_m("first"), mk_m("second")],
        };

        let prog = IrProgram { classes: vec![cls] };
        let (dex_files, _) =
            emit_dex_files_with_pc2pc(&prog, PartitionLimits::default(), true).unwrap();
        let dex = &dex_files[0];

        let map_off = u32::from_le_bytes(dex[52..56].try_into().unwrap()) as usize;
        let map_len = u32::from_le_bytes(dex[map_off..map_off + 4].try_into().unwrap()) as usize;
        let mut code_count = 0u32;
        for i in 0..map_len {
            let base = map_off + 4 + i * 12;
            let code = u16::from_le_bytes(dex[base..base + 2].try_into().unwrap());
            let size = u32::from_le_bytes(dex[base + 4..base + 8].try_into().unwrap());
            if code == 0x2001 {
                code_count = size;
            }
        }
        assert_eq!(code_count, 1, "two identical code_items must deduplicate to 1");
    }
}
