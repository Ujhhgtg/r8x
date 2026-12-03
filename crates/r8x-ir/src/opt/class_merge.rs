//! Vertical (single-subclass) and Horizontal (static-only & leaf-sibling) class merging.

use super::{
    ACC_ABSTRACT, ACC_ANNOTATION, ACC_FINAL, ACC_INTERFACE, ACC_NATIVE, ACC_PRIVATE, ACC_PROTECTED,
    ACC_PUBLIC, ACC_STATIC, ACC_SYNCHRONIZED, ACC_SYNTHETIC, alloc_ir_val, count_value_defs,
    descriptor_to_internal_opt, insn_def_mut_helper, package_of, rewrite_block_targets,
    visit_insn_uses_mut, visit_term_uses_mut,
};
use crate::ir::{
    AnnotationValue, BasicBlock, BlockId, DexInvokeKind, ExternalHierarchy, IrClass, IrField,
    IrInsn, IrMethod, IrProgram, IrType, RegKind, Stmt, Terminator, ValueId,
    parse_method_descriptor,
};
use crate::obfuscate::{rewrite_generic_signature, rewrite_method_desc, rewrite_type_desc};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeMap, VecDeque};

const ACC_ENUM: u16 = 0x4000;
const MAX_VERTICAL_ROUNDS: usize = 2;
const MAX_STATIC_GROUP_CLASSES: usize = 128;
const MAX_STATIC_GROUP_METHODS: usize = 1024;
const MAX_HORIZ_GROUP_CLASSES: usize = 32;
const MAX_HORIZ_GROUP_METHOD_INSNS: usize = 600;
const MAX_HORIZ_GROUP_METHOD_CATCHES: usize = 6;

#[inline]
fn erased_desc(desc: &str) -> &str {
    if desc.starts_with('L') || desc.starts_with('[') {
        "Ljava/lang/Object;"
    } else {
        desc
    }
}

#[inline]
fn record_desc_class(desc: &str, out: &mut FxHashSet<String>) {
    if let Some(internal) = descriptor_to_internal_opt(desc.trim_start_matches('[')) {
        out.insert(internal.to_owned());
    }
}

fn record_method_sig_classes(desc: &str, out: &mut FxHashSet<String>) {
    if !desc.as_bytes().contains(&b'L') {
        return;
    }
    crate::ir::for_each_method_descriptor_type(desc, |ty| {
        record_desc_class(ty, out);
    });
}

struct AccessLookup<'a> {
    program: &'a IrProgram,
    cls_idx: FxHashMap<&'a str, usize>,
}

impl<'a> AccessLookup<'a> {
    fn build(program: &'a IrProgram) -> Self {
        let cls_idx: FxHashMap<&'a str, usize> = program
            .classes
            .iter()
            .enumerate()
            .map(|(i, c)| (c.name.as_str(), i))
            .collect();
        Self { program, cls_idx }
    }

    #[inline]
    fn cls_flags(&self, name: &str) -> Option<u16> {
        self.cls_idx
            .get(name)
            .map(|&i| self.program.classes[i].access_flags)
    }

    fn member_flags(&self, owner: &str, name: &str, descriptor: &str) -> Option<u16> {
        let mut cur = Some(owner);
        for _ in 0..64 {
            let Some(c) = cur else { break };
            let Some(&ci) = self.cls_idx.get(c) else { break };
            let cls = &self.program.classes[ci];
            if let Some(f) = cls
                .fields
                .iter()
                .find(|f| f.name == name && f.descriptor == descriptor)
            {
                return Some(f.access_flags);
            }
            if let Some(m) = cls
                .methods
                .iter()
                .find(|m| m.name == name && m.descriptor == descriptor)
            {
                return Some(m.access_flags);
            }
            cur = cls.super_name.as_deref();
        }
        None
    }

    fn cls_references_non_public(&self, cls: &IrClass, ext: &ExternalHierarchy) -> bool {
        let is_cls_non_pub = |c: &str| -> bool {
            if c == cls.name {
                return false;
            }
            if let Some(cf) = self.cls_flags(c) {
                (cf & ACC_PUBLIC) == 0
            } else if let Some(info) = ext.classes.get(c) {
                (info.access_flags & ACC_PUBLIC) == 0
            } else {
                false
            }
        };
        let check_desc = |desc: &str| -> bool {
            descriptor_to_internal_opt(desc.trim_start_matches('['))
                .is_some_and(is_cls_non_pub)
        };
        if let Some(sup) = &cls.super_name
            && is_cls_non_pub(sup)
        {
            return true;
        }
        if cls.interfaces.iter().any(|iface| is_cls_non_pub(iface)) {
            return true;
        }
        if cls.fields.iter().any(|f| check_desc(&f.descriptor)) {
            return true;
        }
        for m in &cls.methods {
            if let Some((params, ret)) = parse_method_descriptor(&m.descriptor)
                && (params.into_iter().any(check_desc) || check_desc(ret))
            {
                return true;
            }
            if self.method_references_non_public(&cls.name, m, ext) {
                return true;
            }
        }
        false
    }

    fn method_references_non_public(
        &self,
        self_name: &str,
        m: &IrMethod,
        ext: &ExternalHierarchy,
    ) -> bool {
        let is_cls_non_pub = |c: &str| -> bool {
            if c == self_name {
                return false;
            }
            if let Some(cf) = self.cls_flags(c) {
                (cf & ACC_PUBLIC) == 0
            } else if let Some(info) = ext.classes.get(c) {
                (info.access_flags & ACC_PUBLIC) == 0
            } else {
                false
            }
        };
        let check_desc = |desc: &str| -> bool {
            descriptor_to_internal_opt(desc.trim_start_matches('['))
                .is_some_and(is_cls_non_pub)
        };

        for blk in &m.blocks {
            for ch in &blk.catch_handlers {
                if let Some(ct) = &ch.catch_type
                    && is_cls_non_pub(ct)
                {
                    return true;
                }
            }
            for stmt in &blk.insns {
                match &stmt.insn {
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
                    } => {
                        if check_desc(descriptor) {
                            return true;
                        }
                    }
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
                    }
                    | IrInsn::Invoke {
                        owner,
                        name,
                        descriptor,
                        ..
                    } => {
                        if owner != self_name {
                            if is_cls_non_pub(owner) {
                                return true;
                            }
                            if let Some(mf) = self.member_flags(owner, name, descriptor)
                                && (mf & ACC_PUBLIC) == 0
                            {
                                return true;
                            }
                            if let Some(info) = ext.classes.get(owner) {
                                let mf_opt = info
                                    .methods
                                    .get(&(name.clone(), descriptor.clone()))
                                    .or_else(|| info.fields.get(&(name.clone(), descriptor.clone())));
                                if let Some(&mf) = mf_opt
                                    && (mf & ACC_PUBLIC) == 0
                                {
                                    return true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        false
    }
}

fn splice_method_body<F>(
    target_blocks: &mut Vec<BasicBlock>,
    target_types: &mut Vec<IrType>,
    switch_id_cases: &mut Vec<(i32, BlockId)>,
    case_id: i32,
    member_cls: &IrClass,
    group_name: &str,
    group_ty: &IrType,
    src_method: &IrMethod,
    shared_param_by_slot: &FxHashMap<u16, ValueId>,
    mut rewrite_custom: F,
) where
    F: FnMut(&IrInsn, &dyn Fn(ValueId) -> ValueId, &mut Vec<IrType>, &mut Vec<IrInsn>) -> bool,
{
    let mem_desc = format!("L{};", member_cls.name);
    let val_base = target_types.len() as u32;
    target_types.extend(src_method.value_types.iter().map(|t| match t {
        IrType::Ref(d) if d == &mem_desc => group_ty.clone(),
        other => other.clone(),
    }));
    let remap_v = |v: ValueId| ValueId(v.0 + val_base);

    let entry_id = src_method.blocks[0].id;
    let entry_is_loop_target = src_method
        .blocks
        .iter()
        .any(|b| b.terminator.successors().contains(&entry_id));

    let mut bb_base = target_blocks.len() as u32;
    let case_entry_id = BlockId(bb_base);
    if entry_is_loop_target {
        bb_base += 1;
    }
    let mut bb_map = FxHashMap::default();
    for (bi, b) in src_method.blocks.iter().enumerate() {
        bb_map.insert(b.id, BlockId(bb_base + bi as u32));
    }
    switch_id_cases.push((case_id, case_entry_id));

    let _ = group_name;
    let mut param_copies = Vec::new();
    for (bi, cblk) in src_method.blocks.iter().enumerate() {
        let mut insns = Vec::with_capacity(cblk.insns.len());
        for stmt in &cblk.insns {
            match &stmt.insn {
                IrInsn::Param {
                    dst,
                    slot_offset,
                    ty,
                } => {
                    if let Some(&shared_v) = shared_param_by_slot.get(slot_offset) {
                        let cp = Stmt {
                            line: stmt.line,
                            insn: IrInsn::Copy {
                                dst: remap_v(*dst),
                                src: shared_v,
                                kind: ty.reg_kind(),
                            },
                        };
                        if bi == 0 && entry_is_loop_target {
                            param_copies.push(cp);
                        } else {
                            insns.push(cp);
                        }
                    }
                }
                other => {
                    let mut out_custom = Vec::new();
                    if rewrite_custom(other, &remap_v, target_types, &mut out_custom) {
                        for insn in out_custom {
                            insns.push(Stmt {
                                line: stmt.line,
                                insn,
                            });
                        }
                    } else {
                        let mut cloned = other.clone();
                        if let Some(d) = insn_def_mut_helper(&mut cloned) {
                            *d = remap_v(*d);
                        }
                        visit_insn_uses_mut(&mut cloned, |v| *v = remap_v(*v));
                        insns.push(Stmt {
                            line: stmt.line,
                            insn: cloned,
                        });
                    }
                }
            }
        }
        if bi == 0 && entry_is_loop_target {
            target_blocks.push(BasicBlock {
                id: case_entry_id,
                insns: param_copies,
                terminator: Terminator::Goto(bb_map[&entry_id]),
                catch_handlers: Vec::new(),
            });
            param_copies = Vec::new();
        }
        let mut term = cblk.terminator.clone();
        visit_term_uses_mut(&mut term, |v| *v = remap_v(*v));
        rewrite_block_targets(&mut term, &bb_map);
        let catch_handlers = cblk
            .catch_handlers
            .iter()
            .map(|ch| {
                let mut ch2 = ch.clone();
                if let Some(&nb) = bb_map.get(&ch2.target_bb) {
                    ch2.target_bb = nb;
                }
                ch2
            })
            .collect();
        target_blocks.push(BasicBlock {
            id: bb_map[&cblk.id],
            insns,
            terminator: term,
            catch_handlers,
        });
    }
}

// ============================================================================
// Part A: Vertical Class Merging (`Super` -> single `Sub`)
// ============================================================================

/// Merge eligible single-implementation interfaces and single-subclass superclasses into their sole target.
pub fn vertical_class_merge(program: &mut IrProgram, ext: &ExternalHierarchy) {
    for _round in 0..MAX_VERTICAL_ROUNDS {
        let merged_ifaces = run_vertical_interface_round(program, ext);
        let merged_classes = run_vertical_round(program);
        if !merged_ifaces && !merged_classes {
            break;
        }
    }
}

fn record_ann_value_classes(val: &AnnotationValue, out: &mut FxHashSet<String>) {
    match val {
        AnnotationValue::Class(desc) => record_desc_class(desc, out),
        AnnotationValue::Enum { type_desc, .. } => record_desc_class(type_desc, out),
        AnnotationValue::Method {
            owner, descriptor, ..
        } => {
            out.insert(owner.clone());
            record_method_sig_classes(descriptor, out);
        }
        AnnotationValue::Annotation(ann) => {
            record_desc_class(&ann.descriptor, out);
            for el in &ann.elements {
                record_ann_value_classes(&el.value, out);
            }
        }
        AnnotationValue::Array(vals) => {
            for v in vals {
                record_ann_value_classes(v, out);
            }
        }
        _ => {}
    }
}

fn record_anns_classes(anns: &[crate::ir::RawAnnotation], out: &mut FxHashSet<String>) {
    for ann in anns {
        record_desc_class(&ann.descriptor, out);
        for el in &ann.elements {
            record_ann_value_classes(&el.value, out);
        }
    }
}

#[inline]
fn is_object_virtual_method(name: &str, desc: &str) -> bool {
    matches!(
        (name, desc),
        ("toString", "()Ljava/lang/String;")
            | ("hashCode", "()I")
            | ("equals", "(Ljava/lang/Object;)Z")
            | ("clone", "()Ljava/lang/Object;")
            | ("finalize", "()V")
            | ("wait", "()V")
            | ("wait", "(J)V")
            | ("wait", "(JI)V")
            | ("notify", "()V")
            | ("notifyAll", "()V")
            | ("getClass", "()Ljava/lang/Class;")
    )
}

fn superclass_chain_declares_non_static_method(
    start_cls_idx: usize,
    include_start: bool,
    name: &str,
    descriptor: &str,
    program: &IrProgram,
    name_to_idx: &FxHashMap<&str, usize>,
    ext: &ExternalHierarchy,
) -> bool {
    let mut cur = if include_start {
        Some(program.classes[start_cls_idx].name.as_str())
    } else {
        program.classes[start_cls_idx].super_name.as_deref()
    };
    let mut seen: FxHashSet<&str> = FxHashSet::default();
    while let Some(cname) = cur {
        if !seen.insert(cname) {
            break;
        }
        if let Some(&ci) = name_to_idx.get(cname) {
            let cls = &program.classes[ci];
            if cls.methods.iter().any(|m| {
                m.name == name
                    && m.descriptor == descriptor
                    && (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) == 0
            }) {
                return true;
            }
            cur = cls.super_name.as_deref();
        } else if let Some(info) = ext.classes.get(cname) {
            if info
                .methods
                .get(&(name.to_owned(), descriptor.to_owned()))
                .is_some_and(|&f| (f & (ACC_STATIC | ACC_PRIVATE)) == 0)
            {
                return true;
            }
            cur = info.super_name.as_deref();
        } else {
            break;
        }
    }
    false
}

fn build_class_ancestors_descendants(
    program: &IrProgram,
    name_to_idx: &FxHashMap<&str, usize>,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = program.classes.len();
    let mut parents: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ci, cls) in program.classes.iter().enumerate() {
        if let Some(sup) = &cls.super_name
            && let Some(&si) = name_to_idx.get(sup.as_str())
        {
            parents[ci].push(si);
            children[si].push(ci);
        }
        for iface in &cls.interfaces {
            if let Some(&ii) = name_to_idx.get(iface.as_str()) {
                parents[ci].push(ii);
                children[ii].push(ci);
            }
        }
    }
    let bfs = |start: usize, adj: &[Vec<usize>]| -> Vec<usize> {
        let mut out = Vec::new();
        let mut seen: FxHashSet<usize> = FxHashSet::default();
        seen.insert(start);
        let mut q = VecDeque::from([start]);
        while let Some(cur) = q.pop_front() {
            for &nxt in &adj[cur] {
                if seen.insert(nxt) {
                    out.push(nxt);
                    q.push_back(nxt);
                }
            }
        }
        out
    };
    let (ancs, descs) = rayon::join(
        || (0..n).into_par_iter().map(|ci| bfs(ci, &parents)).collect(),
        || (0..n).into_par_iter().map(|ci| bfs(ci, &children)).collect(),
    );
    (ancs, descs)
}

fn run_vertical_interface_round(program: &mut IrProgram, ext: &ExternalHierarchy) -> bool {
    let n = program.classes.len();
    if n < 2 {
        return false;
    }
    let name_to_idx: FxHashMap<&str, usize> = program
        .classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.as_str(), i))
        .collect();

    let mut direct_iface_impls: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ci, cls) in program.classes.iter().enumerate() {
        for iface in &cls.interfaces {
            if let Some(&ii) = name_to_idx.get(iface.as_str())
                && !direct_iface_impls[ii].contains(&ci)
            {
                direct_iface_impls[ii].push(ci);
            }
        }
    }

    let blocked_global: FxHashSet<String> = program
        .classes
        .par_iter()
        .fold(
            || FxHashSet::<String>::default(),
            |mut blocked, cls| {
                if let Some(sup) = &cls.super_name {
                    blocked.insert(sup.clone());
                }
                record_anns_classes(&cls.annotations, &mut blocked);
                let is_kept_cls = cls
                    .keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME);
                if is_kept_cls {
                    for f in &cls.fields {
                        record_desc_class(&f.descriptor, &mut blocked);
                    }
                    for m in &cls.methods {
                        record_method_sig_classes(&m.descriptor, &mut blocked);
                    }
                }
                for f in &cls.fields {
                    record_anns_classes(&f.annotations, &mut blocked);
                    if f.descriptor.starts_with('[')
                        || f.keep_flags
                            .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
                    {
                        record_desc_class(&f.descriptor, &mut blocked);
                    }
                }
                for m in &cls.methods {
                    record_anns_classes(&m.annotations, &mut blocked);
                    for p_anns in &m.parameter_annotations {
                        record_anns_classes(p_anns, &mut blocked);
                    }
                    if let Some(def_v) = &m.annotation_default {
                        record_ann_value_classes(def_v, &mut blocked);
                    }
                    if m.descriptor.contains('[')
                        || m.keep_flags
                            .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
                    {
                        record_method_sig_classes(&m.descriptor, &mut blocked);
                    }
                    for blk in &m.blocks {
                        for ch in &blk.catch_handlers {
                            if let Some(ct) = &ch.catch_type {
                                blocked.insert(ct.clone());
                            }
                        }
                        for stmt in &blk.insns {
                            match &stmt.insn {
                                IrInsn::ConstClass { descriptor, .. }
                                | IrInsn::NewArray {
                                    array_desc: descriptor,
                                    ..
                                } => record_desc_class(descriptor, &mut blocked),
                                IrInsn::CheckCast {
                                    type_desc: descriptor,
                                    ..
                                }
                                | IrInsn::InstanceOf {
                                    type_desc: descriptor,
                                    ..
                                } if descriptor.starts_with('[') => {
                                    record_desc_class(descriptor, &mut blocked);
                                }
                                IrInsn::Invoke {
                                    kind: DexInvokeKind::Super,
                                    owner,
                                    ..
                                } => {
                                    blocked.insert(owner.clone());
                                }
                                _ => {}
                            }
                        }
                    }
                }
                blocked
            },
        )
        .reduce(
            || FxHashSet::default(),
            |mut b1, b2| {
                b1.extend(b2);
                b1
            },
        );

    let access = AccessLookup::build(program);
    let single_target_of: FxHashMap<&str, usize> = (0..n)
        .filter_map(|ii| {
            let iface = &program.classes[ii];
            if (iface.access_flags & ACC_INTERFACE) != 0 && direct_iface_impls[ii].len() == 1 {
                Some((iface.name.as_str(), direct_iface_impls[ii][0]))
            } else {
                None
            }
        })
        .collect();

    let extra_blocked: FxHashSet<String> = program
        .classes
        .par_iter()
        .fold(
            || FxHashSet::<String>::default(),
            |mut bad, cls| {
                for m in &cls.methods {
                    for blk in &m.blocks {
                        for stmt in &blk.insns {
                            match &stmt.insn {
                                IrInsn::Invoke {
                                    kind,
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                } => {
                                    if let Some(&tgt_idx) = single_target_of.get(owner.as_str()) {
                                        let iface_cls = &program.classes[name_to_idx[owner.as_str()]];
                                        let tgt_cls = &program.classes[tgt_idx];
                                        if package_of(owner) != package_of(&tgt_cls.name)
                                            && cls.name != tgt_cls.name
                                            && access
                                                .member_flags(owner, name, descriptor)
                                                .is_some_and(|mf| (mf & ACC_PUBLIC) == 0)
                                        {
                                            bad.insert(owner.clone());
                                        }
                                        // If interface call targets an inherited super-interface method
                                        // and target is a non-interface class that doesn't declare it
                                        // in its class superclass chain, skip to keep dispatch clean.
                                        if *kind == DexInvokeKind::Interface
                                            && (tgt_cls.access_flags & ACC_INTERFACE) == 0
                                            && !is_object_virtual_method(name, descriptor)
                                        {
                                            let in_iface = iface_cls.methods.iter().any(|im| {
                                                im.name == *name
                                                    && im.descriptor == *descriptor
                                                    && (im.access_flags & (ACC_STATIC | ACC_PRIVATE))
                                                        == 0
                                            });
                                            let in_tgt_or_super =
                                                superclass_chain_declares_non_static_method(
                                                    tgt_idx,
                                                    true,
                                                    name,
                                                    descriptor,
                                                    program,
                                                    &name_to_idx,
                                                    ext,
                                                );
                                            if !in_iface && !in_tgt_or_super {
                                                bad.insert(owner.clone());
                                            }
                                        }
                                    }
                                }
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
                                } => {
                                    if let Some(&tgt_idx) = single_target_of.get(owner.as_str()) {
                                        let tgt_cls = &program.classes[tgt_idx];
                                        if package_of(owner) != package_of(&tgt_cls.name)
                                            && cls.name != tgt_cls.name
                                            && access
                                                .member_flags(owner, name, descriptor)
                                                .is_some_and(|mf| (mf & ACC_PUBLIC) == 0)
                                        {
                                            bad.insert(owner.clone());
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                bad
            },
        )
        .reduce(
            || FxHashSet::default(),
            |mut a, b| {
                a.extend(b);
                a
            },
        );

    let mut eligible_pairs: Vec<(usize, usize)> = Vec::new();
    for ii in 0..n {
        if direct_iface_impls[ii].len() != 1 {
            continue;
        }
        let target_idx = direct_iface_impls[ii][0];
        if ii == target_idx {
            continue;
        }
        let iface = &program.classes[ii];
        let target = &program.classes[target_idx];
        if (iface.access_flags & ACC_INTERFACE) == 0
            || (iface.access_flags & ACC_ANNOTATION) != 0
            || (target.access_flags & ACC_ANNOTATION) != 0
            || iface
                .keep_flags
                .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            || !iface.annotations.is_empty()
            || blocked_global.contains(&iface.name)
            || extra_blocked.contains(&iface.name)
            || iface.fields.iter().any(|f| {
                f.keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            })
            || iface.methods.iter().any(|m| {
                m.name == "<clinit>"
                    || m.keep_flags
                        .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
                    || (m.access_flags & ACC_NATIVE) != 0
                    || ((m.access_flags & ACC_STATIC) != 0 && (m.access_flags & ACC_SYNCHRONIZED) != 0)
                    || ((m.access_flags & ACC_ABSTRACT) == 0
                        && !m.keep_flags.contains(KeepFlags::REACHABLE))
            })
        {
            continue;
        }

        let target_is_class = (target.access_flags & ACC_INTERFACE) == 0;
        if target_is_class {
            let has_statics = !iface.fields.is_empty()
                || iface
                    .methods
                    .iter()
                    .any(|m| (m.access_flags & ACC_STATIC) != 0);
            if has_statics && target.methods.iter().any(|m| m.name == "<clinit>") {
                continue;
            }
            let target_is_concrete = (target.access_flags & ACC_ABSTRACT) == 0;
            let mut dispatch_conflict = false;
            for m in &iface.methods {
                let is_default = (m.access_flags & (ACC_ABSTRACT | ACC_STATIC | ACC_PRIVATE)) == 0;
                if is_default
                    && superclass_chain_declares_non_static_method(
                        target_idx,
                        false,
                        &m.name,
                        &m.descriptor,
                        program,
                        &name_to_idx,
                        ext,
                    )
                {
                    dispatch_conflict = true;
                    break;
                }
                if target_is_concrete
                    && (m.access_flags & ACC_ABSTRACT) != 0
                    && !superclass_chain_declares_non_static_method(
                        target_idx,
                        true,
                        &m.name,
                        &m.descriptor,
                        program,
                        &name_to_idx,
                        ext,
                    )
                {
                    dispatch_conflict = true;
                    break;
                }
            }
            if dispatch_conflict {
                continue;
            }
        }

        if package_of(&iface.name) != package_of(&target.name) {
            if (iface.access_flags & ACC_PUBLIC) == 0 {
                continue;
            }
            if iface.methods.iter().any(|m| {
                (m.access_flags & ACC_ABSTRACT) == 0
                    && access.method_references_non_public(&iface.name, m, ext)
            }) {
                continue;
            }
            if (target.access_flags & ACC_PUBLIC) == 0
                && target
                    .keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            {
                continue;
            }
        }

        // Guard against PIN_NAME collisions between interface members and target members.
        let mut pin_collision = false;
        for f in &iface.fields {
            if f.keep_flags.contains(KeepFlags::PIN_NAME)
                && target
                    .fields
                    .iter()
                    .any(|tf| tf.name == f.name && tf.descriptor == f.descriptor)
            {
                pin_collision = true;
                break;
            }
        }
        for m in &iface.methods {
            if (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) != 0
                && m.keep_flags.contains(KeepFlags::PIN_NAME)
                && target
                    .methods
                    .iter()
                    .any(|tm| tm.name == m.name && tm.descriptor == m.descriptor)
            {
                pin_collision = true;
                break;
            }
        }
        if pin_collision {
            continue;
        }

        eligible_pairs.push((ii, target_idx));
    }

    if eligible_pairs.is_empty() {
        return false;
    }
    eligible_pairs.sort_by(|&(ia, _), &(ib, _)| program.classes[ia].name.cmp(&program.classes[ib].name));

    // Independent batch: no class is both a merged interface and a target in the same round,
    // and each target absorbs at most one interface per round.
    let iface_set: FxHashSet<usize> = eligible_pairs.iter().map(|&(ii, _)| ii).collect();
    let mut selected_pairs: Vec<(usize, usize)> = Vec::new();
    let mut used_targets: FxHashSet<usize> = FxHashSet::default();
    for (ii, tgt_idx) in eligible_pairs {
        if iface_set.contains(&tgt_idx) || !used_targets.insert(tgt_idx) {
            continue;
        }
        selected_pairs.push((ii, tgt_idx));
    }
    if selected_pairs.is_empty() {
        return false;
    }

    // Verify descriptor rewrites do not collide anywhere (or introduce accidental overrides).
    let candidate_class_map: FxHashMap<String, String> = selected_pairs
        .iter()
        .map(|&(ii, tgt)| {
            (
                program.classes[ii].name.clone(),
                program.classes[tgt].name.clone(),
            )
        })
        .collect();
    let mut colliding_ifaces: FxHashSet<String> = FxHashSet::default();

    for cls in &program.classes {
        if !check_no_descriptor_collision(cls, &candidate_class_map) {
            for &(ii, _) in &selected_pairs {
                let iname = &program.classes[ii].name;
                let idesc = format!("L{iname};");
                if cls.fields.iter().any(|f| f.descriptor.contains(&idesc))
                    || cls.methods.iter().any(|m| m.descriptor.contains(&idesc))
                {
                    colliding_ifaces.insert(iname.clone());
                }
            }
        }
    }

    // Check hierarchy accidental overrides and target-vs-iface member collisions after rewriting.
    let (ancestors, descendants) = build_class_ancestors_descendants(program, &name_to_idx);
    let (cls_meth_rewritten, cls_meth_orig): (Vec<FxHashSet<(&str, String)>>, Vec<FxHashSet<(&str, &str)>>) =
        program
            .classes
            .par_iter()
            .map(|cls| {
                let mut rew = FxHashSet::with_capacity_and_hasher(cls.methods.len(), Default::default());
                let mut orig = FxHashSet::with_capacity_and_hasher(cls.methods.len(), Default::default());
                for m in &cls.methods {
                    orig.insert((m.name.as_str(), m.descriptor.as_str()));
                    let rew_desc = if m.descriptor.as_bytes().contains(&b'L') {
                        rewrite_method_desc(&m.descriptor, &candidate_class_map)
                    } else {
                        m.descriptor.clone()
                    };
                    rew.insert((m.name.as_str(), rew_desc));
                }
                (rew, orig)
            })
            .unzip();
    let mapped_iface_descs: Vec<(&str, String)> = selected_pairs
        .iter()
        .map(|&(ii, _)| {
            let nm = program.classes[ii].name.as_str();
            (nm, format!("L{nm};"))
        })
        .collect();
    let extra_colliders: FxHashSet<String> = program
        .classes
        .par_iter()
        .enumerate()
        .fold(
            || FxHashSet::<String>::default(),
            |mut bad, (ci, cls)| {
                for m in &cls.methods {
                    let new_d = rewrite_method_desc(&m.descriptor, &candidate_class_map);
                    if new_d == m.descriptor {
                        continue;
                    }
                    let collides_h = ancestors[ci]
                        .iter()
                        .chain(descendants[ci].iter())
                        .any(|&other| {
                            cls_meth_rewritten[other].contains(&(m.name.as_str(), new_d.clone()))
                                && !cls_meth_orig[other]
                                    .contains(&(m.name.as_str(), m.descriptor.as_str()))
                        });
                    if collides_h {
                        for (nm, idesc) in &mapped_iface_descs {
                            if m.descriptor.contains(idesc.as_str()) {
                                bad.insert((*nm).to_owned());
                            }
                        }
                    }
                }
                bad
            },
        )
        .reduce(
            || FxHashSet::default(),
            |mut a, b| {
                a.extend(b);
                a
            },
        );
    colliding_ifaces.extend(extra_colliders);
    for &(ii, tgt_idx) in &selected_pairs {
        let iface = &program.classes[ii];
        let tgt = &program.classes[tgt_idx];
        let tgt_f_rew: FxHashSet<(&str, String)> = tgt
            .fields
            .iter()
            .map(|f| (f.name.as_str(), rewrite_type_desc(&f.descriptor, &candidate_class_map)))
            .collect();
        let mut iface_f_rew: FxHashSet<(&str, String)> = FxHashSet::default();
        for f in &iface.fields {
            let nd = rewrite_type_desc(&f.descriptor, &candidate_class_map);
            if !iface_f_rew.insert((f.name.as_str(), nd.clone())) {
                colliding_ifaces.insert(iface.name.clone());
                break;
            }
            if f.keep_flags.contains(KeepFlags::PIN_NAME)
                && tgt_f_rew.contains(&(f.name.as_str(), nd))
            {
                colliding_ifaces.insert(iface.name.clone());
                break;
            }
        }
        let tgt_m_rew: FxHashMap<(&str, String), &str> = tgt
            .methods
            .iter()
            .map(|m| {
                (
                    (
                        m.name.as_str(),
                        rewrite_method_desc(&m.descriptor, &candidate_class_map),
                    ),
                    m.descriptor.as_str(),
                )
            })
            .collect();
        for m in &iface.methods {
            let nd = rewrite_method_desc(&m.descriptor, &candidate_class_map);
            if let Some(&orig_tgt_d) = tgt_m_rew.get(&(m.name.as_str(), nd))
                && (orig_tgt_d != m.descriptor || m.keep_flags.contains(KeepFlags::PIN_NAME))
            {
                colliding_ifaces.insert(iface.name.clone());
                break;
            }
        }
    }

    selected_pairs.retain(|&(ii, _)| !colliding_ifaces.contains(&program.classes[ii].name));
    if selected_pairs.is_empty() {
        return false;
    }

    let mut class_remap: FxHashMap<String, String> = FxHashMap::default();
    let mut field_redirects: FxHashMap<(String, String, String), (String, String, String)> =
        FxHashMap::default();
    let mut method_redirects: FxHashMap<(String, String, String), (String, String, String)> =
        FxHashMap::default();
    let mut merged_iface_idxs: FxHashSet<usize> = FxHashSet::default();
    let mut target_is_non_interface: FxHashSet<String> = FxHashSet::default();

    struct IfacePairPlan {
        ii: usize,
        tgt_idx: usize,
        abs_in_super: Vec<bool>,
        hierarchy_m_sigs: FxHashSet<(String, String)>,
    }

    let mut pair_plans: Vec<IfacePairPlan> = Vec::with_capacity(selected_pairs.len());
    for &(ii, tgt_idx) in &selected_pairs {
        let tgt_is_class = (program.classes[tgt_idx].access_flags & ACC_INTERFACE) == 0;
        let abs_in_super: Vec<bool> = program.classes[ii]
            .methods
            .iter()
            .map(|m| {
                (m.access_flags & ACC_ABSTRACT) != 0
                    && tgt_is_class
                    && superclass_chain_declares_non_static_method(
                        tgt_idx,
                        false,
                        &m.name,
                        &m.descriptor,
                        program,
                        &name_to_idx,
                        ext,
                    )
            })
            .collect();
        let mut hierarchy_m_sigs: FxHashSet<(String, String)> = FxHashSet::default();
        for &oi in ancestors[tgt_idx]
            .iter()
            .chain(descendants[tgt_idx].iter())
        {
            for om in &program.classes[oi].methods {
                hierarchy_m_sigs.insert((
                    om.name.clone(),
                    rewrite_method_desc(&om.descriptor, &candidate_class_map),
                ));
            }
        }
        pair_plans.push(IfacePairPlan {
            ii,
            tgt_idx,
            abs_in_super,
            hierarchy_m_sigs,
        });
    }
    drop(cls_meth_rewritten);
    drop(cls_meth_orig);
    drop(single_target_of);
    drop(name_to_idx);

    for IfacePairPlan {
        ii,
        tgt_idx,
        abs_in_super,
        hierarchy_m_sigs,
    } in pair_plans
    {
        merged_iface_idxs.insert(ii);
        let iface_cls = program.classes[ii].clone();
        let tgt_name = program.classes[tgt_idx].name.clone();
        let tgt_is_class = (program.classes[tgt_idx].access_flags & ACC_INTERFACE) == 0;
        let tgt_is_abstract = (program.classes[tgt_idx].access_flags & ACC_ABSTRACT) != 0;
        class_remap.insert(iface_cls.name.clone(), tgt_name.clone());
        if tgt_is_class {
            target_is_non_interface.insert(tgt_name.clone());
        }

        // 1. Migrate fields from Iface into Target.
        let tgt = &mut program.classes[tgt_idx];
        crate::art_profile::merge_class_profile(&iface_cls, tgt, None);
        let mut f_seq = 0usize;
        for mut f in iface_cls.fields {
            let collides = tgt
                .fields
                .iter()
                .any(|tf| tf.name == f.name && tf.descriptor == f.descriptor);
            let orig_f_name = f.name.clone();
            if collides {
                f.name = loop {
                    let cand = format!("$r8x$vf${f_seq}${}", orig_f_name);
                    f_seq += 1;
                    if !tgt
                        .fields
                        .iter()
                        .any(|tf| tf.name == cand && tf.descriptor == f.descriptor)
                    {
                        break cand;
                    }
                };
            }
            if (f.access_flags & ACC_PRIVATE) == 0 {
                f.access_flags = (f.access_flags & !(ACC_PRIVATE | ACC_PROTECTED)) | ACC_PUBLIC;
            }
            field_redirects.insert(
                (iface_cls.name.clone(), orig_f_name, f.descriptor.clone()),
                (tgt_name.clone(), f.name.clone(), f.descriptor.clone()),
            );
            tgt.fields.push(f);
        }

        // 2. Migrate methods from Iface into Target.
        let mut m_seq = 0usize;
        for (mi, mut m) in iface_cls.methods.into_iter().enumerate() {
            let orig_m_name = m.name.clone();
            let orig_m_desc = m.descriptor.clone();
            let is_abs = (m.access_flags & ACC_ABSTRACT) != 0;
            let is_stat_or_priv = (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) != 0;

            if is_abs {
                let exists_in_tgt = tgt
                    .methods
                    .iter()
                    .any(|tm| tm.name == orig_m_name && tm.descriptor == orig_m_desc);
                if (!tgt_is_class || (tgt_is_abstract && !abs_in_super[mi])) && !exists_in_tgt {
                    m.access_flags = (m.access_flags & !(ACC_PRIVATE | ACC_PROTECTED)) | ACC_PUBLIC;
                    tgt.methods.push(m);
                }
                method_redirects.insert(
                    (iface_cls.name.clone(), orig_m_name.clone(), orig_m_desc.clone()),
                    (tgt_name.clone(), orig_m_name, orig_m_desc),
                );
                continue;
            }

            if is_stat_or_priv {
                let is_static = (m.access_flags & ACC_STATIC) != 0;
                let rew_desc = rewrite_method_desc(&m.descriptor, &candidate_class_map);
                let collides = tgt
                    .methods
                    .iter()
                    .any(|tm| tm.name == m.name && tm.descriptor == m.descriptor)
                    || (tgt_is_class
                        && is_static
                        && hierarchy_m_sigs.contains(&(m.name.clone(), rew_desc.clone())));
                if collides {
                    m.name = loop {
                        let cand = format!("$r8x$vm${m_seq}${}", orig_m_name);
                        m_seq += 1;
                        let used = tgt
                            .methods
                            .iter()
                            .any(|tm| tm.name == cand && tm.descriptor == m.descriptor)
                            || (tgt_is_class
                                && is_static
                                && hierarchy_m_sigs.contains(&(cand.clone(), rew_desc.clone())));
                        if !used {
                            break cand;
                        }
                    };
                }
                if is_static && (m.access_flags & ACC_PRIVATE) == 0 {
                    m.access_flags = (m.access_flags & !(ACC_PRIVATE | ACC_PROTECTED)) | ACC_PUBLIC;
                }
                method_redirects.insert(
                    (iface_cls.name.clone(), orig_m_name, orig_m_desc.clone()),
                    (tgt_name.clone(), m.name.clone(), orig_m_desc),
                );
                tgt.methods.push(m);
                continue;
            }

            // Default concrete interface method.
            let exists_in_tgt = tgt
                .methods
                .iter()
                .any(|tm| tm.name == orig_m_name && tm.descriptor == orig_m_desc);
            if !exists_in_tgt {
                m.access_flags = (m.access_flags & !(ACC_PRIVATE | ACC_PROTECTED)) | ACC_PUBLIC;
                tgt.methods.push(m);
            }
            method_redirects.insert(
                (iface_cls.name.clone(), orig_m_name.clone(), orig_m_desc.clone()),
                (tgt_name.clone(), orig_m_name, orig_m_desc),
            );
        }

        // 3. Update Target's interfaces & access flags.
        tgt.interfaces.retain(|itf| itf != &iface_cls.name);
        for sup_iface in iface_cls.interfaces {
            if sup_iface != tgt.name && !tgt.interfaces.contains(&sup_iface) {
                tgt.interfaces.push(sup_iface);
            }
        }
        if (iface_cls.access_flags & ACC_PUBLIC) != 0 {
            tgt.access_flags |= ACC_PUBLIC;
        }
    }

    // Drop merged interfaces.
    let mut kept_classes = Vec::with_capacity(program.classes.len() - merged_iface_idxs.len());
    for (ci, cls) in program.classes.drain(..).enumerate() {
        if !merged_iface_idxs.contains(&ci) {
            kept_classes.push(cls);
        }
    }
    program.classes = kept_classes;

    // Rewrite all references across remaining program classes in parallel.
    program.classes.par_iter_mut().for_each(|cls| {
        if let Some(sup) = &mut cls.super_name
            && let Some(new_sup) = class_remap.get(sup.as_str())
        {
            *sup = new_sup.clone();
        }
        if !cls.interfaces.is_empty() {
            let mut new_ifaces = Vec::with_capacity(cls.interfaces.len());
            for iface in cls.interfaces.drain(..) {
                let mapped = class_remap.get(iface.as_str()).cloned().unwrap_or(iface);
                if mapped != cls.name && !new_ifaces.contains(&mapped) {
                    new_ifaces.push(mapped);
                }
            }
            cls.interfaces = new_ifaces;
        }
        if let Some(sig) = &mut cls.signature {
            *sig = rewrite_generic_signature(sig, &class_remap);
        }
        cls.inner_classes.retain(|ic| {
            !class_remap.contains_key(&ic.inner_class)
                && ic
                    .outer_class
                    .as_ref()
                    .is_none_or(|oc| !class_remap.contains_key(oc))
        });
        if let Some(em) = &mut cls.enclosing_method {
            if let Some(new_cls) = class_remap.get(&em.class_name) {
                let orig_owner = em.class_name.clone();
                em.class_name = new_cls.clone();
                if let (Some(mn), Some(md)) = (&mut em.method_name, &mut em.method_descriptor)
                    && let Some((_, new_n, _)) =
                        method_redirects.get(&(orig_owner, mn.clone(), md.clone()))
                {
                    *mn = new_n.clone();
                }
            }
            if let Some(md) = &mut em.method_descriptor {
                *md = rewrite_method_desc(md, &class_remap);
            }
        }

        for f in &mut cls.fields {
            f.descriptor = rewrite_type_desc(&f.descriptor, &class_remap);
            if let Some(sig) = &mut f.signature {
                *sig = rewrite_generic_signature(sig, &class_remap);
            }
        }

        for m in &mut cls.methods {
            m.descriptor = rewrite_method_desc(&m.descriptor, &class_remap);
            for ex in &mut m.exceptions {
                if let Some(new_ex) = class_remap.get(ex.as_str()) {
                    *ex = new_ex.clone();
                }
            }
            if let Some(sig) = &mut m.signature {
                *sig = rewrite_generic_signature(sig, &class_remap);
            }
            for ty in &mut m.value_types {
                if let IrType::Ref(d) = ty {
                    *d = rewrite_type_desc(d, &class_remap);
                }
            }
            for blk in &mut m.blocks {
                for ch in &mut blk.catch_handlers {
                    if let Some(ct) = &mut ch.catch_type
                        && let Some(new_ct) = class_remap.get(ct.as_str())
                    {
                        *ct = new_ct.clone();
                    }
                }
                for stmt in &mut blk.insns {
                    match &mut stmt.insn {
                        IrInsn::Param {
                            ty: IrType::Ref(d), ..
                        }
                        | IrInsn::MoveException {
                            ty: IrType::Ref(d), ..
                        } => {
                            *d = rewrite_type_desc(d, &class_remap);
                        }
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
                        } => {
                            *descriptor = rewrite_type_desc(descriptor, &class_remap);
                        }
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
                        } => {
                            if let Some((no, nn, nd)) = field_redirects.get(&(
                                owner.clone(),
                                name.clone(),
                                descriptor.clone(),
                            )) {
                                *owner = no.clone();
                                *name = nn.clone();
                                *descriptor = nd.clone();
                            } else if let Some(new_o) = class_remap.get(owner.as_str()) {
                                *owner = new_o.clone();
                            }
                            *descriptor = rewrite_type_desc(descriptor, &class_remap);
                        }
                        IrInsn::Invoke {
                            kind,
                            owner,
                            name,
                            descriptor,
                            ..
                        } => {
                            let key = (owner.clone(), name.clone(), descriptor.clone());
                            if let Some((no, nn, nd)) = method_redirects.get(&key) {
                                *owner = no.clone();
                                *name = nn.clone();
                                *descriptor = nd.clone();
                                if *kind == DexInvokeKind::Interface
                                    && target_is_non_interface.contains(no.as_str())
                                {
                                    *kind = DexInvokeKind::Virtual;
                                }
                            } else if let Some(new_o) = class_remap.get(owner.as_str()) {
                                *owner = new_o.clone();
                                if *kind == DexInvokeKind::Interface
                                    && target_is_non_interface.contains(new_o.as_str())
                                {
                                    *kind = DexInvokeKind::Virtual;
                                }
                            }
                            *descriptor = rewrite_method_desc(descriptor, &class_remap);
                        }
                        _ => {}
                    }
                }
            }
        }
    });

    true
}

fn validate_super_ctor(
    ctor: &IrMethod,
    super_cls_name: &str,
    grand_super_name: &str,
) -> Option<(Vec<ValueId>, usize)> {
    if ctor.blocks.is_empty()
        || (ctor.access_flags & (ACC_SYNCHRONIZED | ACC_NATIVE | ACC_ABSTRACT)) != 0
    {
        return None;
    }
    let entry_id = ctor.blocks[0].id;
    if ctor
        .blocks
        .iter()
        .any(|b| b.terminator.successors().contains(&entry_id))
    {
        return None;
    }

    let mut param_vals = Vec::new();
    let mut param_this = None;
    let mut ctor_call_idx = None;
    for (idx, stmt) in ctor.blocks[0].insns.iter().enumerate() {
        match &stmt.insn {
            IrInsn::Param {
                dst, slot_offset, ..
            } => {
                param_vals.push(*dst);
                if *slot_offset == 0 {
                    param_this = Some(*dst);
                }
            }
            IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner,
                name,
                args,
                ..
            } if name == "<init>" && ctor_call_idx.is_none() => {
                if owner != grand_super_name || args.first().copied() != param_this {
                    return None;
                }
                ctor_call_idx = Some(idx);
                break;
            }
            IrInsn::ConstInt { .. }
            | IrInsn::ConstLong { .. }
            | IrInsn::ConstFloat { .. }
            | IrInsn::ConstDouble { .. }
            | IrInsn::ConstNull { .. }
            | IrInsn::ConstString { .. }
            | IrInsn::Copy { .. } => {}
            _ => return None,
        }
    }

    let super_call_i = ctor_call_idx?;
    // Reject recursive `<init>` calls on `Super` or `this` escape before `GrandSuper.<init>`.
    for (bi, blk) in ctor.blocks.iter().enumerate() {
        for (si, stmt) in blk.insns.iter().enumerate() {
            if bi == 0 && si == super_call_i {
                continue;
            }
            if let IrInsn::Invoke {
                kind: DexInvokeKind::Direct,
                owner,
                name,
                args,
                ..
            } = &stmt.insn
                && name == "<init>"
                && (owner == super_cls_name || args.first().copied() == param_this)
            {
                return None;
            }
        }
    }
    Some((param_vals, super_call_i))
}

fn validate_sub_ctors_for_super(
    sub_cls: &IrClass,
    super_cls: &IrClass,
) -> bool {
    let grand_super = super_cls
        .super_name
        .as_deref()
        .unwrap_or("java/lang/Object");
    let mut called_super_ctors = Vec::new();
    for m in &sub_cls.methods {
        if m.name != "<init>" {
            continue;
        }
        let mut this_val = None;
        for stmt in m.blocks.first().into_iter().flat_map(|b| b.insns.iter()) {
            if let IrInsn::Param {
                dst,
                slot_offset: 0,
                ..
            } = stmt.insn
            {
                this_val = Some(dst);
                break;
            }
        }
        for blk in &m.blocks {
            for stmt in &blk.insns {
                if let IrInsn::Invoke {
                    kind: DexInvokeKind::Direct,
                    owner,
                    name,
                    descriptor,
                    args,
                    ..
                } = &stmt.insn
                    && owner == &super_cls.name
                    && name == "<init>"
                {
                    if !blk.catch_handlers.is_empty() || args.first().copied() != this_val {
                        return false;
                    }
                    called_super_ctors.push(descriptor.as_str());
                }
            }
        }
    }
    if called_super_ctors.is_empty() {
        return false;
    }
    for ctor_desc in called_super_ctors {
        let Some(s_ctor) = super_cls
            .methods
            .iter()
            .find(|m| m.name == "<init>" && m.descriptor == ctor_desc)
        else {
            return false;
        };
        if validate_super_ctor(s_ctor, &super_cls.name, grand_super).is_none() {
            return false;
        }
    }
    true
}

fn inline_super_ctor_calls_in_sub_init(
    sub_init: &mut IrMethod,
    super_cls: &IrClass,
    sub_cls_desc: &str,
    super_cls_desc: &str,
) {
    let grand_super = super_cls
        .super_name
        .as_deref()
        .unwrap_or("java/lang/Object");
    loop {
        let mut found: Option<(usize, usize)> = None;
        for (bi, blk) in sub_init.blocks.iter().enumerate() {
            for (si, stmt) in blk.insns.iter().enumerate() {
                if let IrInsn::Invoke {
                    kind: DexInvokeKind::Direct,
                    owner,
                    name,
                    ..
                } = &stmt.insn
                    && owner == &super_cls.name
                    && name == "<init>"
                {
                    found = Some((bi, si));
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        let Some((bi, si)) = found else {
            break;
        };

        let (ctor_desc, call_args, call_line) = {
            let stmt = &sub_init.blocks[bi].insns[si];
            let IrInsn::Invoke {
                descriptor, args, ..
            } = &stmt.insn
            else {
                unreachable!()
            };
            (descriptor.clone(), args.clone(), stmt.line)
        };
        let super_ctor = super_cls
            .methods
            .iter()
            .find(|m| m.name == "<init>" && m.descriptor == ctor_desc)
            .expect("validated super ctor exists");
        let _ = validate_super_ctor(super_ctor, &super_cls.name, grand_super);
        sub_init.keep_flags |= super_ctor.keep_flags & KeepFlags::ART_METHOD_FLAGS;

        let def_counts = count_value_defs(super_ctor);
        let mut value_types = std::mem::take(&mut sub_init.value_types);
        let mut super_param_by_ord: Vec<(ValueId, u16)> = Vec::new();
        for stmt in &super_ctor.blocks[0].insns {
            if let IrInsn::Param {
                dst, slot_offset, ..
            } = stmt.insn
            {
                super_param_by_ord.push((dst, slot_offset));
            }
        }

        // Substitute super `Param(0)` directly with `call_args[0]` (`this`) to avoid copying uninitialized `this`.
        let mut direct_subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut copy_stmts: Vec<Stmt> = Vec::new();
        let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();

        for (ord, &(sp_dst, slot_off)) in super_param_by_ord.iter().enumerate() {
            let arg_val = call_args[ord];
            if slot_off == 0 || def_counts.get(sp_dst.0 as usize).copied().unwrap_or(0) == 1 {
                direct_subst.insert(sp_dst, arg_val);
            } else {
                let raw_ty = super_ctor.value_types[sp_dst.0 as usize].clone();
                let ty = match raw_ty {
                    IrType::Ref(d) if d == super_cls_desc => IrType::Ref(sub_cls_desc.to_owned()),
                    other => other,
                };
                let dst_v = alloc_ir_val(ty.clone(), &mut value_types);
                val_map.insert(sp_dst, dst_v);
                copy_stmts.push(Stmt {
                    line: call_line,
                    insn: IrInsn::Copy {
                        dst: dst_v,
                        src: arg_val,
                        kind: ty.reg_kind(),
                    },
                });
            }
        }

        for (vi, raw_ty) in super_ctor.value_types.iter().enumerate() {
            let v = ValueId(vi as u32);
            if direct_subst.contains_key(&v) || val_map.contains_key(&v) {
                continue;
            }
            let ty = match raw_ty {
                IrType::Ref(d) if d == super_cls_desc => IrType::Ref(sub_cls_desc.to_owned()),
                other => other.clone(),
            };
            let nv = alloc_ir_val(ty, &mut value_types);
            val_map.insert(v, nv);
        }

        let map_val = |v: ValueId| -> ValueId {
            direct_subst
                .get(&v)
                .copied()
                .or_else(|| val_map.get(&v).copied())
                .unwrap_or(v)
        };

        let post_insns = sub_init.blocks[bi].insns.split_off(si + 1);
        sub_init.blocks[bi].insns.pop(); // remove Invoke Super.<init>

        let orig_term = std::mem::replace(
            &mut sub_init.blocks[bi].terminator,
            Terminator::Return(None, None),
        );
        let orig_handlers = std::mem::take(&mut sub_init.blocks[bi].catch_handlers);

        let bb_base = sub_init.blocks.len() as u32;
        let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
        for (k, cblk) in super_ctor.blocks.iter().enumerate() {
            bb_map.insert(cblk.id, BlockId(bb_base + k as u32));
        }
        let post_bb = BlockId(bb_base + super_ctor.blocks.len() as u32);
        let entry_bb = bb_map[&super_ctor.blocks[0].id];
        sub_init.blocks[bi].terminator = Terminator::Goto(entry_bb);

        let mut new_blocks = Vec::with_capacity(super_ctor.blocks.len() + 1);
        for (k, cblk) in super_ctor.blocks.iter().enumerate() {
            let mut insns = if k == 0 {
                std::mem::take(&mut copy_stmts)
            } else {
                Vec::with_capacity(cblk.insns.len())
            };
            for s in &cblk.insns {
                if matches!(s.insn, IrInsn::Param { .. }) {
                    continue;
                }
                let mut cloned = s.insn.clone();
                if let Some(d) = insn_def_mut_helper(&mut cloned) {
                    *d = map_val(*d);
                }
                visit_insn_uses_mut(&mut cloned, |v| *v = map_val(*v));
                insns.push(Stmt {
                    line: s.line,
                    insn: cloned,
                });
            }
            let mut term = match &cblk.terminator {
                Terminator::Return(None, _) => Terminator::Goto(post_bb),
                other => other.clone(),
            };
            visit_term_uses_mut(&mut term, |v| *v = map_val(*v));
            rewrite_block_targets(&mut term, &bb_map);
            let catch_handlers = cblk
                .catch_handlers
                .iter()
                .map(|ch| {
                    let mut ch2 = ch.clone();
                    if let Some(&tb) = bb_map.get(&ch2.target_bb) {
                        ch2.target_bb = tb;
                    }
                    ch2
                })
                .collect();
            new_blocks.push(BasicBlock {
                id: bb_map[&cblk.id],
                insns,
                terminator: term,
                catch_handlers,
            });
        }
        new_blocks.push(BasicBlock {
            id: post_bb,
            insns: post_insns,
            terminator: orig_term,
            catch_handlers: orig_handlers,
        });
        sub_init.blocks.extend(new_blocks);
        sub_init.value_types = value_types;
    }
}

fn check_no_descriptor_collision(
    cls: &IrClass,
    super_to_sub: &FxHashMap<String, String>,
) -> bool {
    if cls.fields.len() > 1 {
        let mut f_sigs = FxHashSet::default();
        for f in &cls.fields {
            let d = rewrite_type_desc(&f.descriptor, super_to_sub);
            if !f_sigs.insert((f.name.as_str(), d)) {
                return false;
            }
        }
    }
    if cls.methods.len() > 1 {
        let mut m_sigs = FxHashSet::default();
        for m in &cls.methods {
            let d = rewrite_method_desc(&m.descriptor, super_to_sub);
            if !m_sigs.insert((m.name.as_str(), d)) {
                return false;
            }
        }
    }
    true
}

fn run_vertical_round(program: &mut IrProgram) -> bool {
    let n = program.classes.len();
    if n < 2 {
        return false;
    }
    let name_to_idx: FxHashMap<&str, usize> = program
        .classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.as_str(), i))
        .collect();

    let mut direct_subs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut implemented_as_iface: FxHashSet<&str> = FxHashSet::default();
    for (ci, cls) in program.classes.iter().enumerate() {
        if let Some(sup) = &cls.super_name
            && let Some(&si) = name_to_idx.get(sup.as_str())
        {
            direct_subs[si].push(ci);
        }
        for iface in &cls.interfaces {
            implemented_as_iface.insert(iface.as_str());
        }
    }

    // Global safety scan across all program classes.
    let (instantiated, blocked_global) = program
        .classes
        .par_iter()
        .fold(
            || (FxHashSet::<String>::default(), FxHashSet::<String>::default()),
            |(mut inst, mut blocked), cls| {
                let is_kept_cls = cls
                    .keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME);
                if is_kept_cls {
                    for f in &cls.fields {
                        record_desc_class(&f.descriptor, &mut blocked);
                    }
                    for m in &cls.methods {
                        record_method_sig_classes(&m.descriptor, &mut blocked);
                    }
                }
                record_anns_classes(&cls.annotations, &mut blocked);
                for f in &cls.fields {
                    record_anns_classes(&f.annotations, &mut blocked);
                    if f.descriptor.starts_with('[') {
                        record_desc_class(&f.descriptor, &mut blocked);
                    } else if f
                        .keep_flags
                        .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
                    {
                        record_desc_class(&f.descriptor, &mut blocked);
                    }
                }
                for m in &cls.methods {
                    record_anns_classes(&m.annotations, &mut blocked);
                    for p_anns in &m.parameter_annotations {
                        record_anns_classes(p_anns, &mut blocked);
                    }
                    if let Some(def_val) = &m.annotation_default {
                        record_ann_value_classes(def_val, &mut blocked);
                    }
                    if m.descriptor.contains('[') {
                        record_method_sig_classes(&m.descriptor, &mut blocked);
                    } else if m
                        .keep_flags
                        .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
                    {
                        record_method_sig_classes(&m.descriptor, &mut blocked);
                    }
                    for blk in &m.blocks {
                        for stmt in &blk.insns {
                            match &stmt.insn {
                                IrInsn::NewInstance { class_desc, .. } => {
                                    if let Some(internal) = descriptor_to_internal_opt(class_desc) {
                                        inst.insert(internal.to_owned());
                                    }
                                }
                                IrInsn::ConstClass { descriptor, .. }
                                | IrInsn::NewArray {
                                    array_desc: descriptor,
                                    ..
                                } => record_desc_class(descriptor, &mut blocked),
                                IrInsn::CheckCast {
                                    type_desc: descriptor,
                                    ..
                                }
                                | IrInsn::InstanceOf {
                                    type_desc: descriptor,
                                    ..
                                } if descriptor.starts_with('[') => {
                                    record_desc_class(descriptor, &mut blocked);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                (inst, blocked)
            },
        )
        .reduce(
            || (FxHashSet::default(), FxHashSet::default()),
            |(mut i1, mut b1), (i2, b2)| {
                i1.extend(i2);
                b1.extend(b2);
                (i1, b1)
            },
        );

    let access = AccessLookup::build(program);
    // Find any `<init>` caller outside single subclass or external cross-package access to non-public members.
    let single_sub_of: FxHashMap<&str, usize> = (0..n)
        .filter_map(|si| {
            if direct_subs[si].len() == 1 {
                Some((program.classes[si].name.as_str(), direct_subs[si][0]))
            } else {
                None
            }
        })
        .collect();

    let extra_blocked: FxHashSet<String> = program
        .classes
        .par_iter()
        .fold(
            || FxHashSet::<String>::default(),
            |mut bad, cls| {
                for m in &cls.methods {
                    for blk in &m.blocks {
                        for stmt in &blk.insns {
                            match &stmt.insn {
                                IrInsn::Invoke {
                                    owner, name, descriptor, ..
                                } => {
                                    if let Some(&sub_idx) = single_sub_of.get(owner.as_str()) {
                                        let sub_cls = &program.classes[sub_idx];
                                        if name == "<init>"
                                            && (cls.name != sub_cls.name || m.name != "<init>")
                                        {
                                            bad.insert(owner.clone());
                                        } else if package_of(owner) != package_of(&sub_cls.name)
                                            && cls.name != sub_cls.name
                                            && access
                                                .member_flags(owner, name, descriptor)
                                                .is_some_and(|mf| (mf & ACC_PUBLIC) == 0)
                                        {
                                            bad.insert(owner.clone());
                                        }
                                    }
                                }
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
                                } => {
                                    if let Some(&sub_idx) = single_sub_of.get(owner.as_str()) {
                                        let sub_cls = &program.classes[sub_idx];
                                        if package_of(owner) != package_of(&sub_cls.name)
                                            && cls.name != sub_cls.name
                                            && access
                                                .member_flags(owner, name, descriptor)
                                                .is_some_and(|mf| (mf & ACC_PUBLIC) == 0)
                                        {
                                            bad.insert(owner.clone());
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                bad
            },
        )
        .reduce(
            || FxHashSet::default(),
            |mut a, b| {
                a.extend(b);
                a
            },
        );

    let mut eligible_pairs: Vec<(usize, usize)> = Vec::new();
    for sup_idx in 0..n {
        if direct_subs[sup_idx].len() != 1 {
            continue;
        }
        let sub_idx = direct_subs[sup_idx][0];
        if sup_idx == sub_idx {
            continue;
        }
        let sup = &program.classes[sup_idx];
        let sub = &program.classes[sub_idx];
        if (sup.access_flags & (ACC_INTERFACE | ACC_ENUM | ACC_ANNOTATION)) != 0
            || (sub.access_flags & (ACC_INTERFACE | ACC_ANNOTATION)) != 0
            || sup
                .keep_flags
                .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::INSTANTIATED)
            || sup.fields.iter().any(|f| {
                f.keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            })
            || instantiated.contains(&sup.name)
            || blocked_global.contains(&sup.name)
            || extra_blocked.contains(&sup.name)
            || implemented_as_iface.contains(sup.name.as_str())
            || !sup.annotations.is_empty()
            || sup.methods.iter().any(|m| {
                m.name == "<clinit>"
                    || m.keep_flags
                        .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
                    || (m.access_flags & ACC_NATIVE) != 0
                    || ((m.access_flags & ACC_STATIC) != 0 && (m.access_flags & ACC_SYNCHRONIZED) != 0)
                    || ((m.access_flags & ACC_ABSTRACT) == 0
                        && m.name != "<init>"
                        && !m.keep_flags.contains(KeepFlags::REACHABLE))
            })
        {
            continue;
        }
        // Check package boundary compatibility (`RespectPackageBoundaries`).
        if package_of(&sup.name) != package_of(&sub.name) {
            let mut crosses_non_public = false;
            for m in &sup.methods {
                if m.name != "<init>"
                    && access.method_references_non_public(
                        &sup.name,
                        m,
                        &ExternalHierarchy::default(),
                    )
                {
                    crosses_non_public = true;
                    break;
                }
            }
            if crosses_non_public {
                continue;
            }
            // If Super had non-public static/ctor accessed from Sub across packages, avoid breaking unless public.
            if (sup.access_flags & ACC_PUBLIC) == 0 {
                // Only safe if nothing outside `sup` references `sup`, except `sub` after widening/moving.
                continue;
            }
        }
        // Check PIN_NAME collisions between Super and Sub.
        let mut pin_collision = false;
        for f in &sup.fields {
            if f.keep_flags.contains(KeepFlags::PIN_NAME)
                && sub
                    .fields
                    .iter()
                    .any(|sf| sf.name == f.name && sf.descriptor == f.descriptor)
            {
                pin_collision = true;
                break;
            }
        }
        for m in &sup.methods {
            if m.name != "<init>"
                && m.keep_flags.contains(KeepFlags::PIN_NAME)
                && sub
                    .methods
                    .iter()
                    .any(|sm| sm.name == m.name && sm.descriptor == m.descriptor)
            {
                pin_collision = true;
                break;
            }
        }
        if pin_collision || !validate_sub_ctors_for_super(sub, sup) {
            continue;
        }
        // If `Sub` invokes `super.m()` on `Sup` where `m` is NOT declared concretely on `Sup` or
        // any superclass of `Sup`, then `super.m()` may resolve to an interface default method
        // (implemented on `Sup` or an ancestor). Merging `Sup` into `Sub` would rewrite the super
        // owner to `Sup`'s superclass (eventually `Object`), causing `NoSuchMethodError`.
        let sup_chain_has_interfaces = {
            let mut cur = Some(sup_idx);
            let mut found = false;
            for _ in 0..64 {
                let Some(ci) = cur else { break };
                let c = &program.classes[ci];
                if !c.interfaces.is_empty() {
                    found = true;
                    break;
                }
                cur = c
                    .super_name
                    .as_deref()
                    .and_then(|s| name_to_idx.get(s).copied());
            }
            found
        };
        if sup_chain_has_interfaces {
            let has_unresolved_iface_super_call = sub.methods.iter().any(|sm| {
                sm.blocks.iter().any(|blk| {
                    blk.insns.iter().any(|stmt| {
                        if let IrInsn::Invoke {
                            kind: DexInvokeKind::Super,
                            owner,
                            name,
                            descriptor,
                            ..
                        } = &stmt.insn
                            && owner == &sup.name
                            && !matches!(
                                name.as_str(),
                                "toString"
                                    | "hashCode"
                                    | "equals"
                                    | "clone"
                                    | "finalize"
                                    | "wait"
                                    | "notify"
                                    | "notifyAll"
                                    | "getClass"
                            )
                        {
                            let mut cur = Some(sup_idx);
                            let mut declared_concrete = false;
                            for _ in 0..64 {
                                let Some(ci) = cur else { break };
                                let c = &program.classes[ci];
                                if c.methods.iter().any(|pm| {
                                    pm.name == *name
                                        && pm.descriptor == *descriptor
                                        && (pm.access_flags
                                            & (ACC_ABSTRACT | ACC_PRIVATE | ACC_STATIC))
                                            == 0
                                }) {
                                    declared_concrete = true;
                                    break;
                                }
                                cur = c
                                    .super_name
                                    .as_deref()
                                    .and_then(|s| name_to_idx.get(s).copied());
                            }
                            !declared_concrete
                        } else {
                            false
                        }
                    })
                })
            });
            if has_unresolved_iface_super_call {
                continue;
            }
        }

        eligible_pairs.push((sup_idx, sub_idx));
    }

    if eligible_pairs.is_empty() {
        return false;
    }
    eligible_pairs.sort_by(|&(sa, _), &(sb, _)| program.classes[sa].name.cmp(&program.classes[sb].name));

    // Pick an independent batch: no class is both a Super and a Sub in this same round.
    let super_set: FxHashSet<usize> = eligible_pairs.iter().map(|&(sup, _)| sup).collect();
    let mut selected_pairs = Vec::new();
    let mut used_subs = FxHashSet::default();
    for (sup_idx, sub_idx) in eligible_pairs {
        if super_set.contains(&sub_idx) || used_subs.contains(&sub_idx) {
            continue;
        }
        used_subs.insert(sub_idx);
        selected_pairs.push((sup_idx, sub_idx));
    }

    // Verify descriptor rewrites won't cause duplicate field/method signatures anywhere in `program`.
    let candidate_class_map: FxHashMap<String, String> = selected_pairs
        .iter()
        .map(|&(sup, sub)| (program.classes[sup].name.clone(), program.classes[sub].name.clone()))
        .collect();
    let mut colliding_supers: FxHashSet<String> = FxHashSet::default();
    for cls in &program.classes {
        if !check_no_descriptor_collision(cls, &candidate_class_map) {
            // Find which mapped Super appears in cls's colliding members and exclude it cleanly.
            for (sup, _) in &selected_pairs {
                let sname = &program.classes[*sup].name;
                let sdesc = format!("L{sname};");
                if cls.fields.iter().any(|f| f.descriptor.contains(&sdesc))
                    || cls.methods.iter().any(|m| m.descriptor.contains(&sdesc))
                {
                    colliding_supers.insert(sname.clone());
                }
            }
        }
    }
    selected_pairs.retain(|&(sup, _)| !colliding_supers.contains(&program.classes[sup].name));
    if selected_pairs.is_empty() {
        return false;
    }

    let mut class_remap: FxHashMap<String, String> = FxHashMap::default();
    let mut field_redirects: FxHashMap<(String, String, String), (String, String, String)> =
        FxHashMap::default();
    let mut method_redirects: FxHashMap<(String, String, String), (String, String, String)> =
        FxHashMap::default();
    let mut super_invoke_redirects: FxHashMap<(String, String, String), (String, String, String)> =
        FxHashMap::default();
    let mut merged_super_parent: FxHashMap<String, String> = FxHashMap::default();
    let mut merged_super_idxs: FxHashSet<usize> = FxHashSet::default();

    for &(sup_idx, sub_idx) in &selected_pairs {
        merged_super_idxs.insert(sup_idx);
        let sup_cls = program.classes[sup_idx].clone();
        let sub_name = program.classes[sub_idx].name.clone();
        let sub_desc = format!("L{sub_name};");
        let sup_desc = format!("L{};", sup_cls.name);
        class_remap.insert(sup_cls.name.clone(), sub_name.clone());
        merged_super_parent.insert(
            sup_cls.name.clone(),
            sup_cls
                .super_name
                .clone()
                .unwrap_or_else(|| "java/lang/Object".to_owned()),
        );

        // Find all `Invoke Super sup_cls.m` inside `sub_cls` (or subclasses of `sub_cls`? `super` in `sub` only!).
        let mut called_via_super: FxHashSet<(String, String)> = FxHashSet::default();
        for m in &program.classes[sub_idx].methods {
            for blk in &m.blocks {
                for stmt in &blk.insns {
                    if let IrInsn::Invoke {
                        kind: DexInvokeKind::Super,
                        owner,
                        name,
                        descriptor,
                        ..
                    } = &stmt.insn
                        && owner == &sup_cls.name
                    {
                        called_via_super.insert((name.clone(), descriptor.clone()));
                    }
                }
            }
        }

        // 1. Inline Super.<init> into Sub.<init> directly.
        for m in &mut program.classes[sub_idx].methods {
            if m.name == "<init>" {
                inline_super_ctor_calls_in_sub_init(m, &sup_cls, &sub_desc, &sup_desc);
            }
        }

        // 2. Migrate fields from Super into Sub.
        let sub = &mut program.classes[sub_idx];
        crate::art_profile::merge_class_profile(&sup_cls, sub, None);
        let mut f_seq = 0usize;
        for mut f in sup_cls.fields {
            let collides = sub
                .fields
                .iter()
                .any(|sf| sf.name == f.name && sf.descriptor == f.descriptor);
            let orig_f_name = f.name.clone();
            if collides {
                f.name = loop {
                    let cand = format!("$r8x$vf${f_seq}${}", orig_f_name);
                    f_seq += 1;
                    if !sub
                        .fields
                        .iter()
                        .any(|sf| sf.name == cand && sf.descriptor == f.descriptor)
                    {
                        break cand;
                    }
                };
            }
            if (sup_cls.access_flags & ACC_PUBLIC) == 0 && (f.access_flags & (ACC_PUBLIC | ACC_PRIVATE)) == 0 {
                // Keep accessible across packages if widened.
                f.access_flags |= ACC_PUBLIC;
            }
            field_redirects.insert(
                (sup_cls.name.clone(), orig_f_name, f.descriptor.clone()),
                (sub_name.clone(), f.name.clone(), f.descriptor.clone()),
            );
            sub.fields.push(f);
        }

        // 3. Migrate methods from Super into Sub.
        let mut m_seq = 0usize;
        let sub_is_abstract = (sub.access_flags & ACC_ABSTRACT) != 0;
        for mut m in sup_cls.methods {
            if m.name == "<init>" || m.name == "<clinit>" {
                continue;
            }
            let orig_m_name = m.name.clone();
            let orig_m_desc = m.descriptor.clone();
            let is_abs = (m.access_flags & ACC_ABSTRACT) != 0;
            let is_stat_or_priv = (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) != 0;

            if is_abs {
                let exists_in_sub = sub
                    .methods
                    .iter()
                    .any(|sm| sm.name == orig_m_name && sm.descriptor == orig_m_desc);
                if sub_is_abstract && !exists_in_sub {
                    sub.methods.push(m);
                }
                method_redirects.insert(
                    (sup_cls.name.clone(), orig_m_name.clone(), orig_m_desc.clone()),
                    (sub_name.clone(), orig_m_name, orig_m_desc),
                );
                continue;
            }

            if is_stat_or_priv {
                let collides = sub
                    .methods
                    .iter()
                    .any(|sm| sm.name == m.name && sm.descriptor == m.descriptor);
                if collides {
                    m.name = loop {
                        let cand = format!("$r8x$vm${m_seq}${}", orig_m_name);
                        m_seq += 1;
                        if !sub
                            .methods
                            .iter()
                            .any(|sm| sm.name == cand && sm.descriptor == m.descriptor)
                        {
                            break cand;
                        }
                    };
                }
                method_redirects.insert(
                    (sup_cls.name.clone(), orig_m_name, orig_m_desc.clone()),
                    (sub_name.clone(), m.name.clone(), orig_m_desc),
                );
                sub.methods.push(m);
                continue;
            }

            // Non-private, non-static virtual method.
            let sub_overrides = sub
                .methods
                .iter()
                .any(|sm| sm.name == orig_m_name && sm.descriptor == orig_m_desc);
            if sub_overrides {
                if called_via_super.contains(&(orig_m_name.clone(), orig_m_desc.clone())) {
                    let vsuper_name = loop {
                        let cand = format!("$r8x$vsuper${m_seq}${}", orig_m_name);
                        m_seq += 1;
                        if !sub
                            .methods
                            .iter()
                            .any(|sm| sm.name == cand && sm.descriptor == orig_m_desc)
                        {
                            break cand;
                        }
                    };
                    m.access_flags = (m.access_flags & !(ACC_PUBLIC | ACC_PROTECTED)) | ACC_PRIVATE;
                    m.name = vsuper_name.clone();
                    super_invoke_redirects.insert(
                        (sup_cls.name.clone(), orig_m_name.clone(), orig_m_desc.clone()),
                        (sub_name.clone(), vsuper_name, orig_m_desc.clone()),
                    );
                    sub.methods.push(m);
                }
                // Any `Invoke Virtual Sup.m` now targets `Sub.m` (already on Sub).
                method_redirects.insert(
                    (sup_cls.name.clone(), orig_m_name.clone(), orig_m_desc.clone()),
                    (sub_name.clone(), orig_m_name, orig_m_desc),
                );
            } else {
                if called_via_super.contains(&(orig_m_name.clone(), orig_m_desc.clone())) {
                    let vsuper_name = loop {
                        let cand = format!("$r8x$vsuper${m_seq}${}", orig_m_name);
                        m_seq += 1;
                        if !sub
                            .methods
                            .iter()
                            .any(|sm| sm.name == cand && sm.descriptor == orig_m_desc)
                        {
                            break cand;
                        }
                    };
                    let mut vsuper_m = m.clone();
                    vsuper_m.access_flags =
                        (vsuper_m.access_flags & !(ACC_PUBLIC | ACC_PROTECTED)) | ACC_PRIVATE;
                    vsuper_m.name = vsuper_name.clone();
                    vsuper_m.keep_flags = m.keep_flags & (KeepFlags::REACHABLE | KeepFlags::ART_METHOD_FLAGS);
                    vsuper_m.annotations.clear();
                    vsuper_m.parameter_annotations.clear();
                    super_invoke_redirects.insert(
                        (sup_cls.name.clone(), orig_m_name.clone(), orig_m_desc.clone()),
                        (sub_name.clone(), vsuper_name, orig_m_desc.clone()),
                    );
                    sub.methods.push(vsuper_m);
                }
                method_redirects.insert(
                    (sup_cls.name.clone(), orig_m_name.clone(), orig_m_desc.clone()),
                    (sub_name.clone(), orig_m_name, orig_m_desc),
                );
                sub.methods.push(m);
            }
        }

        // 4. Update Sub's inheritance & flags.
        sub.super_name = sup_cls.super_name;
        for iface in sup_cls.interfaces {
            if !sub.interfaces.contains(&iface) {
                sub.interfaces.push(iface);
            }
        }
        if (sup_cls.access_flags & ACC_PUBLIC) != 0 {
            sub.access_flags |= ACC_PUBLIC;
        }
    }

    // Drop merged superclasses.
    let mut kept_classes = Vec::with_capacity(program.classes.len() - merged_super_idxs.len());
    for (ci, cls) in program.classes.drain(..).enumerate() {
        if !merged_super_idxs.contains(&ci) {
            kept_classes.push(cls);
        }
    }
    program.classes = kept_classes;

    // Rewrite all references across remaining program classes in parallel.
    program.classes.par_iter_mut().for_each(|cls| {
        let cls_name = cls.name.clone();
        if let Some(sup) = &mut cls.super_name
            && let Some(new_sup) = class_remap.get(sup.as_str())
        {
            *sup = new_sup.clone();
        }
        if let Some(sig) = &mut cls.signature {
            *sig = rewrite_generic_signature(sig, &class_remap);
        }
        cls.inner_classes.retain(|ic| {
            !class_remap.contains_key(&ic.inner_class)
                && ic
                    .outer_class
                    .as_ref()
                    .is_none_or(|oc| !class_remap.contains_key(oc))
        });
        if let Some(em) = &mut cls.enclosing_method {
            if let Some(new_cls) = class_remap.get(&em.class_name) {
                let orig_owner = em.class_name.clone();
                em.class_name = new_cls.clone();
                if let (Some(mn), Some(md)) = (&mut em.method_name, &mut em.method_descriptor)
                    && let Some((_, new_n, _)) =
                        method_redirects.get(&(orig_owner, mn.clone(), md.clone()))
                {
                    *mn = new_n.clone();
                }
            }
            if let Some(md) = &mut em.method_descriptor {
                *md = rewrite_method_desc(md, &class_remap);
            }
        }

        for f in &mut cls.fields {
            f.descriptor = rewrite_type_desc(&f.descriptor, &class_remap);
            if let Some(sig) = &mut f.signature {
                *sig = rewrite_generic_signature(sig, &class_remap);
            }
        }

        for m in &mut cls.methods {
            m.descriptor = rewrite_method_desc(&m.descriptor, &class_remap);
            for ex in &mut m.exceptions {
                if let Some(new_ex) = class_remap.get(ex.as_str()) {
                    *ex = new_ex.clone();
                }
            }
            if let Some(sig) = &mut m.signature {
                *sig = rewrite_generic_signature(sig, &class_remap);
            }
            for ty in &mut m.value_types {
                if let IrType::Ref(d) = ty {
                    *d = rewrite_type_desc(d, &class_remap);
                }
            }
            for blk in &mut m.blocks {
                for ch in &mut blk.catch_handlers {
                    if let Some(ct) = &mut ch.catch_type
                        && let Some(new_ct) = class_remap.get(ct.as_str())
                    {
                        *ct = new_ct.clone();
                    }
                }
                for stmt in &mut blk.insns {
                    match &mut stmt.insn {
                        IrInsn::Param {
                            ty: IrType::Ref(d), ..
                        }
                        | IrInsn::MoveException {
                            ty: IrType::Ref(d), ..
                        } => {
                            *d = rewrite_type_desc(d, &class_remap);
                        }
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
                        } => {
                            *descriptor = rewrite_type_desc(descriptor, &class_remap);
                        }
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
                        } => {
                            if let Some((no, nn, nd)) = field_redirects.get(&(
                                owner.clone(),
                                name.clone(),
                                descriptor.clone(),
                            )) {
                                *owner = no.clone();
                                *name = nn.clone();
                                *descriptor = nd.clone();
                            } else if let Some(new_o) = class_remap.get(owner.as_str()) {
                                *owner = new_o.clone();
                            }
                            *descriptor = rewrite_type_desc(descriptor, &class_remap);
                        }
                        IrInsn::Invoke {
                            kind,
                            owner,
                            name,
                            descriptor,
                            ..
                        } => {
                            let key = (owner.clone(), name.clone(), descriptor.clone());
                            if *kind == DexInvokeKind::Super {
                                if let Some((no, nn, nd)) = super_invoke_redirects.get(&key)
                                    && cls_name == *no
                                {
                                    *kind = DexInvokeKind::Direct;
                                    *owner = no.clone();
                                    *name = nn.clone();
                                    *descriptor = nd.clone();
                                } else if let Some(new_o) = class_remap.get(owner.as_str()) {
                                    if cls_name == *new_o {
                                        if let Some(grand) = merged_super_parent.get(owner.as_str())
                                        {
                                            *owner = grand.clone();
                                        }
                                    } else if let Some((no, nn, nd)) = method_redirects.get(&key) {
                                        *owner = no.clone();
                                        *name = nn.clone();
                                        *descriptor = nd.clone();
                                    } else if let Some(grand) =
                                        merged_super_parent.get(owner.as_str())
                                    {
                                        *owner = grand.clone();
                                    } else {
                                        *owner = new_o.clone();
                                    }
                                }
                            } else if let Some((no, nn, nd)) = method_redirects.get(&key) {
                                *owner = no.clone();
                                *name = nn.clone();
                                *descriptor = nd.clone();
                            } else if let Some(new_o) = class_remap.get(owner.as_str()) {
                                *owner = new_o.clone();
                            }
                            *descriptor = rewrite_method_desc(descriptor, &class_remap);
                        }
                        _ => {}
                    }
                }
            }
        }
    });

    true
}

// ============================================================================
// Part B: Horizontal Class Merging (Static-only + Leaf Sibling Instance)
// ============================================================================

/// Merge eligible static-only utility classes and leaf sibling instance classes horizontally.
pub fn horizontal_class_merge(program: &mut IrProgram, ext: &ExternalHierarchy) {
    merge_static_only_classes(program, ext);
    merge_leaf_sibling_instance_classes(program, ext);
}

fn merge_static_only_classes(program: &mut IrProgram, ext: &ExternalHierarchy) {
    let unsafe_static: FxHashSet<String> = program
        .classes
        .par_iter()
        .fold(
            || FxHashSet::<String>::default(),
            |mut bad, cls| {
                if let Some(sup) = &cls.super_name {
                    bad.insert(sup.clone());
                }
                for iface in &cls.interfaces {
                    bad.insert(iface.clone());
                }
                for f in &cls.fields {
                    record_desc_class(&f.descriptor, &mut bad);
                }
                for m in &cls.methods {
                    record_method_sig_classes(&m.descriptor, &mut bad);
                    for blk in &m.blocks {
                        for ch in &blk.catch_handlers {
                            if let Some(ct) = &ch.catch_type {
                                bad.insert(ct.clone());
                            }
                        }
                        for stmt in &blk.insns {
                            match &stmt.insn {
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
                                } => record_desc_class(descriptor, &mut bad),
                                _ => {}
                            }
                        }
                    }
                }
                bad
            },
        )
        .reduce(
            || FxHashSet::default(),
            |mut a, b| {
                a.extend(b);
                a
            },
        );

    let access = AccessLookup::build(program);
    let mut buckets: FxHashMap<String, Vec<usize>> = FxHashMap::default();
    for (ci, cls) in program.classes.iter().enumerate() {
        if (cls.access_flags & (ACC_INTERFACE | ACC_ABSTRACT | ACC_ANNOTATION | ACC_ENUM)) != 0
            || cls
                .keep_flags
                .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            || cls.super_name.as_deref() != Some("java/lang/Object")
            || !cls.interfaces.is_empty()
            || !cls.annotations.is_empty()
            || unsafe_static.contains(&cls.name)
            || (cls.fields.is_empty() && cls.methods.is_empty())
        {
            continue;
        }
        let fields_ok = cls.fields.iter().all(|f| {
            (f.access_flags & ACC_STATIC) != 0
                && f.annotations.is_empty()
                && !f
                    .keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
        });
        let mut has_static_member = !cls.fields.is_empty();
        let methods_ok = cls.methods.iter().all(|m| {
            if m.name == "<clinit>" {
                return m.blocks.is_empty()
                    || (m.blocks.len() == 1
                        && m.blocks[0].insns.is_empty()
                        && matches!(m.blocks[0].terminator, Terminator::Return(None, _)));
            }
            if (m.access_flags & ACC_STATIC) != 0
                && m.name != "<init>"
                && (m.access_flags & (ACC_SYNCHRONIZED | ACC_NATIVE | ACC_ABSTRACT)) == 0
                && !m
                    .keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            {
                has_static_member = true;
                true
            } else {
                false
            }
        });
        if !fields_ok || !methods_ok || !has_static_member {
            continue;
        }
        let pkg = if access.cls_references_non_public(cls, ext) {
            package_of(&cls.name).to_owned()
        } else {
            String::new()
        };
        buckets.entry(pkg).or_default().push(ci);
    }

    let mut ordered_pkgs: Vec<String> = buckets.keys().cloned().collect();
    ordered_pkgs.sort();

    let mut existing_names: FxHashSet<String> =
        program.classes.iter().map(|c| c.name.clone()).collect();
    let mut next_group_idx = 0usize;
    let mut to_remove: FxHashSet<usize> = FxHashSet::default();
    let mut member_redirects: FxHashMap<(String, String, String), (String, String)> =
        FxHashMap::default();
    let mut removed_cls_names: FxHashSet<String> = FxHashSet::default();
    let mut new_groups: Vec<IrClass> = Vec::new();

    for pkg in ordered_pkgs {
        let mut indices = buckets[&pkg].clone();
        indices.sort_by(|&a, &b| program.classes[a].name.cmp(&program.classes[b].name));
        let mut chunks: Vec<Vec<usize>> = Vec::new();
        let mut cur_chunk = Vec::new();
        let mut cur_methods = 0usize;
        for ci in indices {
            let mc = program.classes[ci].methods.len();
            if mc > MAX_STATIC_GROUP_METHODS {
                continue;
            }
            if !cur_chunk.is_empty()
                && (cur_chunk.len() >= MAX_STATIC_GROUP_CLASSES
                    || cur_methods + mc > MAX_STATIC_GROUP_METHODS)
            {
                chunks.push(std::mem::take(&mut cur_chunk));
                cur_methods = 0;
            }
            cur_chunk.push(ci);
            cur_methods += mc;
        }
        if !cur_chunk.is_empty() {
            chunks.push(cur_chunk);
        }

        for chunk in chunks {
            if chunk.len() < 2 {
                continue;
            }
            let prefix = if pkg.is_empty() {
                String::new()
            } else {
                format!("{pkg}/")
            };
            let group_name = loop {
                let cand = format!("{prefix}$r8x$StaticGroup${next_group_idx}");
                next_group_idx += 1;
                if existing_names.insert(cand.clone()) {
                    break cand;
                }
            };

            let mut used_fields: FxHashSet<(String, String)> = FxHashSet::default();
            let mut used_methods: FxHashSet<(String, String)> = FxHashSet::default();
            let mut fields = Vec::new();
            let mut methods = Vec::new();

            for (slot, &ci) in chunk.iter().enumerate() {
                to_remove.insert(ci);
                let orig_cls = &program.classes[ci];
                removed_cls_names.insert(orig_cls.name.clone());

                for f in &orig_cls.fields {
                    let mut nf = f.clone();
                    nf.access_flags = (nf.access_flags & !(ACC_PRIVATE | ACC_PROTECTED)) | ACC_PUBLIC;
                    if !used_fields.insert((nf.name.clone(), nf.descriptor.clone())) {
                        let mut k = 0usize;
                        nf.name = loop {
                            let cand = if k == 0 {
                                format!("{}$s{slot}", f.name)
                            } else {
                                format!("{}$s{slot}_{k}", f.name)
                            };
                            k += 1;
                            if used_fields.insert((cand.clone(), nf.descriptor.clone())) {
                                break cand;
                            }
                        };
                    }
                    member_redirects.insert(
                        (orig_cls.name.clone(), f.name.clone(), f.descriptor.clone()),
                        (group_name.clone(), nf.name.clone()),
                    );
                    fields.push(nf);
                }

                for m in &orig_cls.methods {
                    if m.name == "<clinit>" {
                        continue;
                    }
                    let mut nm = m.clone();
                    nm.access_flags = (nm.access_flags & !(ACC_PRIVATE | ACC_PROTECTED)) | ACC_PUBLIC;
                    if !used_methods.insert((nm.name.clone(), nm.descriptor.clone())) {
                        let mut k = 0usize;
                        nm.name = loop {
                            let cand = if k == 0 {
                                format!("{}$s{slot}", m.name)
                            } else {
                                format!("{}$s{slot}_{k}", m.name)
                            };
                            k += 1;
                            if used_methods.insert((cand.clone(), nm.descriptor.clone())) {
                                break cand;
                            }
                        };
                    }
                    member_redirects.insert(
                        (orig_cls.name.clone(), m.name.clone(), m.descriptor.clone()),
                        (group_name.clone(), nm.name.clone()),
                    );
                    methods.push(nm);
                }
            }

            let profile = chunk.iter().fold(KeepFlags::empty(), |flags, &index| {
                flags | (program.classes[index].keep_flags & KeepFlags::ART_PROFILE)
            });
            new_groups.push(IrClass {
                access_flags: ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
                name: group_name,
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: Vec::new(),
                source_file: None,
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED | profile,
                fields,
                methods,
            });
        }
    }

    if new_groups.is_empty() {
        return;
    }

    let mut kept_classes = Vec::with_capacity(program.classes.len() - to_remove.len() + new_groups.len());
    for (ci, cls) in program.classes.drain(..).enumerate() {
        if !to_remove.contains(&ci) {
            kept_classes.push(cls);
        }
    }
    program.classes = kept_classes;
    program.classes.extend(new_groups);

    program.classes.par_iter_mut().for_each(|cls| {
        cls.inner_classes.retain(|ic| {
            !removed_cls_names.contains(&ic.inner_class)
                && ic
                    .outer_class
                    .as_ref()
                    .is_none_or(|oc| !removed_cls_names.contains(oc))
        });
        for m in &mut cls.methods {
            for blk in &mut m.blocks {
                for stmt in &mut blk.insns {
                    match &mut stmt.insn {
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
                        | IrInsn::Invoke {
                            kind: DexInvokeKind::Static,
                            owner,
                            name,
                            descriptor,
                            ..
                        } => {
                            if let Some((no, nn)) = member_redirects.get(&(
                                owner.clone(),
                                name.clone(),
                                descriptor.clone(),
                            )) {
                                *owner = no.clone();
                                *name = nn.clone();
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    });
}

#[derive(Clone, Hash, PartialEq, Eq, PartialOrd, Ord)]
enum SuperInitArg {
    This,
    ConstInt(i32),
    ParamIdx(usize),
}

struct LeafCtorAnalysis {
    ctor_idx: usize,
    ctor_param_erased: Vec<String>,
    ctor_param_orig: Vec<String>,
    super_name: String,
    super_ctor_desc: String,
    super_ctor_args: Vec<SuperInitArg>,
    super_init_stmt_idx: usize,
}

fn is_known_safe_horiz_super(sup: &str) -> bool {
    matches!(
        sup,
        "java/lang/Object"
            | "kotlin/coroutines/jvm/internal/SuspendLambda"
            | "kotlin/coroutines/jvm/internal/RestrictedSuspendLambda"
            | "kotlin/jvm/internal/Lambda"
            | "android/animation/AnimatorListenerAdapter"
            | "androidx/room/EntityInsertAdapter"
            | "androidx/room/EntityDeleteOrUpdateAdapter"
            | "org/jsoup/select/Evaluator"
    )
}

fn build_safe_program_super_ctors<'a>(
    program: &'a IrProgram,
) -> FxHashSet<(&'a str, &'a str)> {
    let mut safe = FxHashSet::default();
    for cls in &program.classes {
        if (cls.access_flags & ACC_INTERFACE) != 0 {
            continue;
        }
        for m in &cls.methods {
            if m.name != "<init>"
                || (m.access_flags & (ACC_SYNCHRONIZED | ACC_NATIVE | ACC_ABSTRACT)) != 0
                || m.blocks.is_empty()
            {
                continue;
            }
            let mut this_v = None;
            if let Some(b0) = m.blocks.first() {
                for s in &b0.insns {
                    if let IrInsn::Param {
                        dst,
                        slot_offset: 0,
                        ..
                    } = s.insn
                    {
                        this_v = Some(dst);
                        break;
                    }
                }
            }
            let has_catch = m.blocks.iter().any(|b| !b.catch_handlers.is_empty());
            let has_virt_on_this = m.blocks.iter().any(|b| {
                b.insns.iter().any(|s| {
                    matches!(
                        &s.insn,
                        IrInsn::Invoke {
                            kind: DexInvokeKind::Virtual | DexInvokeKind::Interface,
                            args,
                            ..
                        } if args.first().copied() == this_v
                    )
                })
            });
            if !has_catch && !has_virt_on_this {
                safe.insert((cls.name.as_str(), m.descriptor.as_str()));
            }
        }
    }
    safe
}

fn analyze_leaf_ctor(
    cls: &IrClass,
    safe_program_ctors: &FxHashSet<(&str, &str)>,
) -> Option<LeafCtorAnalysis> {
    let super_name = cls.super_name.as_deref()?;
    let known_safe_sup = is_known_safe_horiz_super(super_name);

    let ctors: Vec<usize> = cls
        .methods
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (m.name == "<init>").then_some(i))
        .collect();
    if ctors.len() != 1 {
        return None;
    }
    let ctor_idx = ctors[0];
    let ctor = &cls.methods[ctor_idx];
    if ctor.blocks.is_empty()
        || (ctor.access_flags & (ACC_SYNCHRONIZED | ACC_NATIVE | ACC_ABSTRACT)) != 0
        || !ctor.annotations.is_empty()
        || ctor.parameter_annotations.iter().any(|p| !p.is_empty())
    {
        return None;
    }

    let (params, ret) = parse_method_descriptor(&ctor.descriptor)?;
    if ret != "V" {
        return None;
    }

    let b0 = &ctor.blocks[0];
    if !b0.catch_handlers.is_empty()
        || ctor
            .blocks
            .iter()
            .any(|b| b.terminator.successors().contains(&b0.id))
    {
        return None;
    }
    let mut param_this = None;
    let mut known_pure_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut known_int_consts: FxHashMap<ValueId, i32> = FxHashMap::default();
    let mut param_idx_of: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut next_param_idx = 0usize;
    let mut super_init_idx = None;
    let mut super_ctor_desc_out = None;
    let mut super_ctor_args_out = None;

    for (si, stmt) in b0.insns.iter().enumerate() {
        match &stmt.insn {
            IrInsn::Param {
                dst, slot_offset, ..
            } => {
                if *slot_offset == 0 {
                    param_this = Some(*dst);
                } else {
                    known_pure_vals.insert(*dst);
                    param_idx_of.insert(*dst, next_param_idx);
                    next_param_idx += 1;
                }
            }
            IrInsn::ConstInt { dst, value } => {
                known_int_consts.insert(*dst, *value);
                known_pure_vals.insert(*dst);
            }
            IrInsn::Copy { dst, src, .. } => {
                if known_pure_vals.contains(src) {
                    known_pure_vals.insert(*dst);
                }
                if let Some(&iv) = known_int_consts.get(src) {
                    known_int_consts.insert(*dst, iv);
                }
                if let Some(&pi) = param_idx_of.get(src) {
                    param_idx_of.insert(*dst, pi);
                }
            }
            IrInsn::PutField {
                src,
                object,
                owner,
                ..
            } if owner == &cls.name
                && Some(*object) == param_this
                && known_pure_vals.contains(src) => {}
            IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner,
                name,
                descriptor,
                args,
            } if owner == super_name
                && name == "<init>"
                && args.first().copied() == param_this =>
            {
                if super_name == "java/lang/Object" && descriptor != "()V" {
                    return None;
                }
                if !known_safe_sup && !safe_program_ctors.contains(&(super_name, descriptor.as_str()))
                {
                    return None;
                }
                let mut s_args = Vec::with_capacity(args.len());
                s_args.push(SuperInitArg::This);
                for &a in &args[1..] {
                    if let Some(&iv) = known_int_consts.get(&a) {
                        s_args.push(SuperInitArg::ConstInt(iv));
                    } else if let Some(&pi) = param_idx_of.get(&a) {
                        s_args.push(SuperInitArg::ParamIdx(pi));
                    } else {
                        return None;
                    }
                }
                super_init_idx = Some(si);
                super_ctor_desc_out = Some(descriptor.clone());
                super_ctor_args_out = Some(s_args);
                break;
            }
            _ => return None,
        }
    }
    let super_init_stmt_idx = super_init_idx?;
    let super_ctor_desc = super_ctor_desc_out?;
    let super_ctor_args = super_ctor_args_out?;

    // Ensure no second super()/this() init call anywhere inside ctor.
    for (bi, blk) in ctor.blocks.iter().enumerate() {
        for (si, stmt) in blk.insns.iter().enumerate() {
            if bi == 0 && si == super_init_stmt_idx {
                continue;
            }
            if let IrInsn::Invoke {
                kind: DexInvokeKind::Direct,
                owner,
                name,
                args,
                ..
            } = &stmt.insn
                && name == "<init>"
                && (owner == &cls.name || (owner == super_name && args.first().copied() == param_this))
            {
                return None;
            }
        }
    }

    let ctor_param_orig: Vec<String> = params.iter().map(|s| (*s).to_owned()).collect();
    let ctor_param_erased: Vec<String> = params
        .iter()
        .map(|s| erased_desc(s).to_owned())
        .collect();
    Some(LeafCtorAnalysis {
        ctor_idx,
        ctor_param_erased,
        ctor_param_orig,
        super_name: super_name.to_owned(),
        super_ctor_desc,
        super_ctor_args,
        super_init_stmt_idx,
    })
}

#[derive(Clone, Hash, PartialEq, Eq, PartialOrd, Ord)]
struct HorizMethodSig {
    name: String,
    descriptor: String,
    access_flags: u16,
    exceptions: Vec<String>,
}

struct HorizLeafCandidate {
    cls_idx: usize,
    pkg: String,
    interfaces: Vec<String>,
    erased_fields: Vec<String>,
    field_counts: BTreeMap<String, usize>,
    /// `(type_occ_idx, orig_name, orig_desc, erased_desc)`
    field_plan: Vec<(usize, String, String, String)>,
    ctor: LeafCtorAnalysis,
    virtual_sigs: Vec<HorizMethodSig>,
    virtual_idxs: Vec<usize>,
    priv_helper_idxs: Vec<usize>,
    max_method_insns: usize,
    max_method_catches: usize,
}

struct HorizGroupRedirect {
    group_name: String,
    group_desc: String,
    group_ctor_desc: String,
    slot_id: usize,
}

fn merge_leaf_sibling_instance_classes(program: &mut IrProgram, ext: &ExternalHierarchy) {
    let safe_program_ctors = build_safe_program_super_ctors(program);
    let safe_program_supers: FxHashSet<&str> =
        safe_program_ctors.iter().map(|&(s, _)| s).collect();
    let candidate_shape_names: FxHashSet<&str> = program
        .classes
        .iter()
        .filter(|c| {
            (c.access_flags & (ACC_INTERFACE | ACC_ABSTRACT | ACC_ANNOTATION | ACC_ENUM)) == 0
                && !c
                    .keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
                && c.super_name.as_deref().is_some_and(|sup| {
                    is_known_safe_horiz_super(sup) || safe_program_supers.contains(sup)
                })
                && !c.interfaces.iter().any(|i| i == "java/io/Serializable")
                && c.annotations.is_empty()
        })
        .map(|c| c.name.as_str())
        .collect();

    if candidate_shape_names.len() < 2 {
        return;
    }

    // Build type -> implementing/subclassing candidate names so external `x.getClass()` calls
    // (where `x` has an interface or superclass type) block horizontal merging of those candidates.
    let mut candidates_by_super_or_iface: FxHashMap<&str, Vec<&str>> = FxHashMap::default();
    let cls_idx_by_name_h: FxHashMap<&str, usize> = program
        .classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.as_str(), i))
        .collect();
    for cls in &program.classes {
        if !candidate_shape_names.contains(cls.name.as_str()) {
            continue;
        }
        let mut q: Vec<&str> = Vec::new();
        let mut seen: FxHashSet<&str> = FxHashSet::default();
        if let Some(sup) = cls.super_name.as_deref() {
            q.push(sup);
        }
        for iface in &cls.interfaces {
            q.push(iface.as_str());
        }
        while let Some(anc) = q.pop() {
            if !seen.insert(anc)
                || anc == "java/lang/Object"
                || anc.starts_with("kotlin/jvm/functions/")
                || matches!(
                    anc,
                    "kotlin/Function"
                        | "kotlin/jvm/internal/FunctionBase"
                        | "kotlin/jvm/internal/Lambda"
                        | "kotlin/coroutines/Continuation"
                        | "kotlin/coroutines/jvm/internal/BaseContinuationImpl"
                        | "kotlin/coroutines/jvm/internal/ContinuationImpl"
                        | "kotlin/coroutines/jvm/internal/SuspendLambda"
                        | "kotlin/coroutines/jvm/internal/RestrictedSuspendLambda"
                )
            {
                continue;
            }
            candidates_by_super_or_iface
                .entry(anc)
                .or_default()
                .push(cls.name.as_str());
            if let Some(&aci) = cls_idx_by_name_h.get(anc) {
                let ac = &program.classes[aci];
                if let Some(sup) = ac.super_name.as_deref() {
                    q.push(sup);
                }
                for iface in &ac.interfaces {
                    q.push(iface.as_str());
                }
            }
        }
    }

    let unsafe_horiz: FxHashSet<String> = program
        .classes
        .par_iter()
        .fold(
            || FxHashSet::<String>::default(),
            |mut bad, cls| {
                let self_name = cls.name.as_str();
                let allow_self_checkcast = matches!(
                    cls.super_name.as_deref(),
                    Some(
                        "kotlin/coroutines/jvm/internal/SuspendLambda"
                            | "kotlin/coroutines/jvm/internal/RestrictedSuspendLambda"
                    )
                );
                if let Some(sup) = &cls.super_name {
                    bad.insert(sup.clone());
                }
                for iface in &cls.interfaces {
                    bad.insert(iface.clone());
                }
                for f in &cls.fields {
                    record_desc_class(&f.descriptor, &mut bad);
                }
                for m in &cls.methods {
                    record_method_sig_classes(&m.descriptor, &mut bad);
                    let mut val_uses: Option<Vec<u32>> = None;
                    for blk in &m.blocks {
                        for ch in &blk.catch_handlers {
                            if let Some(ct) = &ch.catch_type {
                                bad.insert(ct.clone());
                            }
                        }
                        for stmt in &blk.insns {
                            match &stmt.insn {
                                IrInsn::ConstClass { descriptor, .. }
                                | IrInsn::NewArray {
                                    array_desc: descriptor,
                                    ..
                                }
                                | IrInsn::InstanceOf {
                                    type_desc: descriptor,
                                    ..
                                } => record_desc_class(descriptor, &mut bad),
                                IrInsn::CheckCast { type_desc, .. } => {
                                    if !(allow_self_checkcast
                                        && descriptor_to_internal_opt(type_desc) == Some(self_name))
                                    {
                                        record_desc_class(type_desc, &mut bad);
                                    }
                                }
                                IrInsn::GetField { owner, .. }
                                | IrInsn::PutField { owner, .. }
                                | IrInsn::GetStatic { owner, .. }
                                | IrInsn::PutStatic { owner, .. }
                                    if owner.as_str() != self_name =>
                                {
                                    bad.insert(owner.clone());
                                }
                                IrInsn::Invoke {
                                    dst,
                                    owner,
                                    name,
                                    descriptor,
                                    args,
                                    ..
                                } if name == "getClass"
                                    && descriptor == "()Ljava/lang/Class;" =>
                                {
                                    if candidate_shape_names.contains(self_name) {
                                        bad.insert(self_name.to_owned());
                                    }
                                    let observed = dst.is_some_and(|d| {
                                        let counts = val_uses
                                            .get_or_insert_with(|| super::count_value_uses(m));
                                        counts.get(d.0 as usize).copied().unwrap_or(0) > 0
                                    });
                                    if observed {
                                        if candidate_shape_names.contains(owner.as_str()) {
                                            bad.insert(owner.clone());
                                        }
                                        if let Some(subs) =
                                            candidates_by_super_or_iface.get(owner.as_str())
                                        {
                                            for &s in subs {
                                                bad.insert(s.to_owned());
                                            }
                                        }
                                        if let Some(&recv) = args.first()
                                            && let Some(IrType::Ref(rdesc)) =
                                                m.value_types.get(recv.0 as usize)
                                            && let Some(r_int) = descriptor_to_internal_opt(rdesc)
                                        {
                                            if candidate_shape_names.contains(r_int) {
                                                bad.insert(r_int.to_owned());
                                            }
                                            if let Some(subs) =
                                                candidates_by_super_or_iface.get(r_int)
                                            {
                                                for &s in subs {
                                                    bad.insert(s.to_owned());
                                                }
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                bad
            },
        )
        .reduce(
            || FxHashSet::default(),
            |mut a, b| {
                a.extend(b);
                a
            },
        );

    let access = AccessLookup::build(program);
    let mut candidates: Vec<HorizLeafCandidate> = Vec::new();

    for (ci, cls) in program.classes.iter().enumerate() {
        if !candidate_shape_names.contains(cls.name.as_str()) || unsafe_horiz.contains(&cls.name) {
            continue;
        }
        let fields_ok = cls.fields.iter().all(|f| {
            (f.access_flags & ACC_STATIC) == 0
                && f.annotations.is_empty()
                && !f
                    .keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
        });
        if !fields_ok {
            continue;
        }
        if cls.methods.iter().any(|m| {
            m.name == "<clinit>"
                || ((m.access_flags & ACC_STATIC) != 0 && m.name != "<init>")
                || (m.access_flags & (ACC_SYNCHRONIZED | ACC_NATIVE | ACC_ABSTRACT)) != 0
                || m.keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
                || m.blocks.iter().any(|b| {
                    b.insns
                        .iter()
                        .any(|s| matches!(s.insn, IrInsn::MonitorEnter { .. }))
                })
        }) {
            continue;
        }

        let Some(ctor) = analyze_leaf_ctor(cls, &safe_program_ctors) else {
            continue;
        };

        let mut virtual_pairs: Vec<(HorizMethodSig, usize)> = Vec::new();
        let mut priv_helper_idxs: Vec<usize> = Vec::new();
        let mut bad_methods = false;
        let mut max_method_insns = 0usize;
        let mut max_method_catches = 0usize;

        for (mi, m) in cls.methods.iter().enumerate() {
            if mi == ctor.ctor_idx {
                continue;
            }
            if m.blocks.is_empty() {
                bad_methods = true;
                break;
            }
            let icount: usize = m.blocks.iter().map(|b| b.insns.len()).sum();
            max_method_insns = max_method_insns.max(icount);
            let ccount: usize = m.blocks.iter().map(|b| b.catch_handlers.len()).sum();
            max_method_catches = max_method_catches.max(ccount);
            if (m.access_flags & ACC_PRIVATE) != 0 {
                priv_helper_idxs.push(mi);
            } else {
                if !m.annotations.is_empty() || m.parameter_annotations.iter().any(|p| !p.is_empty())
                {
                    bad_methods = true;
                    break;
                }
                let mut ex = m.exceptions.clone();
                ex.sort();
                virtual_pairs.push((
                    HorizMethodSig {
                        name: m.name.clone(),
                        descriptor: m.descriptor.clone(),
                        access_flags: m.access_flags,
                        exceptions: ex,
                    },
                    mi,
                ));
            }
        }
        if bad_methods || virtual_pairs.is_empty() {
            continue;
        }
        virtual_pairs.sort_by(|a, b| a.0.cmp(&b.0));
        // Disallow overloaded/duplicate signatures (impossible in valid Java, safe guard).
        if virtual_pairs.windows(2).any(|w| w[0].0.name == w[1].0.name && w[0].0.descriptor == w[1].0.descriptor) {
            continue;
        }

        let mut field_entries: Vec<(String, String, String)> = cls
            .fields
            .iter()
            .map(|f| {
                (
                    erased_desc(&f.descriptor).to_owned(),
                    f.name.clone(),
                    f.descriptor.clone(),
                )
            })
            .collect();
        field_entries.sort();
        let erased_fields: Vec<String> = field_entries.iter().map(|e| e.0.clone()).collect();
        let mut field_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut field_plan = Vec::with_capacity(field_entries.len());
        for (ed, on, od) in field_entries {
            let occ = field_counts.entry(ed.clone()).or_insert(0);
            let occ_idx = *occ;
            *occ += 1;
            field_plan.push((occ_idx, on, od, ed));
        }

        let mut interfaces = cls.interfaces.clone();
        interfaces.sort();

        let super_non_pub = ctor.super_name != "java/lang/Object"
            && (access
                .cls_flags(&ctor.super_name)
                .is_some_and(|cf| (cf & ACC_PUBLIC) == 0)
                || ext
                    .classes
                    .get(ctor.super_name.as_str())
                    .is_some_and(|info| (info.access_flags & ACC_PUBLIC) == 0));
        let has_non_public_virtual_method = virtual_pairs
            .iter()
            .any(|(sig, _)| (sig.access_flags & (ACC_PUBLIC | ACC_PRIVATE)) == 0);
        let pkg = if super_non_pub
            || has_non_public_virtual_method
            || access.cls_references_non_public(cls, ext)
        {
            package_of(&cls.name).to_owned()
        } else {
            String::new()
        };

        let virtual_sigs = virtual_pairs.iter().map(|(s, _)| s.clone()).collect();
        let virtual_idxs = virtual_pairs.into_iter().map(|(_, i)| i).collect();

        candidates.push(HorizLeafCandidate {
            cls_idx: ci,
            pkg,
            interfaces,
            erased_fields,
            field_counts,
            field_plan,
            ctor,
            virtual_sigs,
            virtual_idxs,
            priv_helper_idxs,
            max_method_insns,
            max_method_catches,
        });
    }

    if candidates.len() < 2 {
        return;
    }

    #[derive(Clone, Hash, PartialEq, Eq, PartialOrd, Ord)]
    struct HorizKey {
        pkg: String,
        super_name: String,
        interfaces: Vec<String>,
        virtual_sigs: Vec<HorizMethodSig>,
    }

    let mut buckets: FxHashMap<HorizKey, Vec<usize>> = FxHashMap::default();
    for (i, c) in candidates.iter().enumerate() {
        buckets
            .entry(HorizKey {
                pkg: c.pkg.clone(),
                super_name: c.ctor.super_name.clone(),
                interfaces: c.interfaces.clone(),
                virtual_sigs: c.virtual_sigs.clone(),
            })
            .or_default()
            .push(i);
    }

    let mut ordered_keys: Vec<HorizKey> = buckets.keys().cloned().collect();
    ordered_keys.sort();

    let mut existing_names: FxHashSet<String> =
        program.classes.iter().map(|c| c.name.clone()).collect();
    let mut next_group_idx = 0usize;
    let mut to_remove: FxHashSet<usize> = FxHashSet::default();
    let mut redirects: FxHashMap<String, HorizGroupRedirect> = FxHashMap::default();
    let mut new_groups: Vec<IrClass> = Vec::new();

    struct OpenHorizChunk<'a> {
        items: Vec<usize>,
        insns: usize,
        catches: usize,
        min_fields: usize,
        pool: BTreeMap<&'a str, usize>,
        pool_total: usize,
        ctor_shapes: FxHashMap<&'a [String], (&'a str, &'a [SuperInitArg])>,
    }

    for key in ordered_keys {
        let mut indices = buckets[&key].clone();
        indices.sort_by(|&a, &b| {
            let ca = &candidates[a];
            let cb = &candidates[b];
            ca.erased_fields
                .len()
                .cmp(&cb.erased_fields.len())
                .then_with(|| ca.erased_fields.cmp(&cb.erased_fields))
                .then_with(|| ca.ctor.ctor_param_erased.cmp(&cb.ctor.ctor_param_erased))
                .then_with(|| ca.ctor.super_ctor_desc.cmp(&cb.ctor.super_ctor_desc))
                .then_with(|| ca.ctor.super_ctor_args.cmp(&cb.ctor.super_ctor_args))
                .then_with(|| {
                    program.classes[ca.cls_idx]
                        .name
                        .cmp(&program.classes[cb.cls_idx].name)
                })
        });
        if indices.len() < 2 {
            continue;
        }
        let mut open_chunks: Vec<OpenHorizChunk<'_>> = Vec::new();
        for c_pos in indices {
            let cand = &candidates[c_pos];
            let cost = cand.max_method_insns;
            let catch_cost = cand.max_method_catches;
            if cost > MAX_HORIZ_GROUP_METHOD_INSNS || catch_cost > MAX_HORIZ_GROUP_METHOD_CATCHES {
                continue;
            }
            let c_fields_len = cand.erased_fields.len();
            let c_ctor_key = cand.ctor.ctor_param_erased.as_slice();
            let c_super = (
                cand.ctor.super_ctor_desc.as_str(),
                cand.ctor.super_ctor_args.as_slice(),
            );

            let mut placed = false;
            for ch in &mut open_chunks {
                if ch.items.len() >= MAX_HORIZ_GROUP_CLASSES
                    || ch.insns + cost > MAX_HORIZ_GROUP_METHOD_INSNS
                    || ch.catches + catch_cost > MAX_HORIZ_GROUP_METHOD_CATCHES
                {
                    continue;
                }
                if let Some(&prev_super) = ch.ctor_shapes.get(c_ctor_key)
                    && prev_super != c_super
                {
                    continue;
                }
                let mut next_total = ch.pool_total;
                for (desc, &cnt) in &cand.field_counts {
                    let prev_cnt = ch.pool.get(desc.as_str()).copied().unwrap_or(0);
                    if cnt > prev_cnt {
                        next_total += cnt - prev_cnt;
                    }
                }
                let next_min = ch.min_fields.min(c_fields_len);
                if next_total.saturating_sub(next_min) > 2 {
                    continue;
                }
                ch.items.push(c_pos);
                ch.insns += cost;
                ch.catches += catch_cost;
                ch.min_fields = next_min;
                ch.pool_total = next_total;
                for (desc, &cnt) in &cand.field_counts {
                    let e = ch.pool.entry(desc.as_str()).or_insert(0);
                    if cnt > *e {
                        *e = cnt;
                    }
                }
                ch.ctor_shapes.entry(c_ctor_key).or_insert(c_super);
                placed = true;
                break;
            }
            if !placed {
                let mut pool = BTreeMap::new();
                for (desc, &cnt) in &cand.field_counts {
                    pool.insert(desc.as_str(), cnt);
                }
                let mut ctor_shapes = FxHashMap::default();
                ctor_shapes.insert(c_ctor_key, c_super);
                open_chunks.push(OpenHorizChunk {
                    items: vec![c_pos],
                    insns: cost,
                    catches: catch_cost,
                    min_fields: c_fields_len,
                    pool,
                    pool_total: c_fields_len,
                    ctor_shapes,
                });
            }
        }

        for chunk_st in open_chunks {
            let chunk = chunk_st.items;
            if chunk.len() < 2 {
                continue;
            }
            let prefix = if key.pkg.is_empty() {
                String::new()
            } else {
                format!("{}/", key.pkg)
            };
            let group_name = loop {
                let cand = format!("{prefix}$r8x$HorizGroup${next_group_idx}");
                next_group_idx += 1;
                if existing_names.insert(cand.clone()) {
                    break cand;
                }
            };
            let group_desc = format!("L{group_name};");
            let members: Vec<&HorizLeafCandidate> =
                chunk.iter().map(|&idx| &candidates[idx]).collect();

            let mut group_cls = build_horiz_group_class(
                &group_name,
                &group_desc,
                &key.super_name,
                &key.interfaces,
                &key.virtual_sigs,
                &members,
                &program.classes,
            );
            for (slot_id, &cand_idx) in chunk.iter().enumerate() {
                let cand = &candidates[cand_idx];
                let constructor = format!("(I{})V", cand.ctor.ctor_param_erased.concat());
                crate::art_profile::merge_class_profile(&program.classes[cand.cls_idx], &mut group_cls, Some(&constructor));
                to_remove.insert(cand.cls_idx);
                redirects.insert(
                    program.classes[cand.cls_idx].name.clone(),
                    HorizGroupRedirect {
                        group_name: group_name.clone(),
                        group_desc: group_desc.clone(),
                        group_ctor_desc: constructor,
                        slot_id,
                    },
                );
            }
            new_groups.push(group_cls);
        }
    }

    if new_groups.is_empty() {
        return;
    }

    let mut kept_classes =
        Vec::with_capacity(program.classes.len() - to_remove.len() + new_groups.len());
    for (ci, cls) in program.classes.drain(..).enumerate() {
        if !to_remove.contains(&ci) {
            kept_classes.push(cls);
        }
    }
    program.classes = kept_classes;
    program.classes.extend(new_groups);

    program.classes.par_iter_mut().for_each(|cls| {
        cls.inner_classes.retain(|ic| {
            !redirects.contains_key(&ic.inner_class)
                && ic
                    .outer_class
                    .as_ref()
                    .is_none_or(|oc| !redirects.contains_key(oc))
        });
        for m in &mut cls.methods {
            for ty in &mut m.value_types {
                if let IrType::Ref(d) = ty
                    && let Some(internal) = d.strip_prefix('L').and_then(|s| s.strip_suffix(';'))
                    && let Some(redir) = redirects.get(internal)
                {
                    *d = redir.group_desc.clone();
                }
            }
            let mut value_types = std::mem::take(&mut m.value_types);
            for blk in &mut m.blocks {
                let mut needs_insert = false;
                for stmt in &mut blk.insns {
                    match &mut stmt.insn {
                        IrInsn::NewInstance { class_desc, .. } => {
                            if let Some(internal) =
                                class_desc.strip_prefix('L').and_then(|s| s.strip_suffix(';'))
                                && let Some(redir) = redirects.get(internal)
                            {
                                *class_desc = redir.group_desc.clone();
                            }
                        }
                        IrInsn::Invoke {
                            kind, owner, name, ..
                        } => {
                            if let Some(redir) = redirects.get(owner.as_str()) {
                                if *kind == DexInvokeKind::Direct && name == "<init>" {
                                    needs_insert = true;
                                } else {
                                    *owner = redir.group_name.clone();
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if needs_insert {
                    let old_insns = std::mem::take(&mut blk.insns);
                    let mut new_insns = Vec::with_capacity(old_insns.len() + 2);
                    for stmt in old_insns {
                        if let IrInsn::Invoke {
                            dst,
                            kind: DexInvokeKind::Direct,
                            owner,
                            name,
                            args,
                            ..
                        } = &stmt.insn
                            && name == "<init>"
                            && let Some(redir) = redirects.get(owner.as_str())
                        {
                            let id_v = alloc_ir_val(IrType::Int, &mut value_types);
                            new_insns.push(Stmt {
                                line: stmt.line,
                                insn: IrInsn::ConstInt {
                                    dst: id_v,
                                    value: redir.slot_id as i32,
                                },
                            });
                            let mut new_args = Vec::with_capacity(1 + args.len());
                            new_args.push(args[0]);
                            new_args.push(id_v);
                            new_args.extend_from_slice(&args[1..]);
                            new_insns.push(Stmt {
                                line: stmt.line,
                                insn: IrInsn::Invoke {
                                    dst: *dst,
                                    kind: DexInvokeKind::Direct,
                                    owner: redir.group_name.clone(),
                                    name: "<init>".to_owned(),
                                    descriptor: redir.group_ctor_desc.clone(),
                                    args: new_args,
                                },
                            });
                        } else {
                            new_insns.push(stmt);
                        }
                    }
                    blk.insns = new_insns;
                }
            }
            m.value_types = value_types;
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn rewrite_horiz_member_insn(
    insn: &IrInsn,
    remap_v: &dyn Fn(ValueId) -> ValueId,
    member_name: &str,
    group_name: &str,
    field_remap: &FxHashMap<(&str, &str), (String, String, String)>,
    priv_method_remap: &FxHashMap<(&str, &str), String>,
    value_types: &mut Vec<IrType>,
    out: &mut Vec<IrInsn>,
) -> bool {
    match insn {
        IrInsn::GetField {
            dst,
            object,
            owner,
            name,
            descriptor,
            kind,
        } if owner == member_name => {
            if let Some((canon_name, canon_desc, orig_desc)) =
                field_remap.get(&(name.as_str(), descriptor.as_str()))
            {
                if canon_desc != orig_desc {
                    let raw_v = alloc_ir_val(IrType::Ref("Ljava/lang/Object;".to_owned()), value_types);
                    out.push(IrInsn::GetField {
                        dst: raw_v,
                        object: remap_v(*object),
                        owner: group_name.to_owned(),
                        name: canon_name.clone(),
                        descriptor: canon_desc.clone(),
                        kind: RegKind::Ref,
                    });
                    out.push(IrInsn::CheckCast {
                        dst: remap_v(*dst),
                        value: raw_v,
                        type_desc: orig_desc.clone(),
                    });
                } else {
                    out.push(IrInsn::GetField {
                        dst: remap_v(*dst),
                        object: remap_v(*object),
                        owner: group_name.to_owned(),
                        name: canon_name.clone(),
                        descriptor: canon_desc.clone(),
                        kind: *kind,
                    });
                }
            } else {
                // Inherited superclass field (e.g. `label` / `completion` in SuspendLambda).
                out.push(IrInsn::GetField {
                    dst: remap_v(*dst),
                    object: remap_v(*object),
                    owner: group_name.to_owned(),
                    name: name.clone(),
                    descriptor: descriptor.clone(),
                    kind: *kind,
                });
            }
            true
        }
        IrInsn::PutField {
            src,
            object,
            owner,
            name,
            descriptor,
            kind,
        } if owner == member_name => {
            if let Some((canon_name, canon_desc, _)) =
                field_remap.get(&(name.as_str(), descriptor.as_str()))
            {
                out.push(IrInsn::PutField {
                    src: remap_v(*src),
                    object: remap_v(*object),
                    owner: group_name.to_owned(),
                    name: canon_name.clone(),
                    descriptor: canon_desc.clone(),
                    kind: *kind,
                });
            } else {
                out.push(IrInsn::PutField {
                    src: remap_v(*src),
                    object: remap_v(*object),
                    owner: group_name.to_owned(),
                    name: name.clone(),
                    descriptor: descriptor.clone(),
                    kind: *kind,
                });
            }
            true
        }
        IrInsn::CheckCast {
            dst,
            value,
            type_desc,
        } if descriptor_to_internal_opt(type_desc) == Some(member_name) => {
            out.push(IrInsn::CheckCast {
                dst: remap_v(*dst),
                value: remap_v(*value),
                type_desc: format!("L{group_name};"),
            });
            true
        }
        IrInsn::Invoke {
            dst,
            kind,
            owner,
            name,
            descriptor,
            args,
        } if owner == member_name && name != "<init>" => {
            let new_name = priv_method_remap
                .get(&(name.as_str(), descriptor.as_str()))
                .cloned()
                .unwrap_or_else(|| name.clone());
            out.push(IrInsn::Invoke {
                dst: dst.map(remap_v),
                kind: *kind,
                owner: group_name.to_owned(),
                name: new_name,
                descriptor: descriptor.clone(),
                args: args.iter().map(|&a| remap_v(a)).collect(),
            });
            true
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_horiz_group_class(
    group_name: &str,
    group_desc: &str,
    super_name: &str,
    interfaces: &[String],
    virtual_sigs: &[HorizMethodSig],
    members: &[&HorizLeafCandidate],
    classes: &[IrClass],
) -> IrClass {
    let group_ty = IrType::Ref(group_desc.to_owned());

    let mut pool_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for cand in members {
        for (ed, &cnt) in &cand.field_counts {
            let e = pool_counts.entry(ed.as_str()).or_insert(0);
            if cnt > *e {
                *e = cnt;
            }
        }
    }
    let mut pool_fields: Vec<String> = Vec::new();
    let mut type_start_slot: FxHashMap<&str, usize> = FxHashMap::default();
    for (ed, cnt) in &pool_counts {
        type_start_slot.insert(*ed, pool_fields.len());
        for _ in 0..*cnt {
            pool_fields.push((*ed).to_owned());
        }
    }

    let mut fields = Vec::with_capacity(1 + pool_fields.len());
    fields.push(IrField {
        access_flags: ACC_PRIVATE | ACC_FINAL | ACC_SYNTHETIC,
        name: "$id".to_owned(),
        descriptor: "I".to_owned(),
        constant_value: None,
        signature: None,
        annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED,
    });
    for (i, desc) in pool_fields.iter().enumerate() {
        fields.push(IrField {
            access_flags: ACC_PRIVATE | ACC_SYNTHETIC,
            name: format!("f${i}"),
            descriptor: desc.clone(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED,
        });
    }

    let mut per_member_field_remaps: Vec<FxHashMap<(&str, &str), (String, String, String)>> =
        Vec::with_capacity(members.len());
    let mut per_member_priv_remaps: Vec<FxHashMap<(&str, &str), String>> =
        Vec::with_capacity(members.len());
    let mut moved_priv_helpers: Vec<IrMethod> = Vec::new();
    let mut used_method_sigs: FxHashSet<(String, String)> = virtual_sigs
        .iter()
        .map(|s| (s.name.clone(), s.descriptor.clone()))
        .collect();

    for (slot, cand) in members.iter().enumerate() {
        let member = &classes[cand.cls_idx];
        let mem_desc = format!("L{};", member.name);
        let mut f_map = FxHashMap::default();
        for (occ_idx, orig_n, orig_d, erased_d) in &cand.field_plan {
            let pool_slot = type_start_slot[erased_d.as_str()] + *occ_idx;
            f_map.insert(
                (orig_n.as_str(), orig_d.as_str()),
                (format!("f${pool_slot}"), erased_d.clone(), orig_d.clone()),
            );
        }
        let mut p_map = FxHashMap::default();
        for &mi in &cand.priv_helper_idxs {
            let pm = &member.methods[mi];
            let mut k = 0usize;
            let new_name = loop {
                let c = if k == 0 {
                    format!("{}$h{slot}", pm.name)
                } else {
                    format!("{}$h{slot}_{k}", pm.name)
                };
                k += 1;
                if used_method_sigs.insert((c.clone(), pm.descriptor.clone())) {
                    break c;
                }
            };
            p_map.insert((pm.name.as_str(), pm.descriptor.as_str()), new_name);
        }

        // Now clone private helper bodies rewriting internal member fields/methods.
        for &mi in &cand.priv_helper_idxs {
            let pm = &member.methods[mi];
            let new_name = p_map[&(pm.name.as_str(), pm.descriptor.as_str())].clone();
            let mut cloned_m = pm.clone();
            cloned_m.name = new_name;
            for ty in &mut cloned_m.value_types {
                if let IrType::Ref(d) = ty
                    && d == &mem_desc
                {
                    *d = group_desc.to_owned();
                }
            }
            let mut vtypes = std::mem::take(&mut cloned_m.value_types);
            let id_fn = |v: ValueId| v;
            for blk in &mut cloned_m.blocks {
                let has_own = blk.insns.iter().any(|s| match &s.insn {
                    IrInsn::GetField { owner, .. }
                    | IrInsn::PutField { owner, .. }
                    | IrInsn::Invoke { owner, .. } => owner == &member.name,
                    IrInsn::CheckCast { type_desc, .. } => {
                        descriptor_to_internal_opt(type_desc) == Some(member.name.as_str())
                    }
                    _ => false,
                });
                if !has_own {
                    continue;
                }
                let old_insns = std::mem::take(&mut blk.insns);
                let mut new_insns = Vec::with_capacity(old_insns.len());
                for s in old_insns {
                    let mut custom = Vec::new();
                    if rewrite_horiz_member_insn(
                        &s.insn,
                        &id_fn,
                        &member.name,
                        group_name,
                        &f_map,
                        &p_map,
                        &mut vtypes,
                        &mut custom,
                    ) {
                        for i in custom {
                            new_insns.push(Stmt {
                                line: s.line,
                                insn: i,
                            });
                        }
                    } else {
                        new_insns.push(s);
                    }
                }
                blk.insns = new_insns;
            }
            cloned_m.value_types = vtypes;
            moved_priv_helpers.push(cloned_m);
        }

        per_member_field_remaps.push(f_map);
        per_member_priv_remaps.push(p_map);
    }

    // Group members by distinct `ctor_param_erased` shape and emit one `<init>(I...)V` per shape.
    let mut ctor_groups: BTreeMap<&[String], Vec<(usize, &HorizLeafCandidate)>> = BTreeMap::new();
    for (slot_id, &cand) in members.iter().enumerate() {
        ctor_groups
            .entry(cand.ctor.ctor_param_erased.as_slice())
            .or_default()
            .push((slot_id, cand));
    }

    let mut methods = Vec::with_capacity(ctor_groups.len() + virtual_sigs.len() + moved_priv_helpers.len());
    for (ctor_param_erased, shape_members) in ctor_groups {
        let shape_ctor_desc = format!("(I{})V", ctor_param_erased.concat());
        let super_ctor_desc = &shape_members[0].1.ctor.super_ctor_desc;
        let super_ctor_args = &shape_members[0].1.ctor.super_ctor_args;

        let mut init_types = vec![group_ty.clone(), IrType::Int];
        let mut init_entry_insns = vec![
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: ValueId(0),
                    slot_offset: 0,
                    ty: group_ty.clone(),
                },
            },
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: ValueId(1),
                    slot_offset: 1,
                    ty: IrType::Int,
                },
            },
        ];
        let mut ctor_slot = 2u16;
        let mut shared_ctor_param_by_orig_slot: Vec<(u16, ValueId)> = Vec::new();
        for p_desc in ctor_param_erased {
            let ty = IrType::from_descriptor(p_desc)
                .unwrap_or(IrType::Ref("Ljava/lang/Object;".to_owned()));
            let wide = ty.is_wide();
            let pv = alloc_ir_val(ty.clone(), &mut init_types);
            init_entry_insns.push(Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: pv,
                    slot_offset: ctor_slot,
                    ty,
                },
            });
            shared_ctor_param_by_orig_slot.push((ctor_slot - 1, pv));
            ctor_slot += if wide { 2 } else { 1 };
        }
        let init_ins_size = ctor_slot;
        let super_param_descs = parse_method_descriptor(super_ctor_desc)
            .map(|(ps, _)| ps)
            .unwrap_or_default();
        let mut super_call_args = Vec::with_capacity(super_ctor_args.len());
        for (apos, arg) in super_ctor_args.iter().enumerate() {
            match arg {
                SuperInitArg::This => super_call_args.push(ValueId(0)),
                SuperInitArg::ConstInt(iv) => {
                    let cv = alloc_ir_val(IrType::Int, &mut init_types);
                    init_entry_insns.push(Stmt {
                        line: None,
                        insn: IrInsn::ConstInt { dst: cv, value: *iv },
                    });
                    super_call_args.push(cv);
                }
                SuperInitArg::ParamIdx(pi) => {
                    let raw_v = shared_ctor_param_by_orig_slot[*pi].1;
                    let expected_desc = super_param_descs
                        .get(apos.saturating_sub(1))
                        .copied()
                        .unwrap_or("Ljava/lang/Object;");
                    let erased_p = ctor_param_erased
                        .get(*pi)
                        .map(String::as_str)
                        .unwrap_or("Ljava/lang/Object;");
                    if erased_p != expected_desc
                        && (expected_desc.starts_with('L') || expected_desc.starts_with('['))
                    {
                        let cast_v = alloc_ir_val(
                            IrType::from_descriptor(expected_desc)
                                .unwrap_or(IrType::Ref(expected_desc.to_owned())),
                            &mut init_types,
                        );
                        init_entry_insns.push(Stmt {
                            line: None,
                            insn: IrInsn::CheckCast {
                                dst: cast_v,
                                value: raw_v,
                                type_desc: expected_desc.to_owned(),
                            },
                        });
                        super_call_args.push(cast_v);
                    } else {
                        super_call_args.push(raw_v);
                    }
                }
            }
        }
        init_entry_insns.push(Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: super_name.to_owned(),
                name: "<init>".to_owned(),
                descriptor: super_ctor_desc.clone(),
                args: super_call_args,
            },
        });
        init_entry_insns.push(Stmt {
            line: None,
            insn: IrInsn::PutField {
                src: ValueId(1),
                object: ValueId(0),
                owner: group_name.to_owned(),
                name: "$id".to_owned(),
                descriptor: "I".to_owned(),
                kind: RegKind::Prim32,
            },
        });

        let mut init_blocks = vec![BasicBlock {
            id: BlockId(0),
            insns: init_entry_insns,
            terminator: Terminator::Goto(BlockId(1)),
            catch_handlers: Vec::new(),
        }];
        let mut init_switch_cases = Vec::with_capacity(shape_members.len());

        for &(slot_id, cand) in &shape_members {
            let member = &classes[cand.cls_idx];
            let src_init = &member.methods[cand.ctor.ctor_idx];
            let mut stripped_init = src_init.clone();
            stripped_init.blocks[0]
                .insns
                .remove(cand.ctor.super_init_stmt_idx);

            let mut param_orig_by_slot: FxHashMap<u16, (ValueId, &str, &str)> = FxHashMap::default();
            let mut p_idx = 0usize;
            for stmt in &stripped_init.blocks[0].insns {
                if let IrInsn::Param {
                    dst, slot_offset, ..
                } = stmt.insn
                    && slot_offset > 0
                {
                    let orig_d = cand.ctor.ctor_param_orig[p_idx].as_str();
                    let erased_d = cand.ctor.ctor_param_erased[p_idx].as_str();
                    param_orig_by_slot.insert(slot_offset, (dst, orig_d, erased_d));
                    p_idx += 1;
                }
            }

            let mem_desc = format!("L{};", member.name);
            let val_base = init_types.len() as u32;
            init_types.extend(stripped_init.value_types.iter().map(|t| match t {
                IrType::Ref(d) if d == &mem_desc => group_ty.clone(),
                other => other.clone(),
            }));
            let remap_v = |v: ValueId| ValueId(v.0 + val_base);
            let bb_base = init_blocks.len() as u32;
            let mut bb_map = FxHashMap::default();
            for (bi, b) in stripped_init.blocks.iter().enumerate() {
                bb_map.insert(b.id, BlockId(bb_base + bi as u32));
            }
            init_switch_cases.push((slot_id as i32, bb_map[&stripped_init.blocks[0].id]));

            for (bi, cblk) in stripped_init.blocks.iter().enumerate() {
                let mut insns = Vec::with_capacity(cblk.insns.len());
                if bi == 0 {
                    for &(orig_slot, shared_v) in &shared_ctor_param_by_orig_slot {
                        if let Some(&(orig_dst, orig_d, erased_d)) =
                            param_orig_by_slot.get(&orig_slot)
                        {
                            if orig_d != erased_d {
                                insns.push(Stmt {
                                    line: None,
                                    insn: IrInsn::CheckCast {
                                        dst: remap_v(orig_dst),
                                        value: shared_v,
                                        type_desc: orig_d.to_owned(),
                                    },
                                });
                            } else {
                                let kind =
                                    stripped_init.value_types[orig_dst.0 as usize].reg_kind();
                                insns.push(Stmt {
                                    line: None,
                                    insn: IrInsn::Copy {
                                        dst: remap_v(orig_dst),
                                        src: shared_v,
                                        kind,
                                    },
                                });
                            }
                        }
                    }
                }
                for stmt in &cblk.insns {
                    match &stmt.insn {
                        IrInsn::Param {
                            dst,
                            slot_offset: 0,
                            ty,
                        } => {
                            insns.push(Stmt {
                                line: stmt.line,
                                insn: IrInsn::Copy {
                                    dst: remap_v(*dst),
                                    src: ValueId(0),
                                    kind: ty.reg_kind(),
                                },
                            });
                        }
                        IrInsn::Param { .. } => {}
                        other => {
                            let mut custom = Vec::new();
                            if rewrite_horiz_member_insn(
                                other,
                                &remap_v,
                                &member.name,
                                group_name,
                                &per_member_field_remaps[slot_id],
                                &per_member_priv_remaps[slot_id],
                                &mut init_types,
                                &mut custom,
                            ) {
                                for i in custom {
                                    insns.push(Stmt {
                                        line: stmt.line,
                                        insn: i,
                                    });
                                }
                            } else {
                                let mut cloned = other.clone();
                                if let Some(d) = insn_def_mut_helper(&mut cloned) {
                                    *d = remap_v(*d);
                                }
                                visit_insn_uses_mut(&mut cloned, |v| *v = remap_v(*v));
                                insns.push(Stmt {
                                    line: stmt.line,
                                    insn: cloned,
                                });
                            }
                        }
                    }
                }
                let mut term = cblk.terminator.clone();
                visit_term_uses_mut(&mut term, |v| *v = remap_v(*v));
                rewrite_block_targets(&mut term, &bb_map);
                let catch_handlers = cblk
                    .catch_handlers
                    .iter()
                    .map(|ch| {
                        let mut ch2 = ch.clone();
                        if let Some(&nb) = bb_map.get(&ch2.target_bb) {
                            ch2.target_bb = nb;
                        }
                        ch2
                    })
                    .collect();
                init_blocks.push(BasicBlock {
                    id: bb_map[&cblk.id],
                    insns,
                    terminator: term,
                    catch_handlers,
                });
            }
        }

        if init_switch_cases.len() == 1 {
            init_blocks[0].terminator = Terminator::Goto(init_switch_cases[0].1);
        } else {
            let first_init_case = init_switch_cases[0].1;
            init_blocks[0].terminator = Terminator::Switch {
                value: ValueId(1),
                cases: init_switch_cases,
                default_bb: first_init_case,
                line: None,
            };
        }

        methods.push(IrMethod {
            access_flags: ACC_PUBLIC | ACC_SYNTHETIC,
            name: "<init>".to_owned(),
            descriptor: shape_ctor_desc,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: init_blocks,
            value_types: init_types,
            ins_size: init_ins_size,
        });
    }

    // Build switched dispatchers for each shared virtual method signature.
    for (v_pos, sig) in virtual_sigs.iter().enumerate() {
        let mut v_types = vec![group_ty.clone()];
        let mut entry_insns = vec![Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: ValueId(0),
                slot_offset: 0,
                ty: group_ty.clone(),
            },
        }];
        let mut shared_params: FxHashMap<u16, ValueId> = FxHashMap::default();
        shared_params.insert(0, ValueId(0));
        let mut v_slot = 1u16;
        if let Some((params, _)) = parse_method_descriptor(&sig.descriptor) {
            for p in params {
                let ty = IrType::from_descriptor(p)
                    .unwrap_or(IrType::Ref("Ljava/lang/Object;".to_owned()));
                let wide = ty.is_wide();
                let pv = alloc_ir_val(ty.clone(), &mut v_types);
                entry_insns.push(Stmt {
                    line: None,
                    insn: IrInsn::Param {
                        dst: pv,
                        slot_offset: v_slot,
                        ty,
                    },
                });
                shared_params.insert(v_slot, pv);
                v_slot += if wide { 2 } else { 1 };
            }
        }
        let v_ins_size = v_slot;
        let id_val = alloc_ir_val(IrType::Int, &mut v_types);
        entry_insns.push(Stmt {
            line: None,
            insn: IrInsn::GetField {
                dst: id_val,
                object: ValueId(0),
                owner: group_name.to_owned(),
                name: "$id".to_owned(),
                descriptor: "I".to_owned(),
                kind: RegKind::Prim32,
            },
        });
        let mut v_blocks = vec![BasicBlock {
            id: BlockId(0),
            insns: entry_insns,
            terminator: Terminator::Goto(BlockId(1)),
            catch_handlers: Vec::new(),
        }];
        let mut v_cases = Vec::with_capacity(members.len());
        let mut v_mapped_lines: Vec<crate::ir::MappedLineRange> = Vec::new();
        let mut next_synth_line = 1u32;

        for (slot_id, cand) in members.iter().enumerate() {
            let member = &classes[cand.cls_idx];
            let src_m = &member.methods[cand.virtual_idxs[v_pos]];
            let f_map = &per_member_field_remaps[slot_id];
            let p_map = &per_member_priv_remaps[slot_id];
            let start_bb_idx = v_blocks.len();
            splice_method_body(
                &mut v_blocks,
                &mut v_types,
                &mut v_cases,
                slot_id as i32,
                member,
                group_name,
                &group_ty,
                src_m,
                &shared_params,
                |insn, remap_v, vtypes, out| {
                    rewrite_horiz_member_insn(
                        insn,
                        remap_v,
                        &member.name,
                        group_name,
                        f_map,
                        p_map,
                        vtypes,
                        out,
                    )
                },
            );
            remap_horiz_branch_lines(
                &mut v_blocks[start_bb_idx..],
                &member.name,
                src_m,
                &mut next_synth_line,
                &mut v_mapped_lines,
            );
        }
        let first_case = v_cases[0].1;
        v_blocks[0].terminator = Terminator::Switch {
            value: id_val,
            cases: v_cases,
            default_bb: first_case,
            line: None,
        };
        methods.push(IrMethod {
            access_flags: sig.access_flags,
            name: sig.name.clone(),
            descriptor: sig.descriptor.clone(),
            exceptions: sig.exceptions.clone(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: v_mapped_lines,
            blocks: v_blocks,
            value_types: v_types,
            ins_size: v_ins_size,
        });
    }

    methods.extend(moved_priv_helpers);

    IrClass {
        access_flags: ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
        name: group_name.to_owned(),
        super_name: Some(super_name.to_owned()),
        interfaces: interfaces.to_vec(),
        source_file: None,
        signature: None,
        nest_host: None,
        nest_members: Vec::new(),
        enclosing_method: None,
        inner_classes: Vec::new(),
        annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED,
        fields,
        methods,
    }
}

/// Remap line numbers inside spliced horizontal-merge blocks into synthetic `MappedLineRange`
/// entries attributing every instruction back to its original merged member class and method.
fn remap_horiz_branch_lines(
    blocks: &mut [BasicBlock],
    member_orig_class: &str,
    src_m: &IrMethod,
    next_synth_line: &mut u32,
    out_mapped: &mut Vec<crate::ir::MappedLineRange>,
) {
    let mut line_remap: FxHashMap<u32, u32> = FxHashMap::default();
    let mut alloc_line = |orig_line: u32| -> u32 {
        if let Some(&mapped) = line_remap.get(&orig_line) {
            return mapped;
        }
        let synth = *next_synth_line;
        *next_synth_line += 1;
        line_remap.insert(orig_line, synth);
        if let Some(existing) = src_m
            .mapped_lines
            .iter()
            .find(|r| r.mapped_start <= orig_line && orig_line <= r.mapped_end)
        {
            out_mapped.push(crate::ir::MappedLineRange {
                mapped_start: synth,
                mapped_end: synth,
                frames: existing.frames.clone(),
                outline_callsite: existing.outline_callsite.clone(),
            });
        } else {
            out_mapped.push(crate::ir::MappedLineRange {
                mapped_start: synth,
                mapped_end: synth,
                frames: vec![crate::ir::InlineFrame {
                    orig_class: member_orig_class.to_owned(),
                    orig_method: src_m.name.clone(),
                    orig_descriptor: src_m.descriptor.clone(),
                    orig_line,
                    synthesized: false,
                }],
                outline_callsite: None,
            });
        }
        synth
    };

    for blk in blocks {
        for stmt in &mut blk.insns {
            if let Some(l) = stmt.line {
                stmt.line = Some(alloc_line(l));
            }
        }
        match &mut blk.terminator {
            Terminator::Return(_, l)
            | Terminator::Throw(_, l)
            | Terminator::IfZero { line: l, .. }
            | Terminator::IfCmp { line: l, .. }
            | Terminator::Switch { line: l, .. } => {
                if let Some(orig) = *l {
                    *l = Some(alloc_line(orig));
                }
            }
            Terminator::Goto(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BinOp, PrimKind};

    fn mk_basic_ctor(owner: &str, super_cls: &str, params: &[(&str, IrType)], field_store: Option<(&str, &str, usize)>) -> IrMethod {
        let mut desc = String::from("(");
        let mut vtypes = vec![IrType::Ref(format!("L{owner};"))];
        let mut insns = vec![Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: ValueId(0),
                slot_offset: 0,
                ty: IrType::Ref(format!("L{owner};")),
            },
        }];
        let mut slot = 1u16;
        let mut pvals = Vec::new();
        for &(pdesc, ref pty) in params {
            desc.push_str(pdesc);
            let id = ValueId(vtypes.len() as u32);
            vtypes.push(pty.clone());
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: id,
                    slot_offset: slot,
                    ty: pty.clone(),
                },
            });
            pvals.push(id);
            slot += if pty.is_wide() { 2 } else { 1 };
        }
        desc.push_str(")V");
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: super_cls.to_owned(),
                name: "<init>".to_owned(),
                descriptor: "()V".to_owned(),
                args: vec![ValueId(0)],
            },
        });
        if let Some((fname, fdesc, pidx)) = field_store {
            let kind = if fdesc.starts_with('L') {
                RegKind::Ref
            } else {
                RegKind::Prim32
            };
            insns.push(Stmt {
                line: None,
                insn: IrInsn::PutField {
                    src: pvals[pidx],
                    object: ValueId(0),
                    owner: owner.to_owned(),
                    name: fname.to_owned(),
                    descriptor: fdesc.to_owned(),
                    kind,
                },
            });
        }
        IrMethod {
            access_flags: ACC_PUBLIC,
            name: "<init>".to_owned(),
            descriptor: desc,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns,
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vtypes,
            ins_size: slot,
        }
    }

    #[test]
    fn vertical_merge_collapses_single_subclass_and_respects_const_class() {
        let base = IrClass {
            access_flags: ACC_PUBLIC | ACC_ABSTRACT,
            name: "p/Base".to_owned(),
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
                access_flags: ACC_PROTECTED,
                name: "x".to_owned(),
                descriptor: "I".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![
                mk_basic_ctor("p/Base", "java/lang/Object", &[("I", IrType::Int)], Some(("x", "I", 0))),
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "calc".to_owned(),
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
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref("Lp/Base;".to_owned()),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::GetField {
                                    dst: ValueId(1),
                                    object: ValueId(0),
                                    owner: "p/Base".to_owned(),
                                    name: "x".to_owned(),
                                    descriptor: "I".to_owned(),
                                    kind: RegKind::Prim32,
                                },
                            },
                        ],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lp/Base;".to_owned()), IrType::Int],
                    ins_size: 1,
                },
            ],
        };

        let mut sub_ctor = mk_basic_ctor("p/Sub", "p/Base", &[("I", IrType::Int)], None);
        if let IrInsn::Invoke {
            descriptor, args, ..
        } = &mut sub_ctor.blocks[0].insns[2].insn
        {
            *descriptor = "(I)V".to_owned();
            args.push(ValueId(1));
        }

        let sub = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Sub".to_owned(),
            super_name: Some("p/Base".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: vec![IrField {
                access_flags: ACC_PRIVATE,
                name: "x".to_owned(),
                descriptor: "I".to_owned(), // collides with Base.x!
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![
                sub_ctor,
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "calc".to_owned(),
                    descriptor: "()I".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref("Lp/Sub;".to_owned()),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: Some(ValueId(1)),
                                    kind: DexInvokeKind::Super,
                                    owner: "p/Base".to_owned(),
                                    name: "calc".to_owned(),
                                    descriptor: "()I".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::ConstInt {
                                    dst: ValueId(2),
                                    value: 10,
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Binary {
                                    dst: ValueId(3),
                                    op: BinOp::Add,
                                    kind: PrimKind::Int,
                                    lhs: ValueId(1),
                                    rhs: ValueId(2),
                                },
                            },
                        ],
                        terminator: Terminator::Return(Some(ValueId(3)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref("Lp/Sub;".to_owned()),
                        IrType::Int,
                        IrType::Int,
                        IrType::Int,
                    ],
                    ins_size: 1,
                },
            ],
        };

        let mut prog = IrProgram {
            classes: vec![base, sub],
        };
        vertical_class_merge(&mut prog, &ExternalHierarchy::default());
        assert_eq!(prog.classes.len(), 1, "p/Base must merge into p/Sub");
        let merged = &prog.classes[0];
        assert_eq!(merged.name, "p/Sub");
        assert_eq!(merged.super_name.as_deref(), Some("java/lang/Object"));
        assert_eq!(merged.fields.len(), 2); // sub.x + disambiguated base.$r8x$vf$0$x
        let sub_calc = merged.methods.iter().find(|m| m.name == "calc").unwrap();
        // super.calc() must have been rewritten to Direct invoke on Sub.$r8x$vsuper$0$calc.
        assert!(sub_calc.blocks.iter().flat_map(|b| &b.insns).any(|s| matches!(
            &s.insn,
            IrInsn::Invoke { kind: DexInvokeKind::Direct, owner, name, .. }
            if owner == "p/Sub" && name.starts_with("$r8x$vsuper$")
        )));
        // Base.<init> should be inlined cleanly (Object.<init> invoked directly, no Super.<init> left).
        let merged_ctor = merged.methods.iter().find(|m| m.name == "<init>").unwrap();
        assert!(!merged_ctor.blocks.iter().flat_map(|b| &b.insns).any(|s| matches!(
            &s.insn,
            IrInsn::Invoke { owner, name, .. } if owner == "p/Base" && name == "<init>"
        )));
        assert!(merged_ctor.blocks.iter().flat_map(|b| &b.insns).any(|s| matches!(
            &s.insn,
            IrInsn::Invoke { owner, name, .. } if owner == "java/lang/Object" && name == "<init>"
        )));

        // Negative test: ConstClass on Base must prevent vertical merge!
        let base2 = IrClass {
            access_flags: ACC_PUBLIC | ACC_ABSTRACT,
            name: "p/GuardedBase".to_owned(),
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
            methods: vec![mk_basic_ctor("p/GuardedBase", "java/lang/Object", &[], None)],
        };
        let mut sub2_ctor = mk_basic_ctor("p/GuardedSub", "p/GuardedBase", &[], None);
        sub2_ctor.blocks[0].insns.push(Stmt {
            line: None,
            insn: IrInsn::ConstClass {
                dst: ValueId(1),
                descriptor: "Lp/GuardedBase;".to_owned(),
            },
        });
        sub2_ctor.value_types.push(IrType::Ref("Ljava/lang/Class;".to_owned()));
        let sub2 = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/GuardedSub".to_owned(),
            super_name: Some("p/GuardedBase".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![sub2_ctor],
        };
        let mut prog2 = IrProgram {
            classes: vec![base2, sub2],
        };
        vertical_class_merge(&mut prog2, &ExternalHierarchy::default());
        assert_eq!(prog2.classes.len(), 2, "ConstClass must block vertical merge");
    }

    #[test]
    fn horizontal_merge_merges_static_utils_and_leaf_siblings_and_guards_instanceof() {
        let mk_util = |name: &str, ret_v: i32| IrClass {
            access_flags: ACC_PUBLIC,
            name: name.to_owned(),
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
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "val".to_owned(),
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
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(0),
                            value: ret_v,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(0)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Int],
                ins_size: 0,
            }],
        };

        let mk_leaf = |name: &str, tag_desc: &str| IrClass {
            access_flags: ACC_PUBLIC,
            name: name.to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: vec!["p/Iface".to_owned()],
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: vec![IrField {
                access_flags: ACC_PRIVATE | ACC_FINAL,
                name: "tag".to_owned(),
                descriptor: tag_desc.to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![
                mk_basic_ctor(
                    name,
                    "java/lang/Object",
                    &[(tag_desc, IrType::Ref(tag_desc.to_owned()))],
                    Some(("tag", tag_desc, 0)),
                ),
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "run".to_owned(),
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
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref(format!("L{name};")),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::GetField {
                                    dst: ValueId(1),
                                    object: ValueId(0),
                                    owner: name.to_owned(),
                                    name: "tag".to_owned(),
                                    descriptor: tag_desc.to_owned(),
                                    kind: RegKind::Ref,
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::NewInstance {
                                    dst: ValueId(2),
                                    class_desc: format!("L{name};"),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Direct,
                                    owner: name.to_owned(),
                                    name: "<init>".to_owned(),
                                    descriptor: format!("({tag_desc})V"),
                                    args: vec![ValueId(2), ValueId(1)],
                                },
                            },
                        ],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref(format!("L{name};")),
                        IrType::Ref(tag_desc.to_owned()),
                        IrType::Ref(format!("L{name};")),
                    ],
                    ins_size: 1,
                },
            ],
        };

        let guarded = mk_leaf("p/LeafGuarded", "Ljava/lang/String;");
        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Main".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "main".to_owned(),
                descriptor: "(Ljava/lang/String;)I".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Static,
                                owner: "p/UtilA".to_owned(),
                                name: "val".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: Vec::new(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(2)),
                                kind: DexInvokeKind::Static,
                                owner: "p/UtilB".to_owned(),
                                name: "val".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: Vec::new(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(3),
                                class_desc: "Lp/LeafA;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/LeafA".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(Ljava/lang/String;)V".to_owned(),
                                args: vec![ValueId(3), ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::InstanceOf {
                                dst: ValueId(4),
                                value: ValueId(0),
                                type_desc: "Lp/LeafGuarded;".to_owned(),
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Int,
                    IrType::Int,
                    IrType::Ref("Lp/LeafA;".to_owned()),
                    IrType::Int,
                ],
                ins_size: 1,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![
                caller,
                mk_util("p/UtilA", 1),
                mk_util("p/UtilB", 2),
                mk_leaf("p/LeafA", "Ljava/lang/String;"),
                mk_leaf("p/LeafB", "Ljava/lang/CharSequence;"),
                guarded,
            ],
        };
        horizontal_class_merge(&mut prog, &ExternalHierarchy::default());

        // UtilA+UtilB -> StaticGroup$0; LeafA+LeafB -> HorizGroup$0; Main & LeafGuarded remain -> 4 classes!
        assert_eq!(prog.classes.len(), 4);
        assert!(prog.classes.iter().any(|c| c.name.contains("$r8x$StaticGroup$")));
        let horiz = prog
            .classes
            .iter()
            .find(|c| c.name.contains("$r8x$HorizGroup$"))
            .expect("missing HorizGroup");
        let run_m = horiz
            .methods
            .iter()
            .find(|m| m.name == "run")
            .expect("missing HorizGroup.run");
        let mut init_calls_to_group = 0usize;
        for blk in &run_m.blocks {
            for stmt in &blk.insns {
                if let IrInsn::Invoke {
                    owner,
                    name,
                    descriptor,
                    args,
                    ..
                } = &stmt.insn
                    && name == "<init>"
                {
                    assert!(
                        owner != "p/LeafA" && owner != "p/LeafB",
                        "unrewritten self-<init> in HorizGroup.run: {owner}"
                    );
                    if owner == &horiz.name {
                        assert_eq!(descriptor, "(ILjava/lang/Object;)V");
                        assert_eq!(args.len(), 3);
                        init_calls_to_group += 1;
                    }
                }
            }
        }
        assert_eq!(init_calls_to_group, 2);
        assert!(prog.classes.iter().any(|c| c.name == "p/LeafGuarded"));
        assert!(!prog.classes.iter().any(|c| c.name == "p/UtilA" || c.name == "p/LeafA"));
    }

    #[test]
    fn merges_suspend_lambda_siblings_with_self_checkcast_and_super_init_args() {
        let mk_suspend = |name: &str, cap_desc: &str, ret_val: i32| {
            let self_desc = format!("L{name};");
            let self_ty = IrType::Ref(self_desc.clone());
            let ctor_desc = format!("({cap_desc}Lkotlin/coroutines/Continuation;)V");
            let ctor = IrMethod {
                access_flags: ACC_PUBLIC,
                name: "<init>".to_owned(),
                descriptor: ctor_desc.clone(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: self_ty.clone(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref(cap_desc.to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(2),
                                slot_offset: 2,
                                ty: IrType::Ref("Lkotlin/coroutines/Continuation;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::PutField {
                                src: ValueId(1),
                                object: ValueId(0),
                                owner: name.to_owned(),
                                name: "$cap".to_owned(),
                                descriptor: cap_desc.to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(3),
                                value: 2,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "kotlin/coroutines/jvm/internal/SuspendLambda".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(ILkotlin/coroutines/Continuation;)V".to_owned(),
                                args: vec![ValueId(0), ValueId(3), ValueId(2)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    self_ty.clone(),
                    IrType::Ref(cap_desc.to_owned()),
                    IrType::Ref("Lkotlin/coroutines/Continuation;".to_owned()),
                    IrType::Int,
                ],
                ins_size: 3,
            };

            let create = IrMethod {
                access_flags: ACC_PUBLIC | ACC_FINAL,
                name: "create".to_owned(),
                descriptor: "(Ljava/lang/Object;Lkotlin/coroutines/Continuation;)Lkotlin/coroutines/Continuation;"
                    .to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: self_ty.clone(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(2),
                                slot_offset: 2,
                                ty: IrType::Ref("Lkotlin/coroutines/Continuation;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::GetField {
                                dst: ValueId(3),
                                object: ValueId(0),
                                owner: name.to_owned(),
                                name: "$cap".to_owned(),
                                descriptor: cap_desc.to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(4),
                                class_desc: self_desc.clone(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: name.to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: ctor_desc.clone(),
                                args: vec![ValueId(4), ValueId(3), ValueId(2)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(4)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    self_ty.clone(),
                    IrType::Ref("Ljava/lang/Object;".to_owned()),
                    IrType::Ref("Lkotlin/coroutines/Continuation;".to_owned()),
                    IrType::Ref(cap_desc.to_owned()),
                    self_ty.clone(),
                ],
                ins_size: 3,
            };

            let invoke = IrMethod {
                access_flags: ACC_PUBLIC | ACC_FINAL,
                name: "invoke".to_owned(),
                descriptor: "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: self_ty.clone(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(2),
                                slot_offset: 2,
                                ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::CheckCast {
                                dst: ValueId(3),
                                value: ValueId(2),
                                type_desc: "Lkotlin/coroutines/Continuation;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(4)),
                                kind: DexInvokeKind::Virtual,
                                owner: name.to_owned(),
                                name: "create".to_owned(),
                                descriptor: "(Ljava/lang/Object;Lkotlin/coroutines/Continuation;)Lkotlin/coroutines/Continuation;"
                                    .to_owned(),
                                args: vec![ValueId(0), ValueId(1), ValueId(3)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::CheckCast {
                                dst: ValueId(5),
                                value: ValueId(4),
                                type_desc: self_desc.clone(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(6)),
                                kind: DexInvokeKind::Virtual,
                                owner: name.to_owned(),
                                name: "invokeSuspend".to_owned(),
                                descriptor: "(Ljava/lang/Object;)Ljava/lang/Object;".to_owned(),
                                args: vec![ValueId(5), ValueId(1)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(6)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    self_ty.clone(),
                    IrType::Ref("Ljava/lang/Object;".to_owned()),
                    IrType::Ref("Ljava/lang/Object;".to_owned()),
                    IrType::Ref("Lkotlin/coroutines/Continuation;".to_owned()),
                    IrType::Ref("Lkotlin/coroutines/Continuation;".to_owned()),
                    self_ty.clone(),
                    IrType::Ref("Ljava/lang/Object;".to_owned()),
                ],
                ins_size: 3,
            };

            let invoke_suspend = IrMethod {
                access_flags: ACC_PUBLIC | ACC_FINAL,
                name: "invokeSuspend".to_owned(),
                descriptor: "(Ljava/lang/Object;)Ljava/lang/Object;".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: self_ty.clone(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::GetField {
                                dst: ValueId(2),
                                object: ValueId(0),
                                owner: name.to_owned(),
                                name: "label".to_owned(),
                                descriptor: "I".to_owned(),
                                kind: RegKind::Prim32,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(3),
                                value: ret_val,
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    self_ty,
                    IrType::Ref("Ljava/lang/Object;".to_owned()),
                    IrType::Int,
                    IrType::Int,
                ],
                ins_size: 2,
            };

            IrClass {
                access_flags: ACC_PUBLIC | ACC_FINAL,
                name: name.to_owned(),
                super_name: Some("kotlin/coroutines/jvm/internal/SuspendLambda".to_owned()),
                interfaces: vec!["kotlin/jvm/functions/Function2".to_owned()],
                source_file: None,
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                fields: vec![IrField {
                    access_flags: ACC_PRIVATE | ACC_FINAL,
                    name: "$cap".to_owned(),
                    descriptor: cap_desc.to_owned(),
                    constant_value: None,
                    signature: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                }],
                methods: vec![ctor, create, invoke, invoke_suspend],
            }
        };

        let mut caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Main".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "run".to_owned(),
                descriptor: "(Ljava/lang/String;Lkotlin/coroutines/Continuation;)Ljava/lang/Object;"
                    .to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Lkotlin/coroutines/Continuation;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(2),
                                class_desc: "Lp/SusA$1;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/SusA$1".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(Ljava/lang/String;Lkotlin/coroutines/Continuation;)V"
                                    .to_owned(),
                                args: vec![ValueId(2), ValueId(0), ValueId(1)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(3),
                                class_desc: "Lp/SusB$1;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/SusB$1".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor:
                                    "(Ljava/lang/CharSequence;Lkotlin/coroutines/Continuation;)V"
                                        .to_owned(),
                                args: vec![ValueId(3), ValueId(0), ValueId(1)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(2)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Ref("Lkotlin/coroutines/Continuation;".to_owned()),
                    IrType::Ref("Lp/SusA$1;".to_owned()),
                    IrType::Ref("Lp/SusB$1;".to_owned()),
                ],
                ins_size: 2,
            }],
        };
        let _ = &mut caller;

        let mut prog = IrProgram {
            classes: vec![
                caller,
                mk_suspend("p/SusA$1", "Ljava/lang/String;", 1),
                mk_suspend("p/SusB$1", "Ljava/lang/CharSequence;", 2),
            ],
        };
        horizontal_class_merge(&mut prog, &ExternalHierarchy::default());

        assert_eq!(prog.classes.len(), 2, "SusA$1 and SusB$1 must merge into 1 HorizGroup");
        let horiz = prog
            .classes
            .iter()
            .find(|c| c.name.contains("$r8x$HorizGroup$"))
            .expect("missing HorizGroup for SuspendLambda");
        assert_eq!(
            horiz.super_name.as_deref(),
            Some("kotlin/coroutines/jvm/internal/SuspendLambda")
        );
        let init_m = horiz.methods.iter().find(|m| m.name == "<init>").unwrap();
        assert_eq!(
            init_m.descriptor,
            "(ILjava/lang/Object;Ljava/lang/Object;)V"
        );
        assert!(init_m.blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Direct,
                owner,
                name,
                descriptor,
                args,
                ..
            } if owner == "kotlin/coroutines/jvm/internal/SuspendLambda"
                && name == "<init>"
                && descriptor == "(ILkotlin/coroutines/Continuation;)V"
                && args.len() == 3
        )));
        assert!(init_m.blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::CheckCast { type_desc, .. } if type_desc == "Lkotlin/coroutines/Continuation;"
        )));

        let invoke_m = horiz.methods.iter().find(|m| m.name == "invoke").unwrap();
        let horiz_desc = format!("L{};", horiz.name);
        assert!(invoke_m.blocks.iter().any(|b| b.insns.iter().any(|s| {
            matches!(&s.insn, IrInsn::CheckCast { type_desc, .. } if type_desc == &horiz_desc)
        })));
        let inv_sus_m = horiz
            .methods
            .iter()
            .find(|m| m.name == "invokeSuspend")
            .unwrap();
        assert!(inv_sus_m.blocks.iter().any(|b| b.insns.iter().any(|s| {
            matches!(&s.insn, IrInsn::GetField { owner, name, .. } if owner == &horiz.name && name == "label")
        })));
    }

    #[test]
    fn vertical_merge_preserves_inherited_super_invoke_across_two_rounds() {
        let mk_ret_method = |owner: &str, name: &str, desc: &str, ret_ty: IrType, insn: IrInsn| {
            IrMethod {
                access_flags: ACC_PUBLIC,
                name: name.to_owned(),
                descriptor: desc.to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref(format!("L{owner};")),
                            },
                        },
                        Stmt { line: None, insn },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref(format!("L{owner};")), ret_ty],
                ins_size: 1,
            }
        };

        let mk_super_call_method = |caller: &str,
                                    super_owner: &str,
                                    name: &str,
                                    target_name: &str,
                                    desc: &str,
                                    ret_ty: IrType| {
            IrMethod {
                access_flags: ACC_PUBLIC,
                name: name.to_owned(),
                descriptor: desc.to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref(format!("L{caller};")),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Super,
                                owner: super_owner.to_owned(),
                                name: target_name.to_owned(),
                                descriptor: desc.to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref(format!("L{caller};")), ret_ty],
                ins_size: 1,
            }
        };

        let grand = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/GrandSuper".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::INSTANTIATED,
            fields: Vec::new(),
            methods: vec![
                mk_basic_ctor("p/GrandSuper", "java/lang/Object", &[], None),
                mk_ret_method(
                    "p/GrandSuper",
                    "foo",
                    "()J",
                    IrType::Long,
                    IrInsn::ConstLong {
                        dst: ValueId(1),
                        value: 1,
                    },
                ),
                mk_ret_method(
                    "p/GrandSuper",
                    "bar",
                    "()I",
                    IrType::Int,
                    IrInsn::ConstInt {
                        dst: ValueId(1),
                        value: 2,
                    },
                ),
            ],
        };

        let sup = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Sup".to_owned(),
            super_name: Some("p/GrandSuper".to_owned()),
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
            methods: vec![
                mk_basic_ctor("p/Sup", "p/GrandSuper", &[], None),
                mk_ret_method(
                    "p/Sup",
                    "baz",
                    "()I",
                    IrType::Int,
                    IrInsn::ConstInt {
                        dst: ValueId(1),
                        value: 3,
                    },
                ),
            ],
        };

        let sub = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Sub".to_owned(),
            super_name: Some("p/Sup".to_owned()),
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
            methods: vec![
                mk_basic_ctor("p/Sub", "p/Sup", &[], None),
                mk_super_call_method("p/Sub", "p/Sup", "foo", "foo", "()J", IrType::Long),
                mk_super_call_method("p/Sub", "p/Sup", "other", "baz", "()I", IrType::Int),
            ],
        };

        let subsub = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/SubSub".to_owned(),
            super_name: Some("p/Sub".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::INSTANTIATED,
            fields: Vec::new(),
            methods: vec![
                mk_basic_ctor("p/SubSub", "p/Sub", &[], None),
                mk_super_call_method("p/SubSub", "p/Sub", "bar", "bar", "()I", IrType::Int),
            ],
        };

        let mut prog = IrProgram {
            classes: vec![grand, sup, sub, subsub],
        };
        vertical_class_merge(&mut prog, &ExternalHierarchy::default());

        assert_eq!(prog.classes.len(), 2, "p/Sup and p/Sub must both merge into p/SubSub");
        let leaf = prog
            .classes
            .iter()
            .find(|c| c.name == "p/SubSub")
            .expect("missing p/SubSub");
        assert_eq!(leaf.super_name.as_deref(), Some("p/GrandSuper"));

        for m in &leaf.methods {
            for b in &m.blocks {
                for s in &b.insns {
                    if let IrInsn::Invoke {
                        kind: DexInvokeKind::Super,
                        owner,
                        ..
                    } = &s.insn
                    {
                        assert_ne!(owner, "p/SubSub", "invoke-super must never target self in {}", m.name);
                        assert_ne!(owner, "p/Sub");
                        assert_ne!(owner, "p/Sup");
                    }
                }
            }
        }

        let foo = leaf.methods.iter().find(|m| m.name == "foo").unwrap();
        assert!(foo.blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Super,
                owner,
                name,
                ..
            } if owner == "p/GrandSuper" && name == "foo"
        )));

        let bar = leaf.methods.iter().find(|m| m.name == "bar").unwrap();
        assert!(bar.blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Super,
                owner,
                name,
                ..
            } if owner == "p/GrandSuper" && name == "bar"
        )));

        let other = leaf.methods.iter().find(|m| m.name == "other").unwrap();
        assert!(other.blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Direct,
                owner,
                name,
                ..
            } if owner == "p/SubSub" && name.contains("$r8x$vsuper$") && name.ends_with("$baz")
        )));
    }

    #[test]
    fn vertical_interface_merge_rewrites_invoke_interface_to_virtual_and_chains_to_class() {
        let iface_a = IrClass {
            access_flags: ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            name: "p/IfaceA".to_owned(),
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
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_ABSTRACT,
                name: "foo".to_owned(),
                descriptor: "()I".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: Vec::new(),
                value_types: Vec::new(),
                ins_size: 1,
            }],
        };

        let iface_b = IrClass {
            access_flags: ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            name: "p/IfaceB".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: vec!["p/IfaceA".to_owned()],
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC, // interface default method!
                name: "defM".to_owned(),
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
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lp/IfaceB;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(1),
                                value: 77,
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lp/IfaceB;".to_owned()), IrType::Int],
                ins_size: 1,
            }],
        };

        // Annotation interface must NEVER merge.
        let ann_iface = IrClass {
            access_flags: ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT | ACC_ANNOTATION,
            name: "p/MyAnn".to_owned(),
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
            methods: Vec::new(),
        };

        let impl_cls = IrClass {
            access_flags: ACC_PUBLIC | ACC_FINAL,
            name: "p/Impl".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: vec!["p/IfaceB".to_owned(), "p/MyAnn".to_owned()],
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::INSTANTIATED,
            fields: Vec::new(),
            methods: vec![
                mk_basic_ctor("p/Impl", "java/lang/Object", &[], None),
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "foo".to_owned(),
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
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref("Lp/Impl;".to_owned()),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::ConstInt {
                                    dst: ValueId(1),
                                    value: 42,
                                },
                            },
                        ],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lp/Impl;".to_owned()), IrType::Int],
                    ins_size: 1,
                },
            ],
        };

        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Caller".to_owned(),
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
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "useIt".to_owned(),
                descriptor: "(Lp/IfaceB;)I".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lp/IfaceB;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Interface,
                                owner: "p/IfaceA".to_owned(),
                                name: "foo".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(2)),
                                kind: DexInvokeKind::Interface,
                                owner: "p/IfaceB".to_owned(),
                                name: "defM".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Binary {
                                dst: ValueId(3),
                                op: BinOp::Add,
                                kind: PrimKind::Int,
                                lhs: ValueId(1),
                                rhs: ValueId(2),
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(3)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/IfaceB;".to_owned()),
                    IrType::Int,
                    IrType::Int,
                    IrType::Int,
                ],
                ins_size: 1,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![iface_a, iface_b, ann_iface, impl_cls, caller],
        };
        vertical_class_merge(&mut prog, &ExternalHierarchy::default());

        assert!(
            !prog.classes.iter().any(|c| c.name == "p/IfaceA" || c.name == "p/IfaceB"),
            "both single-impl interfaces must merge into p/Impl"
        );
        assert!(prog.classes.iter().any(|c| c.name == "p/MyAnn"), "@interface must remain");

        let impl_c = prog.classes.iter().find(|c| c.name == "p/Impl").unwrap();
        assert_eq!(impl_c.interfaces, vec!["p/MyAnn".to_owned()]);
        assert!(impl_c.methods.iter().any(|m| m.name == "defM"));

        let caller_m = &prog.classes.iter().find(|c| c.name == "p/Caller").unwrap().methods[0];
        assert_eq!(caller_m.descriptor, "(Lp/Impl;)I");
        for stmt in &caller_m.blocks[0].insns {
            if let IrInsn::Invoke { kind, owner, .. } = &stmt.insn {
                assert_eq!(*kind, DexInvokeKind::Virtual, "interface invoke must become virtual!");
                assert_eq!(owner, "p/Impl");
            }
        }
    }

    #[test]
    fn horizontal_merge_combines_leaf_siblings_with_different_ctor_and_field_shapes() {
        let mk_leaf_var = |name: &str, fds: Vec<(&str, &str)>, ret_val: i32| {
            let ctor_params: Vec<(&str, IrType)> = fds
                .iter()
                .map(|&(fd, _)| (fd, IrType::from_descriptor(fd).unwrap()))
                .collect();
            let mut ctor = mk_basic_ctor(name, "java/lang/Object", &ctor_params, None);
            // Insert field puts right before Return.
            let p_vals: Vec<ValueId> = ctor.blocks[0]
                .insns
                .iter()
                .filter_map(|s| match s.insn {
                    IrInsn::Param {
                        dst, slot_offset, ..
                    } if slot_offset > 0 => Some(dst),
                    _ => None,
                })
                .collect();
            for ((fd, fnm), pv) in fds.iter().zip(p_vals.into_iter()) {
                let kind = if fd.starts_with('L') {
                    RegKind::Ref
                } else {
                    RegKind::Prim32
                };
                ctor.blocks[0].insns.push(Stmt {
                    line: None,
                    insn: IrInsn::PutField {
                        src: pv,
                        object: ValueId(0),
                        owner: name.to_owned(),
                        name: (*fnm).to_owned(),
                        descriptor: (*fd).to_owned(),
                        kind,
                    },
                });
            }

            let compute = if fds.is_empty() {
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "compute".to_owned(),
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
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref(format!("L{name};")),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::ConstInt {
                                    dst: ValueId(1),
                                    value: ret_val,
                                },
                            },
                        ],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref(format!("L{name};")), IrType::Int],
                    ins_size: 1,
                }
            } else {
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "compute".to_owned(),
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
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref(format!("L{name};")),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::GetField {
                                    dst: ValueId(1),
                                    object: ValueId(0),
                                    owner: name.to_owned(),
                                    name: fds[0].1.to_owned(),
                                    descriptor: fds[0].0.to_owned(),
                                    kind: RegKind::Prim32,
                                },
                            },
                        ],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref(format!("L{name};")), IrType::Int],
                    ins_size: 1,
                }
            };

            IrClass {
                access_flags: ACC_PUBLIC,
                name: name.to_owned(),
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: vec!["p/Task".to_owned()],
                source_file: None,
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                fields: fds
                    .iter()
                    .map(|&(fd, fnm)| IrField {
                        access_flags: ACC_PRIVATE,
                        name: fnm.to_owned(),
                        descriptor: fd.to_owned(),
                        constant_value: None,
                        signature: None,
                        annotations: Vec::new(),
                        keep_flags: KeepFlags::REACHABLE,
                    })
                    .collect(),
                methods: vec![ctor, compute],
            }
        };

        let l0 = mk_leaf_var("p/L0", vec![], 5);
        let l1 = mk_leaf_var("p/L1", vec![("I", "a")], 0);
        let l2 = mk_leaf_var("p/L2", vec![("I", "x"), ("Ljava/lang/String;", "s")], 0);

        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Main".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "main".to_owned(),
                descriptor: "(Ljava/lang/String;)I".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(1),
                                value: 9,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(2),
                                class_desc: "Lp/L0;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/L0".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(2)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(3),
                                class_desc: "Lp/L1;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/L1".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(I)V".to_owned(),
                                args: vec![ValueId(3), ValueId(1)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(4),
                                class_desc: "Lp/L2;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/L2".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(ILjava/lang/String;)V".to_owned(),
                                args: vec![ValueId(4), ValueId(1), ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Int,
                    IrType::Ref("Lp/L0;".to_owned()),
                    IrType::Ref("Lp/L1;".to_owned()),
                    IrType::Ref("Lp/L2;".to_owned()),
                ],
                ins_size: 1,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![caller, l0, l1, l2],
        };
        horizontal_class_merge(&mut prog, &ExternalHierarchy::default());

        assert_eq!(prog.classes.len(), 2, "L0, L1, L2 with <=2 slack fields must merge into 1 HorizGroup");
        let horiz = prog
            .classes
            .iter()
            .find(|c| c.name.contains("$r8x$HorizGroup$"))
            .unwrap();
        let mut ctors: Vec<&str> = horiz
            .methods
            .iter()
            .filter(|m| m.name == "<init>")
            .map(|m| m.descriptor.as_str())
            .collect();
        ctors.sort();
        assert_eq!(ctors, vec!["(I)V", "(II)V", "(IILjava/lang/Object;)V"]);
    }

    #[test]
    fn vertical_merge_skips_superclass_whose_members_are_pinned_by_keep_extends() {
        let mut sup_ctor = mk_basic_ctor("p/Alpha", "java/lang/Object", &[], None);
        sup_ctor.keep_flags = KeepFlags::REACHABLE;
        let sup = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Alpha".to_owned(),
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
            methods: vec![
                sup_ctor,
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "as".to_owned(),
                    descriptor: "()I".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(0),
                                value: 2,
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(0)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Int],
                    ins_size: 0,
                },
            ],
        };
        let mut sub_ctor = mk_basic_ctor("p/Beta", "p/Alpha", &[], None);
        sub_ctor.keep_flags = KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT;
        let sub = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Beta".to_owned(),
            super_name: Some("p/Alpha".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME,
            fields: Vec::new(),
            methods: vec![sub_ctor],
        };
        let mut prog = IrProgram {
            classes: vec![sup, sub],
        };
        vertical_class_merge(&mut prog, &ExternalHierarchy::default());
        assert_eq!(prog.classes.len(), 2, "p/Alpha with pinned member must not be vertically merged into p/Beta");
        assert_eq!(prog.classes[1].super_name.as_deref(), Some("p/Alpha"));
    }

    #[test]
    fn vertical_interface_merge_rewrites_param_type_enabling_checkcast_elimination() {
        let iface = IrClass {
            access_flags: ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            name: "p/SingleIf".to_owned(),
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
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_ABSTRACT,
                name: "tag".to_owned(),
                descriptor: "()I".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: Vec::new(),
                value_types: vec![IrType::Ref("Lp/SingleIf;".to_owned())],
                ins_size: 1,
            }],
        };

        let mut impl_cls = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Impl".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: vec!["p/SingleIf".to_owned()],
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::INSTANTIATED,
            fields: Vec::new(),
            methods: vec![
                mk_basic_ctor("p/Impl", "java/lang/Object", &[], None),
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "tag".to_owned(),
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
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(1),
                                value: 9,
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lp/Impl;".to_owned()), IrType::Int],
                    ins_size: 1,
                },
            ],
        };
        impl_cls.keep_flags = KeepFlags::REACHABLE | KeepFlags::INSTANTIATED;

        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Main".to_owned(),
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
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "useIf".to_owned(),
                descriptor: "(Lp/SingleIf;)I".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lp/SingleIf;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::CheckCast {
                                dst: ValueId(1),
                                value: ValueId(0),
                                type_desc: "Lp/SingleIf;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(2)),
                                kind: DexInvokeKind::Interface,
                                owner: "p/SingleIf".to_owned(),
                                name: "tag".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(1)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(2)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/SingleIf;".to_owned()),
                    IrType::Ref("Lp/SingleIf;".to_owned()),
                    IrType::Int,
                ],
                ins_size: 1,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![iface, impl_cls, caller],
        };
        vertical_class_merge(&mut prog, &ExternalHierarchy::default());

        let main = prog.classes.iter().find(|c| c.name == "p/Main").unwrap();
        let use_if = &main.methods[0];
        assert!(
            matches!(
                &use_if.blocks[0].insns[0].insn,
                IrInsn::Param { ty: IrType::Ref(d), .. } if d == "Lp/Impl;"
            ),
            "Param.ty must be rewritten from Lp/SingleIf; to Lp/Impl;"
        );

        crate::opt::const_dce::propagate_and_dce(
            &mut prog,
            &FxHashSet::default(),
            &ExternalHierarchy::default(),
        );
        let main_after = prog.classes.iter().find(|c| c.name == "p/Main").unwrap();
        assert!(
            !main_after.methods[0].blocks[0]
                .insns
                .iter()
                .any(|s| matches!(s.insn, IrInsn::CheckCast { .. })),
            "const_dce must eliminate redundant CheckCast once Param.ty is rewritten"
        );
    }
}
