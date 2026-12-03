//! Inter-procedural constant fields, intra-block constant/type propagation, branch folding,
//! CFG cleanup, and dead pure instruction elimination.

use super::{
    ACC_ANNOTATION, ACC_FINAL, ACC_NATIVE, ACC_PRIVATE, ACC_STATIC, ACC_SYNCHRONIZED,
    build_class_index, const_value_to_insn, count_value_defs, count_value_uses,
    descriptor_to_internal_opt, insn_def, insn_is_pure_dce_removable, insn_may_throw,
    is_subtype_internal, rewrite_block_targets, visit_insn_uses, visit_insn_uses_mut,
    visit_term_uses, visit_term_uses_mut,
};
use crate::ir::{
    ArrayElemKind, BinOp, BlockId, CmpCond, ConstValue, DexInvokeKind, ExternalHierarchy, IrInsn,
    IrMethod, IrProgram, IrType, PrimKind, RegKind, Terminator, UnOp, ValueId,
};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

/// Configuration options for [`propagate_and_dce_with_options`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstDceOptions {
    pub drop_redundant_null_checks: bool,
    pub lower_null_checks_to_get_class: bool,
    pub skip_entry_const_hoist: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum FoldConst {
    Int(i32),
    Long(i64),
    Float(u32),
    Double(u64),
    String(String),
    Null,
}

impl FoldConst {
    fn from_const_value(cv: &ConstValue) -> Option<Self> {
        match cv {
            ConstValue::Int(v) => Some(Self::Int(*v)),
            ConstValue::Long(v) => Some(Self::Long(*v)),
            ConstValue::Float(b) => Some(Self::Float(*b)),
            ConstValue::Double(b) => Some(Self::Double(*b)),
            ConstValue::String(s) => Some(Self::String(s.clone())),
            _ => None,
        }
    }

    fn default_for_descriptor(desc: &str) -> Option<Self> {
        match desc.as_bytes().first()? {
            b'Z' | b'B' | b'C' | b'S' | b'I' => Some(Self::Int(0)),
            b'J' => Some(Self::Long(0)),
            b'F' => Some(Self::Float(0)),
            b'D' => Some(Self::Double(0)),
            b'L' | b'[' => Some(Self::Null),
            _ => None,
        }
    }

    fn to_insn(&self, dst: ValueId, desc: &str) -> Option<IrInsn> {
        match self {
            Self::Int(v) => {
                if desc == "J" {
                    Some(IrInsn::ConstLong {
                        dst,
                        value: *v as i64,
                    })
                } else {
                    Some(IrInsn::ConstInt { dst, value: *v })
                }
            }
            Self::Long(v) => Some(IrInsn::ConstLong { dst, value: *v }),
            Self::Float(bits) => Some(IrInsn::ConstFloat { dst, bits: *bits }),
            Self::Double(bits) => Some(IrInsn::ConstDouble { dst, bits: *bits }),
            Self::String(s) => Some(IrInsn::ConstString {
                dst,
                value: s.clone(),
            }),
            Self::Null => Some(IrInsn::ConstNull { dst }),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Fact {
    Int(i32),
    Long(i64),
    Float(u32),
    Double(u64),
    Null,
    String(String),
    NonNull,
    ExactType(String),
    KnownRefType(String),
}

struct InterProcFacts {
    const_static_fields: FxHashMap<(String, String, String), FoldConst>,
    pure_const_methods: FxHashMap<(String, String, String), FoldConst>,
    pure_clinit_classes: FxHashSet<String>,
    pure_ctors: FxHashMap<(String, String), u64>,
    program_classes: FxHashSet<String>,
}

/// Perform inter-procedural + intra-method constant folding, branch pruning, CFG cleanup, and DCE.
pub fn propagate_and_dce(
    program: &mut IrProgram,
    side_effect_free_clinits: &FxHashSet<String>,
    ext: &ExternalHierarchy,
) {
    propagate_and_dce_with_options(
        program,
        side_effect_free_clinits,
        ext,
        ConstDceOptions::default(),
    );
}

/// Promote pure-constant prefix `PutStatic` initializers out of `<clinit>` into
/// `IrField::constant_value` (`static_values_off` in DEX), then remove empty `<clinit>` methods.
pub fn promote_clinit_constants_and_strip_empty(program: &mut IrProgram) {
    program.classes.par_iter_mut().for_each(|cls| {
        let Some(clinit_idx) = cls.methods.iter().position(|m| m.name == "<clinit>") else {
            return;
        };
        if cls.methods[clinit_idx]
            .keep_flags
            .contains(KeepFlags::KEPT_ROOT)
            || (cls.methods[clinit_idx].access_flags & ACC_NATIVE) != 0
        {
            return;
        }

        let is_single_clean_block = {
            let m = &cls.methods[clinit_idx];
            m.blocks.len() == 1
                && m.blocks[0].catch_handlers.is_empty()
                && matches!(m.blocks[0].terminator, Terminator::Return(None, _))
        };

        if is_single_clean_block {
            let static_field_map: FxHashMap<(String, String), usize> = cls
                .fields
                .iter()
                .enumerate()
                .filter(|(_, f)| (f.access_flags & ACC_STATIC) != 0)
                .map(|(fi, f)| ((f.name.clone(), f.descriptor.clone()), fi))
                .collect();

            let mut clinit_writes: FxHashMap<usize, usize> = FxHashMap::default();
            for stmt in &cls.methods[clinit_idx].blocks[0].insns {
                if let IrInsn::PutStatic {
                    owner,
                    name,
                    descriptor,
                    ..
                } = &stmt.insn
                    && owner == &cls.name
                    && let Some(&fi) = static_field_map.get(&(name.clone(), descriptor.clone()))
                {
                    *clinit_writes.entry(fi).or_insert(0) += 1;
                }
            }

            let mut local_consts: FxHashMap<ValueId, FoldConst> = FxHashMap::default();
            let mut promoted_fields: FxHashSet<usize> = FxHashSet::default();
            let mut promotions: Vec<(usize, usize, Option<ConstValue>)> = Vec::new();

            for (si, stmt) in cls.methods[clinit_idx].blocks[0].insns.iter().enumerate() {
                match &stmt.insn {
                    IrInsn::ConstInt { dst, value } => {
                        local_consts.insert(*dst, FoldConst::Int(*value));
                    }
                    IrInsn::ConstLong { dst, value } => {
                        local_consts.insert(*dst, FoldConst::Long(*value));
                    }
                    IrInsn::ConstFloat { dst, bits } => {
                        local_consts.insert(*dst, FoldConst::Float(*bits));
                    }
                    IrInsn::ConstDouble { dst, bits } => {
                        local_consts.insert(*dst, FoldConst::Double(*bits));
                    }
                    IrInsn::ConstString { dst, value } => {
                        local_consts.insert(*dst, FoldConst::String(value.clone()));
                    }
                    IrInsn::ConstNull { dst } => {
                        local_consts.insert(*dst, FoldConst::Null);
                    }
                    IrInsn::Copy { dst, src, .. } => {
                        if let Some(cv) = local_consts.get(src).cloned() {
                            local_consts.insert(*dst, cv);
                        } else {
                            local_consts.remove(dst);
                        }
                    }
                    IrInsn::PutStatic {
                        src,
                        owner,
                        name,
                        descriptor,
                        ..
                    } if owner == &cls.name => {
                        let Some(&fi) = static_field_map.get(&(name.clone(), descriptor.clone()))
                        else {
                            break;
                        };
                        if cls.fields[fi].constant_value.is_some()
                            || promoted_fields.contains(&fi)
                            || clinit_writes.get(&fi).copied().unwrap_or(0) != 1
                        {
                            break;
                        }
                        let Some(fc) = local_consts.get(src) else {
                            break;
                        };
                        let Some(promoted_cv) =
                            fold_const_to_static_value(&cls.fields[fi].descriptor, fc)
                        else {
                            break;
                        };
                        promoted_fields.insert(fi);
                        promotions.push((si, fi, promoted_cv));
                    }
                    _ => break,
                }
            }

            if !promotions.is_empty() {
                let mut remove_stmts = vec![false; cls.methods[clinit_idx].blocks[0].insns.len()];
                for (si, fi, cv_opt) in promotions {
                    cls.fields[fi].constant_value = cv_opt;
                    remove_stmts[si] = true;
                }
                let old = std::mem::take(&mut cls.methods[clinit_idx].blocks[0].insns);
                cls.methods[clinit_idx].blocks[0].insns = old
                    .into_iter()
                    .enumerate()
                    .filter_map(|(si, s)| (!remove_stmts[si]).then_some(s))
                    .collect();
                eliminate_dead_pure_insns(&mut cls.methods[clinit_idx]);
            }
        }

        let is_empty_clinit = {
            let m = &cls.methods[clinit_idx];
            !m.keep_flags.contains(KeepFlags::KEPT_ROOT)
                && m.blocks.len() == 1
                && m.blocks[0].insns.is_empty()
                && m.blocks[0].catch_handlers.is_empty()
                && matches!(m.blocks[0].terminator, Terminator::Return(None, _))
        };
        if is_empty_clinit {
            cls.methods.remove(clinit_idx);
        }
    });
}

fn fold_const_to_static_value(desc: &str, fc: &FoldConst) -> Option<Option<ConstValue>> {
    match (desc, fc) {
        ("Z", FoldConst::Int(v)) => {
            if *v == 0 {
                Some(None)
            } else {
                Some(Some(ConstValue::Int(1)))
            }
        }
        ("B", FoldConst::Int(v)) => {
            let narrowed = (*v as i8) as i32;
            if narrowed == 0 {
                Some(None)
            } else {
                Some(Some(ConstValue::Int(narrowed)))
            }
        }
        ("S", FoldConst::Int(v)) => {
            let narrowed = (*v as i16) as i32;
            if narrowed == 0 {
                Some(None)
            } else {
                Some(Some(ConstValue::Int(narrowed)))
            }
        }
        ("C", FoldConst::Int(v)) => {
            let narrowed = (*v as u16) as i32;
            if narrowed == 0 {
                Some(None)
            } else {
                Some(Some(ConstValue::Int(narrowed)))
            }
        }
        ("I", FoldConst::Int(v)) => {
            if *v == 0 {
                Some(None)
            } else {
                Some(Some(ConstValue::Int(*v)))
            }
        }
        ("J", FoldConst::Long(v)) => {
            if *v == 0 {
                Some(None)
            } else {
                Some(Some(ConstValue::Long(*v)))
            }
        }
        ("F", FoldConst::Float(bits)) => {
            if *bits == 0 {
                Some(None)
            } else {
                Some(Some(ConstValue::Float(*bits)))
            }
        }
        ("D", FoldConst::Double(bits)) => {
            if *bits == 0 {
                Some(None)
            } else {
                Some(Some(ConstValue::Double(*bits)))
            }
        }
        ("Ljava/lang/String;", FoldConst::String(s)) => Some(Some(ConstValue::String(s.clone()))),
        (d, FoldConst::Null) if d.starts_with('L') || d.starts_with('[') => Some(None),
        _ => None,
    }
}

/// Precomputed inter-procedural facts and class hierarchy for fast per-method post-inline optimization.
pub(crate) struct LocalOptContext {
    ipf: InterProcFacts,
    hierarchy: FxHashMap<String, (Option<String>, Vec<String>)>,
    opts: ConstDceOptions,
}

/// Snapshot immutable inter-procedural constant/pure/hierarchy tables for `optimize_single_method`.
pub(crate) fn build_local_opt_context(
    program: &IrProgram,
    side_effect_free_clinits: &FxHashSet<String>,
    opts: ConstDceOptions,
) -> LocalOptContext {
    let ipf = collect_interproc_facts(program, side_effect_free_clinits);
    let hierarchy = program
        .classes
        .iter()
        .map(|c| (c.name.clone(), (c.super_name.clone(), c.interfaces.clone())))
        .collect();
    LocalOptContext {
        ipf,
        hierarchy,
        opts,
    }
}

/// Run local constant/type propagation, branch pruning, CFG cleanup, and pure DCE on one method.
pub(crate) fn optimize_single_method(
    owner_cls: &str,
    m: &mut IrMethod,
    ctx: &LocalOptContext,
    ext: &ExternalHierarchy,
) {
    if !m.blocks.is_empty() {
        optimize_method(owner_cls, m, &ctx.ipf, &ctx.hierarchy, ext, ctx.opts, 4, true);
    }
}

/// Fast local constant/copy folding & DCE for speculative/post-inline checks (2 rounds, skips
/// array-init sinking and constant CSE/hoisting which run in the dedicated `const_dce` pass).
pub(crate) fn optimize_single_method_fast(
    owner_cls: &str,
    m: &mut IrMethod,
    ctx: &LocalOptContext,
    ext: &ExternalHierarchy,
) {
    if !m.blocks.is_empty() {
        optimize_method(owner_cls, m, &ctx.ipf, &ctx.hierarchy, ext, ctx.opts, 2, false);
    }
}

/// Count non-`Param` statements across all basic blocks of `m`.
#[inline]
pub(crate) fn count_effective_insns(m: &IrMethod) -> usize {
    m.blocks
        .iter()
        .flat_map(|b| b.insns.iter())
        .filter(|s| !matches!(s.insn, IrInsn::Param { .. }))
        .count()
}

/// Perform constant/type propagation, check-not-null optimization, branch pruning, and DCE.
pub fn propagate_and_dce_with_options(
    program: &mut IrProgram,
    side_effect_free_clinits: &FxHashSet<String>,
    ext: &ExternalHierarchy,
    opts: ConstDceOptions,
) {
    let ctx = build_local_opt_context(program, side_effect_free_clinits, opts);

    program.classes.par_iter_mut().for_each(|cls| {
        let owner_name = cls.name.clone();
        for m in &mut cls.methods {
            optimize_single_method(&owner_name, m, &ctx, ext);
        }
    });

    let _ = (build_class_index, const_value_to_insn, is_subtype_internal);
}

fn resolve_declared_static_owner<'a>(
    owner: &'a str,
    name: &str,
    descriptor: &str,
    declared_static: &FxHashSet<(&'a str, &'a str, &'a str)>,
    cls_headers: &FxHashMap<&'a str, (Option<&'a str>, &'a [String])>,
) -> &'a str {
    let mut q = VecDeque::from([owner]);
    let mut seen: FxHashSet<&'a str> = FxHashSet::default();
    while let Some(cur) = q.pop_front() {
        if !seen.insert(cur) {
            continue;
        }
        if declared_static.contains(&(cur, name, descriptor)) {
            return cur;
        }
        if let Some((sup_opt, ifaces)) = cls_headers.get(cur) {
            for iface in *ifaces {
                q.push_back(iface.as_str());
            }
            if let Some(sup) = *sup_opt {
                q.push_back(sup);
            }
        }
    }
    owner
}

fn collect_interproc_facts(
    program: &IrProgram,
    side_effect_free_clinits: &FxHashSet<String>,
) -> InterProcFacts {
    let mut const_static_fields: FxHashMap<(String, String, String), FoldConst> =
        FxHashMap::default();
    let mut pure_clinit_classes: FxHashSet<String> = side_effect_free_clinits.clone();
    let mut program_classes = FxHashSet::default();

    let mut declared_static: FxHashSet<(&str, &str, &str)> = FxHashSet::default();
    let mut cls_headers: FxHashMap<&str, (Option<&str>, &[String])> =
        FxHashMap::with_capacity_and_hasher(program.classes.len(), Default::default());
    for cls in &program.classes {
        cls_headers.insert(
            cls.name.as_str(),
            (cls.super_name.as_deref(), cls.interfaces.as_slice()),
        );
        for f in &cls.fields {
            if (f.access_flags & ACC_STATIC) != 0 {
                declared_static.insert((
                    cls.name.as_str(),
                    f.name.as_str(),
                    f.descriptor.as_str(),
                ));
            }
        }
    }

    // Count PutStatic writes across the program (separating owner.<clinit> vs external writes).
    let (clinit_writes, ext_writes) = program
        .classes
        .par_iter()
        .fold(
            || {
                (
                    FxHashMap::<(&str, &str, &str), usize>::default(),
                    FxHashMap::<(&str, &str, &str), usize>::default(),
                )
            },
            |(mut cw, mut ew), cls| {
                for m in &cls.methods {
                    let is_clinit = m.name == "<clinit>";
                    for blk in &m.blocks {
                        for stmt in &blk.insns {
                            if let IrInsn::PutStatic {
                                owner,
                                name,
                                descriptor,
                                ..
                            } = &stmt.insn
                            {
                                let decl_owner = resolve_declared_static_owner(
                                    owner.as_str(),
                                    name.as_str(),
                                    descriptor.as_str(),
                                    &declared_static,
                                    &cls_headers,
                                );
                                let key = (decl_owner, name.as_str(), descriptor.as_str());
                                if is_clinit && decl_owner == cls.name {
                                    *cw.entry(key).or_insert(0) += 1;
                                } else {
                                    *ew.entry(key).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
                (cw, ew)
            },
        )
        .reduce(
            || (FxHashMap::default(), FxHashMap::default()),
            |(mut cw1, mut ew1), (cw2, ew2)| {
                for (k, v) in cw2 {
                    *cw1.entry(k).or_insert(0) += v;
                }
                for (k, v) in ew2 {
                    *ew1.entry(k).or_insert(0) += v;
                }
                (cw1, ew1)
            },
        );

    let mut own_pure_clinit: FxHashSet<String> = FxHashSet::default();
    let cls_by_name = super::build_class_index(program);

    for cls in &program.classes {
        program_classes.insert(cls.name.clone());
        let has_native = cls
            .methods
            .iter()
            .any(|m| (m.access_flags & ACC_NATIVE) != 0);
        let is_ann = (cls.access_flags & ACC_ANNOTATION) != 0;

        let mut foldable_static_fields: FxHashSet<(&str, &str)> = FxHashSet::default();
        for f in &cls.fields {
            if (f.access_flags & ACC_STATIC) == 0 {
                continue;
            }
            if (f.access_flags & ACC_FINAL) != 0
                && let Some(cv) = &f.constant_value
                && let Some(fc) = FoldConst::from_const_value(cv)
            {
                const_static_fields.insert(
                    (cls.name.clone(), f.name.clone(), f.descriptor.clone()),
                    fc,
                );
                continue;
            }
            if has_native
                || is_ann
                || f.keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            {
                continue;
            }
            let fkey_ref = (cls.name.as_str(), f.name.as_str(), f.descriptor.as_str());
            let ext_c = ext_writes.get(&fkey_ref).copied().unwrap_or(0);
            if ext_c == 0 {
                let cl_c = clinit_writes.get(&fkey_ref).copied().unwrap_or(0);
                if cl_c == 0 && f.constant_value.is_none() {
                    if let Some(def_val) = FoldConst::default_for_descriptor(&f.descriptor) {
                        const_static_fields.insert(
                            (cls.name.clone(), f.name.clone(), f.descriptor.clone()),
                            def_val,
                        );
                    }
                } else if cl_c == 1 && f.constant_value.is_none() {
                    foldable_static_fields.insert((f.name.as_str(), f.descriptor.as_str()));
                }
            }
        }

        let clinit = cls.methods.iter().find(|m| m.name == "<clinit>");
        match clinit {
            None => {
                own_pure_clinit.insert(cls.name.clone());
            }
            Some(m) => {
                if is_pure_constant_clinit(&cls.name, m) {
                    own_pure_clinit.insert(cls.name.clone());
                }
                if !foldable_static_fields.is_empty() && m.blocks.len() == 1 {
                    let mut consts: FxHashMap<ValueId, FoldConst> = FxHashMap::default();
                    let mut read_in_clinit: FxHashSet<(&str, &str)> = FxHashSet::default();
                    let mut seen_invoke = false;
                    let mut writes: FxHashMap<(&str, &str), Option<FoldConst>> =
                        FxHashMap::default();
                    for stmt in &m.blocks[0].insns {
                        match &stmt.insn {
                            IrInsn::ConstInt { dst, value } => {
                                consts.insert(*dst, FoldConst::Int(*value));
                            }
                            IrInsn::ConstLong { dst, value } => {
                                consts.insert(*dst, FoldConst::Long(*value));
                            }
                            IrInsn::ConstFloat { dst, bits } => {
                                consts.insert(*dst, FoldConst::Float(*bits));
                            }
                            IrInsn::ConstDouble { dst, bits } => {
                                consts.insert(*dst, FoldConst::Double(*bits));
                            }
                            IrInsn::ConstString { dst, value } => {
                                consts.insert(*dst, FoldConst::String(value.clone()));
                            }
                            IrInsn::ConstNull { dst } => {
                                consts.insert(*dst, FoldConst::Null);
                            }
                            IrInsn::Copy { dst, src, .. } => {
                                if let Some(cv) = consts.get(src).cloned() {
                                    consts.insert(*dst, cv);
                                } else {
                                    consts.remove(dst);
                                }
                            }
                            IrInsn::GetStatic {
                                dst,
                                owner,
                                name,
                                descriptor,
                                ..
                            } => {
                                consts.remove(dst);
                                if owner == &cls.name {
                                    read_in_clinit.insert((name.as_str(), descriptor.as_str()));
                                }
                            }
                            IrInsn::Invoke { dst, .. } => {
                                // A helper called before `PutStatic` may transitively read this
                                // class's static field while it still holds its default value.
                                seen_invoke = true;
                                if let Some(d) = dst {
                                    consts.remove(d);
                                }
                            }
                            IrInsn::PutStatic {
                                src,
                                owner,
                                name,
                                descriptor,
                                ..
                            } if owner == &cls.name
                                && foldable_static_fields
                                    .contains(&(name.as_str(), descriptor.as_str())) =>
                            {
                                let k = (name.as_str(), descriptor.as_str());
                                if seen_invoke
                                    || writes.contains_key(&k)
                                    || read_in_clinit.contains(&k)
                                {
                                    writes.insert(k, None);
                                } else {
                                    writes.insert(k, consts.get(src).cloned());
                                }
                            }
                            other => {
                                if let Some(d) = insn_def(other) {
                                    consts.remove(&d);
                                }
                            }
                        }
                    }
                    for ((fname, fdesc), val_opt) in writes {
                        if let Some(cv) = val_opt {
                            const_static_fields.insert(
                                (cls.name.clone(), fname.to_owned(), fdesc.to_owned()),
                                cv,
                            );
                        }
                    }
                }
            }
        }
    }

    // Only promote a class to `pure_clinit_classes` once its entire program superclass chain
    // (and any program superinterface declaring default methods) is also pure.
    for _ in 0..16 {
        let mut added = false;
        for cls in &program.classes {
            if pure_clinit_classes.contains(&cls.name) || !own_pure_clinit.contains(&cls.name) {
                continue;
            }
            if let Some(sup) = &cls.super_name
                && cls_by_name.contains_key(sup.as_str())
                && !pure_clinit_classes.contains(sup)
            {
                continue;
            }
            let mut iface_impure = false;
            for iface in &cls.interfaces {
                if let Some(&ii) = cls_by_name.get(iface.as_str()) {
                    let ic = &program.classes[ii];
                    let has_default = ic
                        .methods
                        .iter()
                        .any(|m| (m.access_flags & (super::ACC_ABSTRACT | ACC_STATIC)) == 0);
                    if has_default && !pure_clinit_classes.contains(iface) {
                        iface_impure = true;
                        break;
                    }
                }
            }
            if iface_impure {
                continue;
            }
            pure_clinit_classes.insert(cls.name.clone());
            added = true;
        }
        if !added {
            break;
        }
    }

    let mut pure_const_methods = FxHashMap::default();
    for cls in &program.classes {
        if cls.name == "kotlin/coroutines/jvm/internal/SpillingKt" {
            continue;
        }
        for m in &cls.methods {
            if (m.access_flags & (ACC_STATIC | ACC_PRIVATE | ACC_FINAL)) == 0 {
                continue;
            }
            if m.name == "<init>"
                || m.name == "<clinit>"
                || m.keep_flags.contains(KeepFlags::NO_INLINE)
                || (m.access_flags & ACC_SYNCHRONIZED) != 0
            {
                continue;
            }
            if (m.access_flags & ACC_STATIC) != 0 && !pure_clinit_classes.contains(&cls.name) {
                continue;
            }
            if let Some(cv) = eval_single_block_const_method(m) {
                pure_const_methods.insert((cls.name.clone(), m.name.clone(), m.descriptor.clone()), cv);
            }
        }
    }

    let pure_ctors = super::compute_pure_ctors(program);
    InterProcFacts {
        const_static_fields,
        pure_const_methods,
        pure_clinit_classes,
        pure_ctors,
        program_classes,
    }
}

fn is_pure_constant_clinit(cls_name: &str, m: &IrMethod) -> bool {
    if m.blocks.is_empty() {
        return true;
    }
    if m.blocks.len() != 1
        || !m.blocks[0].catch_handlers.is_empty()
        || !matches!(m.blocks[0].terminator, Terminator::Return(None, _))
    {
        return false;
    }
    m.blocks[0].insns.iter().all(|s| match &s.insn {
        IrInsn::ConstInt { .. }
        | IrInsn::ConstLong { .. }
        | IrInsn::ConstFloat { .. }
        | IrInsn::ConstDouble { .. }
        | IrInsn::ConstString { .. }
        | IrInsn::ConstNull { .. }
        | IrInsn::Copy { .. } => true,
        IrInsn::PutStatic { owner, .. } => owner == cls_name,
        _ => false,
    })
}

fn eval_single_block_const_method(m: &IrMethod) -> Option<FoldConst> {
    if m.blocks.len() != 1 || !m.blocks[0].catch_handlers.is_empty() {
        return None;
    }
    let Terminator::Return(Some(ret_v), _) = m.blocks[0].terminator else {
        return None;
    };
    let mut map: FxHashMap<ValueId, FoldConst> = FxHashMap::default();
    for stmt in &m.blocks[0].insns {
        match &stmt.insn {
            IrInsn::Param { .. } => {}
            IrInsn::ConstInt { dst, value } => {
                map.insert(*dst, FoldConst::Int(*value));
            }
            IrInsn::ConstLong { dst, value } => {
                map.insert(*dst, FoldConst::Long(*value));
            }
            IrInsn::ConstFloat { dst, bits } => {
                map.insert(*dst, FoldConst::Float(*bits));
            }
            IrInsn::ConstDouble { dst, bits } => {
                map.insert(*dst, FoldConst::Double(*bits));
            }
            IrInsn::ConstString { dst, value } => {
                map.insert(*dst, FoldConst::String(value.clone()));
            }
            IrInsn::ConstNull { dst } => {
                map.insert(*dst, FoldConst::Null);
            }
            IrInsn::Copy { dst, src, .. } => {
                if let Some(cv) = map.get(src).cloned() {
                    map.insert(*dst, cv);
                } else {
                    map.remove(dst);
                }
            }
            _ => return None,
        }
    }
    map.get(&ret_v).cloned()
}

#[allow(clippy::too_many_arguments)]
fn optimize_method(
    owner_cls: &str,
    m: &mut IrMethod,
    ipf: &InterProcFacts,
    hierarchy: &FxHashMap<String, (Option<String>, Vec<String>)>,
    ext: &ExternalHierarchy,
    opts: ConstDceOptions,
    max_rounds: usize,
    run_post_passes: bool,
) {
    let is_static_method = (m.access_flags & ACC_STATIC) != 0;
    let n_vals = m.value_types.len();
    let mut env: Vec<Option<Fact>> = vec![None; n_vals];
    let mut non_null_vals: Vec<bool> = vec![false; n_vals];
    let mut alias_of: Vec<Option<ValueId>> = vec![None; n_vals];
    let mut dirty_env: Vec<usize> = Vec::with_capacity(64);
    let mut dirty_nn: Vec<usize> = Vec::with_capacity(64);
    let mut active_aliases: Vec<usize> = Vec::with_capacity(64);
    let mut entry_casts: FxHashMap<(ValueId, String), ValueId> = FxHashMap::default();
    let mut block_casts: FxHashMap<(ValueId, String), ValueId> = FxHashMap::default();

    for _round in 0..max_rounds {
        let mut changed = false;
        let mut def_counts = count_value_defs(m);
        if eliminate_safe_trivial_copies(m, &def_counts) {
            changed = true;
            def_counts = count_value_defs(m);
        }
        if canonicalize_monitor_copies(m, &def_counts) {
            changed = true;
            def_counts = count_value_defs(m);
        }
        let global_facts = compute_global_single_def_facts(m, is_static_method, &def_counts);
        env.clone_from(&global_facts);
        for (vi, f_opt) in env.iter().enumerate() {
            non_null_vals[vi] = f_opt.as_ref().is_some_and(fact_is_non_null);
        }
        let entry_dominates_all = !m.blocks.is_empty()
            && m.blocks[0].catch_handlers.is_empty()
            && !m.blocks.iter().any(|b| {
                b.terminator.has_successor(m.blocks[0].id)
                    || b.catch_handlers
                        .iter()
                        .any(|ch| ch.target_bb == m.blocks[0].id)
            });
        entry_casts.clear();

        for (bi, blk) in m.blocks.iter_mut().enumerate() {
            let has_catch = !blk.catch_handlers.is_empty();
            block_casts.clear();
            let len = blk.insns.len();
            let mut write = 0usize;

            for read in 0..len {
                if read != write {
                    blk.insns.swap(write, read);
                }
                let stmt = &mut blk.insns[write];
                let mut drop_stmt = false;
                rewrite_stmt_with_env(
                    owner_cls,
                    &mut stmt.insn,
                    has_catch,
                    &env,
                    &mut non_null_vals,
                    &alias_of,
                    &def_counts,
                    ipf,
                    hierarchy,
                    ext,
                    opts,
                    &mut drop_stmt,
                    &mut dirty_nn,
                    &mut changed,
                );
                if drop_stmt {
                    changed = true;
                    continue;
                }
                if let IrInsn::CheckCast { dst, value, .. } = stmt.insn
                    && should_drop_checkcast(&stmt.insn, &env, ipf, hierarchy, ext)
                {
                    stmt.insn = IrInsn::Copy {
                        dst,
                        src: value,
                        kind: RegKind::Ref,
                    };
                    changed = true;
                }
                if let IrInsn::CheckCast {
                    dst,
                    value,
                    type_desc,
                } = &stmt.insn
                {
                    let existing = (!block_casts.is_empty())
                        .then(|| block_casts.get(&(*value, type_desc.clone())).copied())
                        .flatten()
                        .or_else(|| {
                            (bi > 0
                                && !entry_casts.is_empty()
                                && entry_dominates_all
                                && def_counts.get(value.0 as usize).copied().unwrap_or(0) == 1)
                                .then(|| entry_casts.get(&(*value, type_desc.clone())).copied())
                                .flatten()
                        });
                    if let Some(prev_cast) = existing {
                        stmt.insn = IrInsn::Copy {
                            dst: *dst,
                            src: prev_cast,
                            kind: RegKind::Ref,
                        };
                        changed = true;
                    }
                }
                // Post-dereference non-null proofs within the current block.
                match &stmt.insn {
                    IrInsn::GetField { object, .. }
                    | IrInsn::PutField { object, .. }
                    | IrInsn::ArrayLength { array: object, .. }
                    | IrInsn::ArrayGet { array: object, .. }
                    | IrInsn::ArrayPut { array: object, .. }
                    | IrInsn::MonitorEnter { object } => {
                        if !matches!(
                            env.get(object.0 as usize).and_then(|o| o.as_ref()),
                            Some(Fact::Null)
                        ) {
                            mark_non_null(*object, &mut non_null_vals, &mut dirty_nn);
                        }
                    }
                    IrInsn::Invoke { kind, args, .. }
                        if *kind != DexInvokeKind::Static && !args.is_empty() =>
                    {
                        let recv = args[0];
                        if !matches!(
                            env.get(recv.0 as usize).and_then(|o| o.as_ref()),
                            Some(Fact::Null)
                        ) {
                            mark_non_null(recv, &mut non_null_vals, &mut dirty_nn);
                        }
                    }
                    IrInsn::Invoke {
                        kind: DexInvokeKind::Static,
                        owner,
                        name,
                        args,
                        ..
                    } if !args.is_empty()
                        && ((owner == "kotlin/jvm/internal/Intrinsics"
                            && name.starts_with("check")
                            && name.contains("NotNull"))
                            || (owner == "java/util/Objects" && name == "requireNonNull")) =>
                    {
                        let arg = args[0];
                        if !matches!(
                            env.get(arg.0 as usize).and_then(|o| o.as_ref()),
                            Some(Fact::Null)
                        ) {
                            mark_non_null(arg, &mut non_null_vals, &mut dirty_nn);
                        }
                    }
                    _ => {}
                }
                if let Some(d) = insn_def(&stmt.insn) {
                    if !block_casts.is_empty() {
                        block_casts.retain(|&(rv, _), &mut cv| rv != d && cv != d);
                    }
                    if let IrInsn::CheckCast {
                        dst,
                        value,
                        type_desc,
                    } = &stmt.insn
                    {
                        block_casts.insert((*value, type_desc.clone()), *dst);
                        if bi == 0
                            && entry_dominates_all
                            && def_counts.get(value.0 as usize).copied().unwrap_or(0) == 1
                            && def_counts.get(dst.0 as usize).copied().unwrap_or(0) == 1
                            && *value != *dst
                        {
                            entry_casts.insert((*value, type_desc.clone()), *dst);
                        }
                    }
                    update_env_for_def(
                        d,
                        &stmt.insn,
                        is_static_method,
                        &mut env,
                        &mut non_null_vals,
                        &mut alias_of,
                        &mut dirty_env,
                        &mut dirty_nn,
                        &mut active_aliases,
                    );
                }
                write += 1;
            }
            blk.insns.truncate(write);

            if simplify_terminator(&mut blk.terminator, &env, &non_null_vals, &alias_of) {
                changed = true;
            }

            for di in dirty_env.drain(..) {
                env[di] = global_facts[di].clone();
            }
            for ai in active_aliases.drain(..) {
                alias_of[ai] = None;
            }
            for ni in dirty_nn.drain(..) {
                if ni < non_null_vals.len() {
                    non_null_vals[ni] = env[ni].as_ref().is_some_and(fact_is_non_null);
                }
            }
        }

        if cleanup_cfg(m) {
            changed = true;
        }
        if eliminate_dead_pure_insns_with_ctx(owner_cls, m, ipf) {
            changed = true;
        }
        if !changed {
            break;
        }
    }

    if !run_post_passes {
        return;
    }
    let mut post_changed = false;
    if m.blocks
        .iter()
        .any(|b| b.insns.iter().any(|s| matches!(s.insn, IrInsn::NewArray { .. })))
    {
        sink_array_literal_inits(m, ipf);
        post_changed = true;
    }
    if canonicalize_constants(m, opts.skip_entry_const_hoist) {
        post_changed = true;
    }
    if post_changed {
        eliminate_dead_pure_insns_with_ctx(owner_cls, m, ipf);
    }
}

fn is_ref_subtype_desc(desc: &str) -> bool {
    desc != "Ljava/lang/Object;" && (desc.starts_with('L') || desc.starts_with('['))
}

fn compute_global_single_def_facts(
    m: &IrMethod,
    is_static: bool,
    def_counts: &[u32],
) -> Vec<Option<Fact>> {
    let mut facts = vec![None; m.value_types.len()];
    let mut copy_edges = Vec::new();
    for blk in &m.blocks {
        for stmt in &blk.insns {
            match &stmt.insn {
                IrInsn::Param {
                    dst,
                    slot_offset,
                    ty,
                } if def_counts[dst.0 as usize] == 1 => {
                    if !is_static && *slot_offset == 0 {
                        facts[dst.0 as usize] = Some(Fact::NonNull);
                    } else if let IrType::Ref(d) = ty
                        && is_ref_subtype_desc(d)
                    {
                        facts[dst.0 as usize] = Some(Fact::KnownRefType(d.clone()));
                    }
                }
                IrInsn::ConstInt { dst, value } if def_counts[dst.0 as usize] == 1 => {
                    facts[dst.0 as usize] = Some(Fact::Int(*value));
                }
                IrInsn::ConstLong { dst, value } if def_counts[dst.0 as usize] == 1 => {
                    facts[dst.0 as usize] = Some(Fact::Long(*value));
                }
                IrInsn::ConstFloat { dst, bits } if def_counts[dst.0 as usize] == 1 => {
                    facts[dst.0 as usize] = Some(Fact::Float(*bits));
                }
                IrInsn::ConstDouble { dst, bits } if def_counts[dst.0 as usize] == 1 => {
                    facts[dst.0 as usize] = Some(Fact::Double(*bits));
                }
                IrInsn::ConstNull { dst } if def_counts[dst.0 as usize] == 1 => {
                    facts[dst.0 as usize] = Some(Fact::Null);
                }
                IrInsn::ConstString { dst, value } if def_counts[dst.0 as usize] == 1 => {
                    facts[dst.0 as usize] = Some(Fact::String(value.clone()));
                }
                IrInsn::NewInstance { dst, class_desc } if def_counts[dst.0 as usize] == 1 => {
                    facts[dst.0 as usize] = Some(Fact::ExactType(class_desc.clone()));
                }
                IrInsn::NewArray {
                    dst, array_desc, ..
                } if def_counts[dst.0 as usize] == 1 => {
                    facts[dst.0 as usize] = Some(Fact::ExactType(array_desc.clone()));
                }
                IrInsn::GetStatic {
                    dst, descriptor, ..
                }
                | IrInsn::GetField {
                    dst, descriptor, ..
                } if def_counts[dst.0 as usize] == 1 && is_ref_subtype_desc(descriptor) => {
                    facts[dst.0 as usize] = Some(Fact::KnownRefType(descriptor.clone()));
                }
                IrInsn::Invoke {
                    dst: Some(dst),
                    descriptor,
                    ..
                } if def_counts[dst.0 as usize] == 1 => {
                    if let Some((_, ret)) = descriptor.rsplit_once(')')
                        && is_ref_subtype_desc(ret)
                    {
                        facts[dst.0 as usize] = Some(Fact::KnownRefType(ret.to_owned()));
                    }
                }
                IrInsn::CheckCast { dst, type_desc, .. }
                    if def_counts[dst.0 as usize] == 1 && is_ref_subtype_desc(type_desc) =>
                {
                    facts[dst.0 as usize] = Some(Fact::KnownRefType(type_desc.clone()));
                }
                IrInsn::Copy { dst, src, .. }
                    if def_counts[dst.0 as usize] == 1 && def_counts[src.0 as usize] == 1 =>
                {
                    copy_edges.push((*dst, *src));
                }
                _ => {}
            }
        }
    }

    for _ in 0..4 {
        let mut prog = false;
        for &(d, s) in &copy_edges {
            if facts[d.0 as usize].is_none()
                && let Some(f) = facts[s.0 as usize].clone()
            {
                facts[d.0 as usize] = Some(f);
                prog = true;
            }
        }
        if !prog {
            break;
        }
    }
    facts
}

#[inline]
fn mark_non_null(v: ValueId, non_null_vals: &mut [bool], dirty_nn: &mut Vec<usize>) {
    let idx = v.0 as usize;
    if let Some(slot) = non_null_vals.get_mut(idx)
        && !*slot
    {
        *slot = true;
        dirty_nn.push(idx);
    }
}

#[inline]
fn is_non_null(v: ValueId, env: &[Option<Fact>], non_null_vals: &[bool]) -> bool {
    non_null_vals.get(v.0 as usize).copied().unwrap_or(false)
        || env
            .get(v.0 as usize)
            .and_then(|o| o.as_ref())
            .is_some_and(fact_is_non_null)
}

#[inline]
fn is_kotlin_void_null_check(name: &str, descriptor: &str) -> bool {
    matches!(
        (name, descriptor),
        (
            "checkNotNullParameter",
            "(Ljava/lang/Object;Ljava/lang/String;)V"
        ) | (
            "checkParameterIsNotNull",
            "(Ljava/lang/Object;Ljava/lang/String;)V"
        ) | (
            "checkNotNullExpressionValue",
            "(Ljava/lang/Object;Ljava/lang/String;)V"
        ) | (
            "checkExpressionValueIsNotNull",
            "(Ljava/lang/Object;Ljava/lang/String;)V"
        ) | ("checkNotNull", "(Ljava/lang/Object;)V")
            | ("checkNotNull", "(Ljava/lang/Object;Ljava/lang/String;)V")
            | (
                "checkReturnedValueIsNotNull",
                "(Ljava/lang/Object;Ljava/lang/String;)V"
            )
            | (
                "checkFieldIsNotNull",
                "(Ljava/lang/Object;Ljava/lang/String;)V"
            )
    )
}

#[allow(clippy::too_many_arguments)]
fn rewrite_stmt_with_env(
    owner_cls: &str,
    insn: &mut IrInsn,
    has_catch: bool,
    env: &[Option<Fact>],
    non_null_vals: &mut [bool],
    alias_of: &[Option<ValueId>],
    def_counts: &[u32],
    ipf: &InterProcFacts,
    hierarchy: &FxHashMap<String, (Option<String>, Vec<String>)>,
    ext: &ExternalHierarchy,
    opts: ConstDceOptions,
    drop_stmt: &mut bool,
    dirty_nn: &mut Vec<usize>,
    changed: &mut bool,
) {
    // Replace uses via intra-block or single-def aliases when safe.
    visit_insn_uses_mut(insn, |v| {
        if let Some(a) = resolve_alias(*v, alias_of, def_counts)
            && a != *v
        {
            *v = a;
            *changed = true;
        }
    });

    match insn {
        IrInsn::Copy { dst, src, .. } => {
            if let Some(f) = env.get(src.0 as usize).and_then(|o| o.as_ref())
                && let Some(c_insn) = fact_to_const_insn(*dst, f)
                && (!has_catch || !insn_may_throw(&c_insn))
            {
                *insn = c_insn;
                *changed = true;
            }
        }
        IrInsn::Unary { dst, op, src } => {
            if let Some(f) = env.get(src.0 as usize).and_then(|o| o.as_ref())
                && let Some(folded) = eval_unary(*dst, *op, f)
            {
                *insn = folded;
                *changed = true;
            }
        }
        IrInsn::Binary {
            dst,
            op,
            kind,
            lhs,
            rhs,
        } => {
            if let (Some(lf), Some(rf)) = (
                env.get(lhs.0 as usize).and_then(|o| o.as_ref()),
                env.get(rhs.0 as usize).and_then(|o| o.as_ref()),
            ) && let Some(folded) = eval_binary(*dst, *op, *kind, lf, rf)
            {
                *insn = folded;
                *changed = true;
            }
        }
        IrInsn::CmpLong { dst, lhs, rhs } => {
            if let (Some(Fact::Long(a)), Some(Fact::Long(b))) = (
                env.get(lhs.0 as usize).and_then(|o| o.as_ref()),
                env.get(rhs.0 as usize).and_then(|o| o.as_ref()),
            ) {
                let v = match a.cmp(b) {
                    std::cmp::Ordering::Less => -1,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                };
                *insn = IrInsn::ConstInt { dst: *dst, value: v };
                *changed = true;
            }
        }
        IrInsn::CmpFloat {
            dst,
            gt_bias,
            lhs,
            rhs,
        } => {
            if let (Some(Fact::Float(ab)), Some(Fact::Float(bb))) = (
                env.get(lhs.0 as usize).and_then(|o| o.as_ref()),
                env.get(rhs.0 as usize).and_then(|o| o.as_ref()),
            ) {
                let a = f32::from_bits(*ab);
                let b = f32::from_bits(*bb);
                let v = if a.is_nan() || b.is_nan() {
                    if *gt_bias { 1 } else { -1 }
                } else if a < b {
                    -1
                } else if a > b {
                    1
                } else {
                    0
                };
                *insn = IrInsn::ConstInt { dst: *dst, value: v };
                *changed = true;
            }
        }
        IrInsn::CmpDouble {
            dst,
            gt_bias,
            lhs,
            rhs,
        } => {
            if let (Some(Fact::Double(ab)), Some(Fact::Double(bb))) = (
                env.get(lhs.0 as usize).and_then(|o| o.as_ref()),
                env.get(rhs.0 as usize).and_then(|o| o.as_ref()),
            ) {
                let a = f64::from_bits(*ab);
                let b = f64::from_bits(*bb);
                let v = if a.is_nan() || b.is_nan() {
                    if *gt_bias { 1 } else { -1 }
                } else if a < b {
                    -1
                } else if a > b {
                    1
                } else {
                    0
                };
                *insn = IrInsn::ConstInt { dst: *dst, value: v };
                *changed = true;
            }
        }
        IrInsn::GetStatic {
            dst,
            owner,
            name,
            descriptor,
            ..
        } => {
            let can_fold = owner == owner_cls || ipf.pure_clinit_classes.contains(owner);
            if can_fold
                && let Some(cv) =
                    ipf.const_static_fields
                        .get(&(owner.clone(), name.clone(), descriptor.clone()))
                && let Some(c_insn) = cv.to_insn(*dst, descriptor)
            {
                *insn = c_insn;
                *changed = true;
            }
        }
        IrInsn::Invoke {
            dst,
            kind,
            owner,
            name,
            descriptor,
            args,
        } => {
            if let Some(d) = *dst {
                let receiver_non_null = *kind == DexInvokeKind::Static
                    || args
                        .first()
                        .is_some_and(|v| is_non_null(*v, env, non_null_vals));
                if receiver_non_null
                    && !ipf.pure_const_methods.is_empty()
                    && let Some(cv) =
                        ipf.pure_const_methods
                            .get(&(owner.clone(), name.clone(), descriptor.clone()))
                {
                    let ret_desc = descriptor.rsplit_once(')').map_or("V", |(_, r)| r);
                    if let Some(c_insn) = cv.to_insn(d, ret_desc) {
                        *insn = c_insn;
                        *changed = true;
                        return;
                    }
                }
            }

            if (opts.drop_redundant_null_checks || opts.lower_null_checks_to_get_class)
                && *kind == DexInvokeKind::Static
                && !args.is_empty()
            {
                let arg = args[0];
                if dst.is_none()
                    && owner == "kotlin/jvm/internal/Intrinsics"
                    && is_kotlin_void_null_check(name, descriptor)
                {
                    if opts.drop_redundant_null_checks && is_non_null(arg, env, non_null_vals) {
                        *drop_stmt = true;
                        *changed = true;
                        return;
                    }
                    if opts.lower_null_checks_to_get_class {
                        *insn = IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/Object".to_owned(),
                            name: "getClass".to_owned(),
                            descriptor: "()Ljava/lang/Class;".to_owned(),
                            args: vec![arg],
                        };
                        if !matches!(
                            env.get(arg.0 as usize).and_then(|o| o.as_ref()),
                            Some(Fact::Null)
                        ) {
                            mark_non_null(arg, non_null_vals, dirty_nn);
                        }
                        *changed = true;
                        return;
                    }
                }
                if owner == "java/util/Objects"
                    && name == "requireNonNull"
                    && matches!(
                        descriptor.as_str(),
                        "(Ljava/lang/Object;)Ljava/lang/Object;"
                            | "(Ljava/lang/Object;Ljava/lang/String;)Ljava/lang/Object;"
                    )
                {
                    if opts.drop_redundant_null_checks && is_non_null(arg, env, non_null_vals) {
                        if let Some(d) = *dst {
                            *insn = IrInsn::Copy {
                                dst: d,
                                src: arg,
                                kind: RegKind::Ref,
                            };
                        } else {
                            *drop_stmt = true;
                        }
                        *changed = true;
                        return;
                    }
                    if dst.is_none() && opts.lower_null_checks_to_get_class {
                        *insn = IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/Object".to_owned(),
                            name: "getClass".to_owned(),
                            descriptor: "()Ljava/lang/Class;".to_owned(),
                            args: vec![arg],
                        };
                        if !matches!(
                            env.get(arg.0 as usize).and_then(|o| o.as_ref()),
                            Some(Fact::Null)
                        ) {
                            mark_non_null(arg, non_null_vals, dirty_nn);
                        }
                        *changed = true;
                        return;
                    }
                    if opts.lower_null_checks_to_get_class
                        && descriptor == "(Ljava/lang/Object;Ljava/lang/String;)Ljava/lang/Object;"
                    {
                        *descriptor = "(Ljava/lang/Object;)Ljava/lang/Object;".to_owned();
                        args.truncate(1);
                        if !matches!(
                            env.get(arg.0 as usize).and_then(|o| o.as_ref()),
                            Some(Fact::Null)
                        ) {
                            mark_non_null(arg, non_null_vals, dirty_nn);
                        }
                        *changed = true;
                    }
                }
            }
        }
        IrInsn::InstanceOf {
            dst,
            value,
            type_desc,
        } => {
            match env.get(value.0 as usize).and_then(|o| o.as_ref()) {
                Some(Fact::Null) => {
                    *insn = IrInsn::ConstInt {
                        dst: *dst,
                        value: 0,
                    };
                    *changed = true;
                }
                Some(Fact::ExactType(_)) | Some(Fact::String(_))
                    if type_desc != "[Ljava/lang/Object;" =>
                {
                    let actual_desc = match env.get(value.0 as usize).and_then(|o| o.as_ref()) {
                        Some(Fact::String(_)) => "Ljava/lang/String;",
                        Some(Fact::ExactType(s)) => s.as_str(),
                        _ => "",
                    };
                    if let (Some(src_i), Some(dst_i)) = (
                        descriptor_to_internal_opt(actual_desc),
                        descriptor_to_internal_opt(type_desc),
                    ) && (ipf.program_classes.contains(src_i) || ext.contains_class(src_i))
                        && is_subtype_summary(src_i, dst_i, hierarchy, ext)
                    {
                        *insn = IrInsn::ConstInt {
                            dst: *dst,
                            value: 1,
                        };
                        *changed = true;
                    }
                }
                _ => {}
            }
        }
        _ => {}
    }
}

fn should_drop_checkcast(
    insn: &IrInsn,
    env: &[Option<Fact>],
    ipf: &InterProcFacts,
    hierarchy: &FxHashMap<String, (Option<String>, Vec<String>)>,
    ext: &ExternalHierarchy,
) -> bool {
    let IrInsn::CheckCast {
        value, type_desc, ..
    } = insn
    else {
        return false;
    };
    if type_desc == "Ljava/lang/Object;" {
        return true;
    }
    match env.get(value.0 as usize).and_then(|o| o.as_ref()) {
        Some(Fact::Null) => true,
        Some(Fact::String(_)) => {
            type_desc == "Ljava/lang/String;"
                || is_subtype_summary(
                    "java/lang/String",
                    descriptor_to_internal_opt(type_desc).unwrap_or(""),
                    hierarchy,
                    ext,
                )
        }
        Some(Fact::ExactType(src_desc)) => {
            if src_desc == type_desc {
                true
            } else if let (Some(si), Some(di)) = (
                descriptor_to_internal_opt(src_desc),
                descriptor_to_internal_opt(type_desc),
            ) {
                is_subtype_summary(si, di, hierarchy, ext)
            } else {
                false
            }
        }
        Some(Fact::KnownRefType(src_desc)) => {
            if src_desc == type_desc {
                true
            } else if src_desc != "Ljava/lang/Object;"
                && let (Some(si), Some(di)) = (
                    descriptor_to_internal_opt(src_desc),
                    descriptor_to_internal_opt(type_desc),
                )
                && (ipf.program_classes.contains(si) || ext.contains_class(si))
                && (ipf.program_classes.contains(di) || ext.contains_class(di))
            {
                is_subtype_summary(si, di, hierarchy, ext)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn is_subtype_summary(
    sub: &str,
    sup: &str,
    hierarchy: &FxHashMap<String, (Option<String>, Vec<String>)>,
    ext: &ExternalHierarchy,
) -> bool {
    if sub.is_empty() || sup.is_empty() {
        return false;
    }
    if sub == sup || sup == "java/lang/Object" {
        return true;
    }
    let mut q = VecDeque::from([sub]);
    let mut seen = FxHashSet::default();
    while let Some(cur) = q.pop_front() {
        if !seen.insert(cur) {
            continue;
        }
        if cur == sup {
            return true;
        }
        if let Some((sup_opt, ifaces)) = hierarchy.get(cur) {
            if let Some(s) = sup_opt {
                q.push_back(s.as_str());
            }
            for i in ifaces {
                q.push_back(i.as_str());
            }
        } else if let Some(info) = ext.classes.get(cur) {
            if let Some(s) = &info.super_name {
                q.push_back(s.as_str());
            }
            for i in &info.interfaces {
                q.push_back(i.as_str());
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn update_env_for_def(
    dst: ValueId,
    insn: &IrInsn,
    is_static_method: bool,
    env: &mut [Option<Fact>],
    non_null_vals: &mut [bool],
    alias_of: &mut [Option<ValueId>],
    dirty_env: &mut Vec<usize>,
    dirty_nn: &mut Vec<usize>,
    active_aliases: &mut Vec<usize>,
) {
    let di = dst.0 as usize;
    if di >= env.len() {
        return;
    }
    // Invalidate any previous alias pointing to overwritten register `dst`,
    // plus `dst`'s own prior alias, scanning only active alias slots.
    let mut i = 0;
    while i < active_aliases.len() {
        let slot_idx = active_aliases[i];
        if slot_idx == di || alias_of[slot_idx] == Some(dst) {
            alias_of[slot_idx] = None;
            active_aliases.swap_remove(i);
        } else {
            i += 1;
        }
    }

    let (new_fact, new_nn) = match insn {
        IrInsn::ConstInt { value, .. } => (Some(Fact::Int(*value)), false),
        IrInsn::ConstLong { value, .. } => (Some(Fact::Long(*value)), false),
        IrInsn::ConstFloat { bits, .. } => (Some(Fact::Float(*bits)), false),
        IrInsn::ConstDouble { bits, .. } => (Some(Fact::Double(*bits)), false),
        IrInsn::ConstNull { .. } => (Some(Fact::Null), false),
        IrInsn::ConstString { value, .. } => (Some(Fact::String(value.clone())), true),
        IrInsn::ConstClass { .. } => (Some(Fact::NonNull), true),
        IrInsn::NewInstance { class_desc, .. } => (Some(Fact::ExactType(class_desc.clone())), true),
        IrInsn::NewArray { array_desc, .. } => (Some(Fact::ExactType(array_desc.clone())), true),
        IrInsn::GetStatic { descriptor, .. } | IrInsn::GetField { descriptor, .. } => {
            let f = is_ref_subtype_desc(descriptor).then(|| Fact::KnownRefType(descriptor.clone()));
            (f, false)
        }
        IrInsn::Invoke {
            kind,
            owner,
            name,
            descriptor,
            args,
            ..
        } => {
            let ret_fact = descriptor
                .rsplit_once(')')
                .map(|(_, r)| r)
                .filter(|r| is_ref_subtype_desc(r))
                .map(|r| Fact::KnownRefType(r.to_owned()));
            let req_nn = *kind == DexInvokeKind::Static
                && owner == "java/util/Objects"
                && name == "requireNonNull"
                && !args.is_empty();
            if req_nn
                && !matches!(
                    env.get(args[0].0 as usize).and_then(|o| o.as_ref()),
                    Some(Fact::Null)
                )
            {
                mark_non_null(args[0], non_null_vals, dirty_nn);
            }
            (ret_fact, req_nn)
        }
        IrInsn::Copy { src, .. } => {
            let root = alias_of.get(src.0 as usize).copied().flatten().unwrap_or(*src);
            if root != dst {
                alias_of[di] = Some(root);
                active_aliases.push(di);
            }
            let nn = non_null_vals.get(src.0 as usize).copied().unwrap_or(false);
            (env.get(src.0 as usize).cloned().flatten(), nn)
        }
        IrInsn::CheckCast {
            value, type_desc, ..
        } => {
            if matches!(env.get(value.0 as usize), Some(Some(Fact::Null))) {
                (Some(Fact::Null), false)
            } else {
                let nn = non_null_vals.get(value.0 as usize).copied().unwrap_or(false);
                let f = if is_ref_subtype_desc(type_desc) {
                    Some(Fact::KnownRefType(type_desc.clone()))
                } else {
                    None
                };
                (f, nn)
            }
        }
        IrInsn::Param {
            slot_offset, ty, ..
        } => {
            if !is_static_method && *slot_offset == 0 {
                let f = match ty {
                    IrType::Ref(d) if is_ref_subtype_desc(d) => Some(Fact::KnownRefType(d.clone())),
                    _ => Some(Fact::NonNull),
                };
                (f, true)
            } else if let IrType::Ref(d) = ty
                && is_ref_subtype_desc(d)
            {
                (Some(Fact::KnownRefType(d.clone())), false)
            } else {
                (None, false)
            }
        }
        IrInsn::MoveException { ty, .. } => {
            let f = match ty {
                IrType::Ref(d) if is_ref_subtype_desc(d) => Some(Fact::KnownRefType(d.clone())),
                _ => Some(Fact::NonNull),
            };
            (f, true)
        }
        _ => (None, false),
    };
    if env[di] != new_fact {
        env[di] = new_fact;
        dirty_env.push(di);
    }
    if di < non_null_vals.len() && non_null_vals[di] != new_nn {
        non_null_vals[di] = new_nn;
        dirty_nn.push(di);
    }
}

fn resolve_alias(v: ValueId, alias_of: &[Option<ValueId>], def_counts: &[u32]) -> Option<ValueId> {
    let cur = alias_of.get(v.0 as usize).copied().flatten()?;
    if def_counts.get(cur.0 as usize).copied().unwrap_or(0) == 1 || cur != v {
        Some(cur)
    } else {
        None
    }
}

fn simplify_terminator(
    term: &mut Terminator,
    env: &[Option<Fact>],
    non_null_vals: &[bool],
    alias_of: &[Option<ValueId>],
) -> bool {
    let mut changed = false;
    visit_term_uses_mut(term, |v| {
        if let Some(a) = alias_of.get(v.0 as usize).copied().flatten()
            && a != *v
        {
            *v = a;
            changed = true;
        }
    });

    match *term {
        Terminator::IfZero {
            cond,
            value,
            is_ref,
            true_bb,
            false_bb,
            ..
        } => {
            if true_bb == false_bb {
                *term = Terminator::Goto(true_bb);
                return true;
            }
            match env.get(value.0 as usize).and_then(|o| o.as_ref()) {
                Some(Fact::Int(v)) if !is_ref => {
                    let taken = eval_cmp(cond, *v, 0);
                    *term = Terminator::Goto(if taken { true_bb } else { false_bb });
                    return true;
                }
                Some(Fact::Null) => {
                    if let Some(taken) = match cond {
                        CmpCond::Eq => Some(true),
                        CmpCond::Ne => Some(false),
                        _ => None,
                    } {
                        *term = Terminator::Goto(if taken { true_bb } else { false_bb });
                        return true;
                    }
                }
                _ if is_ref && is_non_null(value, env, non_null_vals) => {
                    if let Some(taken) = match cond {
                        CmpCond::Eq => Some(false),
                        CmpCond::Ne => Some(true),
                        _ => None,
                    } {
                        *term = Terminator::Goto(if taken { true_bb } else { false_bb });
                        return true;
                    }
                }
                _ => {}
            }
        }
        Terminator::IfCmp {
            cond,
            lhs,
            rhs,
            is_ref,
            true_bb,
            false_bb,
            ..
        } => {
            if true_bb == false_bb {
                *term = Terminator::Goto(true_bb);
                return true;
            }
            if lhs == rhs
                && let Some(taken) = match cond {
                    CmpCond::Eq | CmpCond::Ge | CmpCond::Le => Some(true),
                    CmpCond::Ne | CmpCond::Lt | CmpCond::Gt => Some(false),
                }
            {
                *term = Terminator::Goto(if taken { true_bb } else { false_bb });
                return true;
            }
            match (
                env.get(lhs.0 as usize).and_then(|o| o.as_ref()),
                env.get(rhs.0 as usize).and_then(|o| o.as_ref()),
            ) {
                (Some(Fact::Int(a)), Some(Fact::Int(b))) if !is_ref => {
                    let taken = eval_cmp(cond, *a, *b);
                    *term = Terminator::Goto(if taken { true_bb } else { false_bb });
                    return true;
                }
                (Some(Fact::Null), Some(Fact::Null)) => {
                    if let Some(taken) = match cond {
                        CmpCond::Eq => Some(true),
                        CmpCond::Ne => Some(false),
                        _ => None,
                    } {
                        *term = Terminator::Goto(if taken { true_bb } else { false_bb });
                        return true;
                    }
                }
                (Some(Fact::Null), _) if is_ref && is_non_null(rhs, env, non_null_vals) => {
                    if let Some(taken) = match cond {
                        CmpCond::Eq => Some(false),
                        CmpCond::Ne => Some(true),
                        _ => None,
                    } {
                        *term = Terminator::Goto(if taken { true_bb } else { false_bb });
                        return true;
                    }
                }
                (_, Some(Fact::Null)) if is_ref && is_non_null(lhs, env, non_null_vals) => {
                    if let Some(taken) = match cond {
                        CmpCond::Eq => Some(false),
                        CmpCond::Ne => Some(true),
                        _ => None,
                    } {
                        *term = Terminator::Goto(if taken { true_bb } else { false_bb });
                        return true;
                    }
                }
                _ => {}
            }
        }
        Terminator::Switch {
            value,
            ref cases,
            default_bb,
            ..
        } => {
            if cases.is_empty() {
                *term = Terminator::Goto(default_bb);
                return true;
            }
            if let Some(Fact::Int(k)) = env.get(value.0 as usize).and_then(|o| o.as_ref()) {
                let target = cases
                    .iter()
                    .find(|(key, _)| key == k)
                    .map_or(default_bb, |(_, bb)| *bb);
                *term = Terminator::Goto(target);
                return true;
            }
        }
        _ => {}
    }
    changed
}

fn eval_cmp(cond: CmpCond, a: i32, b: i32) -> bool {
    match cond {
        CmpCond::Eq => a == b,
        CmpCond::Ne => a != b,
        CmpCond::Lt => a < b,
        CmpCond::Ge => a >= b,
        CmpCond::Gt => a > b,
        CmpCond::Le => a <= b,
    }
}

fn fact_is_non_null(f: &Fact) -> bool {
    matches!(f, Fact::NonNull | Fact::ExactType(_) | Fact::String(_))
}

fn fact_to_const_insn(dst: ValueId, f: &Fact) -> Option<IrInsn> {
    match f {
        Fact::Int(value) => Some(IrInsn::ConstInt { dst, value: *value }),
        Fact::Long(value) => Some(IrInsn::ConstLong { dst, value: *value }),
        Fact::Float(bits) => Some(IrInsn::ConstFloat { dst, bits: *bits }),
        Fact::Double(bits) => Some(IrInsn::ConstDouble { dst, bits: *bits }),
        Fact::Null => Some(IrInsn::ConstNull { dst }),
        Fact::String(value) => Some(IrInsn::ConstString {
            dst,
            value: value.clone(),
        }),
        Fact::NonNull | Fact::ExactType(_) | Fact::KnownRefType(_) => None,
    }
}

fn eval_unary(dst: ValueId, op: UnOp, f: &Fact) -> Option<IrInsn> {
    match (op, f) {
        (UnOp::NegInt, Fact::Int(v)) => Some(IrInsn::ConstInt {
            dst,
            value: v.wrapping_neg(),
        }),
        (UnOp::NegLong, Fact::Long(v)) => Some(IrInsn::ConstLong {
            dst,
            value: v.wrapping_neg(),
        }),
        (UnOp::NegFloat, Fact::Float(b)) => Some(IrInsn::ConstFloat {
            dst,
            bits: (-f32::from_bits(*b)).to_bits(),
        }),
        (UnOp::NegDouble, Fact::Double(b)) => Some(IrInsn::ConstDouble {
            dst,
            bits: (-f64::from_bits(*b)).to_bits(),
        }),
        (UnOp::IntToByte, Fact::Int(v)) => Some(IrInsn::ConstInt {
            dst,
            value: (*v as i8) as i32,
        }),
        (UnOp::IntToChar, Fact::Int(v)) => Some(IrInsn::ConstInt {
            dst,
            value: (*v as u16) as i32,
        }),
        (UnOp::IntToShort, Fact::Int(v)) => Some(IrInsn::ConstInt {
            dst,
            value: (*v as i16) as i32,
        }),
        (UnOp::IntToLong, Fact::Int(v)) => Some(IrInsn::ConstLong {
            dst,
            value: *v as i64,
        }),
        (UnOp::IntToFloat, Fact::Int(v)) => Some(IrInsn::ConstFloat {
            dst,
            bits: (*v as f32).to_bits(),
        }),
        (UnOp::IntToDouble, Fact::Int(v)) => Some(IrInsn::ConstDouble {
            dst,
            bits: (*v as f64).to_bits(),
        }),
        (UnOp::LongToInt, Fact::Long(v)) => Some(IrInsn::ConstInt {
            dst,
            value: *v as i32,
        }),
        (UnOp::LongToFloat, Fact::Long(v)) => Some(IrInsn::ConstFloat {
            dst,
            bits: (*v as f32).to_bits(),
        }),
        (UnOp::LongToDouble, Fact::Long(v)) => Some(IrInsn::ConstDouble {
            dst,
            bits: (*v as f64).to_bits(),
        }),
        (UnOp::FloatToInt, Fact::Float(b)) => Some(IrInsn::ConstInt {
            dst,
            value: f32::from_bits(*b) as i32,
        }),
        (UnOp::FloatToLong, Fact::Float(b)) => Some(IrInsn::ConstLong {
            dst,
            value: f32::from_bits(*b) as i64,
        }),
        (UnOp::FloatToDouble, Fact::Float(b)) => Some(IrInsn::ConstDouble {
            dst,
            bits: (f32::from_bits(*b) as f64).to_bits(),
        }),
        (UnOp::DoubleToInt, Fact::Double(b)) => Some(IrInsn::ConstInt {
            dst,
            value: f64::from_bits(*b) as i32,
        }),
        (UnOp::DoubleToLong, Fact::Double(b)) => Some(IrInsn::ConstLong {
            dst,
            value: f64::from_bits(*b) as i64,
        }),
        (UnOp::DoubleToFloat, Fact::Double(b)) => Some(IrInsn::ConstFloat {
            dst,
            bits: (f64::from_bits(*b) as f32).to_bits(),
        }),
        _ => None,
    }
}

fn eval_binary(dst: ValueId, op: BinOp, kind: PrimKind, lhs: &Fact, rhs: &Fact) -> Option<IrInsn> {
    match (kind, lhs, rhs) {
        (PrimKind::Int, Fact::Int(a), Fact::Int(b)) => {
            let value = match op {
                BinOp::Add => a.wrapping_add(*b),
                BinOp::Sub => a.wrapping_sub(*b),
                BinOp::Mul => a.wrapping_mul(*b),
                BinOp::Div if *b != 0 => a.wrapping_div(*b),
                BinOp::Rem if *b != 0 => a.wrapping_rem(*b),
                BinOp::And => a & b,
                BinOp::Or => a | b,
                BinOp::Xor => a ^ b,
                BinOp::Shl => a.wrapping_shl((*b & 0x1f) as u32),
                BinOp::Shr => a.wrapping_shr((*b & 0x1f) as u32),
                BinOp::Ushr => ((*a as u32).wrapping_shr((*b & 0x1f) as u32)) as i32,
                _ => return None,
            };
            Some(IrInsn::ConstInt { dst, value })
        }
        (PrimKind::Long, Fact::Long(a), Fact::Long(b)) => {
            let value = match op {
                BinOp::Add => a.wrapping_add(*b),
                BinOp::Sub => a.wrapping_sub(*b),
                BinOp::Mul => a.wrapping_mul(*b),
                BinOp::Div if *b != 0 => a.wrapping_div(*b),
                BinOp::Rem if *b != 0 => a.wrapping_rem(*b),
                BinOp::And => a & b,
                BinOp::Or => a | b,
                BinOp::Xor => a ^ b,
                BinOp::Shl => a.wrapping_shl((*b & 0x3f) as u32),
                BinOp::Shr => a.wrapping_shr((*b & 0x3f) as u32),
                BinOp::Ushr => ((*a as u64).wrapping_shr((*b & 0x3f) as u32)) as i64,
                _ => return None,
            };
            Some(IrInsn::ConstLong { dst, value })
        }
        (PrimKind::Long, Fact::Long(a), Fact::Int(s))
            if matches!(op, BinOp::Shl | BinOp::Shr | BinOp::Ushr) =>
        {
            let sh = (*s & 0x3f) as u32;
            let value = match op {
                BinOp::Shl => a.wrapping_shl(sh),
                BinOp::Shr => a.wrapping_shr(sh),
                BinOp::Ushr => ((*a as u64).wrapping_shr(sh)) as i64,
                _ => unreachable!(),
            };
            Some(IrInsn::ConstLong { dst, value })
        }
        (PrimKind::Float, Fact::Float(ab), Fact::Float(bb)) => {
            let a = f32::from_bits(*ab);
            let b = f32::from_bits(*bb);
            let out = match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => a / b,
                BinOp::Rem => a % b,
                _ => return None,
            };
            Some(IrInsn::ConstFloat {
                dst,
                bits: out.to_bits(),
            })
        }
        (PrimKind::Double, Fact::Double(ab), Fact::Double(bb)) => {
            let a = f64::from_bits(*ab);
            let b = f64::from_bits(*bb);
            let out = match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => a / b,
                BinOp::Rem => a % b,
                _ => return None,
            };
            Some(IrInsn::ConstDouble {
                dst,
                bits: out.to_bits(),
            })
        }
        _ => None,
    }
}

fn stmt_reads_value(insn: &IrInsn, target: ValueId) -> bool {
    let mut found = false;
    visit_insn_uses(insn, |v| {
        if v == target {
            found = true;
        }
    });
    found
}

fn sink_array_literal_inits(m: &mut IrMethod, ipf: &InterProcFacts) {
    let def_counts = count_value_defs(m);
    for blk in &mut m.blocks {
        if !blk.catch_handlers.is_empty() || blk.insns.len() < 3 {
            continue;
        }
        let mut int_consts: FxHashMap<ValueId, i32> = FxHashMap::default();
        for stmt in &blk.insns {
            if let IrInsn::ConstInt { dst, value } = &stmt.insn
                && def_counts.get(dst.0 as usize).copied().unwrap_or(0) == 1
            {
                int_consts.insert(*dst, *value);
            }
        }
        if int_consts.is_empty() {
            continue;
        }

        let mut new_si = blk.insns.len();
        while new_si > 0 {
            new_si -= 1;
            let IrInsn::NewArray {
                dst: arr,
                len: len_v,
                array_desc,
            } = &blk.insns[new_si].insn
            else {
                continue;
            };
            let arr = *arr;
            let len_v = *len_v;
            if def_counts.get(arr.0 as usize).copied().unwrap_or(0) != 1
                || def_counts.get(len_v.0 as usize).copied().unwrap_or(0) != 1
            {
                continue;
            }
            let Some(&len_i32) = int_consts.get(&len_v) else {
                continue;
            };
            if !(1..=5).contains(&len_i32) {
                continue;
            }
            let len = len_i32 as usize;
            let is_ref_array = array_desc.starts_with("[L") || array_desc.starts_with("[[");
            if array_desc != "[I" && !is_ref_array {
                continue;
            }
            let elem_desc = &array_desc[1..];
            let base_type_desc = elem_desc.trim_start_matches('[');
            let safe_base_type = array_desc == "[I"
                || matches!(
                    base_type_desc,
                    "Ljava/lang/Object;"
                        | "Ljava/lang/String;"
                        | "Ljava/lang/Class;"
                        | "Ljava/lang/CharSequence;"
                        | "Ljava/lang/Throwable;"
                )
                || base_type_desc.len() == 1
                || descriptor_to_internal_opt(base_type_desc)
                    .is_some_and(|internal| ipf.program_classes.contains(internal));
            if !safe_base_type {
                continue;
            }

            let expected_elem_kind = if array_desc == "[I" {
                ArrayElemKind::Int
            } else {
                ArrayElemKind::Object
            };
            let end_limit = (new_si + 32).min(blk.insns.len());
            let mut puts: Vec<usize> = Vec::with_capacity(len);
            let mut has_intervening_non_const = false;
            let mut scan_ok = true;
            for cur in (new_si + 1)..end_limit {
                if puts.len() == len {
                    break;
                }
                let stmt = &blk.insns[cur];
                match &stmt.insn {
                    IrInsn::ArrayPut {
                        src,
                        array,
                        index,
                        elem_kind,
                    } if *array == arr => {
                        if *src == arr
                            || *elem_kind != expected_elem_kind
                            || def_counts.get(src.0 as usize).copied().unwrap_or(0) != 1
                            || def_counts.get(index.0 as usize).copied().unwrap_or(0) != 1
                            || int_consts.get(index) != Some(&(puts.len() as i32))
                        {
                            scan_ok = false;
                            break;
                        }
                        let Some(e_ty) = m.value_types.get(src.0 as usize) else {
                            scan_ok = false;
                            break;
                        };
                        let ty_ok = if array_desc == "[I" {
                            matches!(e_ty, IrType::Int)
                        } else if elem_desc == "Ljava/lang/Object;" {
                            e_ty.reg_kind() == RegKind::Ref
                        } else if elem_desc == "Ljava/lang/CharSequence;" {
                            matches!(e_ty, IrType::Null)
                                || matches!(
                                    e_ty,
                                    IrType::Ref(a)
                                        if a == "Ljava/lang/CharSequence;"
                                            || a == "Ljava/lang/String;"
                                )
                        } else {
                            matches!(e_ty, IrType::Null)
                                || matches!(e_ty, IrType::Ref(a) if a == elem_desc)
                        };
                        if !ty_ok {
                            scan_ok = false;
                            break;
                        }
                        puts.push(cur);
                    }
                    other => {
                        if stmt_reads_value(other, arr)
                            || insn_def(other).is_some_and(|d| d == arr || d == len_v)
                        {
                            scan_ok = false;
                            break;
                        }
                        if !matches!(
                            other,
                            IrInsn::ConstInt { .. }
                                | IrInsn::ConstFloat { .. }
                                | IrInsn::ConstLong { .. }
                                | IrInsn::ConstDouble { .. }
                                | IrInsn::ConstNull { .. }
                                | IrInsn::ConstString { .. }
                                | IrInsn::Copy { .. }
                        ) {
                            has_intervening_non_const = true;
                        }
                    }
                }
            }

            if !scan_ok || puts.len() != len || !has_intervening_non_const {
                continue;
            }
            let put_last_si = *puts.last().unwrap();
            let mut is_put = vec![false; put_last_si - new_si + 1];
            is_put[0] = true;
            for &p in &puts {
                is_put[p - new_si] = true;
            }
            let mut reordered = Vec::with_capacity(is_put.len());
            let mut drained: Vec<_> = blk.insns.drain(new_si..=put_last_si).map(Some).collect();
            for (rel_i, slot) in drained.iter_mut().enumerate() {
                if !is_put[rel_i] {
                    reordered.push(slot.take().unwrap());
                }
            }
            reordered.push(drained[0].take().unwrap());
            for &p in &puts {
                reordered.push(drained[p - new_si].take().unwrap());
            }
            blk.insns.splice(new_si..new_si, reordered);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum ConstKey {
    Int(i32),
    Long(i64),
    Float(u32),
    Double(u64),
    Null,
    String(String),
    Class(String),
}

impl ConstKey {
    fn is_tiny(&self) -> bool {
        match *self {
            Self::Int(v) => (-8..=7).contains(&v),
            Self::Float(0) | Self::Null => true,
            _ => false,
        }
    }

    fn ir_type(&self) -> Option<IrType> {
        Some(match self {
            Self::Int(_) => IrType::Int,
            Self::Long(_) => IrType::Long,
            Self::Float(_) => IrType::Float,
            Self::Double(_) => IrType::Double,
            Self::Null => IrType::Null,
            Self::String(_) => IrType::Ref("Ljava/lang/String;".to_owned()),
            Self::Class(_) => return None,
        })
    }

    fn to_insn(&self, dst: ValueId) -> Option<IrInsn> {
        Some(match self {
            Self::Int(value) => IrInsn::ConstInt { dst, value: *value },
            Self::Long(value) => IrInsn::ConstLong { dst, value: *value },
            Self::Float(bits) => IrInsn::ConstFloat { dst, bits: *bits },
            Self::Double(bits) => IrInsn::ConstDouble { dst, bits: *bits },
            Self::Null => IrInsn::ConstNull { dst },
            Self::String(value) => IrInsn::ConstString {
                dst,
                value: value.clone(),
            },
            Self::Class(_) => return None,
        })
    }
}

fn extract_const_key(insn: &IrInsn, vtype: Option<&IrType>) -> Option<(ValueId, ConstKey)> {
    match insn {
        IrInsn::ConstInt { dst, value } if matches!(vtype, Some(IrType::Int)) => {
            Some((*dst, ConstKey::Int(*value)))
        }
        IrInsn::ConstLong { dst, value } if matches!(vtype, Some(IrType::Long)) => {
            Some((*dst, ConstKey::Long(*value)))
        }
        IrInsn::ConstFloat { dst, bits } if matches!(vtype, Some(IrType::Float)) => {
            Some((*dst, ConstKey::Float(*bits)))
        }
        IrInsn::ConstDouble { dst, bits } if matches!(vtype, Some(IrType::Double)) => {
            Some((*dst, ConstKey::Double(*bits)))
        }
        IrInsn::ConstNull { dst } if vtype.is_some_and(IrType::is_ref) => {
            Some((*dst, ConstKey::Null))
        }
        IrInsn::ConstString { dst, value } => Some((*dst, ConstKey::String(value.clone()))),
        IrInsn::ConstClass { dst, descriptor } => {
            Some((*dst, ConstKey::Class(descriptor.clone())))
        }
        _ => None,
    }
}

fn compute_const_skip_flags(m: &IrMethod) -> (Vec<u32>, Vec<bool>, Vec<bool>) {
    let n_vals = m.value_types.len();
    let def_counts = count_value_defs(m);
    let use_counts = count_value_uses(m);
    let mut const_int_vals = vec![None; n_vals];
    let mut is_tiny_or_null = vec![false; n_vals];

    for blk in &m.blocks {
        for stmt in &blk.insns {
            if let Some((dst, key)) =
                extract_const_key(&stmt.insn, m.value_types.get(match insn_def(&stmt.insn) {
                    Some(d) => d.0 as usize,
                    None => usize::MAX,
                }))
                && def_counts.get(dst.0 as usize).copied().unwrap_or(0) == 1
            {
                let di = dst.0 as usize;
                if let ConstKey::Int(v) = key {
                    const_int_vals[di] = Some(v);
                }
                if matches!(key, ConstKey::Null)
                    || matches!(key, ConstKey::Int(v) if (-8..=7).contains(&v))
                {
                    is_tiny_or_null[di] = true;
                }
            }
        }
    }

    let mut skip_cse = vec![false; n_vals];
    let mut skip_hoist = vec![false; n_vals];

    for blk in &m.blocks {
        for stmt in &blk.insns {
            match &stmt.insn {
                IrInsn::NewArray { len, .. } => {
                    let li = len.0 as usize;
                    if li < n_vals {
                        skip_hoist[li] = true;
                        if use_counts[li] == 1 && is_tiny_or_null[li] {
                            skip_cse[li] = true;
                        }
                    }
                }
                IrInsn::ArrayPut {
                    src,
                    index,
                    elem_kind,
                    ..
                } => {
                    let ii = index.0 as usize;
                    if ii < n_vals {
                        skip_hoist[ii] = true;
                        if use_counts[ii] == 1 && is_tiny_or_null[ii] {
                            skip_cse[ii] = true;
                        }
                    }
                    let si = src.0 as usize;
                    if *elem_kind != ArrayElemKind::Object && si < n_vals {
                        skip_hoist[si] = true;
                    }
                }
                IrInsn::Binary {
                    op,
                    kind: PrimKind::Int,
                    lhs,
                    rhs,
                    ..
                } if lhs != rhs => {
                    let ri = rhs.0 as usize;
                    if ri < n_vals
                        && use_counts[ri] == 1
                        && let Some(cval) = const_int_vals[ri]
                    {
                        let lit8_ok = match op {
                            BinOp::Shl | BinOp::Shr | BinOp::Ushr => true,
                            BinOp::Sub => cval.checked_neg().and_then(|n| i8::try_from(n).ok()).is_some(),
                            _ => i8::try_from(cval).is_ok(),
                        };
                        let lit16_ok = match op {
                            BinOp::Add | BinOp::Mul | BinOp::Div | BinOp::Rem | BinOp::And | BinOp::Or | BinOp::Xor => i16::try_from(cval).is_ok(),
                            BinOp::Sub => cval.checked_neg().and_then(|n| i16::try_from(n).ok()).is_some(),
                            _ => false,
                        };
                        if lit8_ok || lit16_ok {
                            skip_cse[ri] = true;
                            skip_hoist[ri] = true;
                        }
                    }
                    let li = lhs.0 as usize;
                    if li < n_vals
                        && use_counts[li] == 1
                        && matches!(
                            op,
                            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::And | BinOp::Or | BinOp::Xor
                        )
                        && const_int_vals[li].is_some_and(|c| i16::try_from(c).is_ok())
                    {
                        skip_cse[li] = true;
                        skip_hoist[li] = true;
                    }
                }
                IrInsn::Invoke { args, .. } => {
                    let slots: usize = args
                        .iter()
                        .map(|a| {
                            if m.value_types.get(a.0 as usize).is_some_and(IrType::is_wide) {
                                2
                            } else {
                                1
                            }
                        })
                        .sum();
                    if slots > 5 {
                        for &a in args {
                            let ai = a.0 as usize;
                            if ai < n_vals && use_counts[ai] == 1 && is_tiny_or_null[ai] {
                                skip_cse[ai] = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    (def_counts, skip_cse, skip_hoist)
}

fn canonicalize_constants(m: &mut IrMethod, skip_entry_const_hoist: bool) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    // Quick exit: CSE and hoisting require at least 2 constant instructions in the method.
    let mut const_cnt = 0usize;
    'count: for blk in &m.blocks {
        for stmt in &blk.insns {
            if matches!(
                stmt.insn,
                IrInsn::ConstInt { .. }
                    | IrInsn::ConstLong { .. }
                    | IrInsn::ConstFloat { .. }
                    | IrInsn::ConstDouble { .. }
                    | IrInsn::ConstNull { .. }
                    | IrInsn::ConstString { .. }
                    | IrInsn::ConstClass { .. }
            ) {
                const_cnt += 1;
                if const_cnt >= 2 {
                    break 'count;
                }
            }
        }
    }
    if const_cnt < 2 {
        return false;
    }

    // Pass 1: Bounded intra-block constant CSE.
    let (def_counts, skip_cse, _) = compute_const_skip_flags(m);
    let mut pass1_remap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for blk in &mut m.blocks {
        if blk.insns.len() < 2 {
            continue;
        }
        let mut seen: FxHashMap<ConstKey, (ValueId, usize)> = FxHashMap::default();
        let mut drop_stmt = vec![false; blk.insns.len()];
        let mut blk_dropped = false;

        for (si, stmt) in blk.insns.iter().enumerate() {
            let d_idx = insn_def(&stmt.insn).map_or(usize::MAX, |d| d.0 as usize);
            let Some((dst, key)) = extract_const_key(&stmt.insn, m.value_types.get(d_idx)) else {
                continue;
            };
            let di = dst.0 as usize;
            if def_counts.get(di).copied().unwrap_or(0) != 1 || skip_cse[di] {
                continue;
            }
            if let Some(&(prev_v, prev_si)) = seen.get(&key)
                && si - prev_si <= 40
            {
                if matches!(key, ConstKey::Null)
                    && let Some(vt) = m.value_types.get_mut(prev_v.0 as usize)
                {
                    *vt = IrType::Null;
                }
                pass1_remap.insert(dst, prev_v);
                drop_stmt[si] = true;
                blk_dropped = true;
                seen.insert(key, (prev_v, si));
                continue;
            }
            if seen.len() < 8 {
                seen.insert(key, (dst, si));
            }
        }
        if blk_dropped {
            let mut i = 0usize;
            blk.insns.retain(|_| {
                let keep = !drop_stmt[i];
                i += 1;
                keep
            });
        }
    }
    if !pass1_remap.is_empty() {
        for blk in &mut m.blocks {
            for stmt in &mut blk.insns {
                visit_insn_uses_mut(&mut stmt.insn, |v| {
                    if let Some(&rep) = pass1_remap.get(v) {
                        *v = rep;
                    }
                });
            }
            visit_term_uses_mut(&mut blk.terminator, |v| {
                if let Some(&rep) = pass1_remap.get(v) {
                    *v = rep;
                }
            });
        }
    }

    let pass1_changed = !pass1_remap.is_empty();

    // Pass 2: Conservative entry-block constant hoisting for multi-block methods.
    if skip_entry_const_hoist
        || m.blocks.len() <= 1
        || m.blocks.len() > 24
        || m.value_types.len() > 160
        || !m.blocks[0].catch_handlers.is_empty()
        || m.ins_size > 8
    {
        return pass1_changed;
    }
    let entry_id = m.blocks[0].id;
    let entry_has_pred = m.blocks.iter().any(|b| {
        b.terminator.has_successor(entry_id)
            || b.catch_handlers.iter().any(|ch| ch.target_bb == entry_id)
    });
    if entry_has_pred {
        return pass1_changed;
    }
    let param_end = m.blocks[0]
        .insns
        .iter()
        .take_while(|s| matches!(s.insn, IrInsn::Param { .. }))
        .count();
    let existing_entry_consts = m.blocks[0].insns[param_end..]
        .iter()
        .take_while(|s| {
            matches!(
                s.insn,
                IrInsn::ConstInt { .. }
                    | IrInsn::ConstLong { .. }
                    | IrInsn::ConstFloat { .. }
                    | IrInsn::ConstDouble { .. }
                    | IrInsn::ConstNull { .. }
                    | IrInsn::ConstString { .. }
            )
        })
        .count();
    let hoist_budget = 4usize.saturating_sub(existing_entry_consts);
    if hoist_budget == 0 {
        return pass1_changed;
    }
    let has_range_invoke = m.blocks.iter().any(|b| {
        b.insns.iter().any(|s| {
            if let IrInsn::Invoke { args, .. } = &s.insn {
                args.iter()
                    .map(|a| {
                        if m.value_types.get(a.0 as usize).is_some_and(IrType::is_wide) {
                            2usize
                        } else {
                            1usize
                        }
                    })
                    .sum::<usize>()
                    > 5
            } else {
                false
            }
        })
    });

    let (def_counts, skip_cse, skip_hoist) = compute_const_skip_flags(m);
    let mut counts: FxHashMap<ConstKey, (usize, usize, usize)> = FxHashMap::default();
    // (total_occ, distinct_blocks, last_bi_seen)
    for (bi, blk) in m.blocks.iter().enumerate() {
        for stmt in &blk.insns {
            let d_idx = insn_def(&stmt.insn).map_or(usize::MAX, |d| d.0 as usize);
            let Some((dst, key)) = extract_const_key(&stmt.insn, m.value_types.get(d_idx)) else {
                continue;
            };
            if matches!(key, ConstKey::Class(_)) {
                continue;
            }
            let di = dst.0 as usize;
            if def_counts.get(di).copied().unwrap_or(0) != 1 || skip_cse[di] || skip_hoist[di] {
                continue;
            }
            let entry = counts.entry(key).or_insert((0, 0, usize::MAX));
            entry.0 += 1;
            if entry.2 != bi {
                entry.1 += 1;
                entry.2 = bi;
            }
        }
    }

    let mut ranked: Vec<(usize, ConstKey)> = counts
        .into_iter()
        .filter_map(|(key, (cnt, distinct_blks, _))| {
            if distinct_blks < 2 || (has_range_invoke && key.is_tiny()) {
                return None;
            }
            let (min_cnt, weight) = if key.is_tiny() {
                (3usize, 2usize)
            } else if matches!(key, ConstKey::Long(_) | ConstKey::Double(_)) {
                (2usize, 6usize)
            } else {
                (2usize, 4usize)
            };
            (cnt >= min_cnt).then_some((cnt * weight, key))
        })
        .collect();
    if ranked.is_empty() {
        return pass1_changed;
    }
    ranked.sort_by(|(sa, ka), (sb, kb)| sb.cmp(sa).then_with(|| ka.cmp(kb)));
    ranked.truncate(hoist_budget);

    let mut key_to_hoisted: FxHashMap<ConstKey, ValueId> = FxHashMap::default();
    let mut inserted_stmts: Vec<crate::ir::Stmt> = Vec::with_capacity(ranked.len());
    for (_, key) in ranked {
        let Some(ir_ty) = key.ir_type() else {
            continue;
        };
        let fresh_v = ValueId(m.value_types.len() as u32);
        let Some(insn) = key.to_insn(fresh_v) else {
            continue;
        };
        m.value_types.push(ir_ty);
        key_to_hoisted.insert(key, fresh_v);
        inserted_stmts.push(crate::ir::Stmt { line: None, insn });
    }
    if inserted_stmts.is_empty() {
        return pass1_changed;
    }

    let mut global_remap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for blk in &mut m.blocks {
        blk.insns.retain(|stmt| {
            let d_idx = insn_def(&stmt.insn).map_or(usize::MAX, |d| d.0 as usize);
            if let Some((dst, key)) = extract_const_key(&stmt.insn, m.value_types.get(d_idx)) {
                let di = dst.0 as usize;
                if def_counts.get(di).copied().unwrap_or(0) == 1
                    && !skip_cse[di]
                    && !skip_hoist[di]
                    && let Some(&hv) = key_to_hoisted.get(&key)
                {
                    global_remap.insert(dst, hv);
                    return false;
                }
            }
            true
        });
    }

    for blk in &mut m.blocks {
        for stmt in &mut blk.insns {
            visit_insn_uses_mut(&mut stmt.insn, |v| {
                if let Some(&hv) = global_remap.get(v) {
                    *v = hv;
                }
            });
        }
        visit_term_uses_mut(&mut blk.terminator, |v| {
            if let Some(&hv) = global_remap.get(v) {
                *v = hv;
            }
        });
    }

    let insert_pos = m.blocks[0]
        .insns
        .iter()
        .take_while(|s| matches!(s.insn, IrInsn::Param { .. }))
        .count();
    m.blocks[0]
        .insns
        .splice(insert_pos..insert_pos, inserted_stmts);
    true
}

fn cleanup_cfg(m: &mut IrMethod) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let mut changed = false;

    // 1. Strip catch handlers on blocks that cannot throw.
    for blk in &mut m.blocks {
        if !blk.catch_handlers.is_empty()
            && !matches!(blk.terminator, Terminator::Throw(_, _))
            && blk.insns.iter().all(|s| !insn_may_throw(&s.insn))
        {
            blk.catch_handlers.clear();
            changed = true;
        }
    }

    // Fast path for single-block dense methods (no trampolines, reachability, or merges possible).
    if m.blocks.len() == 1 && m.blocks[0].id == BlockId(0) {
        return changed;
    }

    // 2. Thread empty Goto(next) trampoline blocks (excluding BlockId(0)).
    let mut trampolines: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for blk in &m.blocks {
        if blk.id != BlockId(0)
            && blk.insns.is_empty()
            && blk.catch_handlers.is_empty()
            && let Terminator::Goto(target) = blk.terminator
            && target != blk.id
        {
            trampolines.insert(blk.id, target);
        }
    }
    if !trampolines.is_empty() {
        let keys: Vec<BlockId> = trampolines.keys().copied().collect();
        for k in keys {
            let mut cur = trampolines[&k];
            let mut steps = 0usize;
            while let Some(&next) = trampolines.get(&cur) {
                if next == k || steps >= trampolines.len() {
                    break;
                }
                cur = next;
                steps += 1;
            }
            trampolines.insert(k, cur);
        }
        for blk in &mut m.blocks {
            rewrite_block_targets(&mut blk.terminator, &trampolines);
            for ch in &mut blk.catch_handlers {
                if let Some(&t) = trampolines.get(&ch.target_bb) {
                    ch.target_bb = t;
                }
            }
        }
        changed = true;
    }

    // 3. Prune blocks unreachable from BlockId(0) & compact BlockIds densely to 0..len.
    let n_blks = m.blocks.len();
    let is_dense = m
        .blocks
        .iter()
        .enumerate()
        .all(|(i, b)| b.id.0 as usize == i);
    if is_dense {
        let mut reachable = vec![false; n_blks];
        let mut queue = Vec::with_capacity(n_blks);
        reachable[0] = true;
        queue.push(0usize);
        let mut reach_count = 1usize;
        let mut head = 0usize;
        while head < queue.len() {
            let pos = queue[head];
            head += 1;
            let blk = &m.blocks[pos];
            blk.terminator.for_each_successor(|s| {
                let si = s.0 as usize;
                if si < n_blks && !reachable[si] {
                    reachable[si] = true;
                    reach_count += 1;
                    queue.push(si);
                }
            });
            for ch in &blk.catch_handlers {
                let ti = ch.target_bb.0 as usize;
                if ti < n_blks && !reachable[ti] {
                    reachable[ti] = true;
                    reach_count += 1;
                    queue.push(ti);
                }
            }
        }
        if reach_count < n_blks {
            m.blocks.retain(|b| reachable[b.id.0 as usize]);
            renumber_blocks_dense(m);
            changed = true;
        }
    } else {
        let mut id_to_pos: FxHashMap<BlockId, usize> =
            FxHashMap::with_capacity_and_hasher(n_blks, Default::default());
        for (idx, b) in m.blocks.iter().enumerate() {
            id_to_pos.insert(b.id, idx);
        }
        let mut reachable = FxHashSet::default();
        let mut queue = VecDeque::from([BlockId(0)]);
        while let Some(bid) = queue.pop_front() {
            if !reachable.insert(bid) {
                continue;
            }
            if let Some(&pos) = id_to_pos.get(&bid) {
                let blk = &m.blocks[pos];
                for s in blk.terminator.successors() {
                    queue.push_back(s);
                }
                for ch in &blk.catch_handlers {
                    queue.push_back(ch.target_bb);
                }
            }
        }
        compact_blocks(m, &reachable);
        changed = true;
    }

    // 4. Merge single-predecessor unconditional Goto targets into their unique predecessor.
    while merge_one_single_pred_block(m) {
        changed = true;
    }

    changed
}

fn compact_blocks(m: &mut IrMethod, reachable: &FxHashSet<BlockId>) {
    m.blocks.retain(|b| reachable.contains(&b.id));
    renumber_blocks_dense(m);
}

fn renumber_blocks_dense(m: &mut IrMethod) {
    let mut remap: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for (new_idx, b) in m.blocks.iter_mut().enumerate() {
        let new_id = BlockId(new_idx as u32);
        remap.insert(b.id, new_id);
        b.id = new_id;
    }
    for blk in &mut m.blocks {
        rewrite_block_targets(&mut blk.terminator, &remap);
        for ch in &mut blk.catch_handlers {
            if let Some(&nb) = remap.get(&ch.target_bb) {
                ch.target_bb = nb;
            }
        }
    }
}

fn merge_one_single_pred_block(m: &mut IrMethod) -> bool {
    let n = m.blocks.len();
    if n <= 1 {
        return false;
    }
    let mut in_deg = vec![0u32; n];
    in_deg[0] = 1;
    for blk in &m.blocks {
        blk.terminator.for_each_successor(|s| {
            if (s.0 as usize) < n {
                in_deg[s.0 as usize] += 1;
            }
        });
        for ch in &blk.catch_handlers {
            if (ch.target_bb.0 as usize) < n {
                in_deg[ch.target_bb.0 as usize] += 1;
            }
        }
    }

    for ai in 0..n {
        let Terminator::Goto(target) = m.blocks[ai].terminator else {
            continue;
        };
        let bi = target.0 as usize;
        if bi < n
            && bi != 0
            && bi != ai
            && in_deg[bi] == 1
            && m.blocks[ai].catch_handlers == m.blocks[bi].catch_handlers
        {
            let absorbed = m.blocks.remove(bi);
            let adj_ai = if ai > bi { ai - 1 } else { ai };
            m.blocks[adj_ai].insns.extend(absorbed.insns);
            m.blocks[adj_ai].terminator = absorbed.terminator;
            renumber_blocks_dense(m);
            return true;
        }
    }
    false
}

fn eliminate_dead_pure_insns(m: &mut IrMethod) -> bool {
    let mut any_changed = false;
    loop {
        let uses = count_value_uses(m);
        let mut removed = false;
        for blk in &mut m.blocks {
            let before = blk.insns.len();
            blk.insns.retain(|stmt| {
                if insn_is_pure_dce_removable(&stmt.insn)
                    && let Some(d) = insn_def(&stmt.insn)
                    && uses.get(d.0 as usize).copied().unwrap_or(0) == 0
                {
                    return false;
                }
                true
            });
            if blk.insns.len() < before {
                removed = true;
            }
        }
        if !removed {
            break;
        }
        any_changed = true;
    }
    any_changed
}

fn eliminate_dead_pure_insns_with_ctx(
    owner_cls: &str,
    m: &mut IrMethod,
    ipf: &InterProcFacts,
) -> bool {
    let mut any_changed = false;
    loop {
        let uses = count_value_uses(m);
        let mut removed = false;
        for blk in &mut m.blocks {
            let before = blk.insns.len();
            blk.insns.retain(|stmt| {
                if let Some(d) = insn_def(&stmt.insn)
                    && uses.get(d.0 as usize).copied().unwrap_or(0) == 0
                {
                    let is_pure_dead = insn_is_pure_dce_removable(&stmt.insn)
                        || matches!(
                            &stmt.insn,
                            IrInsn::GetStatic { owner, .. }
                                if owner == owner_cls || ipf.pure_clinit_classes.contains(owner)
                        );
                    if is_pure_dead {
                        return false;
                    }
                }
                true
            });
            if blk.insns.len() < before {
                removed = true;
            }
        }

        let has_alloc = m.blocks.iter().any(|b| {
            b.insns
                .iter()
                .any(|s| matches!(s.insn, IrInsn::NewInstance { .. } | IrInsn::NewArray { .. }))
        });
        if !has_alloc {
            if !removed {
                break;
            }
            any_changed = true;
            continue;
        }

        let def_counts = count_value_defs(m);
        let mut single_const_int: FxHashMap<ValueId, i32> = FxHashMap::default();
        let mut single_str_or_null: FxHashSet<ValueId> = FxHashSet::default();
        let mut known_nn: FxHashSet<ValueId> = FxHashSet::default();
        let mut term_used: FxHashSet<ValueId> = FxHashSet::default();
        let is_static_m = (m.access_flags & ACC_STATIC) != 0;
        for blk in &m.blocks {
            visit_term_uses(&blk.terminator, |v| {
                term_used.insert(v);
            });
            for stmt in &blk.insns {
                match &stmt.insn {
                    IrInsn::ConstInt { dst, value }
                        if def_counts.get(dst.0 as usize).copied().unwrap_or(0) == 1 =>
                    {
                        single_const_int.insert(*dst, *value);
                    }
                    IrInsn::ConstString { dst, .. }
                        if def_counts.get(dst.0 as usize).copied().unwrap_or(0) == 1 =>
                    {
                        single_str_or_null.insert(*dst);
                        known_nn.insert(*dst);
                    }
                    IrInsn::ConstNull { dst }
                        if def_counts.get(dst.0 as usize).copied().unwrap_or(0) == 1 =>
                    {
                        single_str_or_null.insert(*dst);
                    }
                    IrInsn::NewInstance { dst, .. }
                    | IrInsn::NewArray { dst, .. }
                    | IrInsn::ConstClass { dst, .. }
                    | IrInsn::MoveException { dst, .. }
                        if def_counts.get(dst.0 as usize).copied().unwrap_or(0) == 1 =>
                    {
                        known_nn.insert(*dst);
                    }
                    IrInsn::Param {
                        dst,
                        slot_offset: 0,
                        ..
                    } if !is_static_m
                        && def_counts.get(dst.0 as usize).copied().unwrap_or(0) == 1 =>
                    {
                        known_nn.insert(*dst);
                    }
                    _ => {}
                }
            }
        }

        let mut cand_allocs: FxHashMap<ValueId, String> = FxHashMap::default();
        let mut cand_arrays: FxHashMap<ValueId, (String, i32)> = FxHashMap::default();
        for blk in &m.blocks {
            for stmt in &blk.insns {
                match &stmt.insn {
                    IrInsn::NewInstance { dst, class_desc }
                        if def_counts.get(dst.0 as usize).copied().unwrap_or(0) == 1
                            && !term_used.contains(dst)
                            && descriptor_to_internal_opt(class_desc).is_some_and(|c| {
                                c == owner_cls
                                    || ipf.pure_clinit_classes.contains(c)
                                    || super::is_pure_jdk_class(c)
                            }) =>
                    {
                        if let Some(c) = descriptor_to_internal_opt(class_desc) {
                            cand_allocs.insert(*dst, c.to_owned());
                        }
                    }
                    IrInsn::NewArray {
                        dst,
                        len,
                        array_desc,
                    } if def_counts.get(dst.0 as usize).copied().unwrap_or(0) == 1
                        && !term_used.contains(dst)
                        && single_const_int.get(len).is_some_and(|&alen| alen >= 0) =>
                    {
                        cand_arrays.insert(*dst, (array_desc.clone(), single_const_int[len]));
                    }
                    _ => {}
                }
            }
        }

        if !cand_allocs.is_empty() || !cand_arrays.is_empty() {
            let mut disq_allocs: FxHashSet<ValueId> = FxHashSet::default();
            let mut disq_arrays: FxHashSet<ValueId> = FxHashSet::default();

            for blk in &m.blocks {
                for stmt in &blk.insns {
                    match &stmt.insn {
                        IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner,
                            name,
                            descriptor,
                            args,
                        } if name == "<init>"
                            && args.first().is_some_and(|v| cand_allocs.contains_key(v)) =>
                        {
                            let obj = args[0];
                            let pure_ctor = !args[1..].contains(&obj)
                                && (super::is_pure_jdk_ctor(owner, descriptor)
                                    || ((owner == owner_cls
                                        || ipf.pure_clinit_classes.contains(owner))
                                        && ipf
                                            .pure_ctors
                                            .get(&(owner.clone(), descriptor.clone()))
                                            .is_some_and(|&req_mask| {
                                                (1usize..64).all(|k| {
                                                    (req_mask & (1u64 << k)) == 0
                                                        || args
                                                            .get(k)
                                                            .is_some_and(|v| known_nn.contains(v))
                                                })
                                            })));
                            if !pure_ctor {
                                disq_allocs.insert(obj);
                            }
                            for &a in &args[1..] {
                                disq_allocs.insert(a);
                                disq_arrays.insert(a);
                            }
                        }
                        IrInsn::PutField { src, object, .. }
                            if cand_allocs.contains_key(object) && *src != *object =>
                        {
                            disq_allocs.insert(*src);
                            disq_arrays.insert(*src);
                        }
                        IrInsn::ArrayPut {
                            src,
                            array,
                            index,
                            elem_kind,
                        } if cand_arrays.contains_key(array) => {
                            let (arr_desc, arr_len) = &cand_arrays[array];
                            let ap_ok = *src != *array
                                && single_const_int
                                    .get(index)
                                    .is_some_and(|&idx| 0 <= idx && idx < *arr_len)
                                && ((*elem_kind != ArrayElemKind::Object
                                    && arr_desc.len() == 2
                                    && arr_desc.starts_with('['))
                                    || arr_desc == "[Ljava/lang/Object;"
                                    || (arr_desc == "[Ljava/lang/String;"
                                        && single_str_or_null.contains(src)));
                            if !ap_ok {
                                disq_arrays.insert(*array);
                            }
                            disq_allocs.insert(*src);
                            disq_arrays.insert(*src);
                            disq_allocs.insert(*index);
                            disq_arrays.insert(*index);
                        }
                        other => {
                            visit_insn_uses(other, |v| {
                                disq_allocs.insert(v);
                                disq_arrays.insert(v);
                            });
                        }
                    }
                }
            }

            let dead_allocs: FxHashSet<ValueId> = cand_allocs
                .keys()
                .copied()
                .filter(|v| !disq_allocs.contains(v))
                .collect();
            let dead_arrays: FxHashSet<ValueId> = cand_arrays
                .keys()
                .copied()
                .filter(|v| !disq_arrays.contains(v))
                .collect();

            if !dead_allocs.is_empty() || !dead_arrays.is_empty() {
                for blk in &mut m.blocks {
                    let before = blk.insns.len();
                    blk.insns.retain(|stmt| match &stmt.insn {
                        IrInsn::NewInstance { dst, .. } => !dead_allocs.contains(dst),
                        IrInsn::NewArray { dst, .. } => !dead_arrays.contains(dst),
                        IrInsn::Invoke {
                            kind: DexInvokeKind::Direct,
                            name,
                            args,
                            ..
                        } if name == "<init>" => {
                            !args.first().is_some_and(|v| dead_allocs.contains(v))
                        }
                        IrInsn::PutField { object, .. } => !dead_allocs.contains(object),
                        IrInsn::ArrayPut { array, .. } => !dead_arrays.contains(array),
                        _ => true,
                    });
                    if blk.insns.len() < before {
                        removed = true;
                    }
                }
            }
        }

        if !removed {
            break;
        }
        any_changed = true;
    }
    any_changed
}

/// Collapse non-loop-varying `Copy` chains whose root is guaranteed single-assignment and
/// unchanging (`Param`, pure constant, or entry-block def when `BlockId(0)` has no predecessors).
fn eliminate_safe_trivial_copies(m: &mut IrMethod, def_counts: &[u32]) -> bool {
    let n_vals = m.value_types.len();
    if n_vals == 0 || m.blocks.is_empty() {
        return false;
    }

    let mut block0_has_preds = false;
    for blk in &m.blocks {
        if blk.terminator.successors().contains(&BlockId(0))
            || blk
                .catch_handlers
                .iter()
                .any(|ch| ch.target_bb == BlockId(0))
        {
            block0_has_preds = true;
            break;
        }
    }

    let mut safe_once_val = vec![false; n_vals];
    let mut trivial_src: Vec<Option<Option<ValueId>>> = vec![None; n_vals];

    for (bi, blk) in m.blocks.iter().enumerate() {
        for stmt in &blk.insns {
            match &stmt.insn {
                IrInsn::Copy { dst, src, .. } => {
                    let di = dst.0 as usize;
                    if di < n_vals && dst != src {
                        trivial_src[di] = match trivial_src[di] {
                            None => Some(Some(*src)),
                            Some(Some(prev)) if prev == *src => Some(Some(prev)),
                            _ => Some(None),
                        };
                    }
                }
                other => {
                    if let Some(d) = insn_def(other) {
                        let di = d.0 as usize;
                        if di < n_vals {
                            trivial_src[di] = Some(None);
                            if def_counts.get(di).copied().unwrap_or(0) == 1 {
                                let is_const_or_param = matches!(
                                    other,
                                    IrInsn::Param { .. }
                                        | IrInsn::ConstInt { .. }
                                        | IrInsn::ConstLong { .. }
                                        | IrInsn::ConstFloat { .. }
                                        | IrInsn::ConstDouble { .. }
                                        | IrInsn::ConstNull { .. }
                                        | IrInsn::ConstString { .. }
                                        | IrInsn::ConstClass { .. }
                                );
                                if is_const_or_param || (bi == 0 && !block0_has_preds) {
                                    safe_once_val[di] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut replace_with: Vec<Option<ValueId>> = vec![None; n_vals];
    let mut has_any = false;
    for v in 0..n_vals {
        let Some(Some(mut cur)) = trivial_src[v] else {
            continue;
        };
        let mut hops = 0usize;
        while hops < 16 {
            let ci = cur.0 as usize;
            if ci >= n_vals || ci == v {
                break;
            }
            if let Some(Some(next)) = trivial_src[ci] {
                if next == cur {
                    break;
                }
                cur = next;
                hops += 1;
            } else {
                break;
            }
        }
        let ri = cur.0 as usize;
        if ri < n_vals
            && ri != v
            && safe_once_val[ri]
            && m.value_types[v].reg_kind() == m.value_types[ri].reg_kind()
        {
            replace_with[v] = Some(cur);
            has_any = true;
        }
    }

    if !has_any {
        return false;
    }

    let mut changed = false;
    for blk in &mut m.blocks {
        for stmt in &mut blk.insns {
            visit_insn_uses_mut(&mut stmt.insn, |v| {
                if let Some(Some(rep)) = replace_with.get(v.0 as usize)
                    && *rep != *v
                {
                    *v = *rep;
                    changed = true;
                }
            });
        }
        visit_term_uses_mut(&mut blk.terminator, |v| {
            if let Some(Some(rep)) = replace_with.get(v.0 as usize)
                && *rep != *v
            {
                *v = *rep;
                changed = true;
            }
        });
        let before = blk.insns.len();
        blk.insns
            .retain(|s| !matches!(&s.insn, IrInsn::Copy { dst, src, .. } if dst == src));
        if blk.insns.len() < before {
            changed = true;
        }
    }
    changed
}

/// For methods containing `MonitorEnter`/`MonitorExit`, collapse trivial `Copy` aliases (such as
/// try-handler home sync copies and branch merge copies of a lock object) whenever the alias is
/// never live across any definition of its source. ART's structured lock verifier tracks locks by
/// physical register number and rejects both `monitor-enter vX` / `monitor-exit vY` mismatches and
/// writes (`move-object vX, vY`) that overwrite a locked register.
fn canonicalize_monitor_copies(m: &mut IrMethod, def_counts: &[u32]) -> bool {
    let n_vals = m.value_types.len();
    let n_blocks = m.blocks.len();
    if n_vals == 0 || n_blocks == 0 {
        return false;
    }

    let has_monitor = m.blocks.iter().any(|blk| {
        blk.insns.iter().any(|s| {
            matches!(
                s.insn,
                IrInsn::MonitorEnter { .. } | IrInsn::MonitorExit { .. }
            )
        })
    });
    if !has_monitor {
        return false;
    }

    let mut trivial_src: Vec<Option<Option<ValueId>>> = vec![None; n_vals];
    for blk in &m.blocks {
        for stmt in &blk.insns {
            match &stmt.insn {
                IrInsn::Copy { dst, src, .. } => {
                    let di = dst.0 as usize;
                    if di < n_vals && dst != src {
                        trivial_src[di] = match trivial_src[di] {
                            None => Some(Some(*src)),
                            Some(Some(prev)) if prev == *src => Some(Some(prev)),
                            _ => Some(None),
                        };
                    }
                }
                other => {
                    if let Some(d) = insn_def(other) {
                        let di = d.0 as usize;
                        if di < n_vals {
                            trivial_src[di] = Some(None);
                        }
                    }
                }
            }
        }
    }

    let mut tracked_src_slot: Vec<usize> = vec![usize::MAX; n_vals];
    let mut num_tracked_srcs = 0usize;
    let mut has_candidate = false;
    for v in 0..n_vals {
        if let Some(Some(src)) = trivial_src[v] {
            let si = src.0 as usize;
            if si < n_vals && si != v {
                has_candidate = true;
                if tracked_src_slot[si] == usize::MAX {
                    tracked_src_slot[si] = num_tracked_srcs;
                    num_tracked_srcs += 1;
                }
            }
        }
    }
    if !has_candidate {
        return false;
    }

    let words = n_vals.div_ceil(64);
    let mut bb_to_idx: FxHashMap<BlockId, usize> = FxHashMap::default();
    bb_to_idx.reserve(n_blocks);
    for (i, blk) in m.blocks.iter().enumerate() {
        bb_to_idx.insert(blk.id, i);
    }

    let mut live_in = vec![0u64; n_blocks * words];
    let mut normal_live_out = vec![0u64; n_blocks * words];
    let mut handler_live_out = vec![0u64; n_blocks * words];
    let mut cur_live = vec![0u64; words];

    #[inline]
    fn bit_set(bits: &mut [u64], idx: usize) {
        bits[idx >> 6] |= 1u64 << (idx & 63);
    }
    #[inline]
    fn bit_clear(bits: &mut [u64], idx: usize) {
        bits[idx >> 6] &= !(1u64 << (idx & 63));
    }
    #[inline]
    fn bit_get(bits: &[u64], idx: usize) -> bool {
        (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }
    #[inline]
    fn bit_or(dst: &mut [u64], src: &[u64]) {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d |= s;
        }
    }

    loop {
        let mut iter_changed = false;
        for b_idx in (0..n_blocks).rev() {
            let blk = &m.blocks[b_idx];
            let base = b_idx * words;
            normal_live_out[base..base + words].fill(0);
            for succ in blk.terminator.successors() {
                if let Some(&si) = bb_to_idx.get(&succ) {
                    let sbase = si * words;
                    for w in 0..words {
                        normal_live_out[base + w] |= live_in[sbase + w];
                    }
                }
            }
            handler_live_out[base..base + words].fill(0);
            for ch in &blk.catch_handlers {
                if let Some(&hi) = bb_to_idx.get(&ch.target_bb) {
                    let hbase = hi * words;
                    for w in 0..words {
                        handler_live_out[base + w] |= live_in[hbase + w];
                    }
                }
            }

            cur_live.copy_from_slice(&normal_live_out[base..base + words]);
            if matches!(blk.terminator, Terminator::Throw(..)) {
                bit_or(&mut cur_live, &handler_live_out[base..base + words]);
            }
            visit_term_uses(&blk.terminator, |u| {
                let ui = u.0 as usize;
                if ui < n_vals {
                    bit_set(&mut cur_live, ui);
                }
            });
            for stmt in blk.insns.iter().rev() {
                if insn_may_throw(&stmt.insn) {
                    bit_or(&mut cur_live, &handler_live_out[base..base + words]);
                }
                if let Some(d) = insn_def(&stmt.insn) {
                    let di = d.0 as usize;
                    if di < n_vals {
                        bit_clear(&mut cur_live, di);
                    }
                }
                visit_insn_uses(&stmt.insn, |u| {
                    let ui = u.0 as usize;
                    if ui < n_vals {
                        bit_set(&mut cur_live, ui);
                    }
                });
            }

            if cur_live.as_slice() != &live_in[base..base + words] {
                live_in[base..base + words].copy_from_slice(&cur_live);
                iter_changed = true;
            }
        }
        if !iter_changed {
            break;
        }
    }

    // Collect every value live immediately after (or on throw from) any definition of a tracked
    // copy source. If `v` is never live at any definition of `src`, then `src` cannot be
    // redefined between `Copy { dst: v, src }` and any use of `v`.
    let mut def_live_at_src = vec![0u64; num_tracked_srcs * words];
    for b_idx in 0..n_blocks {
        let blk = &m.blocks[b_idx];
        let base = b_idx * words;
        cur_live.copy_from_slice(&normal_live_out[base..base + words]);
        if matches!(blk.terminator, Terminator::Throw(..)) {
            bit_or(&mut cur_live, &handler_live_out[base..base + words]);
        }
        visit_term_uses(&blk.terminator, |u| {
            let ui = u.0 as usize;
            if ui < n_vals {
                bit_set(&mut cur_live, ui);
            }
        });
        for stmt in blk.insns.iter().rev() {
            if insn_may_throw(&stmt.insn) {
                bit_or(&mut cur_live, &handler_live_out[base..base + words]);
            }
            if let Some(d) = insn_def(&stmt.insn) {
                let di = d.0 as usize;
                if di < n_vals {
                    let slot = tracked_src_slot[di];
                    if slot != usize::MAX {
                        let sbase = slot * words;
                        bit_or(&mut def_live_at_src[sbase..sbase + words], &cur_live);
                    }
                    bit_clear(&mut cur_live, di);
                }
            }
            visit_insn_uses(&stmt.insn, |u| {
                let ui = u.0 as usize;
                if ui < n_vals {
                    bit_set(&mut cur_live, ui);
                }
            });
        }
    }

    let entry_live = &live_in[0..words];
    let mut replace_with: Vec<Option<ValueId>> = vec![None; n_vals];
    let mut has_any = false;
    for v in 0..n_vals {
        let Some(Some(first_src)) = trivial_src[v] else {
            continue;
        };
        if bit_get(entry_live, v) {
            continue;
        }
        let v_kind = m.value_types[v].reg_kind();
        let mut cur = first_src;
        let mut best: Option<ValueId> = None;
        for _ in 0..16 {
            let ci = cur.0 as usize;
            if ci >= n_vals
                || ci == v
                || def_counts.get(ci).copied().unwrap_or(0) == 0
                || m.value_types[ci].reg_kind() != v_kind
            {
                break;
            }
            let slot = tracked_src_slot[ci];
            if slot == usize::MAX || bit_get(&def_live_at_src[slot * words..(slot + 1) * words], v)
            {
                break;
            }
            best = Some(cur);
            if let Some(Some(next)) = trivial_src[ci]
                && next != cur
            {
                cur = next;
            } else {
                break;
            }
        }
        if let Some(rep) = best {
            replace_with[v] = Some(rep);
            has_any = true;
        }
    }

    if !has_any {
        return false;
    }

    let mut changed = false;
    for blk in &mut m.blocks {
        for stmt in &mut blk.insns {
            visit_insn_uses_mut(&mut stmt.insn, |v| {
                if let Some(Some(rep)) = replace_with.get(v.0 as usize)
                    && *rep != *v
                {
                    *v = *rep;
                    changed = true;
                }
            });
        }
        visit_term_uses_mut(&mut blk.terminator, |v| {
            if let Some(Some(rep)) = replace_with.get(v.0 as usize)
                && *rep != *v
            {
                *v = *rep;
                changed = true;
            }
        });
        let before = blk.insns.len();
        blk.insns
            .retain(|s| !matches!(&s.insn, IrInsn::Copy { dst, src, .. } if dst == src));
        if blk.insns.len() < before {
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, CmpCond, IrClass, IrField, IrType, RegKind, Stmt};
    use r8x_symbols::KeepFlags;

    #[test]
    fn eliminates_multi_branch_trivial_copies_but_keeps_loop_carried_copies() {
        // Branch case: v_param -> (then: v_join = Copy(v_param); else: v_join = Copy(v_param)) -> ret v_join
        let mut branch_m = IrMethod {
            access_flags: ACC_STATIC,
            name: "branchJoin".to_owned(),
            descriptor: "(II)I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Int,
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
                    ],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Eq,
                        value: ValueId(1),
                        is_ref: false,
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::Copy {
                            dst: ValueId(2),
                            src: ValueId(0),
                            kind: RegKind::Prim32,
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(3)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::Copy {
                            dst: ValueId(2),
                            src: ValueId(0),
                            kind: RegKind::Prim32,
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(3)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(3),
                    insns: Vec::new(),
                    terminator: Terminator::Return(Some(ValueId(2)), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![IrType::Int, IrType::Int, IrType::Int],
            ins_size: 2,
        };

        let mut def_counts = count_value_defs(&branch_m);
        assert!(eliminate_safe_trivial_copies(&mut branch_m, &def_counts));
        let ipf = InterProcFacts {
            const_static_fields: FxHashMap::default(),
            pure_const_methods: FxHashMap::default(),
            pure_clinit_classes: FxHashSet::default(),
            pure_ctors: FxHashMap::default(),
            program_classes: FxHashSet::default(),
        };
        optimize_method(
            "test/A",
            &mut branch_m,
            &ipf,
            &FxHashMap::default(),
            &ExternalHierarchy::default(),
            ConstDceOptions::default(),
            4,
            true,
        );
        assert_eq!(branch_m.blocks.len(), 1);
        assert!(matches!(
            branch_m.blocks[0].terminator,
            Terminator::Return(Some(ValueId(0)), None)
        ));

        // Loop-carried case: `cur` is redefined inside loop BB1, so `prev = Copy(cur)` must NOT be replaced!
        let mut loop_m = IrMethod {
            access_flags: ACC_STATIC,
            name: "loopFib".to_owned(),
            descriptor: "()I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(0), // one
                            value: 1,
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(1)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Binary {
                                dst: ValueId(1), // cur (single IR def inside loop!)
                                op: BinOp::Add,
                                kind: PrimKind::Int,
                                lhs: ValueId(0),
                                rhs: ValueId(0),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(2), // prev = cur
                                src: ValueId(1),
                                kind: RegKind::Prim32,
                            },
                        },
                    ],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Ne,
                        value: ValueId(1),
                        is_ref: false,
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: Vec::new(),
                    terminator: Terminator::Return(Some(ValueId(2)), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![IrType::Int, IrType::Int, IrType::Int],
            ins_size: 0,
        };
        def_counts = count_value_defs(&loop_m);
        assert!(
            !eliminate_safe_trivial_copies(&mut loop_m, &def_counts),
            "loop-redefined source ValueId(1) must not be marked safe_once"
        );
    }

    #[test]
    fn folds_unwritten_static_field_and_allocation_pure_clinit_and_intrinsics_check_not_null() {
        let opaque_key = IrClass {
            access_flags: 0x0011,
            name: "p/OpaqueKey".to_owned(),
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
                access_flags: ACC_PRIVATE | ACC_FINAL,
                name: "k".to_owned(),
                descriptor: "Ljava/lang/String;".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![IrMethod {
                access_flags: 0x0001,
                name: "<init>".to_owned(),
                descriptor: "(Ljava/lang/String;)V".to_owned(),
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
                                ty: IrType::Ref("Lp/OpaqueKey;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "java/lang/Object".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::PutField {
                                src: ValueId(1),
                                object: ValueId(0),
                                owner: "p/OpaqueKey".to_owned(),
                                name: "k".to_owned(),
                                descriptor: "Ljava/lang/String;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/OpaqueKey;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                ],
                ins_size: 2,
            }],
        };

        let composer_kt = IrClass {
            access_flags: 0x0011,
            name: "p/ComposerKt".to_owned(),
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
            fields: vec![
                IrField {
                    access_flags: ACC_PRIVATE | ACC_STATIC,
                    name: "tracer".to_owned(),
                    descriptor: "Ljava/lang/Object;".to_owned(),
                    constant_value: None,
                    signature: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                },
                IrField {
                    access_flags: ACC_PRIVATE | ACC_STATIC,
                    name: "mode".to_owned(),
                    descriptor: "I".to_owned(),
                    constant_value: None,
                    signature: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                },
                IrField {
                    access_flags: ACC_PRIVATE | ACC_STATIC | ACC_FINAL,
                    name: "key".to_owned(),
                    descriptor: "Lp/OpaqueKey;".to_owned(),
                    constant_value: None,
                    signature: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                },
            ],
            methods: vec![IrMethod {
                access_flags: ACC_STATIC,
                name: "<clinit>".to_owned(),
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
                            insn: IrInsn::ConstInt {
                                dst: ValueId(0),
                                value: 0,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::PutStatic {
                                src: ValueId(0),
                                owner: "p/ComposerKt".to_owned(),
                                name: "mode".to_owned(),
                                descriptor: "I".to_owned(),
                                kind: RegKind::Prim32,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(1),
                                class_desc: "Lp/OpaqueKey;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstString {
                                dst: ValueId(2),
                                value: "provider".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/OpaqueKey".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(Ljava/lang/String;)V".to_owned(),
                                args: vec![ValueId(1), ValueId(2)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::PutStatic {
                                src: ValueId(1),
                                owner: "p/ComposerKt".to_owned(),
                                name: "key".to_owned(),
                                descriptor: "Lp/OpaqueKey;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Int,
                    IrType::Ref("Lp/OpaqueKey;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                ],
                ins_size: 0,
            }],
        };

        let caller = IrClass {
            access_flags: 0x0001,
            name: "p/ScreenKt".to_owned(),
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
                access_flags: 0x0009,
                name: "draw".to_owned(),
                descriptor: "(Ljava/lang/String;)Ljava/lang/CharSequence;".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                mapped_lines: Vec::new(),
                blocks: vec![
                    BasicBlock {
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
                                insn: IrInsn::ConstString {
                                    dst: ValueId(1),
                                    value: "s".to_owned(),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Static,
                                    owner: "kotlin/jvm/internal/Intrinsics".to_owned(),
                                    name: "checkNotNullParameter".to_owned(),
                                    descriptor: "(Ljava/lang/Object;Ljava/lang/String;)V"
                                        .to_owned(),
                                    args: vec![ValueId(0), ValueId(1)],
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::ConstString {
                                    dst: ValueId(2),
                                    value: "redundant".to_owned(),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Static,
                                    owner: "kotlin/jvm/internal/Intrinsics".to_owned(),
                                    name: "checkNotNullParameter".to_owned(),
                                    descriptor: "(Ljava/lang/Object;Ljava/lang/String;)V"
                                        .to_owned(),
                                    args: vec![ValueId(0), ValueId(2)],
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::GetStatic {
                                    dst: ValueId(3),
                                    owner: "p/ComposerKt".to_owned(),
                                    name: "tracer".to_owned(),
                                    descriptor: "Ljava/lang/Object;".to_owned(),
                                    kind: RegKind::Ref,
                                },
                            },
                        ],
                        terminator: Terminator::IfZero {
                            cond: CmpCond::Eq,
                            value: ValueId(3),
                            is_ref: true,
                            true_bb: BlockId(2),
                            false_bb: BlockId(1),
                            line: None,
                        },
                        catch_handlers: Vec::new(),
                    },
                    BasicBlock {
                        id: BlockId(1),
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::ConstString {
                                    dst: ValueId(4),
                                    value: "Screen.kt:123".to_owned(),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Static,
                                    owner: "p/Log".to_owned(),
                                    name: "trace".to_owned(),
                                    descriptor: "(Ljava/lang/String;)V".to_owned(),
                                    args: vec![ValueId(4)],
                                },
                            },
                        ],
                        terminator: Terminator::Goto(BlockId(2)),
                        catch_handlers: Vec::new(),
                    },
                    BasicBlock {
                        id: BlockId(2),
                        insns: vec![Stmt {
                            line: None,
                            insn: IrInsn::CheckCast {
                                dst: ValueId(5),
                                value: ValueId(0),
                                type_desc: "Ljava/lang/CharSequence;".to_owned(),
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(5)), None),
                        catch_handlers: Vec::new(),
                    },
                ],
                value_types: vec![
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Ref("Ljava/lang/Object;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Ref("Ljava/lang/CharSequence;".to_owned()),
                ],
                ins_size: 1,
            }],
        };

        let mut ext = ExternalHierarchy::default();
        ext.classes.insert(
            "java/lang/String".to_owned(),
            crate::ir::ExternalClassInfo {
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: vec!["java/lang/CharSequence".to_owned()],
                ..Default::default()
            },
        );
        ext.classes.insert(
            "java/lang/CharSequence".to_owned(),
            crate::ir::ExternalClassInfo {
                access_flags: 0x0201,
                ..Default::default()
            },
        );

        let mut prog = IrProgram {
            classes: vec![opaque_key, composer_kt, caller],
        };
        let pure_clinits = super::super::compute_pure_clinit_classes(&prog, &FxHashSet::default());
        assert!(pure_clinits.contains("p/ComposerKt"));

        propagate_and_dce_with_options(
            &mut prog,
            &pure_clinits,
            &ext,
            ConstDceOptions {
                drop_redundant_null_checks: true,
                lower_null_checks_to_get_class: true,
                skip_entry_const_hoist: false,
            },
        );

        let draw = &prog.classes[2].methods[0];
        assert_eq!(draw.blocks.len(), 1, "trace branch should fold completely");
        let get_class_cnt = draw.blocks[0]
            .insns
            .iter()
            .filter(|s| {
                matches!(
                    &s.insn,
                    IrInsn::Invoke {
                        owner,
                        name,
                        ..
                    } if owner == "java/lang/Object" && name == "getClass"
                )
            })
            .count();
        assert_eq!(
            get_class_cnt, 1,
            "first Intrinsics check converts to getClass(); second redundant one is deleted"
        );
        assert!(
            !draw.blocks[0]
                .insns
                .iter()
                .any(|s| matches!(&s.insn, IrInsn::ConstString { .. })),
            "param-name & trace strings must be pruned: {:?}",
            draw.blocks[0].insns
        );
        assert!(
            !draw.blocks[0]
                .insns
                .iter()
                .any(|s| matches!(&s.insn, IrInsn::CheckCast { .. })),
            "String -> CharSequence CheckCast must be dropped"
        );
    }

    #[test]
    fn promotes_clinit_constants_preserving_neg_zero_and_strips_empty_clinit() {
        let mk_sf = |name: &str, desc: &str| crate::IrField {
            access_flags: ACC_STATIC,
            name: name.to_owned(),
            descriptor: desc.to_owned(),
            signature: None,
            constant_value: None,
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
        };
        let all_const_cls = crate::IrClass {
            access_flags: 0x0001,
            name: "p/AllConst".to_owned(),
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
            fields: vec![
                mk_sf("z", "Z"),
                mk_sf("b", "B"),
                mk_sf("s", "S"),
                mk_sf("c", "C"),
                mk_sf("i", "I"),
                mk_sf("l", "J"),
                mk_sf("negZeroF", "F"),
                mk_sf("d", "D"),
                mk_sf("str", "Ljava/lang/String;"),
                mk_sf("nil", "Ljava/lang/Object;"),
            ],
            methods: vec![IrMethod {
                access_flags: ACC_STATIC,
                name: "<clinit>".to_owned(),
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
                        Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(0), value: 2 } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(0), owner: "p/AllConst".to_owned(), name: "z".to_owned(), descriptor: "Z".to_owned(), kind: RegKind::Prim32 } },
                        Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(1), value: 255 } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(1), owner: "p/AllConst".to_owned(), name: "b".to_owned(), descriptor: "B".to_owned(), kind: RegKind::Prim32 } },
                        Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(2), value: -5 } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(2), owner: "p/AllConst".to_owned(), name: "s".to_owned(), descriptor: "S".to_owned(), kind: RegKind::Prim32 } },
                        Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(3), value: 65 } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(3), owner: "p/AllConst".to_owned(), name: "c".to_owned(), descriptor: "C".to_owned(), kind: RegKind::Prim32 } },
                        Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(4), value: 0 } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(4), owner: "p/AllConst".to_owned(), name: "i".to_owned(), descriptor: "I".to_owned(), kind: RegKind::Prim32 } },
                        Stmt { line: None, insn: IrInsn::ConstLong { dst: ValueId(5), value: 99 } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(5), owner: "p/AllConst".to_owned(), name: "l".to_owned(), descriptor: "J".to_owned(), kind: RegKind::Wide64 } },
                        Stmt { line: None, insn: IrInsn::ConstFloat { dst: ValueId(6), bits: 0x8000_0000 } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(6), owner: "p/AllConst".to_owned(), name: "negZeroF".to_owned(), descriptor: "F".to_owned(), kind: RegKind::Prim32 } },
                        Stmt { line: None, insn: IrInsn::ConstDouble { dst: ValueId(7), bits: 0 } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(7), owner: "p/AllConst".to_owned(), name: "d".to_owned(), descriptor: "D".to_owned(), kind: RegKind::Wide64 } },
                        Stmt { line: None, insn: IrInsn::ConstString { dst: ValueId(8), value: "hi".to_owned() } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(8), owner: "p/AllConst".to_owned(), name: "str".to_owned(), descriptor: "Ljava/lang/String;".to_owned(), kind: RegKind::Ref } },
                        Stmt { line: None, insn: IrInsn::ConstNull { dst: ValueId(9) } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(9), owner: "p/AllConst".to_owned(), name: "nil".to_owned(), descriptor: "Ljava/lang/Object;".to_owned(), kind: RegKind::Ref } },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Int, IrType::Int, IrType::Int, IrType::Int, IrType::Int,
                    IrType::Long, IrType::Float, IrType::Double,
                    IrType::Ref("Ljava/lang/String;".to_owned()), IrType::Null,
                ],
                ins_size: 0,
            }],
        };

        // Prefix promoted up to throwing NewInstance; trailing PutStatic stays in <clinit>.
        let partial_cls = crate::IrClass {
            access_flags: 0x0001,
            name: "p/Partial".to_owned(),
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
            fields: vec![mk_sf("head", "I"), mk_sf("tail", "I"), mk_sf("obj", "Ljava/lang/Object;")],
            methods: vec![IrMethod {
                access_flags: ACC_STATIC,
                name: "<clinit>".to_owned(),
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
                        Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(0), value: 7 } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(0), owner: "p/Partial".to_owned(), name: "head".to_owned(), descriptor: "I".to_owned(), kind: RegKind::Prim32 } },
                        Stmt { line: None, insn: IrInsn::NewInstance { dst: ValueId(1), class_desc: "Ljava/lang/Object;".to_owned() } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(1), owner: "p/Partial".to_owned(), name: "obj".to_owned(), descriptor: "Ljava/lang/Object;".to_owned(), kind: RegKind::Ref } },
                        Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(2), value: 9 } },
                        Stmt { line: None, insn: IrInsn::PutStatic { src: ValueId(2), owner: "p/Partial".to_owned(), name: "tail".to_owned(), descriptor: "I".to_owned(), kind: RegKind::Prim32 } },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Int, IrType::Ref("Ljava/lang/Object;".to_owned()), IrType::Int],
                ins_size: 0,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![all_const_cls, partial_cls],
        };
        promote_clinit_constants_and_strip_empty(&mut prog);

        let ac = &prog.classes[0];
        assert!(ac.methods.is_empty(), "empty <clinit> must be removed after promotion");
        assert_eq!(ac.fields[0].constant_value, Some(ConstValue::Int(1)));
        assert_eq!(ac.fields[1].constant_value, Some(ConstValue::Int(-1)));
        assert_eq!(ac.fields[2].constant_value, Some(ConstValue::Int(-5)));
        assert_eq!(ac.fields[3].constant_value, Some(ConstValue::Int(65)));
        assert_eq!(ac.fields[4].constant_value, None); // 0 left as None
        assert_eq!(ac.fields[5].constant_value, Some(ConstValue::Long(99)));
        assert_eq!(ac.fields[6].constant_value, Some(ConstValue::Float(0x8000_0000)));
        assert_eq!(ac.fields[7].constant_value, None); // +0.0 left as None
        assert_eq!(ac.fields[8].constant_value, Some(ConstValue::String("hi".to_owned())));
        assert_eq!(ac.fields[9].constant_value, None); // null left as None

        let pc = &prog.classes[1];
        assert_eq!(pc.methods.len(), 1, "partial <clinit> stays");
        assert_eq!(pc.fields[0].constant_value, Some(ConstValue::Int(7)));
        assert_eq!(pc.fields[1].constant_value, None);
        assert!(
            pc.methods[0].blocks[0].insns.len() == 4,
            "head PutStatic and dead ConstInt(7) removed; NewInstance..tail PutStatic kept: {:?}",
            pc.methods[0].blocks[0].insns
        );
    }

    #[test]
    fn eliminates_dead_pure_alloc_and_array_chains_after_dead_putstatic() {
        use crate::ir::IrClass;

        // Pure target object with 1-block Object.<init> + field set in ctor
        let box_cls = IrClass {
            access_flags: 0x0001,
            name: "p/Box".to_owned(),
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
            fields: vec![crate::ir::IrField {
                access_flags: 0x0001,
                name: "x".to_owned(),
                descriptor: "I".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![IrMethod {
                access_flags: 0x0001,
                name: "<init>".to_owned(),
                descriptor: "(I)V".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![crate::ir::BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lp/Box;".to_owned()),
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Int,
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "java/lang/Object".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::PutField {
                                src: ValueId(1),
                                object: ValueId(0),
                                owner: "p/Box".to_owned(),
                                name: "x".to_owned(),
                                descriptor: "I".to_owned(),
                                kind: RegKind::Prim32,
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lp/Box;".to_owned()), IrType::Int],
                ins_size: 2,
            }],
        };

        let caller = IrClass {
            access_flags: 0x0001,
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
            fields: vec![crate::ir::IrField {
                access_flags: 0x0009,
                name: "PURE_LIVE".to_owned(),
                descriptor: "I".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![IrMethod {
                access_flags: 0x0009,
                name: "go".to_owned(),
                descriptor: "()V".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                mapped_lines: Vec::new(),
                blocks: vec![crate::ir::BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        // 1. Dead GetStatic on own pure-clinit class
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::GetStatic {
                                dst: ValueId(0),
                                owner: "p/Main".to_owned(),
                                name: "PURE_LIVE".to_owned(),
                                descriptor: "I".to_owned(),
                                kind: RegKind::Prim32,
                            },
                        },
                        // 2. Dead NewInstance + <init>(ConstInt 7) on pure Box (ctor takes non-escaping const)
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(1),
                                class_desc: "Lp/Box;".to_owned(),
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(2),
                                value: 7,
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/Box".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(I)V".to_owned(),
                                args: vec![ValueId(1), ValueId(2)],
                            },
                        },
                        // 3. Dead HashMap()
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(3),
                                class_desc: "Ljava/util/HashMap;".to_owned(),
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "java/util/HashMap".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(3)],
                            },
                        },
                        // 4. Dead NewArray(int[2]) + in-bounds ArrayPut
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(4),
                                value: 2,
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::NewArray {
                                dst: ValueId(5),
                                len: ValueId(4),
                                array_desc: "[I".to_owned(),
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(6),
                                value: 1,
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::ArrayPut {
                                src: ValueId(2),
                                array: ValueId(5),
                                index: ValueId(6),
                                elem_kind: ArrayElemKind::Int,
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Int,
                    IrType::Ref("Lp/Box;".to_owned()),
                    IrType::Int,
                    IrType::Ref("Ljava/util/HashMap;".to_owned()),
                    IrType::Int,
                    IrType::Ref("[I".to_owned()),
                    IrType::Int,
                ],
                ins_size: 0,
            }],
        };

        let mut pure_clinits = FxHashSet::default();
        pure_clinits.insert("p/Main".to_owned());
        pure_clinits.insert("p/Box".to_owned());

        let mut prog = IrProgram {
            classes: vec![box_cls, caller],
        };
        propagate_and_dce(&mut prog, &pure_clinits, &ExternalHierarchy::default());

        let go = &prog.classes[1].methods[0];
        assert!(
            go.blocks[0].insns.is_empty(),
            "All dead pure GetStatic / NewInstance+init / HashMap() / NewArray+ArrayPut instructions must cascade away, left: {:?}",
            go.blocks[0].insns
        );
    }

    #[test]
    fn pure_ctor_with_kotlin_null_checks_eliminates_dead_alloc_when_args_non_null() {
        use crate::ir::IrClass;

        let dep_cls = IrClass {
            access_flags: 0x0001,
            name: "p/Dep".to_owned(),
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
                blocks: vec![crate::ir::BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lp/Dep;".to_owned()),
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "java/lang/Object".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lp/Dep;".to_owned())],
                ins_size: 1,
            }],
        };

        let style_cls = IrClass {
            access_flags: 0x0001,
            name: "p/GlassStyle".to_owned(),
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
            fields: vec![crate::ir::IrField {
                access_flags: 0x0001,
                name: "dep".to_owned(),
                descriptor: "Lp/Dep;".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![IrMethod {
                access_flags: 0x0001,
                name: "<init>".to_owned(),
                descriptor: "(Lp/Dep;)V".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![crate::ir::BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lp/GlassStyle;".to_owned()),
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Lp/Dep;".to_owned()),
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Virtual,
                                owner: "java/lang/Object".to_owned(),
                                name: "getClass".to_owned(),
                                descriptor: "()Ljava/lang/Class;".to_owned(),
                                args: vec![ValueId(1)],
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "java/lang/Object".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::PutField {
                                src: ValueId(1),
                                object: ValueId(0),
                                owner: "p/GlassStyle".to_owned(),
                                name: "dep".to_owned(),
                                descriptor: "Lp/Dep;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/GlassStyle;".to_owned()),
                    IrType::Ref("Lp/Dep;".to_owned()),
                ],
                ins_size: 2,
            }],
        };

        let caller = IrClass {
            access_flags: 0x0001,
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
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![
                // Non-null fresh Dep passed -> GlassStyle + Dep must both cascade away!
                IrMethod {
                    access_flags: 0x0009,
                    name: "freshArgDead".to_owned(),
                    descriptor: "()V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                    mapped_lines: Vec::new(),
                    blocks: vec![crate::ir::BasicBlock {
                        id: BlockId(0),
                        insns: vec![
                            crate::ir::Stmt {
                                line: None,
                                insn: IrInsn::NewInstance {
                                    dst: ValueId(0),
                                    class_desc: "Lp/Dep;".to_owned(),
                                },
                            },
                            crate::ir::Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Direct,
                                    owner: "p/Dep".to_owned(),
                                    name: "<init>".to_owned(),
                                    descriptor: "()V".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                            crate::ir::Stmt {
                                line: None,
                                insn: IrInsn::NewInstance {
                                    dst: ValueId(1),
                                    class_desc: "Lp/GlassStyle;".to_owned(),
                                },
                            },
                            crate::ir::Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Direct,
                                    owner: "p/GlassStyle".to_owned(),
                                    name: "<init>".to_owned(),
                                    descriptor: "(Lp/Dep;)V".to_owned(),
                                    args: vec![ValueId(1), ValueId(0)],
                                },
                            },
                        ],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref("Lp/Dep;".to_owned()),
                        IrType::Ref("Lp/GlassStyle;".to_owned()),
                    ],
                    ins_size: 0,
                },
                // Nullable Param passed -> must keep GlassStyle.<init> for potential NPE!
                IrMethod {
                    access_flags: 0x0009,
                    name: "nullableParamKept".to_owned(),
                    descriptor: "(Lp/Dep;)V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                    mapped_lines: Vec::new(),
                    blocks: vec![crate::ir::BasicBlock {
                        id: BlockId(0),
                        insns: vec![
                            crate::ir::Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref("Lp/Dep;".to_owned()),
                                },
                            },
                            crate::ir::Stmt {
                                line: None,
                                insn: IrInsn::NewInstance {
                                    dst: ValueId(1),
                                    class_desc: "Lp/GlassStyle;".to_owned(),
                                },
                            },
                            crate::ir::Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Direct,
                                    owner: "p/GlassStyle".to_owned(),
                                    name: "<init>".to_owned(),
                                    descriptor: "(Lp/Dep;)V".to_owned(),
                                    args: vec![ValueId(1), ValueId(0)],
                                },
                            },
                        ],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref("Lp/Dep;".to_owned()),
                        IrType::Ref("Lp/GlassStyle;".to_owned()),
                    ],
                    ins_size: 1,
                },
            ],
        };

        let mut pure_clinits = FxHashSet::default();
        pure_clinits.insert("p/Dep".to_owned());
        pure_clinits.insert("p/GlassStyle".to_owned());

        let mut prog = IrProgram {
            classes: vec![dep_cls, style_cls, caller],
        };
        propagate_and_dce(&mut prog, &pure_clinits, &ExternalHierarchy::default());

        assert!(
            prog.classes[2].methods[0].blocks[0].insns.is_empty(),
            "Dead GlassStyle(new Dep()) chain must cascade away: {:?}",
            prog.classes[2].methods[0].blocks[0].insns
        );
        assert!(
            prog.classes[2].methods[1].blocks[0]
                .insns
                .iter()
                .any(|s| matches!(&s.insn, IrInsn::Invoke { owner, name, .. } if owner == "p/GlassStyle" && name == "<init>")),
            "Nullable Param into null-checking GlassStyle.<init> must preserve NPE check"
        );
    }

    #[test]
    fn sinks_array_literal_past_intervening_element_calls() {
        let caller = IrClass {
            name: "p/ArrCaller".to_owned(),
            access_flags: 0x0001,
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            fields: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            inner_classes: Vec::new(),
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            source_file: None,
            keep_flags: KeepFlags::KEPT_ROOT,
            methods: vec![IrMethod {
                access_flags: 0x0009,
                name: "build".to_owned(),
                descriptor: "()[Ljava/lang/Object;".to_owned(),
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
                            insn: IrInsn::ConstInt {
                                dst: ValueId(0),
                                value: 2,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewArray {
                                dst: ValueId(1),
                                len: ValueId(0),
                                array_desc: "[Ljava/lang/Object;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(2),
                                value: 0,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(3)),
                                kind: DexInvokeKind::Static,
                                owner: "java/lang/System".to_owned(),
                                name: "lineSeparator".to_owned(),
                                descriptor: "()Ljava/lang/String;".to_owned(),
                                args: Vec::new(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ArrayPut {
                                src: ValueId(3),
                                array: ValueId(1),
                                index: ValueId(2),
                                elem_kind: ArrayElemKind::Object,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(4),
                                value: 1,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(5)),
                                kind: DexInvokeKind::Static,
                                owner: "java/lang/System".to_owned(),
                                name: "getenv".to_owned(),
                                descriptor: "()Ljava/util/Map;".to_owned(),
                                args: Vec::new(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ArrayPut {
                                src: ValueId(5),
                                array: ValueId(1),
                                index: ValueId(4),
                                elem_kind: ArrayElemKind::Object,
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Int,
                    IrType::Ref("[Ljava/lang/Object;".to_owned()),
                    IrType::Int,
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Int,
                    IrType::Ref("Ljava/util/Map;".to_owned()),
                ],
                ins_size: 0,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![caller],
        };
        propagate_and_dce(&mut prog, &FxHashSet::default(), &ExternalHierarchy::default());
        let insns = &prog.classes[0].methods[0].blocks[0].insns;
        let new_pos = insns
            .iter()
            .position(|s| matches!(s.insn, IrInsn::NewArray { .. }))
            .unwrap();
        let inv1_pos = insns
            .iter()
            .position(|s| matches!(s.insn, IrInsn::Invoke { .. }))
            .unwrap();
        let inv2_pos = insns
            .iter()
            .rposition(|s| matches!(s.insn, IrInsn::Invoke { .. }))
            .unwrap();
        assert!(
            inv1_pos < new_pos && inv2_pos < new_pos,
            "NewArray must be sunk after element Invoke calls, got {:?}",
            insns
        );
        assert!(matches!(insns[new_pos + 1].insn, IrInsn::ArrayPut { .. }));
        assert!(matches!(insns[new_pos + 2].insn, IrInsn::ArrayPut { .. }));
    }

    #[test]
    fn canonicalizes_constants_intrablock_separating_null_vs_int_and_hoists_multiblock() {
        // Test 1 (single block): deduplicates repeated ConstInt(0) & ConstString("x"),
        // keeps ConstNull separate from ConstInt(0), and preserves single-use NewArray len.
        let single_blk = IrMethod {
            access_flags: 0x0009,
            name: "intraCse".to_owned(),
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
                        insn: IrInsn::ConstInt {
                            dst: ValueId(0),
                            value: 42,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Static,
                            owner: "p/H".to_owned(),
                            name: "takeInt".to_owned(),
                            descriptor: "(I)V".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstNull { dst: ValueId(1) },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Static,
                            owner: "p/H".to_owned(),
                            name: "takeObj".to_owned(),
                            descriptor: "(Ljava/lang/Object;)V".to_owned(),
                            args: vec![ValueId(1)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(2),
                            value: 42,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Static,
                            owner: "p/H".to_owned(),
                            name: "takeInt".to_owned(),
                            descriptor: "(I)V".to_owned(),
                            args: vec![ValueId(2)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstString {
                            dst: ValueId(3),
                            value: "x".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Static,
                            owner: "p/H".to_owned(),
                            name: "takeObj".to_owned(),
                            descriptor: "(Ljava/lang/Object;)V".to_owned(),
                            args: vec![ValueId(3)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstString {
                            dst: ValueId(4),
                            value: "x".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Static,
                            owner: "p/H".to_owned(),
                            name: "takeObj".to_owned(),
                            descriptor: "(Ljava/lang/Object;)V".to_owned(),
                            args: vec![ValueId(4)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(2)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Int,
                IrType::Null,
                IrType::Int,
                IrType::Ref("Ljava/lang/String;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
            ],
            ins_size: 1,
        };

        // Test 2 (multi block): hoists ConstString("tag") used in blocks 1 & 2 and ConstInt(0) across 3 blocks.
        let multi_blk = IrMethod {
            access_flags: 0x0009,
            name: "hoistEntry".to_owned(),
            descriptor: "(I)V".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Int,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(1),
                                value: 0,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Static,
                                owner: "p/H".to_owned(),
                                name: "takeInt".to_owned(),
                                descriptor: "(I)V".to_owned(),
                                args: vec![ValueId(1)],
                            },
                        },
                    ],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Eq,
                        value: ValueId(0),
                        is_ref: false,
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstString {
                                dst: ValueId(2),
                                value: "tag".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(3),
                                value: 0,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Static,
                                owner: "p/H".to_owned(),
                                name: "log".to_owned(),
                                descriptor: "(Ljava/lang/String;I)V".to_owned(),
                                args: vec![ValueId(2), ValueId(3)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstString {
                                dst: ValueId(4),
                                value: "tag".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(5),
                                value: 0,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Static,
                                owner: "p/H".to_owned(),
                                name: "log".to_owned(),
                                descriptor: "(Ljava/lang/String;I)V".to_owned(),
                                args: vec![ValueId(4), ValueId(5)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![
                IrType::Int,
                IrType::Int,
                IrType::Ref("Ljava/lang/String;".to_owned()),
                IrType::Int,
                IrType::Ref("Ljava/lang/String;".to_owned()),
                IrType::Int,
            ],
            ins_size: 1,
        };

        let cls = IrClass {
            name: "p/CseHost".to_owned(),
            access_flags: 0x0001,
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            fields: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            inner_classes: Vec::new(),
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            source_file: None,
            keep_flags: KeepFlags::KEPT_ROOT,
            methods: vec![single_blk, multi_blk],
        };
        let mut prog = IrProgram { classes: vec![cls] };
        propagate_and_dce(&mut prog, &FxHashSet::default(), &ExternalHierarchy::default());

        let m0 = &prog.classes[0].methods[0];
        let c_int_42 = m0.blocks[0]
            .insns
            .iter()
            .filter(|s| matches!(s.insn, IrInsn::ConstInt { value: 42, .. }))
            .count();
        let c_null = m0.blocks[0]
            .insns
            .iter()
            .filter(|s| matches!(s.insn, IrInsn::ConstNull { .. }))
            .count();
        let c_str = m0.blocks[0]
            .insns
            .iter()
            .filter(|s| matches!(s.insn, IrInsn::ConstString { .. }))
            .count();
        assert_eq!(c_int_42, 1, "ConstInt(42) must dedup in block");
        assert_eq!(c_null, 1, "ConstNull must stay separate from ConstInt");
        assert_eq!(c_str, 1, "ConstString(\"x\") must dedup in block");

        let m1 = &prog.classes[0].methods[1];
        let b0_str = m1.blocks[0]
            .insns
            .iter()
            .filter(|s| matches!(s.insn, IrInsn::ConstString { .. }))
            .count();
        let b0_zero = m1.blocks[0]
            .insns
            .iter()
            .filter(|s| matches!(s.insn, IrInsn::ConstInt { value: 0, .. }))
            .count();
        let b12_consts = m1.blocks[1..]
            .iter()
            .flat_map(|b| b.insns.iter())
            .filter(|s| matches!(s.insn, IrInsn::ConstString { .. } | IrInsn::ConstInt { .. }))
            .count();
        assert_eq!(b0_str, 1, "ConstString(\"tag\") must hoist to block 0");
        assert_eq!(b0_zero, 1, "ConstInt(0) across 3 blocks must hoist to block 0");
        assert_eq!(b12_consts, 0, "hoisted constants must be removed from blocks 1 & 2");
    }

    #[test]
    fn pass1_intrablock_cse_rewrites_cross_block_uses_of_deduped_const() {
        // Models Kotlin coroutine `FlowKt` invokeSuspend pattern:
        // BB0 defines `v1 = ConstInt(i32::MIN)` (used in BB0) and `v3 = ConstInt(i32::MIN)`
        // (defined in BB0, used ONLY in BB1 after an IfZero branch).
        // Pass 1 dedups v3 -> v1 in BB0 and MUST rewrite BB1's use of v3 -> v1.
        let m = IrMethod {
            access_flags: 0x0001,
            name: "crossBlockConstUse".to_owned(),
            descriptor: "(I)I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Int,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(1),
                                value: i32::MIN,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Binary {
                                dst: ValueId(2),
                                op: BinOp::Or,
                                kind: PrimKind::Int,
                                lhs: ValueId(0),
                                rhs: ValueId(1),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(3),
                                value: i32::MIN,
                            },
                        },
                    ],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Eq,
                        value: ValueId(2),
                        is_ref: false,
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: ValueId(4),
                            op: BinOp::And,
                            kind: PrimKind::Int,
                            lhs: ValueId(2),
                            rhs: ValueId(3),
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(4)), None),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: Vec::new(),
                    terminator: Terminator::Return(Some(ValueId(2)), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Int,
            ],
            ins_size: 1,
        };

        let cls = IrClass {
            name: "p/CrossBlkConst".to_owned(),
            access_flags: 0x0001,
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            fields: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            inner_classes: Vec::new(),
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            source_file: None,
            keep_flags: KeepFlags::KEPT_ROOT,
            methods: vec![m],
        };

        let mut prog = IrProgram { classes: vec![cls] };
        propagate_and_dce(&mut prog, &FxHashSet::default(), &ExternalHierarchy::default());

        let m_out = &prog.classes[0].methods[0];
        let defined: FxHashSet<ValueId> = m_out
            .blocks
            .iter()
            .flat_map(|b| b.insns.iter())
            .filter_map(|s| insn_def(&s.insn))
            .collect();
        for blk in &m_out.blocks {
            for stmt in &blk.insns {
                visit_insn_uses(&stmt.insn, |u| {
                    assert!(
                        defined.contains(&u),
                        "use of {u:?} in {:?} has no live definition!",
                        stmt.insn
                    );
                });
            }
            visit_term_uses(&blk.terminator, |u| {
                assert!(defined.contains(&u), "terminator use of {u:?} has no live definition!");
            });
        }
        assert!(
            defined.contains(&ValueId(1)) && !defined.contains(&ValueId(3)),
            "expected v3 deduped into v1"
        );
    }

    #[test]
    fn canonicalizes_monitor_lock_copy_and_branch_join_aliases() {
        use crate::ir::CatchHandler;
        // Mirrors synchronized(this.lock) inside a non-entry block with handler-home copy (v2)
        // and branch-join copy (v3) before normal monitor-exit, plus catch handler monitor-exit.
        let mut m = IrMethod {
            access_flags: 0x0001,
            name: "syncInBranch".to_owned(),
            descriptor: "(Z)V".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::KEPT_ROOT,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lp/A;".to_owned()),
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
                    ],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Eq,
                        value: ValueId(1),
                        is_ref: false,
                        true_bb: BlockId(5),
                        false_bb: BlockId(1),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::GetField {
                                dst: ValueId(2), // v_lock
                                object: ValueId(0),
                                owner: "p/A".to_owned(),
                                name: "lock".to_owned(),
                                descriptor: "Ljava/lang/Object;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(3), // v_home = Copy(v_lock)
                                src: ValueId(2),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::MonitorEnter { object: ValueId(2) },
                        },
                    ],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Ne,
                        value: ValueId(1),
                        is_ref: false,
                        true_bb: BlockId(2),
                        false_bb: BlockId(3),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::Copy {
                            dst: ValueId(4), // v_join = Copy(v_home)
                            src: ValueId(3),
                            kind: RegKind::Ref,
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(4)),
                    catch_handlers: vec![CatchHandler {
                        catch_type: None,
                        target_bb: BlockId(6),
                    }],
                },
                BasicBlock {
                    id: BlockId(3),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::Copy {
                            dst: ValueId(4), // v_join = Copy(v_home)
                            src: ValueId(3),
                            kind: RegKind::Ref,
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(4)),
                    catch_handlers: vec![CatchHandler {
                        catch_type: None,
                        target_bb: BlockId(6),
                    }],
                },
                BasicBlock {
                    id: BlockId(4),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::MonitorExit { object: ValueId(4) },
                    }],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(5),
                    insns: Vec::new(),
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(6),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::MoveException {
                                dst: ValueId(5),
                                ty: IrType::Ref("Ljava/lang/Throwable;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::MonitorExit { object: ValueId(3) },
                        },
                    ],
                    terminator: Terminator::Throw(ValueId(5), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![
                IrType::Ref("Lp/A;".to_owned()),
                IrType::Int,
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/Throwable;".to_owned()),
            ],
            ins_size: 2,
        };

        let def_counts = count_value_defs(&m);
        assert!(canonicalize_monitor_copies(&mut m, &def_counts));
        let mut monitor_objs: Vec<ValueId> = Vec::new();
        for blk in &m.blocks {
            for stmt in &blk.insns {
                match stmt.insn {
                    IrInsn::MonitorEnter { object } | IrInsn::MonitorExit { object } => {
                        monitor_objs.push(object);
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(monitor_objs, vec![ValueId(2), ValueId(2), ValueId(2)]);
    }

    #[test]
    fn preserves_loop_carried_copy_in_monitor_method() {
        // v3 carries previous iteration's v2 across `v2 = next()` inside a loop that also
        // contains a monitor: v3 IS live at `def(v2)` so `canonicalize_monitor_copies` must NOT
        // replace v3 with v2.
        let mut m = IrMethod {
            access_flags: ACC_STATIC,
            name: "loopCarriedWithMonitor".to_owned(),
            descriptor: "(Ljava/lang/Object;)I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::KEPT_ROOT,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(1),
                                value: 1,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(2),
                                value: 0,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(3),
                                src: ValueId(2),
                                kind: RegKind::Prim32,
                            },
                        },
                    ],
                    terminator: Terminator::Goto(BlockId(1)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::MonitorEnter { object: ValueId(0) },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Binary {
                                dst: ValueId(2), // redefines v2 while v3 is live!
                                op: BinOp::Add,
                                kind: PrimKind::Int,
                                lhs: ValueId(2),
                                rhs: ValueId(1),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Binary {
                                dst: ValueId(4), // reads previous v3 AFTER v2 was redefined!
                                op: BinOp::Add,
                                kind: PrimKind::Int,
                                lhs: ValueId(3),
                                rhs: ValueId(2),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(3),
                                src: ValueId(2),
                                kind: RegKind::Prim32,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::MonitorExit { object: ValueId(0) },
                        },
                    ],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Ne,
                        value: ValueId(4),
                        is_ref: false,
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: Vec::new(),
                    terminator: Terminator::Return(Some(ValueId(4)), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Int,
            ],
            ins_size: 1,
        };

        let def_counts = count_value_defs(&m);
        assert!(
            !canonicalize_monitor_copies(&mut m, &def_counts),
            "v3 is live across def(v2) so it must not be replaced by v2"
        );
    }
}
