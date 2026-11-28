//! Devirtualization via exact receiver type tracking and unique closed-hierarchy targets.

use super::{
    ACC_ABSTRACT, ACC_FINAL, ACC_INTERFACE, ACC_PRIVATE, ACC_PROTECTED, ACC_PUBLIC, ACC_STATIC,
    descriptor_to_internal_opt, insn_def, is_class_accessible, is_member_accessible,
    is_open_world_class, is_open_world_method, is_overriding,
};
use crate::ir::{DexInvokeKind, ExternalHierarchy, IrInsn, IrProgram, Stmt, Terminator, ValueId};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

#[derive(Clone, Debug)]
enum ResolvedCallMethod {
    Interface,
    ObjectPublic,
    Class { holder: String, flags: u16 },
}

enum LookupMethod {
    Prog(usize, usize, u16),
    ExtConcrete(u16),
    ExtAbstract(u16),
}

type ClsMetaVec = Vec<(String, u16, KeepFlags, Vec<(String, String, u16, KeepFlags)>)>;
type HierarchyMap = FxHashMap<String, (Option<String>, Vec<String>, u16)>;

/// Rewrite `Virtual` / `Interface` invocations whose concrete target is uniquely determined.
pub fn devirtualize_program(program: &mut IrProgram, ext: &ExternalHierarchy) {
    let n = program.classes.len();
    if n == 0 {
        return;
    }

    // Snapshot class metadata up front so both closed-hierarchy and exact-receiver resolution share
    // the exact same JVMS §5.4.5 override semantics.
    let cls_meta: ClsMetaVec = program
        .classes
        .iter()
        .map(|c| {
            let ms = c
                .methods
                .iter()
                .map(|m| {
                    (
                        m.name.clone(),
                        m.descriptor.clone(),
                        m.access_flags,
                        m.keep_flags,
                    )
                })
                .collect();
            (c.name.clone(), c.access_flags, c.keep_flags, ms)
        })
        .collect();
    let cls_idx_owned: FxHashMap<String, usize> = cls_meta
        .iter()
        .enumerate()
        .map(|(i, (n, _, _, _))| (n.clone(), i))
        .collect();
    let hierarchy: HierarchyMap = program
        .classes
        .iter()
        .map(|c| {
            (
                c.name.clone(),
                (c.super_name.clone(), c.interfaces.clone(), c.access_flags),
            )
        })
        .collect();

    let mut subtypes: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, cls) in program.classes.iter().enumerate() {
        if let Some(sup) = &cls.super_name
            && let Some(&si) = cls_idx_owned.get(sup.as_str())
        {
            subtypes[si].push(idx);
        }
        for iface in &cls.interfaces {
            if let Some(&ii) = cls_idx_owned.get(iface.as_str()) {
                subtypes[ii].push(idx);
            }
        }
    }

    // Build `(owner_idx, is_interface_call, name, desc) -> (target_cls_idx, method_idx)`
    // for unique non-abstract targets.
    let mut query_keys: FxHashSet<(usize, bool, String, String)> = FxHashSet::default();
    for cls in &program.classes {
        for m in &cls.methods {
            for blk in &m.blocks {
                for stmt in &blk.insns {
                    if let IrInsn::Invoke {
                        kind: kind @ (DexInvokeKind::Virtual | DexInvokeKind::Interface),
                        owner,
                        name,
                        descriptor,
                        ..
                    } = &stmt.insn
                        && let Some(&oi) = cls_idx_owned.get(owner.as_str())
                    {
                        query_keys.insert((
                            oi,
                            *kind == DexInvokeKind::Interface,
                            name.clone(),
                            descriptor.clone(),
                        ));
                    }
                }
            }
        }
    }

    let query_vec: Vec<(usize, bool, String, String)> = query_keys.into_iter().collect();
    let unique_virtual_targets: FxHashMap<(usize, bool, String, String), (usize, usize)> =
        query_vec
            .into_par_iter()
            .filter_map(|key| {
                let (oi, is_iface_call, ref name, ref desc) = key;
                find_unique_concrete_impl(
                    oi,
                    is_iface_call,
                    name,
                    desc,
                    &cls_idx_owned,
                    &cls_meta,
                    &hierarchy,
                    &subtypes,
                    ext,
                )
                .map(|target| (key, target))
            })
            .collect();

    program.classes.par_iter_mut().enumerate().for_each(|(ci, cls)| {
        let caller_name = &cls_meta[ci].0;
        for m in &mut cls.methods {
            if m.blocks.is_empty() {
                continue;
            }
            let def_counts = super::count_value_defs(m);
            let mut value_types = std::mem::take(&mut m.value_types);
            let entry_dominates_all = !m.blocks.is_empty()
                && m.blocks[0].catch_handlers.is_empty()
                && !m.blocks.iter().any(|b| {
                    b.terminator.successors().contains(&m.blocks[0].id)
                        || b.catch_handlers
                            .iter()
                            .any(|ch| ch.target_bb == m.blocks[0].id)
                });
            let mut entry_casts: FxHashMap<(ValueId, String), ValueId> = FxHashMap::default();
            let mut hoist_after_si: FxHashMap<usize, Vec<(ValueId, String, ValueId)>> =
                FxHashMap::default();

            if entry_dominates_all {
                let mut entry_def_si: FxHashMap<ValueId, usize> = FxHashMap::default();
                let mut last_param_si: Option<usize> = None;
                let mut entry_existing_casts: FxHashSet<(ValueId, String)> = FxHashSet::default();
                for (si, stmt) in m.blocks[0].insns.iter().enumerate() {
                    if matches!(stmt.insn, IrInsn::Param { .. }) {
                        last_param_si = Some(si);
                    }
                    if let Some(d) = insn_def(&stmt.insn)
                        && def_counts.get(d.0 as usize).copied().unwrap_or(0) == 1
                    {
                        entry_def_si.insert(d, si);
                    }
                    if let IrInsn::CheckCast {
                        value, type_desc, ..
                    } = &stmt.insn
                    {
                        entry_existing_casts.insert((*value, type_desc.clone()));
                    }
                }

                let mut blocks_needing_cast: FxHashMap<(ValueId, String), FxHashSet<usize>> =
                    FxHashMap::default();
                for (bi, blk) in m.blocks.iter().enumerate() {
                    for stmt in &blk.insns {
                        if let IrInsn::Invoke {
                            kind: kind @ (DexInvokeKind::Virtual | DexInvokeKind::Interface),
                            owner,
                            name,
                            descriptor,
                            args,
                            ..
                        } = &stmt.insn
                            && let Some(&recv) = args.first()
                            && entry_def_si.contains_key(&recv)
                            && let Some(&oi) = cls_idx_owned.get(owner.as_str())
                            && let Some(&(target_ci, target_mi)) = unique_virtual_targets.get(&(
                                oi,
                                *kind == DexInvokeKind::Interface,
                                name.clone(),
                                descriptor.clone(),
                            ))
                        {
                            let (ref target_name, target_cls_flags, _, ref ms) = cls_meta[target_ci];
                            let m_flags = ms[target_mi].2;
                            if (target_cls_flags & ACC_INTERFACE) == 0
                                && target_name != owner
                                && is_member_accessible(
                                    target_cls_flags,
                                    target_name,
                                    m_flags,
                                    caller_name,
                                )
                                && let Some(recv_internal) =
                                    value_types.get(recv.0 as usize).and_then(|ty| match ty {
                                        crate::ir::IrType::Ref(d) => descriptor_to_internal_opt(d),
                                        _ => None,
                                    })
                                && is_subtype_h(recv_internal, owner, &hierarchy, ext)
                                && !is_subtype_h(recv_internal, target_name, &hierarchy, ext)
                            {
                                let target_desc =
                                    crate::ir::class_internal_to_descriptor(target_name);
                                blocks_needing_cast
                                    .entry((recv, target_desc))
                                    .or_default()
                                    .insert(bi);
                            }
                        }
                    }
                }

                let mut to_hoist: Vec<(ValueId, String)> = blocks_needing_cast
                    .into_iter()
                    .filter(|(k, bset)| bset.len() >= 2 && !entry_existing_casts.contains(k))
                    .map(|(k, _)| k)
                    .collect();
                to_hoist.sort_unstable_by(|a, b| a.0.0.cmp(&b.0.0).then_with(|| a.1.cmp(&b.1)));
                for (recv, target_desc) in to_hoist {
                    let def_si = entry_def_si[&recv];
                    let insert_after_si = if matches!(m.blocks[0].insns[def_si].insn, IrInsn::Param { .. }) {
                        last_param_si.unwrap_or(def_si)
                    } else {
                        def_si
                    };
                    let cast_dst = super::alloc_ir_val(
                        crate::ir::IrType::Ref(target_desc.clone()),
                        &mut value_types,
                    );
                    entry_casts.insert((recv, target_desc.clone()), cast_dst);
                    hoist_after_si
                        .entry(insert_after_si)
                        .or_default()
                        .push((recv, target_desc, cast_dst));
                }
            }

            for (bi, blk) in m.blocks.iter_mut().enumerate() {
                let mut exact_types: FxHashMap<ValueId, String> = FxHashMap::default();
                let mut block_casts: FxHashMap<(ValueId, String), ValueId> = FxHashMap::default();
                let mut new_insns = Vec::with_capacity(blk.insns.len());
                for (si, stmt) in blk.insns.iter().enumerate() {
                    let mut rewritten = stmt.clone();
                    if let IrInsn::Invoke {
                        kind: ref mut ik @ (DexInvokeKind::Virtual | DexInvokeKind::Interface),
                        ref mut owner,
                        ref name,
                        ref descriptor,
                        ref mut args,
                        ..
                    } = rewritten.insn
                        && let Some(&recv) = args.first()
                    {
                        let is_iface_call = *ik == DexInvokeKind::Interface;
                        if let Some(exact_internal) = exact_types.get(&recv)
                            && let Some(resolved_static) = resolve_static_call_target(
                                owner,
                                is_iface_call,
                                name,
                                descriptor,
                                &cls_idx_owned,
                                &cls_meta,
                                &hierarchy,
                                ext,
                            )
                            && let Some((target_ci, target_mi)) = resolve_runtime_dispatch(
                                exact_internal,
                                &resolved_static,
                                name,
                                descriptor,
                                &cls_idx_owned,
                                &cls_meta,
                                &hierarchy,
                                ext,
                            )
                        {
                            let (ref target_name, target_cls_flags, _, ref ms) = cls_meta[target_ci];
                            let m_flags = ms[target_mi].2;
                            if (target_cls_flags & ACC_INTERFACE) == 0
                                && is_member_accessible(
                                    target_cls_flags,
                                    target_name,
                                    m_flags,
                                    caller_name,
                                )
                            {
                                *owner = target_name.clone();
                                *ik = DexInvokeKind::Virtual;
                            }
                        } else if let Some(&oi) = cls_idx_owned.get(owner.as_str())
                            && let Some(&(target_ci, target_mi)) = unique_virtual_targets.get(&(
                                oi,
                                is_iface_call,
                                name.clone(),
                                descriptor.clone(),
                            ))
                        {
                            let (ref target_name, target_cls_flags, _, ref ms) = cls_meta[target_ci];
                            let m_flags = ms[target_mi].2;
                            if (target_cls_flags & ACC_INTERFACE) == 0
                                && target_name != owner
                                && is_member_accessible(
                                    target_cls_flags,
                                    target_name,
                                    m_flags,
                                    caller_name,
                                )
                            {
                                let needs_cast = value_types
                                    .get(recv.0 as usize)
                                    .and_then(|ty| match ty {
                                        crate::ir::IrType::Ref(d) => descriptor_to_internal_opt(d),
                                        _ => None,
                                    })
                                    .is_none_or(|arg_cls| {
                                        !is_subtype_h(arg_cls, target_name, &hierarchy, ext)
                                    });
                                if needs_cast {
                                    let target_desc =
                                        crate::ir::class_internal_to_descriptor(target_name);
                                    let existing = block_casts
                                        .get(&(recv, target_desc.clone()))
                                        .copied()
                                        .or_else(|| {
                                            (bi > 0
                                                && entry_dominates_all
                                                && def_counts
                                                    .get(recv.0 as usize)
                                                    .copied()
                                                    .unwrap_or(0)
                                                    == 1)
                                                .then(|| {
                                                    entry_casts
                                                        .get(&(recv, target_desc.clone()))
                                                        .copied()
                                                })
                                                .flatten()
                                        });
                                    let cast_v = if let Some(prev_v) = existing {
                                        prev_v
                                    } else {
                                        let cast_dst = super::alloc_ir_val(
                                            crate::ir::IrType::Ref(target_desc.clone()),
                                            &mut value_types,
                                        );
                                        new_insns.push(Stmt {
                                            line: stmt.line,
                                            insn: IrInsn::CheckCast {
                                                dst: cast_dst,
                                                value: recv,
                                                type_desc: target_desc.clone(),
                                            },
                                        });
                                        block_casts.insert((recv, target_desc.clone()), cast_dst);
                                        if bi == 0
                                            && entry_dominates_all
                                            && def_counts.get(recv.0 as usize).copied().unwrap_or(0)
                                                == 1
                                        {
                                            entry_casts.insert((recv, target_desc), cast_dst);
                                        }
                                        cast_dst
                                    };
                                    if let Some(first) = args.first_mut() {
                                        *first = cast_v;
                                    }
                                }
                                *owner = target_name.clone();
                                *ik = DexInvokeKind::Virtual;
                            }
                        }
                    }

                    // Update exact receiver types in the block after processing the statement.
                    match &rewritten.insn {
                        IrInsn::NewInstance { dst, class_desc } => {
                            if let Some(internal) = descriptor_to_internal_opt(class_desc) {
                                exact_types.insert(*dst, internal.to_owned());
                            } else {
                                exact_types.remove(dst);
                            }
                        }
                        IrInsn::ConstString { dst, .. } => {
                            exact_types.insert(*dst, "java/lang/String".to_owned());
                        }
                        IrInsn::Copy { dst, src, .. } => {
                            if let Some(t) = exact_types.get(src).cloned() {
                                exact_types.insert(*dst, t);
                            } else {
                                exact_types.remove(dst);
                            }
                        }
                        _ => {
                            if let Some(d) = insn_def(&rewritten.insn) {
                                exact_types.remove(&d);
                            }
                        }
                    }
                    if let IrInsn::CheckCast {
                        dst,
                        value,
                        type_desc,
                    } = &rewritten.insn
                    {
                        block_casts.retain(|&(rv, _), &mut cv| rv != *dst && cv != *dst);
                        block_casts.insert((*value, type_desc.clone()), *dst);
                        if bi == 0
                            && entry_dominates_all
                            && def_counts.get(value.0 as usize).copied().unwrap_or(0) == 1
                            && def_counts.get(dst.0 as usize).copied().unwrap_or(0) == 1
                            && *value != *dst
                        {
                            entry_casts.insert((*value, type_desc.clone()), *dst);
                        }
                    } else if let Some(d) = insn_def(&rewritten.insn) {
                        block_casts.retain(|&(rv, _), &mut cv| rv != d && cv != d);
                    }
                    new_insns.push(rewritten);
                    if bi == 0
                        && let Some(hoists) = hoist_after_si.get(&si)
                    {
                        for (recv, target_desc, cast_dst) in hoists {
                            new_insns.push(Stmt {
                                line: stmt.line,
                                insn: IrInsn::CheckCast {
                                    dst: *cast_dst,
                                    value: *recv,
                                    type_desc: target_desc.clone(),
                                },
                            });
                            block_casts.insert((*recv, target_desc.clone()), *cast_dst);
                        }
                    }
                }
                blk.insns = new_insns;
            }
            m.value_types = value_types;
        }
    });
}

fn find_unique_concrete_impl(
    owner_idx: usize,
    is_iface_call: bool,
    name: &str,
    descriptor: &str,
    cls_idx: &FxHashMap<String, usize>,
    cls_meta: &ClsMetaVec,
    hierarchy: &HierarchyMap,
    subtypes: &[Vec<usize>],
    ext: &ExternalHierarchy,
) -> Option<(usize, usize)> {
    let owner_name = &cls_meta[owner_idx].0;
    let resolved_static = resolve_static_call_target(
        owner_name,
        is_iface_call,
        name,
        descriptor,
        cls_idx,
        cls_meta,
        hierarchy,
        ext,
    )?;

    let mut queue = VecDeque::from([owner_idx]);
    let mut visited = FxHashSet::default();
    let mut unique: Option<(usize, usize)> = None;

    while let Some(ci) = queue.pop_front() {
        if !visited.insert(ci) {
            continue;
        }
        let (ref cname, cflags, ckeep, ref ms) = cls_meta[ci];
        // Closed-world assumption does not hold if `owner_idx` or any reachable subtype is a kept
        // non-final class/interface (without `allowoptimization`), or declares the target method
        // as kept (without `allowoptimization`): external code / dynamically loaded DEXes may
        // introduce additional implementations at runtime.
        if is_open_world_class(cflags, ckeep) {
            return None;
        }
        if (cflags & ACC_FINAL) == 0
            && ms
                .iter()
                .any(|(n, d, mf, mk)| n == name && d == descriptor && is_open_world_method(*mf, *mk))
        {
            return None;
        }
        if (cflags & (ACC_INTERFACE | ACC_ABSTRACT)) == 0 {
            let impl_pair = resolve_runtime_dispatch(
                cname,
                &resolved_static,
                name,
                descriptor,
                cls_idx,
                cls_meta,
                hierarchy,
                ext,
            )?;
            match unique {
                None => unique = Some(impl_pair),
                Some(prev) if prev == impl_pair => {}
                Some(_) => return None,
            }
        }
        for &sub in &subtypes[ci] {
            queue.push_back(sub);
        }
    }
    unique
}

fn class_flags_of<'a>(
    cname: &str,
    hierarchy: &'a HierarchyMap,
    ext: &'a ExternalHierarchy,
) -> Option<u16> {
    if let Some((_, _, flags)) = hierarchy.get(cname) {
        Some(*flags)
    } else {
        ext.classes.get(cname).map(|info| info.access_flags)
    }
}

fn super_name_of<'a>(
    cname: &'a str,
    hierarchy: &'a HierarchyMap,
    ext: &'a ExternalHierarchy,
) -> Option<&'a str> {
    if let Some((sup, _, _)) = hierarchy.get(cname) {
        sup.as_deref()
    } else if let Some(info) = ext.classes.get(cname) {
        info.super_name.as_deref()
    } else {
        None
    }
}

fn interfaces_of<'a>(
    cname: &'a str,
    hierarchy: &'a HierarchyMap,
    ext: &'a ExternalHierarchy,
) -> Option<&'a [String]> {
    if let Some((_, ifaces, _)) = hierarchy.get(cname) {
        Some(ifaces.as_slice())
    } else if let Some(info) = ext.classes.get(cname) {
        Some(info.interfaces.as_slice())
    } else {
        None
    }
}

fn lookup_declared_method(
    cname: &str,
    name: &str,
    descriptor: &str,
    cls_idx: &FxHashMap<String, usize>,
    cls_meta: &ClsMetaVec,
    ext: &ExternalHierarchy,
) -> Option<LookupMethod> {
    if let Some(&ci) = cls_idx.get(cname) {
        let mi = cls_meta[ci].3.iter().position(|(n, d, flags, _)| {
            n == name && d == descriptor && (*flags & (ACC_STATIC | ACC_PRIVATE)) == 0
        })?;
        let flags = cls_meta[ci].3[mi].2;
        Some(LookupMethod::Prog(ci, mi, flags))
    } else if let Some(info) = ext.classes.get(cname) {
        let &flags = info.methods.get(&(name.to_owned(), descriptor.to_owned()))?;
        if (flags & (ACC_STATIC | ACC_PRIVATE)) != 0 {
            return None;
        }
        if (flags & ACC_ABSTRACT) != 0 {
            Some(LookupMethod::ExtAbstract(flags))
        } else {
            Some(LookupMethod::ExtConcrete(flags))
        }
    } else {
        None
    }
}

fn has_superinterface_declaring(
    start_internal: &str,
    name: &str,
    descriptor: &str,
    cls_idx: &FxHashMap<String, usize>,
    cls_meta: &ClsMetaVec,
    hierarchy: &HierarchyMap,
    ext: &ExternalHierarchy,
) -> bool {
    let mut q = VecDeque::from([start_internal]);
    let mut seen: FxHashSet<&str> = FxHashSet::default();
    while let Some(cur) = q.pop_front() {
        if !seen.insert(cur) {
            continue;
        }
        if let Some(flags) = class_flags_of(cur, hierarchy, ext)
            && (flags & ACC_INTERFACE) != 0
            && lookup_declared_method(cur, name, descriptor, cls_idx, cls_meta, ext).is_some()
        {
            return true;
        }
        if let Some(sup) = super_name_of(cur, hierarchy, ext) {
            q.push_back(sup);
        }
        if let Some(ifaces) = interfaces_of(cur, hierarchy, ext) {
            for iface in ifaces {
                q.push_back(iface.as_str());
            }
        }
    }
    false
}

fn resolve_static_call_target(
    call_owner: &str,
    is_iface_call: bool,
    name: &str,
    descriptor: &str,
    cls_idx: &FxHashMap<String, usize>,
    cls_meta: &ClsMetaVec,
    hierarchy: &HierarchyMap,
    ext: &ExternalHierarchy,
) -> Option<ResolvedCallMethod> {
    if is_iface_call {
        return Some(ResolvedCallMethod::Interface);
    }
    let Some(owner_flags) = class_flags_of(call_owner, hierarchy, ext) else {
        if call_owner == "java/lang/Object" {
            return Some(ResolvedCallMethod::ObjectPublic);
        }
        return None;
    };
    if (owner_flags & ACC_INTERFACE) != 0 {
        return Some(ResolvedCallMethod::Interface);
    }

    let mut cur = Some(call_owner);
    while let Some(cname) = cur {
        if let Some(m) = lookup_declared_method(cname, name, descriptor, cls_idx, cls_meta, ext) {
            let flags = match m {
                LookupMethod::Prog(_, _, f)
                | LookupMethod::ExtConcrete(f)
                | LookupMethod::ExtAbstract(f) => f,
            };
            return Some(ResolvedCallMethod::Class {
                holder: cname.to_owned(),
                flags,
            });
        }
        if cname == "java/lang/Object" {
            return Some(ResolvedCallMethod::ObjectPublic);
        }
        if class_flags_of(cname, hierarchy, ext).is_none() {
            return None;
        }
        cur = super_name_of(cname, hierarchy, ext);
    }

    if has_superinterface_declaring(call_owner, name, descriptor, cls_idx, cls_meta, hierarchy, ext) {
        return Some(ResolvedCallMethod::Interface);
    }
    None
}

fn resolve_runtime_dispatch(
    start_internal: &str,
    resolved_static: &ResolvedCallMethod,
    name: &str,
    descriptor: &str,
    cls_idx: &FxHashMap<String, usize>,
    cls_meta: &ClsMetaVec,
    hierarchy: &HierarchyMap,
    ext: &ExternalHierarchy,
) -> Option<(usize, usize)> {
    match resolved_static {
        ResolvedCallMethod::Interface | ResolvedCallMethod::ObjectPublic => {
            let require_public = matches!(resolved_static, ResolvedCallMethod::Interface);
            let mut cur = Some(start_internal);
            while let Some(cname) = cur {
                match lookup_declared_method(cname, name, descriptor, cls_idx, cls_meta, ext) {
                    Some(LookupMethod::Prog(ci, mi, flags)) => {
                        if require_public && (flags & ACC_PUBLIC) == 0 {
                            return None;
                        }
                        if (flags & ACC_ABSTRACT) == 0 {
                            return Some((ci, mi));
                        }
                        return None;
                    }
                    Some(LookupMethod::ExtConcrete(_)) | Some(LookupMethod::ExtAbstract(_)) => {
                        return None;
                    }
                    None => {}
                }
                if cname == "java/lang/Object" {
                    return None;
                }
                if class_flags_of(cname, hierarchy, ext).is_none() {
                    return None;
                }
                cur = super_name_of(cname, hierarchy, ext);
            }
            None
        }
        ResolvedCallMethod::Class {
            holder,
            flags: holder_flags,
        } => {
            // Collect chain `[start_internal, super1, ..., holder]`.
            let mut chain: Vec<&str> = Vec::new();
            let mut cur = Some(start_internal);
            let mut found_holder = false;
            while let Some(cname) = cur {
                chain.push(cname);
                if cname == holder.as_str() {
                    found_holder = true;
                    break;
                }
                if class_flags_of(cname, hierarchy, ext).is_none() {
                    return None;
                }
                cur = super_name_of(cname, hierarchy, ext);
            }
            if !found_holder {
                return None;
            }

            // Walk top-down from `holder` down to `start_internal`, accepting only candidates
            // that satisfy JVMS §5.4.5 `is_overriding(cur_holder, cur_flags, cname, m_flags)`.
            let mut cur_holder: &str = holder.as_str();
            let mut cur_flags: u16 = *holder_flags;
            let mut best: Option<(usize, usize)> = match lookup_declared_method(
                holder.as_str(),
                name,
                descriptor,
                cls_idx,
                cls_meta,
                ext,
            )? {
                LookupMethod::Prog(ci, mi, f) if (f & ACC_ABSTRACT) == 0 => Some((ci, mi)),
                LookupMethod::Prog(_, _, _)
                | LookupMethod::ExtConcrete(_)
                | LookupMethod::ExtAbstract(_) => None,
            };

            for &cname in chain.iter().rev().skip(1) {
                let Some(m) = lookup_declared_method(cname, name, descriptor, cls_idx, cls_meta, ext)
                else {
                    continue;
                };
                let m_flags = match m {
                    LookupMethod::Prog(_, _, f)
                    | LookupMethod::ExtConcrete(f)
                    | LookupMethod::ExtAbstract(f) => f,
                };
                if is_overriding(cur_holder, cur_flags, cname, m_flags) {
                    cur_holder = cname;
                    cur_flags = m_flags;
                    best = match m {
                        LookupMethod::Prog(ci, mi, f) if (f & ACC_ABSTRACT) == 0 => Some((ci, mi)),
                        _ => None,
                    };
                }
            }
            best
        }
    }
}

fn is_subtype_h(
    sub: &str,
    sup: &str,
    hierarchy: &HierarchyMap,
    ext: &ExternalHierarchy,
) -> bool {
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
        if let Some((sup_opt, ifaces, _)) = hierarchy.get(cur) {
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

struct RebindEnv<'a> {
    cls_by_name: FxHashMap<String, usize>,
    cls_names: Vec<String>,
    cls_flags: Vec<u16>,
    super_of: Vec<Option<String>>,
    ifaces_of: Vec<Vec<String>>,
    has_nonempty_clinit: FxHashSet<String>,
    decl_methods: Vec<FxHashMap<(String, String), u16>>,
    ext: &'a ExternalHierarchy,
}

fn has_nonempty_clinit_method(cls: &crate::ir::IrClass) -> bool {
    let Some(clinit) = cls.methods.iter().find(|m| m.name == "<clinit>") else {
        return false;
    };
    if clinit.blocks.is_empty() {
        return false;
    }
    !(clinit.blocks.len() == 1
        && clinit.blocks[0].insns.is_empty()
        && clinit.blocks[0].catch_handlers.is_empty()
        && matches!(clinit.blocks[0].terminator, Terminator::Return(None, _)))
}

fn is_class_subclass(sub: &str, sup: &str, env: &RebindEnv<'_>) -> bool {
    let mut cur = Some(sub);
    for _ in 0..64 {
        let Some(c) = cur else {
            return false;
        };
        if c == sup {
            return true;
        }
        cur = if let Some(&ci) = env.cls_by_name.get(c) {
            env.super_of[ci].as_deref()
        } else if let Some(info) = env.ext.classes.get(c) {
            info.super_name.as_deref()
        } else {
            None
        };
    }
    false
}

fn is_rebind_member_accessible(
    holder_flags: u16,
    holder: &str,
    mflags: u16,
    caller_cls: &str,
    receiver: &str,
    env: &RebindEnv<'_>,
) -> bool {
    if is_member_accessible(holder_flags, holder, mflags, caller_cls) {
        return true;
    }
    is_class_accessible(holder_flags, holder, caller_cls)
        && (mflags & ACC_PROTECTED) != 0
        && is_class_subclass(caller_cls, holder, env)
        && is_class_subclass(receiver, caller_cls, env)
}

fn rebind_static_target(
    owner_ci: usize,
    sig: &(String, String),
    caller_cls: &str,
    env: &RebindEnv<'_>,
) -> Option<String> {
    let mut cur_ci = owner_ci;
    for _ in 0..64 {
        if env.has_nonempty_clinit.contains(&env.cls_names[cur_ci]) {
            return None;
        }
        let sup_name = env.super_of[cur_ci].as_deref()?;
        let &sup_ci = env.cls_by_name.get(sup_name)?;
        if let Some(&mflags) = env.decl_methods[sup_ci].get(sig) {
            if (mflags & ACC_STATIC) != 0
                && (mflags & ACC_PRIVATE) == 0
                && is_member_accessible(env.cls_flags[sup_ci], sup_name, mflags, caller_cls)
            {
                return Some(sup_name.to_owned());
            }
            return None;
        }
        cur_ci = sup_ci;
    }
    None
}

fn rebind_virtual_target(
    owner_ci: usize,
    owner: &str,
    sig: &(String, String),
    caller_cls: &str,
    env: &RebindEnv<'_>,
) -> Option<String> {
    let mut cur_sup = env.super_of[owner_ci].as_deref();
    let mut first_ext: Option<&str> = None;
    for _ in 0..64 {
        let sup_name = cur_sup?;
        if let Some(&sup_ci) = env.cls_by_name.get(sup_name) {
            if let Some(&mflags) = env.decl_methods[sup_ci].get(sig)
                && (mflags & (ACC_STATIC | ACC_PRIVATE)) == 0
            {
                return is_rebind_member_accessible(
                    env.cls_flags[sup_ci],
                    sup_name,
                    mflags,
                    caller_cls,
                    owner,
                    env,
                )
                .then(|| sup_name.to_owned());
            }
            cur_sup = env.super_of[sup_ci].as_deref();
        } else {
            first_ext = Some(sup_name);
            break;
        }
    }

    let first_ext = first_ext?;
    let first_info = env.ext.classes.get(first_ext)?;
    if (first_info.access_flags & ACC_INTERFACE) != 0 {
        return None;
    }

    let mut cur_ext = Some(first_ext);
    for _ in 0..64 {
        let ext_name = cur_ext?;
        let info = env.ext.classes.get(ext_name)?;
        if let Some(&mflags) = info.methods.get(sig)
            && (mflags & (ACC_STATIC | ACC_PRIVATE)) == 0
        {
            if ext_name == "java/lang/Object"
                && matches!(
                    sig.0.as_str(),
                    "hashCode" | "equals" | "toString" | "getClass" | "notify" | "notifyAll" | "wait"
                )
                && (mflags & ACC_PUBLIC) != 0
            {
                return Some("java/lang/Object".to_owned());
            }
            if ext_name == "java/lang/Enum"
                && matches!(
                    sig.0.as_str(),
                    "ordinal" | "name" | "compareTo" | "getDeclaringClass"
                )
                && (mflags & ACC_PUBLIC) != 0
            {
                return Some("java/lang/Enum".to_owned());
            }
            if (first_info.access_flags & ACC_PUBLIC) != 0 && (mflags & ACC_PUBLIC) != 0 {
                return Some(first_ext.to_owned());
            }
            return None;
        }
        cur_ext = info.super_name.as_deref();
    }
    None
}

fn rebind_interface_target(
    owner_ci: usize,
    sig: &(String, String),
    caller_cls: &str,
    env: &RebindEnv<'_>,
) -> Option<String> {
    let mut queue: VecDeque<String> = env.ifaces_of[owner_ci].iter().cloned().collect();
    let mut visited: FxHashSet<String> = FxHashSet::default();
    let mut decl_candidates: Vec<(String, u16, u16, bool)> = Vec::new();

    while let Some(iface) = queue.pop_front() {
        if !visited.insert(iface.clone()) {
            continue;
        }
        if let Some(&ici) = env.cls_by_name.get(iface.as_str()) {
            if let Some(&mflags) = env.decl_methods[ici].get(sig)
                && (mflags & (ACC_STATIC | ACC_PRIVATE)) == 0
            {
                decl_candidates.push((iface, env.cls_flags[ici], mflags, true));
                continue;
            }
            for sup_iface in &env.ifaces_of[ici] {
                queue.push_back(sup_iface.clone());
            }
        } else if let Some(ext_info) = env.ext.classes.get(iface.as_str())
            && (ext_info.access_flags & ACC_INTERFACE) != 0
            && let Some(&mflags) = ext_info.methods.get(sig)
            && (mflags & (ACC_STATIC | ACC_PRIVATE)) == 0
        {
            decl_candidates.push((iface, ext_info.access_flags, mflags, false));
        }
    }

    if decl_candidates.len() != 1 {
        return None;
    }
    let (target, tflags, mflags, is_prog) = decl_candidates.pop()?;
    if is_prog {
        is_member_accessible(tflags, &target, mflags, caller_cls).then_some(target)
    } else {
        ((tflags & ACC_INTERFACE) != 0
            && (tflags & ACC_PUBLIC) != 0
            && (mflags & ACC_PUBLIC) != 0)
            .then_some(target)
    }
}

/// Rebind inherited `Static`, `Virtual`, and `Interface` invocations to their declaring class/interface
/// (or `firstLibraryClass` / `Object` / `Enum` for library inheritance) to deduplicate `method_ids`.
pub fn rebind_inherited_invokes(program: &mut IrProgram, ext: &ExternalHierarchy) {
    let n = program.classes.len();
    if n == 0 {
        return;
    }
    let mut cls_by_name = FxHashMap::with_capacity_and_hasher(n, Default::default());
    let mut cls_names = Vec::with_capacity(n);
    let mut cls_flags = Vec::with_capacity(n);
    let mut super_of = Vec::with_capacity(n);
    let mut ifaces_of = Vec::with_capacity(n);
    let mut has_nonempty_clinit = FxHashSet::default();
    let mut decl_methods = Vec::with_capacity(n);

    for (ci, cls) in program.classes.iter().enumerate() {
        cls_by_name.insert(cls.name.clone(), ci);
        cls_names.push(cls.name.clone());
        cls_flags.push(cls.access_flags);
        super_of.push(cls.super_name.clone());
        ifaces_of.push(cls.interfaces.clone());
        if has_nonempty_clinit_method(cls) {
            has_nonempty_clinit.insert(cls.name.clone());
        }
        let mut dm = FxHashMap::default();
        for m in &cls.methods {
            dm.insert((m.name.clone(), m.descriptor.clone()), m.access_flags);
        }
        decl_methods.push(dm);
    }

    let env = RebindEnv {
        cls_by_name,
        cls_names,
        cls_flags,
        super_of,
        ifaces_of,
        has_nonempty_clinit,
        decl_methods,
        ext,
    };

    program.classes.par_iter_mut().for_each(|cls| {
        let caller_cls = cls.name.as_str();
        for m in &mut cls.methods {
            for blk in &mut m.blocks {
                for stmt in &mut blk.insns {
                    let IrInsn::Invoke {
                        kind,
                        owner,
                        name,
                        descriptor,
                        ..
                    } = &mut stmt.insn
                    else {
                        continue;
                    };
                    if name == "<init>"
                        || name == "<clinit>"
                        || owner.starts_with('[')
                        || matches!(kind, DexInvokeKind::Direct | DexInvokeKind::Super)
                    {
                        continue;
                    }
                    let Some(&owner_ci) = env.cls_by_name.get(owner.as_str()) else {
                        continue;
                    };
                    let sig = (name.clone(), descriptor.clone());
                    let new_owner = match kind {
                        DexInvokeKind::Static => {
                            if env.decl_methods[owner_ci].contains_key(&sig) {
                                None
                            } else {
                                rebind_static_target(owner_ci, &sig, caller_cls, &env)
                            }
                        }
                        DexInvokeKind::Virtual => {
                            if (env.cls_flags[owner_ci] & ACC_INTERFACE) != 0
                                || env.decl_methods[owner_ci]
                                    .get(&sig)
                                    .is_some_and(|&f| (f & (ACC_STATIC | ACC_PRIVATE)) == 0)
                            {
                                None
                            } else {
                                rebind_virtual_target(owner_ci, owner, &sig, caller_cls, &env)
                            }
                        }
                        DexInvokeKind::Interface => {
                            if (env.cls_flags[owner_ci] & ACC_INTERFACE) == 0
                                || env.decl_methods[owner_ci]
                                    .get(&sig)
                                    .is_some_and(|&f| (f & (ACC_STATIC | ACC_PRIVATE)) == 0)
                            {
                                None
                            } else {
                                rebind_interface_target(owner_ci, &sig, caller_cls, &env)
                            }
                        }
                        DexInvokeKind::Direct
                        | DexInvokeKind::Super
                        | DexInvokeKind::Polymorphic => None,
                    };
                    if let Some(target) = new_owner {
                        *owner = target;
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, BlockId, IrClass, IrMethod, IrType, Terminator};
    use r8x_symbols::KeepFlags;

    fn mk_cls(name: &str, flags: u16, sup: &str, methods: Vec<IrMethod>) -> IrClass {
        IrClass {
            access_flags: flags,
            name: name.to_owned(),
            super_name: Some(sup.to_owned()),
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
            methods,
        }
    }

    fn mk_tag_method(flags: u16, val: &str) -> IrMethod {
        IrMethod {
            access_flags: flags,
            name: "tag".to_owned(),
            descriptor: "()Ljava/lang/String;".to_owned(),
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
                    line: Some(1),
                    insn: IrInsn::ConstString {
                        dst: ValueId(1),
                        value: val.to_owned(),
                    },
                }],
                terminator: Terminator::Return(Some(ValueId(1)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
            ],
            ins_size: 1,
        }
    }

    fn mk_caller(recv_internal: &str, call_owner: &str) -> IrMethod {
        IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "call".to_owned(),
            descriptor: "(Ljava/lang/Object;)Ljava/lang/String;".to_owned(),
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
                        line: Some(1),
                        insn: IrInsn::NewInstance {
                            dst: ValueId(1),
                            class_desc: format!("L{recv_internal};"),
                        },
                    },
                    Stmt {
                        line: Some(1),
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(2)),
                            kind: DexInvokeKind::Virtual,
                            owner: call_owner.to_owned(),
                            name: "tag".to_owned(),
                            descriptor: "()Ljava/lang/String;".to_owned(),
                            args: vec![ValueId(1)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(2)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref(format!("L{recv_internal};")),
                IrType::Ref("Ljava/lang/String;".to_owned()),
            ],
            ins_size: 1,
        }
    }

    fn invoked_owner(m: &IrMethod) -> &str {
        m.blocks[0]
            .insns
            .iter()
            .find_map(|s| match &s.insn {
                IrInsn::Invoke { owner, name, .. } if name == "tag" => Some(owner.as_str()),
                _ => None,
            })
            .unwrap()
    }

    #[test]
    fn handles_transitive_package_private_overrides_per_jvms_5_4_5() {
        // Case 1: p/A (pkg-priv) -> p/B (public) -> q/C (public): q/C overrides p/A transitively.
        // Case 2: p/A (pkg-priv) -> q/D (public) -> p/E (public): q/D does not override p/A,
        //         while p/E in same package `p` overrides p/A directly.
        let mut prog = IrProgram {
            classes: vec![
                mk_cls("p/A", ACC_PUBLIC, "java/lang/Object", vec![mk_tag_method(0, "a")]),
                mk_cls(
                    "p/B",
                    ACC_PUBLIC,
                    "p/A",
                    vec![mk_tag_method(ACC_PUBLIC, "b")],
                ),
                mk_cls(
                    "q/C",
                    ACC_PUBLIC,
                    "p/B",
                    vec![mk_tag_method(ACC_PUBLIC, "c")],
                ),
                mk_cls(
                    "q/D",
                    ACC_PUBLIC,
                    "p/A",
                    vec![mk_tag_method(ACC_PUBLIC, "d")],
                ),
                mk_cls(
                    "p/E",
                    ACC_PUBLIC,
                    "q/D",
                    vec![mk_tag_method(ACC_PUBLIC, "e")],
                ),
                mk_cls(
                    "p/Caller",
                    ACC_PUBLIC,
                    "java/lang/Object",
                    vec![mk_caller("q/C", "p/A"), mk_caller("p/E", "p/A")],
                ),
            ],
        };
        devirtualize_program(&mut prog, &ExternalHierarchy::default());
        let caller = prog.classes.iter().find(|c| c.name == "p/Caller").unwrap();
        assert_eq!(invoked_owner(&caller.methods[0]), "q/C");
        assert_eq!(invoked_owner(&caller.methods[1]), "p/E");
    }

    #[test]
    fn unique_hierarchy_does_not_rewrite_abstract_base_pkg_priv_to_cross_pkg_sub() {
        let mut prog = IrProgram {
            classes: vec![
                mk_cls(
                    "p/AbsBase",
                    ACC_PUBLIC | ACC_ABSTRACT,
                    "java/lang/Object",
                    vec![mk_tag_method(0, "base")],
                ),
                mk_cls(
                    "q/OnlySub",
                    ACC_PUBLIC,
                    "p/AbsBase",
                    vec![mk_tag_method(ACC_PUBLIC, "sub")],
                ),
                mk_cls(
                    "p/Main",
                    ACC_PUBLIC,
                    "java/lang/Object",
                    vec![IrMethod {
                        access_flags: ACC_PUBLIC | ACC_STATIC,
                        name: "useBase".to_owned(),
                        descriptor: "(Lp/AbsBase;)Ljava/lang/String;".to_owned(),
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
                                    line: Some(1),
                                    insn: IrInsn::Param {
                                        dst: ValueId(0),
                                        slot_offset: 0,
                                        ty: IrType::Ref("Lp/AbsBase;".to_owned()),
                                    },
                                },
                                Stmt {
                                    line: Some(1),
                                    insn: IrInsn::Invoke {
                                        dst: Some(ValueId(1)),
                                        kind: DexInvokeKind::Virtual,
                                        owner: "p/AbsBase".to_owned(),
                                        name: "tag".to_owned(),
                                        descriptor: "()Ljava/lang/String;".to_owned(),
                                        args: vec![ValueId(0)],
                                    },
                                },
                            ],
                            terminator: Terminator::Return(Some(ValueId(1)), None),
                            catch_handlers: Vec::new(),
                        }],
                        value_types: vec![
                            IrType::Ref("Lp/AbsBase;".to_owned()),
                            IrType::Ref("Ljava/lang/String;".to_owned()),
                        ],
                        ins_size: 1,
                    }],
                ),
            ],
        };
        devirtualize_program(&mut prog, &ExternalHierarchy::default());
        let main = prog.classes.iter().find(|c| c.name == "p/Main").unwrap();
        assert_eq!(invoked_owner(&main.methods[0]), "p/AbsBase");
    }

    #[test]
    fn rebinds_static_virtual_interface_and_enum_object_methods_respecting_clinit_and_visibility() {
        use crate::ir::ExternalClassInfo;
        use crate::opt::ACC_FINAL;

        let mk_method = |flags: u16, name: &str, desc: &str, is_abstract: bool| -> IrMethod {
            let blocks = if is_abstract {
                Vec::new()
            } else {
                vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(0),
                            value: 7,
                        },
                    }],
                    terminator: if desc.ends_with(")V") {
                        Terminator::Return(None, None)
                    } else {
                        Terminator::Return(Some(ValueId(0)), None)
                    },
                    catch_handlers: Vec::new(),
                }]
            };
            IrMethod {
                access_flags: flags,
                name: name.to_owned(),
                descriptor: desc.to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks,
                value_types: vec![IrType::Int],
                ins_size: u16::from((flags & ACC_STATIC) == 0),
            }
        };
        let invoke_stmt = |kind: DexInvokeKind, owner: &str, name: &str, desc: &str, args: Vec<ValueId>| Stmt {
            line: Some(1),
            insn: IrInsn::Invoke {
                dst: Some(ValueId(1)),
                kind,
                owner: owner.to_owned(),
                name: name.to_owned(),
                descriptor: desc.to_owned(),
                args,
            },
        };

        // 1. Static inheritance: p/StaticChild -> p/StaticBase (clean), p/StaticSubClinit -> p/StaticBase (blocked by <clinit>)
        let mut sbase = mk_cls(
            "p/StaticBase",
            ACC_PUBLIC,
            "java/lang/Object",
            vec![mk_method(ACC_PUBLIC | ACC_STATIC, "sfn", "()I", false)],
        );
        sbase.methods[0].ins_size = 0;
        let schild = mk_cls("p/StaticChild", ACC_PUBLIC, "p/StaticBase", Vec::new());
        let mut clinit_blk = mk_method(ACC_STATIC, "<clinit>", "()V", false);
        clinit_blk.blocks[0].insns.push(Stmt {
            line: None,
            insn: IrInsn::ConstInt {
                dst: ValueId(0),
                value: 1,
            },
        });
        let sblocked = mk_cls("p/StaticBlocked", ACC_PUBLIC, "p/StaticBase", vec![clinit_blk]);

        // 2. Virtual inheritance: p/VChild -> pkg/VPrivBase (package-private, in another pkg `pkg`, not accessible to `caller/Main`)
        //    vs q/VCleanChild -> p/VCleanBase (public, accessible)
        let mut priv_base = mk_cls(
            "pkg/VPrivBase",
            0, // package-private!
            "java/lang/Object",
            vec![mk_method(ACC_PUBLIC, "vfn", "()I", false)],
        );
        priv_base.methods[0].value_types = vec![IrType::Ref("Lpkg/VPrivBase;".to_owned())];
        let vpriv_child = mk_cls("caller/VPrivChild", ACC_PUBLIC, "pkg/VPrivBase", Vec::new());

        let mut clean_base = mk_cls(
            "pkg/VCleanBase",
            ACC_PUBLIC,
            "java/lang/Object",
            vec![mk_method(ACC_PUBLIC, "vfn", "()I", false)],
        );
        clean_base.methods[0].value_types = vec![IrType::Ref("Lpkg/VCleanBase;".to_owned())];
        let vclean_child = mk_cls("caller/VCleanChild", ACC_PUBLIC, "pkg/VCleanBase", Vec::new());

        // 3. Interface inheritance: p/SubIface -> p/SuperIface
        let mut super_iface = mk_cls(
            "p/SuperIface",
            ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            "java/lang/Object",
            vec![mk_method(ACC_PUBLIC | ACC_ABSTRACT, "ifn", "()I", true)],
        );
        super_iface.methods[0].value_types = vec![IrType::Ref("Lp/SuperIface;".to_owned())];
        let mut sub_iface = mk_cls(
            "p/SubIface",
            ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            "java/lang/Object",
            Vec::new(),
        );
        sub_iface.interfaces.push("p/SuperIface".to_owned());

        // 4. Enum.ordinal(), Object.hashCode(), Android library ViewGroup -> firstLibraryClass ViewGroup
        let my_enum = mk_cls("caller/MyEnum", ACC_PUBLIC | ACC_FINAL, "java/lang/Enum", Vec::new());
        let my_obj = mk_cls("caller/MyObj", ACC_PUBLIC, "java/lang/Object", Vec::new());
        let my_vg = mk_cls("caller/MyVG", ACC_PUBLIC, "android/view/ViewGroup", Vec::new());

        let main_cls = mk_cls(
            "caller/Main",
            ACC_PUBLIC,
            "java/lang/Object",
            vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "go".to_owned(),
                descriptor: "(Lcaller/VPrivChild;Lcaller/VCleanChild;Lp/SubIface;Lcaller/MyEnum;Lcaller/MyObj;Lcaller/MyVG;)I".to_owned(),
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
                        invoke_stmt(DexInvokeKind::Static, "p/StaticChild", "sfn", "()I", vec![]),
                        invoke_stmt(DexInvokeKind::Static, "p/StaticBlocked", "sfn", "()I", vec![]),
                        invoke_stmt(DexInvokeKind::Virtual, "caller/VPrivChild", "vfn", "()I", vec![ValueId(0)]),
                        invoke_stmt(DexInvokeKind::Virtual, "caller/VCleanChild", "vfn", "()I", vec![ValueId(1)]),
                        invoke_stmt(DexInvokeKind::Interface, "p/SubIface", "ifn", "()I", vec![ValueId(2)]),
                        invoke_stmt(DexInvokeKind::Virtual, "caller/MyEnum", "ordinal", "()I", vec![ValueId(3)]),
                        invoke_stmt(DexInvokeKind::Virtual, "caller/MyObj", "hashCode", "()I", vec![ValueId(4)]),
                        invoke_stmt(DexInvokeKind::Virtual, "caller/MyVG", "getContext", "()I", vec![ValueId(5)]),
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lcaller/VPrivChild;".to_owned()),
                    IrType::Ref("Lcaller/VCleanChild;".to_owned()),
                    IrType::Ref("Lp/SubIface;".to_owned()),
                    IrType::Ref("Lcaller/MyEnum;".to_owned()),
                    IrType::Ref("Lcaller/MyObj;".to_owned()),
                    IrType::Ref("Lcaller/MyVG;".to_owned()),
                    IrType::Int,
                ],
                ins_size: 6,
            }],
        );

        let mut ext = ExternalHierarchy::default();
        ext.classes.insert(
            "java/lang/Object".to_owned(),
            ExternalClassInfo {
                access_flags: ACC_PUBLIC,
                super_name: None,
                interfaces: Vec::new(),
                virtual_methods: [("hashCode".to_owned(), "()I".to_owned())].into_iter().collect(),
                fields: FxHashMap::default(),
                methods: [(("hashCode".to_owned(), "()I".to_owned()), ACC_PUBLIC)].into_iter().collect(),
                abstract_methods: FxHashSet::default(),
            },
        );
        ext.classes.insert(
            "java/lang/Enum".to_owned(),
            ExternalClassInfo {
                access_flags: ACC_PUBLIC | ACC_ABSTRACT,
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: Vec::new(),
                virtual_methods: [("ordinal".to_owned(), "()I".to_owned())].into_iter().collect(),
                fields: FxHashMap::default(),
                methods: [(("ordinal".to_owned(), "()I".to_owned()), ACC_PUBLIC | ACC_FINAL)].into_iter().collect(),
                abstract_methods: FxHashSet::default(),
            },
        );
        ext.classes.insert(
            "android/view/View".to_owned(),
            ExternalClassInfo {
                access_flags: ACC_PUBLIC,
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: Vec::new(),
                virtual_methods: [("getContext".to_owned(), "()I".to_owned())].into_iter().collect(),
                fields: FxHashMap::default(),
                methods: [(("getContext".to_owned(), "()I".to_owned()), ACC_PUBLIC)].into_iter().collect(),
                abstract_methods: FxHashSet::default(),
            },
        );
        ext.classes.insert(
            "android/view/ViewGroup".to_owned(),
            ExternalClassInfo {
                access_flags: ACC_PUBLIC | ACC_ABSTRACT,
                super_name: Some("android/view/View".to_owned()),
                interfaces: Vec::new(),
                virtual_methods: FxHashSet::default(),
                fields: FxHashMap::default(),
                methods: FxHashMap::default(),
                abstract_methods: FxHashSet::default(),
            },
        );

        let mut prog = IrProgram {
            classes: vec![
                sbase,
                schild,
                sblocked,
                priv_base,
                vpriv_child,
                clean_base,
                vclean_child,
                super_iface,
                sub_iface,
                my_enum,
                my_obj,
                my_vg,
                main_cls,
            ],
        };
        rebind_inherited_invokes(&mut prog, &ext);

        let main = prog.classes.iter().find(|c| c.name == "caller/Main").unwrap();
        let owners: Vec<&str> = main.methods[0].blocks[0]
            .insns
            .iter()
            .filter_map(|s| match &s.insn {
                IrInsn::Invoke { owner, .. } => Some(owner.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            owners,
            vec![
                "p/StaticBase",             // rebound across clean subclass
                "p/StaticBlocked",          // NOT rebound past non-empty <clinit>
                "caller/VPrivChild",        // NOT rebound to inaccessible pkg-private pkg/VPrivBase
                "pkg/VCleanBase",           // rebound to accessible program superclass
                "p/SuperIface",             // rebound to declaring superinterface
                "java/lang/Enum",           // Enum.ordinal()
                "java/lang/Object",         // Object.hashCode()
                "android/view/ViewGroup",   // R8 firstLibraryClass rule (ViewGroup, not View)
            ]
        );
    }

    #[test]
    fn reuses_devirt_checkcast_across_block_and_entry_dominated_blocks() {
        let iface = IrClass {
            access_flags: ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            name: "p/Composer".to_owned(),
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
                name: "emit".to_owned(),
                descriptor: "()V".to_owned(),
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

        let mut impl_cls = mk_cls(
            "p/GapComposer",
            ACC_PUBLIC,
            "java/lang/Object",
            vec![IrMethod {
                access_flags: ACC_PUBLIC,
                name: "emit".to_owned(),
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
                value_types: vec![IrType::Ref("Lp/GapComposer;".to_owned())],
                ins_size: 1,
            }],
        );
        impl_cls.interfaces.push("p/Composer".to_owned());
        impl_cls.keep_flags = KeepFlags::REACHABLE | KeepFlags::INSTANTIATED;

        let caller = mk_cls(
            "p/Sheet",
            ACC_PUBLIC,
            "java/lang/Object",
            vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "render".to_owned(),
                descriptor: "(Lp/Composer;)V".to_owned(),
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
                                    ty: IrType::Ref("Lp/Composer;".to_owned()),
                                },
                            },
                            Stmt {
                                line: Some(1),
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Interface,
                                    owner: "p/Composer".to_owned(),
                                    name: "emit".to_owned(),
                                    descriptor: "()V".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                            Stmt {
                                line: Some(2),
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Interface,
                                    owner: "p/Composer".to_owned(),
                                    name: "emit".to_owned(),
                                    descriptor: "()V".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                        ],
                        terminator: Terminator::Goto(BlockId(1)),
                        catch_handlers: Vec::new(),
                    },
                    BasicBlock {
                        id: BlockId(1),
                        insns: vec![Stmt {
                            line: Some(3),
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Interface,
                                owner: "p/Composer".to_owned(),
                                name: "emit".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        }],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    },
                ],
                value_types: vec![IrType::Ref("Lp/Composer;".to_owned())],
                ins_size: 1,
            }],
        );

        let mut prog = IrProgram {
            classes: vec![iface, impl_cls, caller],
        };
        devirtualize_program(&mut prog, &ExternalHierarchy::default());

        let render = &prog.classes[2].methods[0];
        let cast_count: usize = render
            .blocks
            .iter()
            .flat_map(|b| &b.insns)
            .filter(|s| matches!(s.insn, IrInsn::CheckCast { .. }))
            .count();
        assert_eq!(
            cast_count, 1,
            "All 3 devirtualized invokes across block 0 and dominated block 1 must share 1 CheckCast"
        );
        assert_eq!(
            render.blocks[1].insns.len(),
            1,
            "Dominated block 1 must reuse entry block CheckCast directly"
        );
    }

    #[test]
    fn hoists_devirt_checkcast_for_entry_def_used_across_multiple_blocks() {
        let iface = IrClass {
            access_flags: ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            name: "p/Composer".to_owned(),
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
                name: "emit".to_owned(),
                descriptor: "()V".to_owned(),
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

        let mut impl_cls = mk_cls(
            "p/GapComposer",
            ACC_PUBLIC,
            "java/lang/Object",
            vec![IrMethod {
                access_flags: ACC_PUBLIC,
                name: "emit".to_owned(),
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
                value_types: vec![IrType::Ref("Lp/GapComposer;".to_owned())],
                ins_size: 1,
            }],
        );
        impl_cls.interfaces.push("p/Composer".to_owned());
        impl_cls.keep_flags = KeepFlags::REACHABLE | KeepFlags::INSTANTIATED;

        let caller = mk_cls(
            "p/Sheet",
            ACC_PUBLIC,
            "java/lang/Object",
            vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "compose".to_owned(),
                descriptor: "(Lp/Composer;I)V".to_owned(),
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
                                    ty: IrType::Ref("Lp/Composer;".to_owned()),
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
                            Stmt {
                                line: Some(1),
                                insn: IrInsn::Copy {
                                    dst: ValueId(2),
                                    src: ValueId(0),
                                    kind: crate::ir::RegKind::Ref,
                                },
                            },
                        ],
                        terminator: Terminator::IfZero {
                            cond: crate::ir::CmpCond::Eq,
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
                            line: Some(2),
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Interface,
                                owner: "p/Composer".to_owned(),
                                name: "emit".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(2)],
                            },
                        }],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    },
                    BasicBlock {
                        id: BlockId(2),
                        insns: vec![Stmt {
                            line: Some(3),
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Interface,
                                owner: "p/Composer".to_owned(),
                                name: "emit".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(2)],
                            },
                        }],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    },
                ],
                value_types: vec![
                    IrType::Ref("Lp/Composer;".to_owned()),
                    IrType::Int,
                    IrType::Ref("Lp/Composer;".to_owned()),
                ],
                ins_size: 2,
            }],
        );

        let mut prog = IrProgram {
            classes: vec![iface, impl_cls, caller],
        };
        devirtualize_program(&mut prog, &ExternalHierarchy::default());

        let compose = &prog.classes[2].methods[0];
        let total_casts: usize = compose
            .blocks
            .iter()
            .flat_map(|b| &b.insns)
            .filter(|s| matches!(s.insn, IrInsn::CheckCast { .. }))
            .count();
        assert_eq!(
            total_casts, 1,
            "Both branch blocks using entry-defined Composer must share 1 hoisted CheckCast in block 0"
        );
        assert!(
            matches!(
                compose.blocks[0].insns.last().map(|s| &s.insn),
                Some(IrInsn::CheckCast { type_desc, .. }) if type_desc == "Lp/GapComposer;"
            ),
            "Hoisted CheckCast must be placed in block 0 after v2 def"
        );
        assert_eq!(compose.blocks[1].insns.len(), 1);
        assert_eq!(compose.blocks[2].insns.len(), 1);
    }
}
