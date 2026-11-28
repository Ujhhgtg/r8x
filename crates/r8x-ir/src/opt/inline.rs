//! Targeted method inlining with strict ART/clinit safety gates and `MappedLineRange` stack preservation.

use super::const_dce::{
    ConstDceOptions, LocalOptContext, build_local_opt_context, count_effective_insns,
    optimize_single_method_fast,
};
use super::{
    ACC_ABSTRACT, ACC_INTERFACE, ACC_NATIVE, ACC_PRIVATE, ACC_PROTECTED, ACC_PUBLIC, ACC_STATIC,
    ACC_SYNCHRONIZED, build_class_index, count_value_defs, descriptor_to_internal_opt,
    insn_may_throw, is_class_accessible, is_member_accessible, package_of, rewrite_block_targets,
    visit_insn_uses_mut, visit_term_uses_mut,
};
use crate::ir::{
    BasicBlock, BlockId, DexInvokeKind, ExternalHierarchy, InlineFrame, IrClass, IrInsn, IrMethod,
    IrProgram, MappedLineRange, Stmt, Terminator, ValueId, parse_method_descriptor,
};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::atomic::{AtomicBool, Ordering};

const SMALL_METHOD_LIMIT: usize = 8;
const SYNTHETIC_METHOD_LIMIT: usize = 10;
const THREE_CALLER_LIMIT: usize = 10;
const TWO_CALLER_LIMIT: usize = 14;
const SINGLE_CALLER_LIMIT: usize = 200;
const SMALL_SINGLE_CALLER_LIMIT: usize = 24;
const MEDIUM_SINGLE_CALLER_MAX_CALLER: usize = 450;
const LARGE_CALLER_MIN_INSNS: usize = 250;
const CALLER_GROWTH_ALLOWANCE: usize = 1200;
const HARD_MAX_CALLER_INSNS: usize = 6000;
const TINY_SINGLE_CALLER_INSNS: usize = 10;
const ULTRA_TINY_WRAPPER_INSNS: usize = 3;
const TINY_INLINE_MAX_CALLER_INSNS: usize = 30_000;
const MERGED_GROUP_MAX_CALLEE: usize = 12;
const MERGED_GROUP_MAX_CALLER: usize = 350;
const SWITCH_HEAVY_MAX_CALLEE: usize = 16;
const SWITCH_HEAVY_MAX_CALLER: usize = 500;
const MAX_INLINE_ROUNDS: usize = 4;
const MAX_SITES_PER_CALLER: usize = 128;
const MAX_ROLLBACKS_PER_CALLER: usize = 24;

#[derive(Clone)]
struct CalleeSnapshot {
    id: usize,
    is_fresh: bool,
    owner_cls: String,
    owner_cls_flags: u16,
    method: IrMethod,
    eff_insns: usize,
    derefs_this_first: bool,
    triggers_owner_clinit_first: bool,
    is_monomorphic: bool,
    is_single_caller_deletable: bool,
    total_calls: usize,
    is_kept_root: bool,
}

type CalleeMap = FxHashMap<String, FxHashMap<String, Vec<CalleeSnapshot>>>;

#[inline]
fn lookup_callee<'a>(
    callees: &'a CalleeMap,
    owner: &str,
    name: &str,
    desc: &str,
) -> Option<&'a CalleeSnapshot> {
    callees
        .get(owner)?
        .get(name)?
        .iter()
        .find(|s| s.method.descriptor == desc)
}

/// Inline eligible single-caller, small, and synthetic methods, populating `MappedLineRange`s.
pub fn inline_program(
    program: &mut IrProgram,
    ext: &ExternalHierarchy,
    side_effect_free_clinits: &FxHashSet<String>,
) {
    inline_program_with_options(
        program,
        ext,
        side_effect_free_clinits,
        MAX_INLINE_ROUNDS,
        ConstDceOptions::default(),
    );
}

/// Inline eligible methods for up to `max_rounds` rounds.
pub fn inline_program_with_rounds(
    program: &mut IrProgram,
    ext: &ExternalHierarchy,
    side_effect_free_clinits: &FxHashSet<String>,
    max_rounds: usize,
) {
    inline_program_with_options(
        program,
        ext,
        side_effect_free_clinits,
        max_rounds,
        ConstDceOptions::default(),
    );
}

/// Inline eligible methods with post-inline local optimization, rollback, and immediate callee cleanup.
pub fn inline_program_with_options(
    program: &mut IrProgram,
    ext: &ExternalHierarchy,
    side_effect_free_clinits: &FxHashSet<String>,
    max_rounds: usize,
    local_opt_opts: ConstDceOptions,
) {
    let local_opt = build_local_opt_context(program, side_effect_free_clinits, local_opt_opts);
    // ProgramAccessInfo (class/field/method access flags and hierarchy) is invariant across
    // inlining rounds (inlining only deletes unreferenced single-caller methods).
    let access_info = build_program_access_info(program);
    let mut has_subclass: FxHashSet<String> = FxHashSet::default();
    for cls in &program.classes {
        if let Some(sup) = &cls.super_name {
            has_subclass.insert(sup.clone());
        }
        for iface in &cls.interfaces {
            has_subclass.insert(iface.clone());
        }
    }

    let mut prev_modified_methods: FxHashSet<(String, String, String)> = FxHashSet::default();
    let mut prev_callee_calls: FxHashMap<(String, String, String), usize> = FxHashMap::default();
    let detail = std::env::var_os("R8X_INLINE_DETAIL").is_some();

    for round in 0..max_rounds {
        let t_round = std::time::Instant::now();
        let (call_counts, self_recursive, mut has_impure_clinit, creator_stats) = program
            .classes
            .par_iter()
            .fold(
                || {
                    (
                        FxHashMap::<(&str, &str, &str), usize>::default(),
                        FxHashSet::<(&str, &str, &str)>::default(),
                        FxHashSet::<String>::default(),
                        CreatorFold::default(),
                    )
                },
                |(mut cc, mut sr, mut hic, mut cs), cls| {
                    if let Some(clinit) = cls.methods.iter().find(|m| m.name == "<clinit>")
                        && !side_effect_free_clinits.contains(&cls.name)
                        && !is_trivial_clinit(clinit)
                    {
                        hic.insert(cls.name.clone());
                    }
                    let caller_name = cls.name.as_str();
                    for m in &cls.methods {
                        let in_clinit = m.name == "<clinit>";
                        let is_static_m = (m.access_flags & ACC_STATIC) != 0;
                        for blk in &m.blocks {
                            for stmt in &blk.insns {
                                match &stmt.insn {
                                    IrInsn::NewInstance { class_desc, .. } => {
                                        if let Some(target) = descriptor_to_internal_opt(class_desc) {
                                            if target == caller_name && in_clinit {
                                                cs.record_self_clinit_new(target);
                                            } else if target == caller_name && !is_static_m {
                                                // An instance method of `target` (e.g. Kotlin SuspendLambda.create()) can only run
                                                // after an instance of `target` already exists, so it never creates the first instance.
                                            } else {
                                                cs.record_ext_new(target, caller_name);
                                            }
                                        }
                                    }
                                    IrInsn::GetStatic { owner, .. } => {
                                        if owner != caller_name {
                                            cs.record_ext_getstatic(owner.as_str(), caller_name);
                                        }
                                    }
                                    IrInsn::PutStatic { owner, .. } => {
                                        if owner != caller_name {
                                            cs.record_disqualified_static_ref(owner.as_str());
                                        }
                                    }
                                    IrInsn::Invoke {
                                        kind,
                                        owner,
                                        name,
                                        descriptor,
                                        ..
                                    } => {
                                        let key = (
                                            owner.as_str(),
                                            name.as_str(),
                                            descriptor.as_str(),
                                        );
                                        *cc.entry(key).or_insert(0) += 1;
                                        if owner == caller_name
                                            && name == &m.name
                                            && descriptor == &m.descriptor
                                        {
                                            sr.insert(key);
                                        }
                                        if *kind == DexInvokeKind::Static && owner != caller_name {
                                            cs.record_disqualified_static_ref(owner.as_str());
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    (cc, sr, hic, cs)
                },
            )
            .reduce(
                || {
                    (
                        FxHashMap::default(),
                        FxHashSet::default(),
                        FxHashSet::default(),
                        CreatorFold::default(),
                    )
                },
                |(mut cc1, mut sr1, mut hic1, mut cs1), (cc2, sr2, hic2, cs2)| {
                    for (k, v) in cc2 {
                        *cc1.entry(k).or_insert(0) += v;
                    }
                    sr1.extend(sr2);
                    hic1.extend(hic2);
                    cs1.merge(cs2);
                    (cc1, sr1, hic1, cs1)
                },
            );

        let unique_creator = build_unique_creator_map(program, &has_subclass, &creator_stats);
        drop(creator_stats);

        let cls_by_name = build_class_index(program);
        // Propagate impure `<clinit>` downward along `super_name` so subclasses of an impure
        // superclass are also recognized as triggering an impure `<clinit>` on initialization.
        if !has_impure_clinit.is_empty() {
            loop {
                let mut added = false;
                for cls in &program.classes {
                    if has_impure_clinit.contains(&cls.name) {
                        continue;
                    }
                    if let Some(sup) = &cls.super_name
                        && has_impure_clinit.contains(sup)
                    {
                        has_impure_clinit.insert(cls.name.clone());
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
        }
        let mut subtypes: Vec<Vec<usize>> = vec![Vec::new(); program.classes.len()];
        let mut declared_non_static: Vec<FxHashSet<(&str, &str)>> =
            Vec::with_capacity(program.classes.len());
        let mut declared_non_priv_virtuals: Vec<FxHashSet<(&str, &str)>> =
            Vec::with_capacity(program.classes.len());
        for (ci, cls) in program.classes.iter().enumerate() {
            if let Some(sup) = &cls.super_name
                && let Some(&si) = cls_by_name.get(sup.as_str())
            {
                subtypes[si].push(ci);
            }
            for iface in &cls.interfaces {
                if let Some(&ii) = cls_by_name.get(iface.as_str()) {
                    subtypes[ii].push(ci);
                }
            }
            let mut non_static = FxHashSet::default();
            let mut non_priv_virt = FxHashSet::default();
            for m in &cls.methods {
                if m.name != "<init>"
                    && m.name != "<clinit>"
                    && (m.access_flags & ACC_STATIC) == 0
                {
                    non_static.insert((m.name.as_str(), m.descriptor.as_str()));
                    if (m.access_flags & ACC_PRIVATE) == 0 {
                        non_priv_virt.insert((m.name.as_str(), m.descriptor.as_str()));
                    }
                }
            }
            declared_non_static.push(non_static);
            declared_non_priv_virtuals.push(non_priv_virt);
        }

        let program_ref: &IrProgram = program;
        let prev_mod_ref = &prev_modified_methods;
        let prev_calls_ref = &prev_callee_calls;
        let callee_list: Vec<CalleeSnapshot> = program_ref
            .classes
            .par_iter()
            .enumerate()
            .flat_map_iter(|(ci, cls)| {
                let is_syn_cls = cls.name.contains("$Lambda") || cls.name.contains("$$r8x$");
                let owner_cls = cls.name.as_str();
                let owner_cls_flags = cls.access_flags;
                let call_counts_ref = &call_counts;
                let self_recursive_ref = &self_recursive;
                let cls_by_name_ref = &cls_by_name;
                let subtypes_ref = &subtypes;
                let declared_non_static_ref = &declared_non_static;
                let declared_non_priv_virtuals_ref = &declared_non_priv_virtuals;
                cls.methods.iter().filter_map(move |m| {
                    if m.blocks.is_empty()
                        || m.name == "<clinit>"
                        || m.keep_flags.contains(KeepFlags::NO_INLINE)
                        || (m.access_flags & (ACC_NATIVE | ACC_ABSTRACT | ACC_SYNCHRONIZED)) != 0
                    {
                        return None;
                    }
                    let key = (owner_cls, m.name.as_str(), m.descriptor.as_str());
                    let calls = call_counts_ref.get(&key).copied().unwrap_or(0);
                    if calls == 0 || self_recursive_ref.contains(&key) {
                        return None;
                    }
                    if m.name == "<init>" && m.blocks.iter().any(|b| !b.catch_handlers.is_empty()) {
                        return None;
                    }
                    let eff_insns = count_effective_insns(m);
                    // Cheap upper-bound rejection BEFORE expensive hierarchy / ext BFS checks.
                    let max_possible = if calls == 1 {
                        SINGLE_CALLER_LIMIT
                    } else if calls <= 2 {
                        TWO_CALLER_LIMIT
                    } else if calls <= 3 {
                        THREE_CALLER_LIMIT
                    } else {
                        SYNTHETIC_METHOD_LIMIT
                    };
                    if eff_insns > max_possible {
                        return None;
                    }
                    if !callee_has_no_super_invoke(m) {
                        return None;
                    }
                    let has_prog_override = (m.access_flags
                        & (ACC_STATIC | ACC_PRIVATE | 0x0010))
                        == 0
                        && (cls.access_flags & (ACC_INTERFACE | 0x0010)) == 0
                        && method_has_program_override(
                            ci,
                            &m.name,
                            &m.descriptor,
                            subtypes_ref,
                            declared_non_static_ref,
                        );
                    let open_world_sub = m.name != "<init>"
                        && (m.access_flags & (ACC_STATIC | ACC_PRIVATE | 0x0010)) == 0
                        && (cls.access_flags & 0x0010) == 0
                        && hierarchy_has_open_world_class(ci, program_ref, subtypes_ref);
                    let is_monomorphic = if (m.access_flags
                        & (ACC_STATIC | ACC_PRIVATE | 0x0010))
                        != 0
                        || (cls.access_flags & 0x0010) != 0
                    {
                        true
                    } else if (cls.access_flags & ACC_INTERFACE) != 0 {
                        false
                    } else {
                        !has_prog_override && !open_world_sub
                    };
                    let is_single_caller_deletable = !open_world_sub
                        && is_method_single_caller_deletable(
                            ci,
                            cls,
                            m,
                            calls,
                            has_prog_override,
                            program_ref,
                            cls_by_name_ref,
                            subtypes_ref,
                            declared_non_priv_virtuals_ref,
                            call_counts_ref,
                            ext,
                        );
                    if !is_callee_eligible_with_eff(
                        m,
                        eff_insns,
                        is_syn_cls,
                        calls,
                        is_single_caller_deletable,
                    ) {
                        return None;
                    }
                    let is_fresh = round == 0 || {
                        let owned_k = (owner_cls.to_owned(), m.name.clone(), m.descriptor.clone());
                        prev_mod_ref.contains(&owned_k)
                            || prev_calls_ref
                                .get(&owned_k)
                                .is_none_or(|&prev_c| calls < prev_c)
                    };
                    Some(CalleeSnapshot {
                        id: 0,
                        is_fresh,
                        owner_cls: owner_cls.to_owned(),
                        owner_cls_flags,
                        method: m.clone(),
                        eff_insns,
                        derefs_this_first: method_derefs_this_before_other_side_effect(m),
                        triggers_owner_clinit_first: (m.access_flags & ACC_STATIC) != 0
                            && method_triggers_owner_clinit_before_side_effect(cls, m),
                        is_monomorphic,
                        is_single_caller_deletable,
                        total_calls: calls,
                        is_kept_root: m.keep_flags.contains(KeepFlags::KEPT_ROOT),
                    })
                })
            })
            .collect();
        drop(declared_non_priv_virtuals);
        drop(declared_non_static);
        drop(subtypes);
        drop(cls_by_name);
        drop(call_counts);
        drop(self_recursive);

        if callee_list.is_empty() {
            break;
        }

        let mut next_callee_calls: FxHashMap<(String, String, String), usize> =
            FxHashMap::with_capacity_and_hasher(callee_list.len(), Default::default());
        let mut callees: CalleeMap = FxHashMap::default();
        let mut any_fresh_callee = false;
        for (id, mut snap) in callee_list.into_iter().enumerate() {
            snap.id = id;
            if snap.is_fresh {
                any_fresh_callee = true;
            }
            next_callee_calls.insert(
                (
                    snap.owner_cls.clone(),
                    snap.method.name.clone(),
                    snap.method.descriptor.clone(),
                ),
                snap.total_calls,
            );
            callees
                .entry(snap.owner_cls.clone())
                .or_default()
                .entry(snap.method.name.clone())
                .or_default()
                .push(snap);
        }

        if round > 0 && !any_fresh_callee && prev_modified_methods.is_empty() {
            break;
        }
        let ms_setup = t_round.elapsed().as_millis();
        let t_inl = std::time::Instant::now();

        let any_inlined = AtomicBool::new(false);
        let fast_cnt = std::sync::atomic::AtomicUsize::new(0);
        let slow_ok_cnt = std::sync::atomic::AtomicUsize::new(0);
        let slow_rb_cnt = std::sync::atomic::AtomicUsize::new(0);
        let (consumed_single, next_modified): (
            FxHashSet<(String, String, String)>,
            FxHashSet<(String, String, String)>,
        ) = program
            .classes
            .par_iter_mut()
            .fold(
                || (FxHashSet::default(), FxHashSet::default()),
                |(mut acc_del, mut acc_mod), cls| {
                    let caller_cls = cls.name.clone();
                    for m in &mut cls.methods {
                        if m.blocks.is_empty() {
                            continue;
                        }
                        let only_fresh = round > 0
                            && !prev_modified_methods.contains(&(
                                caller_cls.clone(),
                                m.name.clone(),
                                m.descriptor.clone(),
                            ));
                        if only_fresh && !any_fresh_callee {
                            continue;
                        }
                        let caller_name = m.name.clone();
                        let caller_desc = m.descriptor.clone();
                        let (changed, consumed, f_n, s_ok, s_rb) = inline_into_method(
                            &caller_cls,
                            &caller_name,
                            &caller_desc,
                            m,
                            &callees,
                            round,
                            only_fresh,
                            &has_impure_clinit,
                            &unique_creator,
                            &access_info,
                            &local_opt,
                            ext,
                        );
                        if f_n > 0 {
                            fast_cnt.fetch_add(f_n, Ordering::Relaxed);
                        }
                        if s_ok > 0 {
                            slow_ok_cnt.fetch_add(s_ok, Ordering::Relaxed);
                        }
                        if s_rb > 0 {
                            slow_rb_cnt.fetch_add(s_rb, Ordering::Relaxed);
                        }
                        if changed {
                            any_inlined.store(true, Ordering::Relaxed);
                            acc_del.extend(consumed);
                            acc_mod.insert((caller_cls.clone(), caller_name, caller_desc));
                        }
                    }
                    (acc_del, acc_mod)
                },
            )
            .reduce(
                || (FxHashSet::default(), FxHashSet::default()),
                |(mut d1, mut m1), (d2, m2)| {
                    d1.extend(d2);
                    m1.extend(m2);
                    (d1, m1)
                },
            );
        let ms_inl = t_inl.elapsed().as_millis();
        let t_rem = std::time::Instant::now();

        prev_modified_methods = next_modified;
        prev_callee_calls = next_callee_calls;
        // Drop cloned callee snapshots in parallel instead of single-threaded on the main thread.
        callees.into_par_iter().for_each(|(_, by_name)| drop(by_name));

        if !consumed_single.is_empty() {
            remove_unreferenced_single_callers(program, consumed_single);
        }
        if detail {
            eprintln!(
                "[r8x:inline r{round}] setup={ms_setup}ms inl={ms_inl}ms rem={}ms callees={} fast={} slow_ok={} slow_rb={} mod={}",
                t_rem.elapsed().as_millis(),
                prev_callee_calls.len(),
                fast_cnt.load(Ordering::Relaxed),
                slow_ok_cnt.load(Ordering::Relaxed),
                slow_rb_cnt.load(Ordering::Relaxed),
                prev_modified_methods.len(),
            );
        }

        if !any_inlined.load(Ordering::Relaxed)
            || (round >= 1 && prev_modified_methods.len() < 200)
        {
            break;
        }
    }
    access_info.classes.into_par_iter().for_each(|(_, v)| drop(v));
}

fn hierarchy_has_open_world_class(
    owner_ci: usize,
    program: &IrProgram,
    subtypes: &[Vec<usize>],
) -> bool {
    let mut queue = std::collections::VecDeque::from([owner_ci]);
    let mut visited: FxHashSet<usize> = FxHashSet::default();
    while let Some(ci) = queue.pop_front() {
        if !visited.insert(ci) {
            continue;
        }
        let c = &program.classes[ci];
        if super::is_open_world_class(c.access_flags, c.keep_flags) {
            return true;
        }
        queue.extend(subtypes[ci].iter().copied());
    }
    false
}

fn method_has_program_override(
    owner_ci: usize,
    name: &str,
    desc: &str,
    subtypes: &[Vec<usize>],
    declared_non_static: &[FxHashSet<(&str, &str)>],
) -> bool {
    let mut queue: std::collections::VecDeque<usize> = subtypes[owner_ci].iter().copied().collect();
    let mut visited: FxHashSet<usize> = FxHashSet::default();
    while let Some(sub_ci) = queue.pop_front() {
        if !visited.insert(sub_ci) {
            continue;
        }
        if declared_non_static[sub_ci].contains(&(name, desc)) {
            return true;
        }
        queue.extend(subtypes[sub_ci].iter().copied());
    }
    false
}

fn method_called_on_descendant(
    owner_ci: usize,
    name: &str,
    desc: &str,
    program: &IrProgram,
    subtypes: &[Vec<usize>],
    call_counts: &FxHashMap<(&str, &str, &str), usize>,
) -> bool {
    let mut queue: std::collections::VecDeque<usize> = subtypes[owner_ci].iter().copied().collect();
    let mut visited: FxHashSet<usize> = FxHashSet::default();
    while let Some(sub_ci) = queue.pop_front() {
        if !visited.insert(sub_ci) {
            continue;
        }
        if call_counts.contains_key(&(program.classes[sub_ci].name.as_str(), name, desc)) {
            return true;
        }
        queue.extend(subtypes[sub_ci].iter().copied());
    }
    false
}

fn ext_declares_non_static_or_iface(info: &crate::ir::ExternalClassInfo, name: &str, desc: &str) -> bool {
    let sig = (name.to_owned(), desc.to_owned());
    info.virtual_methods.contains(&sig)
        || info.abstract_methods.contains(&sig)
        || info
            .methods
            .get(&sig)
            .is_some_and(|&f| (f & ACC_STATIC) == 0)
}

fn check_supertype_bfs<'a>(
    mut queue: std::collections::VecDeque<&'a str>,
    name: &str,
    desc: &str,
    program: &'a IrProgram,
    cls_by_name: &FxHashMap<&str, usize>,
    declared_non_priv_virtuals: &[FxHashSet<(&str, &str)>],
    ext: &'a ExternalHierarchy,
) -> bool {
    let mut visited: FxHashSet<&str> = FxHashSet::default();
    while let Some(anc) = queue.pop_front() {
        if !visited.insert(anc) {
            continue;
        }
        if anc == "java/lang/Object" {
            continue;
        }
        if let Some(&anc_ci) = cls_by_name.get(anc) {
            if declared_non_priv_virtuals[anc_ci].contains(&(name, desc)) {
                return true;
            }
            let anc_cls = &program.classes[anc_ci];
            if let Some(sup) = &anc_cls.super_name {
                queue.push_back(sup.as_str());
            }
            for iface in &anc_cls.interfaces {
                queue.push_back(iface.as_str());
            }
        } else if let Some(ext_info) = ext.classes.get(anc) {
            if ext_declares_non_static_or_iface(ext_info, name, desc) {
                return true;
            }
            if let Some(sup) = &ext_info.super_name {
                queue.push_back(sup.as_str());
            }
            for iface in &ext_info.interfaces {
                queue.push_back(iface.as_str());
            }
        } else {
            return true;
        }
    }
    false
}

fn method_overrides_ancestor_or_iface(
    owner_ci: usize,
    name: &str,
    desc: &str,
    program: &IrProgram,
    cls_by_name: &FxHashMap<&str, usize>,
    declared_non_priv_virtuals: &[FxHashSet<(&str, &str)>],
    ext: &ExternalHierarchy,
) -> bool {
    if matches!(
        name,
        "toString" | "equals" | "hashCode" | "clone" | "finalize" | "getClass" | "notify" | "notifyAll" | "wait"
    ) {
        return true;
    }
    let cls = &program.classes[owner_ci];
    let mut queue = std::collections::VecDeque::new();
    if let Some(sup) = &cls.super_name {
        queue.push_back(sup.as_str());
    }
    for iface in &cls.interfaces {
        queue.push_back(iface.as_str());
    }
    check_supertype_bfs(
        queue,
        name,
        desc,
        program,
        cls_by_name,
        declared_non_priv_virtuals,
        ext,
    )
}

#[allow(clippy::too_many_arguments)]
fn descendant_exposes_via_interface(
    owner_ci: usize,
    name: &str,
    desc: &str,
    program: &IrProgram,
    cls_by_name: &FxHashMap<&str, usize>,
    subtypes: &[Vec<usize>],
    declared_non_priv_virtuals: &[FxHashSet<(&str, &str)>],
    ext: &ExternalHierarchy,
) -> bool {
    let mut sub_q: std::collections::VecDeque<usize> = subtypes[owner_ci].iter().copied().collect();
    let mut seen_subs: FxHashSet<usize> = FxHashSet::default();
    let mut iface_q: std::collections::VecDeque<&str> = std::collections::VecDeque::new();
    while let Some(sub_ci) = sub_q.pop_front() {
        if !seen_subs.insert(sub_ci) {
            continue;
        }
        for iface in &program.classes[sub_ci].interfaces {
            iface_q.push_back(iface.as_str());
        }
        sub_q.extend(subtypes[sub_ci].iter().copied());
    }
    if iface_q.is_empty() {
        return false;
    }
    check_supertype_bfs(
        iface_q,
        name,
        desc,
        program,
        cls_by_name,
        declared_non_priv_virtuals,
        ext,
    )
}

#[allow(clippy::too_many_arguments)]
fn is_method_single_caller_deletable(
    owner_ci: usize,
    cls: &IrClass,
    m: &IrMethod,
    calls: usize,
    has_prog_override: bool,
    program: &IrProgram,
    cls_by_name: &FxHashMap<&str, usize>,
    subtypes: &[Vec<usize>],
    declared_non_priv_virtuals: &[FxHashSet<(&str, &str)>],
    call_counts: &FxHashMap<(&str, &str, &str), usize>,
    ext: &ExternalHierarchy,
) -> bool {
    if calls != 1 || m.keep_flags.intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME) {
        return false;
    }
    if (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) != 0 || m.name == "<init>" {
        return true;
    }
    if (m.access_flags & ACC_ABSTRACT) != 0 || (cls.access_flags & ACC_INTERFACE) != 0 {
        return false;
    }
    !has_prog_override
        && !method_called_on_descendant(
            owner_ci,
            &m.name,
            &m.descriptor,
            program,
            subtypes,
            call_counts,
        )
        && !method_overrides_ancestor_or_iface(
            owner_ci,
            &m.name,
            &m.descriptor,
            program,
            cls_by_name,
            declared_non_priv_virtuals,
            ext,
        )
        && !descendant_exposes_via_interface(
            owner_ci,
            &m.name,
            &m.descriptor,
            program,
            cls_by_name,
            subtypes,
            declared_non_priv_virtuals,
            ext,
        )
}

/// Remove inlined single-caller callees only after verifying zero surviving call sites remain.
fn remove_unreferenced_single_callers(
    program: &mut IrProgram,
    mut to_delete: FxHashSet<(String, String, String)>,
) {
    if to_delete.is_empty() {
        return;
    }
    {
        let cls_by_name: FxHashMap<&str, usize> = program
            .classes
            .iter()
            .enumerate()
            .map(|(i, c)| (c.name.as_str(), i))
            .collect();

        loop {
            if to_delete.is_empty() {
                return;
            }
            let del_refs: FxHashSet<(&str, &str, &str)> = to_delete
                .iter()
                .map(|(o, n, d)| (o.as_str(), n.as_str(), d.as_str()))
                .collect();
            let del_sigs: FxHashSet<(&str, &str)> = to_delete
                .iter()
                .map(|(_, n, d)| (n.as_str(), d.as_str()))
                .collect();
            let still_called: FxHashSet<(String, String, String)> = program
                .classes
                .par_iter()
                .fold(FxHashSet::default, |mut acc, cls| {
                    let cname = cls.name.as_str();
                    for m in &cls.methods {
                        if del_refs.contains(&(cname, m.name.as_str(), m.descriptor.as_str())) {
                            continue;
                        }
                        for blk in &m.blocks {
                            for stmt in &blk.insns {
                                let IrInsn::Invoke {
                                    kind,
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                } = &stmt.insn
                                else {
                                    continue;
                                };
                                if !del_sigs.contains(&(name.as_str(), descriptor.as_str())) {
                                    continue;
                                }
                                if del_refs.contains(&(
                                    owner.as_str(),
                                    name.as_str(),
                                    descriptor.as_str(),
                                )) {
                                    acc.insert((owner.clone(), name.clone(), descriptor.clone()));
                                    continue;
                                }
                                // Resolve inherited static / virtual / super / interface invokes up
                                // the superclass & interface hierarchy so a call via a subclass (e.g.
                                // `CollectionsKt.joinToString$default` -> `CollectionsKt___CollectionsKt`)
                                // never allows the declaring superclass method to be deleted.
                                if matches!(
                                    kind,
                                    DexInvokeKind::Static
                                        | DexInvokeKind::Virtual
                                        | DexInvokeKind::Super
                                        | DexInvokeKind::Interface
                                ) && let Some(&start_ci) = cls_by_name.get(owner.as_str())
                                {
                                    let mut cur = Some(start_ci);
                                    let mut found_decl = false;
                                    while let Some(ci) = cur {
                                        if program.classes[ci]
                                            .methods
                                            .iter()
                                            .any(|cm| cm.name == *name && cm.descriptor == *descriptor)
                                        {
                                            let decl_owner = program.classes[ci].name.as_str();
                                            if del_refs.contains(&(
                                                decl_owner,
                                                name.as_str(),
                                                descriptor.as_str(),
                                            )) {
                                                acc.insert((
                                                    decl_owner.to_owned(),
                                                    name.clone(),
                                                    descriptor.clone(),
                                                ));
                                            }
                                            found_decl = true;
                                            break;
                                        }
                                        cur = program.classes[ci]
                                            .super_name
                                            .as_deref()
                                            .and_then(|s| cls_by_name.get(s).copied());
                                    }
                                    if !found_decl
                                        && matches!(
                                            kind,
                                            DexInvokeKind::Virtual | DexInvokeKind::Interface
                                        )
                                    {
                                        let mut q = std::collections::VecDeque::from([start_ci]);
                                        let mut seen = FxHashSet::default();
                                        while let Some(ci) = q.pop_front() {
                                            if !seen.insert(ci) {
                                                continue;
                                            }
                                            if program.classes[ci].methods.iter().any(|cm| {
                                                cm.name == *name && cm.descriptor == *descriptor
                                            }) {
                                                let decl_owner = program.classes[ci].name.as_str();
                                                if del_refs.contains(&(
                                                    decl_owner,
                                                    name.as_str(),
                                                    descriptor.as_str(),
                                                )) {
                                                    acc.insert((
                                                        decl_owner.to_owned(),
                                                        name.clone(),
                                                        descriptor.clone(),
                                                    ));
                                                }
                                                break;
                                            }
                                            if let Some(sup) = &program.classes[ci].super_name
                                                && let Some(&si) = cls_by_name.get(sup.as_str())
                                            {
                                                q.push_back(si);
                                            }
                                            for iface in &program.classes[ci].interfaces {
                                                if let Some(&ii) = cls_by_name.get(iface.as_str()) {
                                                    q.push_back(ii);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    acc
                })
                .reduce(FxHashSet::default, |mut a, b| {
                    a.extend(b);
                    a
                });
            if still_called.is_empty() {
                break;
            }
            for k in still_called {
                to_delete.remove(&k);
            }
        }
    }

    let mut del_by_cls: FxHashMap<String, FxHashSet<(String, String)>> = FxHashMap::default();
    for (o, n, d) in to_delete {
        del_by_cls.entry(o).or_default().insert((n, d));
    }
    for cls in &mut program.classes {
        if let Some(mset) = del_by_cls.get(&cls.name) {
            cls.methods
                .retain(|m| !mset.contains(&(m.name.clone(), m.descriptor.clone())));
        }
    }
}

#[derive(Clone, Default)]
enum CreatorSite<'a> {
    #[default]
    None,
    One(&'a str),
    Many,
}

impl<'a> CreatorSite<'a> {
    fn add(&mut self, cls: &'a str) {
        match *self {
            Self::None => *self = Self::One(cls),
            Self::One(prev) if prev == cls => {}
            Self::One(_) | Self::Many => *self = Self::Many,
        }
    }

    fn merge_from(&mut self, other: Self) {
        match other {
            Self::None => {}
            Self::One(c) => self.add(c),
            Self::Many => *self = Self::Many,
        }
    }
}

#[derive(Default)]
struct CreatorFold<'a> {
    self_clinit_new: FxHashSet<&'a str>,
    ext_new: FxHashMap<&'a str, CreatorSite<'a>>,
    ext_getstatic: FxHashMap<&'a str, CreatorSite<'a>>,
    disqualified_static: FxHashSet<&'a str>,
}

impl<'a> CreatorFold<'a> {
    fn record_self_clinit_new(&mut self, target: &'a str) {
        self.self_clinit_new.insert(target);
    }

    fn record_ext_new(&mut self, target: &'a str, caller: &'a str) {
        self.ext_new.entry(target).or_default().add(caller);
    }

    fn record_ext_getstatic(&mut self, target: &'a str, caller: &'a str) {
        self.ext_getstatic.entry(target).or_default().add(caller);
    }

    fn record_disqualified_static_ref(&mut self, target: &'a str) {
        self.disqualified_static.insert(target);
    }

    fn merge(&mut self, other: Self) {
        self.self_clinit_new.extend(other.self_clinit_new);
        for (k, v) in other.ext_new {
            self.ext_new.entry(k).or_default().merge_from(v);
        }
        for (k, v) in other.ext_getstatic {
            self.ext_getstatic.entry(k).or_default().merge_from(v);
        }
        self.disqualified_static.extend(other.disqualified_static);
    }
}

fn build_unique_creator_map(
    program: &IrProgram,
    has_subclass: &FxHashSet<String>,
    stats: &CreatorFold<'_>,
) -> FxHashMap<String, String> {
    let non_interface: FxHashSet<&str> = program
        .classes
        .iter()
        .filter(|c| (c.access_flags & ACC_INTERFACE) == 0)
        .map(|c| c.name.as_str())
        .collect();

    let mut out = FxHashMap::default();
    for cls in &program.classes {
        let cname = cls.name.as_str();
        if (cls.access_flags & ACC_INTERFACE) != 0
            || cls.keep_flags.contains(KeepFlags::KEPT_ROOT)
            || has_subclass.contains(cname)
        {
            continue;
        }
        let ext_new = stats.ext_new.get(cname);
        let self_clinit = stats.self_clinit_new.contains(cname);
        if !self_clinit {
            if let Some(CreatorSite::One(creator)) = ext_new
                && *creator != cname
                && non_interface.contains(*creator)
            {
                out.insert(cname.to_owned(), (*creator).to_owned());
            }
        } else if ext_new.is_none()
            && !stats.disqualified_static.contains(cname)
            && let Some(CreatorSite::One(creator)) = stats.ext_getstatic.get(cname)
            && *creator != cname
            && non_interface.contains(*creator)
        {
            out.insert(cname.to_owned(), (*creator).to_owned());
        }
    }
    out
}

struct ClassAccessEntry {
    flags: u16,
    super_name: Option<String>,
    interfaces: Vec<String>,
    fields: Vec<(String, String, u16)>,
    methods: Vec<(String, String, u16)>,
}

impl ClassAccessEntry {
    #[inline]
    fn find_member(members: &[(String, String, u16)], name: &str, desc: &str) -> Option<u16> {
        members
            .binary_search_by(|(n, d, _)| n.as_str().cmp(name).then_with(|| d.as_str().cmp(desc)))
            .ok()
            .map(|i| members[i].2)
    }
}

struct ProgramAccessInfo {
    classes: FxHashMap<String, ClassAccessEntry>,
}

fn build_program_access_info(program: &IrProgram) -> ProgramAccessInfo {
    let entries: Vec<(String, ClassAccessEntry)> = program
        .classes
        .par_iter()
        .map(|cls| {
            let mut fields: Vec<(String, String, u16)> = cls
                .fields
                .iter()
                .map(|f| (f.name.clone(), f.descriptor.clone(), f.access_flags))
                .collect();
            fields.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mut methods: Vec<(String, String, u16)> = cls
                .methods
                .iter()
                .map(|m| (m.name.clone(), m.descriptor.clone(), m.access_flags))
                .collect();
            methods.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            (
                cls.name.clone(),
                ClassAccessEntry {
                    flags: cls.access_flags,
                    super_name: cls.super_name.clone(),
                    interfaces: cls.interfaces.clone(),
                    fields,
                    methods,
                },
            )
        })
        .collect();
    ProgramAccessInfo {
        classes: entries.into_iter().collect(),
    }
}

fn is_trivial_clinit(m: &IrMethod) -> bool {
    m.blocks.is_empty()
        || (m.blocks.len() == 1
            && m.blocks[0].insns.is_empty()
            && matches!(m.blocks[0].terminator, Terminator::Return(None, _)))
}

fn is_callee_eligible_with_eff(
    m: &IrMethod,
    eff_insns: usize,
    is_syn_cls: bool,
    calls: usize,
    is_single_caller_deletable: bool,
) -> bool {
    let is_kept_root = m.keep_flags.contains(KeepFlags::KEPT_ROOT);
    let is_syn = is_syn_cls
        || m.name.contains("$r8x$")
        || m.name.contains("access$")
        || m.name.contains("$lambda$");
    let limit = if is_single_caller_deletable {
        SINGLE_CALLER_LIMIT
    } else if calls <= 2 && !is_kept_root {
        TWO_CALLER_LIMIT
    } else if calls <= 3 && !is_kept_root {
        THREE_CALLER_LIMIT
    } else if is_syn {
        SYNTHETIC_METHOD_LIMIT
    } else {
        SMALL_METHOD_LIMIT
    };
    eff_insns <= limit
}

fn callee_has_no_super_invoke(m: &IrMethod) -> bool {
    for blk in &m.blocks {
        for stmt in &blk.insns {
            if matches!(
                stmt.insn,
                IrInsn::Invoke {
                    kind: DexInvokeKind::Super,
                    ..
                }
            ) {
                return false;
            }
        }
    }
    true
}

fn method_derefs_this_before_other_side_effect(m: &IrMethod) -> bool {
    let Some(b0) = m.blocks.first() else {
        return false;
    };
    if !b0.catch_handlers.is_empty() {
        return false;
    }
    let mut this_id = None;
    for stmt in &b0.insns {
        if let IrInsn::Param {
            dst,
            slot_offset: 0,
            ..
        } = stmt.insn
        {
            this_id = Some(dst);
            break;
        }
    }
    let Some(this_v) = this_id else {
        return false;
    };
    for stmt in &b0.insns {
        match &stmt.insn {
            IrInsn::Param { .. }
            | IrInsn::ConstInt { .. }
            | IrInsn::ConstLong { .. }
            | IrInsn::ConstFloat { .. }
            | IrInsn::ConstDouble { .. }
            | IrInsn::ConstNull { .. }
            | IrInsn::Copy { .. }
            | IrInsn::Unary { .. } => {}
            IrInsn::GetField { object, .. }
            | IrInsn::PutField { object, .. }
            | IrInsn::MonitorEnter { object } => {
                if *object == this_v {
                    return true;
                }
                return false;
            }
            IrInsn::Invoke { kind, args, .. } if *kind != DexInvokeKind::Static => {
                return args.first().copied() == Some(this_v);
            }
            _ => {
                if insn_may_throw(&stmt.insn) {
                    return false;
                }
            }
        }
    }
    false
}

fn method_triggers_owner_clinit_before_side_effect(cls: &IrClass, m: &IrMethod) -> bool {
    let owner_cls = cls.name.as_str();
    let Some(b0) = m.blocks.first() else {
        return false;
    };
    if !b0.catch_handlers.is_empty() {
        return false;
    }
    for stmt in &b0.insns {
        match &stmt.insn {
            IrInsn::Param { .. }
            | IrInsn::ConstInt { .. }
            | IrInsn::ConstLong { .. }
            | IrInsn::ConstFloat { .. }
            | IrInsn::ConstDouble { .. }
            | IrInsn::ConstNull { .. }
            | IrInsn::ConstString { .. }
            | IrInsn::ConstClass { .. }
            | IrInsn::Copy { .. }
            | IrInsn::Unary { .. }
            | IrInsn::CmpLong { .. }
            | IrInsn::CmpFloat { .. }
            | IrInsn::CmpDouble { .. } => {}
            IrInsn::Binary { op, .. }
                if !matches!(op, crate::ir::BinOp::Div | crate::ir::BinOp::Rem) => {}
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
            } if owner == owner_cls => {
                // JVMS §5.5: field access only initializes the class that *declares* the field,
                // not a subclass through which an inherited field was referenced.
                return cls.fields.iter().any(|f| {
                    (f.access_flags & ACC_STATIC) != 0
                        && f.name == *name
                        && f.descriptor == *descriptor
                });
            }
            IrInsn::NewInstance { class_desc, .. }
                if descriptor_to_internal_opt(class_desc) == Some(owner_cls) =>
            {
                return true;
            }
            IrInsn::Invoke {
                kind: DexInvokeKind::Static,
                owner,
                name,
                descriptor,
                ..
            } if owner == owner_cls => {
                // JVMS §5.5: invokestatic only initializes the class that *declares* the method.
                return cls.methods.iter().any(|cm| {
                    (cm.access_flags & ACC_STATIC) != 0
                        && cm.name == *name
                        && cm.descriptor == *descriptor
                });
            }
            _ => return false,
        }
    }
    false
}

fn is_subtype_any(
    sub: &str,
    target: &str,
    info: &ProgramAccessInfo,
    ext: &ExternalHierarchy,
) -> bool {
    if sub == target || target == "java/lang/Object" {
        return true;
    }
    let mut queue = std::collections::VecDeque::from([sub]);
    let mut visited: FxHashSet<&str> = FxHashSet::default();
    while let Some(cur) = queue.pop_front() {
        if !visited.insert(cur) {
            continue;
        }
        if cur == target {
            return true;
        }
        if let Some(entry) = info.classes.get(cur) {
            if let Some(sup) = &entry.super_name {
                queue.push_back(sup.as_str());
            }
            for iface in &entry.interfaces {
                queue.push_back(iface.as_str());
            }
        } else if ext.is_subtype(cur, target) {
            return true;
        }
    }
    false
}

fn check_resolved_external_member_access(
    caller_cls: &str,
    receiver_owner: &str,
    decl_c: &str,
    decl_cf: u16,
    mf: u16,
    info: &ProgramAccessInfo,
    ext: &ExternalHierarchy,
) -> bool {
    if (decl_cf & ACC_PUBLIC) == 0 && package_of(decl_c) != package_of(caller_cls) {
        return false;
    }
    if (mf & ACC_PUBLIC) != 0 {
        return true;
    }
    if (mf & ACC_PRIVATE) != 0 {
        return false;
    }
    if (mf & ACC_PROTECTED) != 0 {
        if package_of(decl_c) == package_of(caller_cls) {
            return true;
        }
        let is_static = (mf & ACC_STATIC) != 0;
        return is_subtype_any(caller_cls, decl_c, info, ext)
            && (is_static || is_subtype_any(receiver_owner, caller_cls, info, ext));
    }
    package_of(decl_c) == package_of(caller_cls)
}

fn callee_accessible_from(
    callee: &CalleeSnapshot,
    caller_cls: &str,
    info: &ProgramAccessInfo,
    ext: &ExternalHierarchy,
) -> bool {
    if callee.owner_cls == caller_cls {
        return true;
    }
    if !is_class_accessible(callee.owner_cls_flags, &callee.owner_cls, caller_cls) {
        return false;
    }
    if !is_member_accessible(
        callee.owner_cls_flags,
        &callee.owner_cls,
        callee.method.access_flags,
        caller_cls,
    ) {
        return false;
    }

    for blk in &callee.method.blocks {
        for ch in &blk.catch_handlers {
            if let Some(ct) = &ch.catch_type {
                if let Some(entry) = info.classes.get(ct) {
                    if !is_class_accessible(entry.flags, ct, caller_cls) {
                        return false;
                    }
                } else if let Some(ext_info) = ext.classes.get(ct.as_str())
                    && !is_class_accessible(ext_info.access_flags, ct, caller_cls)
                {
                    return false;
                }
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
                    let internal = descriptor_to_internal_opt(descriptor.trim_start_matches('['))
                        .unwrap_or("");
                    if let Some(entry) = info.classes.get(internal) {
                        if !is_class_accessible(entry.flags, internal, caller_cls) {
                            return false;
                        }
                    } else if let Some(ext_info) = ext.classes.get(internal)
                        && !is_class_accessible(ext_info.access_flags, internal, caller_cls)
                    {
                        return false;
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
                    if !resolve_and_check_field(owner, name, descriptor, caller_cls, info, ext) {
                        return false;
                    }
                }
                IrInsn::Invoke {
                    owner,
                    name,
                    descriptor,
                    ..
                } => {
                    if !resolve_and_check_method(owner, name, descriptor, caller_cls, info, ext) {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

fn resolve_and_check_field(
    owner: &str,
    name: &str,
    desc: &str,
    caller_cls: &str,
    info: &ProgramAccessInfo,
    ext: &ExternalHierarchy,
) -> bool {
    let mut visited = FxHashSet::default();
    let mut ext_boundaries: Vec<&str> = Vec::new();
    if let Some(allowed) = resolve_prog_field_rec(
        owner,
        name,
        desc,
        caller_cls,
        info,
        &mut visited,
        &mut ext_boundaries,
    ) {
        return allowed;
    }
    if ext.classes.is_empty() {
        return true;
    }
    for ext_start in ext_boundaries {
        if let Some((decl_c, decl_cf, mf)) = ext.resolve_field_access(ext_start, name, desc) {
            return check_resolved_external_member_access(
                caller_cls,
                owner,
                decl_c,
                decl_cf,
                mf,
                info,
                ext,
            );
        }
    }
    false
}

fn resolve_prog_field_rec<'a>(
    cur: &'a str,
    name: &str,
    desc: &str,
    caller_cls: &str,
    info: &'a ProgramAccessInfo,
    visited: &mut FxHashSet<&'a str>,
    ext_boundaries: &mut Vec<&'a str>,
) -> Option<bool> {
    if !visited.insert(cur) {
        return None;
    }
    let Some(entry) = info.classes.get(cur) else {
        ext_boundaries.push(cur);
        return None;
    };
    if let Some(mf) = ClassAccessEntry::find_member(&entry.fields, name, desc) {
        return Some(is_member_accessible(entry.flags, cur, mf, caller_cls));
    }
    for iface in &entry.interfaces {
        if let Some(res) = resolve_prog_field_rec(
            iface.as_str(),
            name,
            desc,
            caller_cls,
            info,
            visited,
            ext_boundaries,
        ) {
            return Some(res);
        }
    }
    if let Some(sup) = &entry.super_name {
        return resolve_prog_field_rec(
            sup.as_str(),
            name,
            desc,
            caller_cls,
            info,
            visited,
            ext_boundaries,
        );
    }
    None
}

fn resolve_and_check_method(
    owner: &str,
    name: &str,
    desc: &str,
    caller_cls: &str,
    info: &ProgramAccessInfo,
    ext: &ExternalHierarchy,
) -> bool {
    if let Some(entry) = info.classes.get(owner) {
        if !is_class_accessible(entry.flags, owner, caller_cls) {
            return false;
        }
    } else if let Some(ext_info) = ext.classes.get(owner)
        && !is_class_accessible(ext_info.access_flags, owner, caller_cls)
    {
        return false;
    }

    let mut cur = Some(owner);
    let mut seen_super = FxHashSet::default();
    let mut ext_boundaries: Vec<&str> = Vec::new();
    while let Some(c) = cur {
        if !seen_super.insert(c) {
            break;
        }
        let Some(entry) = info.classes.get(c) else {
            ext_boundaries.push(c);
            break;
        };
        if let Some(mf) = ClassAccessEntry::find_member(&entry.methods, name, desc) {
            return is_member_accessible(entry.flags, c, mf, caller_cls);
        }
        cur = entry.super_name.as_deref();
    }

    let mut q = std::collections::VecDeque::from([owner]);
    let mut visited = FxHashSet::default();
    while let Some(c) = q.pop_front() {
        if !visited.insert(c) {
            continue;
        }
        let Some(entry) = info.classes.get(c) else {
            ext_boundaries.push(c);
            continue;
        };
        if let Some(mf) = ClassAccessEntry::find_member(&entry.methods, name, desc) {
            return is_member_accessible(entry.flags, c, mf, caller_cls);
        }
        if let Some(sup) = &entry.super_name {
            q.push_back(sup.as_str());
        }
        for iface in &entry.interfaces {
            q.push_back(iface.as_str());
        }
    }

    if ext.classes.is_empty() {
        return true;
    }
    for ext_start in ext_boundaries {
        if let Some((decl_c, decl_cf, mf)) = ext.resolve_method_access(ext_start, name, desc) {
            return check_resolved_external_member_access(
                caller_cls,
                owner,
                decl_c,
                decl_cf,
                mf,
                info,
                ext,
            );
        }
    }
    false
}

fn collect_single_def_facts(m: &IrMethod) -> (FxHashSet<ValueId>, FxHashSet<ValueId>) {
    let defs = count_value_defs(m);
    let is_static = (m.access_flags & ACC_STATIC) != 0;
    let mut nn = FxHashSet::default();
    let mut consts = FxHashSet::default();
    for blk in &m.blocks {
        for stmt in &blk.insns {
            match &stmt.insn {
                IrInsn::Param {
                    dst,
                    slot_offset: 0,
                    ..
                } if !is_static && defs[dst.0 as usize] == 1 => {
                    nn.insert(*dst);
                }
                IrInsn::NewInstance { dst, .. }
                | IrInsn::NewArray { dst, .. }
                    if defs[dst.0 as usize] == 1 =>
                {
                    nn.insert(*dst);
                }
                IrInsn::ConstString { dst, .. } | IrInsn::ConstClass { dst, .. }
                    if defs[dst.0 as usize] == 1 =>
                {
                    nn.insert(*dst);
                    consts.insert(*dst);
                }
                IrInsn::ConstInt { dst, .. }
                | IrInsn::ConstLong { dst, .. }
                | IrInsn::ConstFloat { dst, .. }
                | IrInsn::ConstDouble { dst, .. }
                | IrInsn::ConstNull { dst }
                    if defs[dst.0 as usize] == 1 =>
                {
                    consts.insert(*dst);
                }
                _ => {}
            }
        }
    }
    (nn, consts)
}

#[inline]
fn is_tiny_exempt_callee(snap: &CalleeSnapshot) -> bool {
    let is_simple_one_block = snap.method.blocks.len() == 1
        && snap.method.blocks[0].catch_handlers.is_empty()
        && !matches!(snap.method.blocks[0].terminator, Terminator::Switch { .. });
    is_simple_one_block
        && ((snap.is_single_caller_deletable && snap.eff_insns <= TINY_SINGLE_CALLER_INSNS)
            || snap.eff_insns <= ULTRA_TINY_WRAPPER_INSNS)
}

#[allow(clippy::too_many_arguments)]
fn inline_into_method(
    caller_cls: &str,
    caller_name: &str,
    caller_desc: &str,
    caller: &mut IrMethod,
    callees: &CalleeMap,
    round: usize,
    only_fresh: bool,
    has_impure_clinit: &FxHashSet<String>,
    unique_creator: &FxHashMap<String, String>,
    access_info: &ProgramAccessInfo,
    local_opt: &LocalOptContext,
    ext: &ExternalHierarchy,
) -> (bool, Vec<(String, String, String)>, usize, usize, usize) {
    let mut changed = false;
    let mut consumed_single = Vec::new();
    let mut fast_n = 0usize;
    let mut slow_ok_n = 0usize;
    let initial_insns = count_effective_insns(caller);
    let max_caller_insns = (initial_insns + CALLER_GROWTH_ALLOWANCE).min(HARD_MAX_CALLER_INSNS);
    if initial_insns >= TINY_INLINE_MAX_CALLER_INSNS {
        return (false, consumed_single, 0, 0, 0);
    }
    // Quick exit: if the caller contains zero invokes matching any eligible callee, skip all setup.
    let has_any_candidate = caller.blocks.iter().any(|blk| {
        blk.insns.iter().any(|stmt| {
            if let IrInsn::Invoke {
                kind,
                owner,
                name,
                descriptor,
                ..
            } = &stmt.insn
            {
                matches!(
                    kind,
                    DexInvokeKind::Static | DexInvokeKind::Direct | DexInvokeKind::Virtual
                ) && lookup_callee(callees, owner, name, descriptor)
                    .is_some_and(|s| !only_fresh || s.is_fresh)
            } else {
                false
            }
        })
    });
    if !has_any_candidate {
        return (false, consumed_single, 0, 0, 0);
    }

    let mut cur_insns = initial_insns;
    let caller_is_instance = (caller.access_flags & ACC_STATIC) == 0 && caller_name != "<clinit>";
    let caller_is_merged_group = caller_cls.contains("$r8x$LambdaGroup$")
        || caller_cls.contains("$r8x$StatefulLambdaGroup$")
        || caller_cls.contains("$r8x$HorizGroup$");
    let caller_is_switch_heavy = caller.blocks.iter().any(|b| {
        matches!(
            &b.terminator,
            Terminator::Switch { cases, .. } if cases.len() >= 6
        )
    });

    let caller_this_val: Option<ValueId> = if caller_name == "<init>" {
        let defs = count_value_defs(caller);
        caller.blocks[0].insns.iter().find_map(|s| {
            if let IrInsn::Param {
                dst,
                slot_offset: 0,
                ..
            } = s.insn
                && defs.get(dst.0 as usize).copied().unwrap_or(0) == 1
            {
                Some(dst)
            } else {
                None
            }
        })
    } else {
        None
    };

    let mut rejected_sites: FxHashSet<(usize, usize)> = FxHashSet::default();
    let mut rejected_targets: FxHashMap<usize, u8> = FxHashMap::default();
    let mut rollbacks = 0usize;
    let max_rollbacks = if initial_insns > 300 {
        4
    } else if initial_insns > 100 {
        8
    } else {
        MAX_ROLLBACKS_PER_CALLER
    };
    let mut single_def_facts: Option<(FxHashSet<ValueId>, FxHashSet<ValueId>)> = None;
    let mut scan_bi = 0usize;
    let mut scan_si = 0usize;

    for _site in 0..MAX_SITES_PER_CALLER {
        let mut target_site: Option<(usize, usize)> = None;

        'search: for bi in scan_bi..caller.blocks.len() {
            let blk = &caller.blocks[bi];
            let start_si = if bi == scan_bi { scan_si } else { 0 };
            for si in start_si..blk.insns.len() {
                if rejected_sites.contains(&(bi, si)) {
                    continue;
                }
                let stmt = &blk.insns[si];
                let IrInsn::Invoke {
                    kind,
                    owner,
                    name,
                    descriptor,
                    args,
                    ..
                } = &stmt.insn
                else {
                    continue;
                };
                if !matches!(
                    kind,
                    DexInvokeKind::Static | DexInvokeKind::Direct | DexInvokeKind::Virtual
                ) {
                    continue;
                }
                if owner == caller_cls && name == caller_name && descriptor == caller_desc {
                    continue;
                }
                if name == "<init>" {
                    let same_class_this_init = caller_name == "<init>"
                        && owner == caller_cls
                        && descriptor != caller_desc
                        && blk.catch_handlers.is_empty()
                        && caller_this_val.is_some()
                        && args.first().copied() == caller_this_val;
                    if !same_class_this_init {
                        continue;
                    }
                }
                let Some(snap) = lookup_callee(callees, owner, name, descriptor) else {
                    continue;
                };
                if only_fresh && !changed && !snap.is_fresh {
                    continue;
                }
                if rejected_targets.get(&snap.id).copied().unwrap_or(0) >= 2 {
                    continue;
                }
                let is_tiny_exempt = is_tiny_exempt_callee(snap);
                if !is_tiny_exempt {
                    if caller_is_merged_group
                        && (snap.eff_insns > MERGED_GROUP_MAX_CALLEE
                            || cur_insns + snap.eff_insns > MERGED_GROUP_MAX_CALLER)
                    {
                        continue;
                    }
                    if !caller_is_merged_group
                        && caller_is_switch_heavy
                        && (snap.eff_insns > SWITCH_HEAVY_MAX_CALLEE
                            || cur_insns + snap.eff_insns > SWITCH_HEAVY_MAX_CALLER)
                    {
                        continue;
                    }
                }
                if snap.is_single_caller_deletable
                    && snap.eff_insns > SMALL_SINGLE_CALLER_LIMIT
                    && initial_insns < LARGE_CALLER_MIN_INSNS
                    && (cur_insns + snap.eff_insns > MEDIUM_SINGLE_CALLER_MAX_CALLER
                        || caller.value_types.len() + snap.method.value_types.len() > 180)
                {
                    continue;
                }
                let is_fast_path = snap.is_single_caller_deletable
                    || (snap.eff_insns <= 2 && snap.method.blocks.len() == 1);
                if !is_fast_path {
                    if rollbacks >= max_rollbacks {
                        continue;
                    }
                    if round >= 1 && !snap.is_fresh && cur_insns > 80 {
                        continue;
                    }
                    let spec_limit = if snap.total_calls == 2 && !snap.is_kept_root {
                        (snap.eff_insns / 2).min(4)
                    } else if snap.total_calls == 3 && !snap.is_kept_root {
                        (snap.eff_insns / 3).min(2)
                    } else {
                        1
                    };
                    if cur_insns > 60
                        && snap.eff_insns > spec_limit + 2
                        && snap.method.blocks.len() == 1
                    {
                        let (nn, consts) = single_def_facts
                            .get_or_insert_with(|| collect_single_def_facts(caller));
                        if !args.iter().any(|a| consts.contains(a) || nn.contains(a)) {
                            continue;
                        }
                    }
                }
                let effective_max_caller = if is_tiny_exempt {
                    TINY_INLINE_MAX_CALLER_INSNS
                } else {
                    max_caller_insns
                };
                if is_fast_path && cur_insns + snap.eff_insns > effective_max_caller {
                    continue;
                }
                if !is_fast_path && cur_insns > effective_max_caller {
                    continue;
                }
                if *kind == DexInvokeKind::Static
                    && owner != caller_cls
                    && has_impure_clinit.contains(owner)
                    && !snap.triggers_owner_clinit_first
                {
                    let mut creator_ok = false;
                    if caller_is_instance {
                        let mut cur = caller_cls;
                        for _ in 0..16 {
                            let Some(parent) = unique_creator.get(cur) else {
                                break;
                            };
                            if parent == owner {
                                creator_ok = true;
                                break;
                            }
                            cur = parent.as_str();
                        }
                    }
                    if !creator_ok {
                        continue;
                    }
                }
                if *kind != DexInvokeKind::Static {
                    if *kind == DexInvokeKind::Virtual && !snap.is_monomorphic {
                        continue;
                    }
                    let recv_ok = snap.derefs_this_first
                        || args.first().is_some_and(|r| {
                            single_def_facts
                                .get_or_insert_with(|| collect_single_def_facts(caller))
                                .0
                                .contains(r)
                        });
                    if !recv_ok {
                        continue;
                    }
                }
                if !callee_accessible_from(snap, caller_cls, access_info, ext) {
                    continue;
                }
                target_site = Some((bi, si));
                break 'search;
            }
        }

        let Some((bi, si)) = target_site else {
            break;
        };

        let stmt_clone = caller.blocks[bi].insns[si].clone();
        let IrInsn::Invoke {
            dst: call_dst,
            owner,
            name,
            descriptor,
            args: call_args,
            ..
        } = stmt_clone.insn
        else {
            unreachable!();
        };
        let snap = lookup_callee(callees, &owner, &name, &descriptor).unwrap();
        let snap_id = snap.id;
        let is_fast_path = snap.is_single_caller_deletable
            || (snap.eff_insns <= 2 && snap.method.blocks.len() == 1);

        if is_fast_path {
            splice_callee(
                caller_cls,
                caller_name,
                caller_desc,
                caller,
                bi,
                si,
                stmt_clone.line,
                call_dst,
                &call_args,
                snap,
            );
            cur_insns = count_effective_insns(caller);
            caller.keep_flags |= snap.method.keep_flags & KeepFlags::ART_METHOD_FLAGS;
            changed = true;
            fast_n += 1;
            single_def_facts = None;
            scan_bi = 0;
            scan_si = 0;
            if snap.is_single_caller_deletable {
                consumed_single.push((owner, name, descriptor));
            }
        } else {
            let pre_insns = cur_insns;
            let limit = if snap.is_single_caller_deletable {
                snap.eff_insns + 4
            } else if snap.total_calls == 2 && !snap.is_kept_root {
                (snap.eff_insns / 2).min(4)
            } else if snap.total_calls == 3 && !snap.is_kept_root {
                (snap.eff_insns / 3).min(2)
            } else {
                1
            };
            let saved_blocks = caller.blocks.clone();
            let saved_vtypes = caller.value_types.clone();
            let saved_lines = caller.mapped_lines.clone();

            splice_callee(
                caller_cls,
                caller_name,
                caller_desc,
                caller,
                bi,
                si,
                stmt_clone.line,
                call_dst,
                &call_args,
                snap,
            );
            optimize_single_method_fast(caller_cls, caller, local_opt, ext);
            let post_insns = count_effective_insns(caller);

            let effective_max_caller = if is_tiny_exempt_callee(snap) {
                TINY_INLINE_MAX_CALLER_INSNS
            } else {
                max_caller_insns
            };
            if post_insns > pre_insns + limit || post_insns > effective_max_caller {
                caller.blocks = saved_blocks;
                caller.value_types = saved_vtypes;
                caller.mapped_lines = saved_lines;
                rejected_sites.insert((bi, si));
                *rejected_targets.entry(snap_id).or_insert(0) += 1;
                scan_bi = bi;
                scan_si = si + 1;
                rollbacks += 1;
            } else {
                cur_insns = post_insns;
                caller.keep_flags |= snap.method.keep_flags & KeepFlags::ART_METHOD_FLAGS;
                changed = true;
                slow_ok_n += 1;
                single_def_facts = None;
                rejected_sites.clear();
                scan_bi = 0;
                scan_si = 0;
                if snap.is_single_caller_deletable {
                    consumed_single.push((owner, name, descriptor));
                }
            }
        }
    }

    if changed {
        optimize_single_method_fast(caller_cls, caller, local_opt, ext);
    }

    (changed, consumed_single, fast_n, slow_ok_n, rollbacks)
}

#[allow(clippy::too_many_arguments)]
fn splice_callee(
    caller_cls: &str,
    caller_name: &str,
    caller_desc: &str,
    caller: &mut IrMethod,
    bi: usize,
    si: usize,
    call_line: Option<u32>,
    call_dst: Option<ValueId>,
    call_args: &[ValueId],
    callee: &CalleeSnapshot,
) {
    let val_base = caller.value_types.len() as u32;
    caller.value_types.extend(callee.method.value_types.iter().cloned());

    let remap_val = |v: ValueId| ValueId(v.0 + val_base);

    // Map callee Param `slot_offset` -> `call_args[arg_idx]`.
    let mut slot_to_arg: FxHashMap<u16, ValueId> = FxHashMap::default();
    let mut slot = 0u16;
    let mut arg_idx = 0usize;
    if (callee.method.access_flags & ACC_STATIC) == 0 {
        if let Some(&a) = call_args.get(arg_idx) {
            slot_to_arg.insert(slot, a);
        }
        slot += 1;
        arg_idx += 1;
    }
    if let Some((param_descs, _)) = parse_method_descriptor(&callee.method.descriptor) {
        for p in param_descs {
            if let Some(&a) = call_args.get(arg_idx) {
                slot_to_arg.insert(slot, a);
            }
            slot += if matches!(p, "J" | "D") { 2 } else { 1 };
            arg_idx += 1;
        }
    }

    // Build suffix frames representing the call site inside caller.
    let call_suffix: Vec<InlineFrame> = if let Some(cln) = call_line
        && let Some(existing) = caller
            .mapped_lines
            .iter()
            .find(|r| r.mapped_start <= cln && cln <= r.mapped_end)
    {
        existing.frames.clone()
    } else {
        vec![InlineFrame {
            orig_class: caller_cls.to_owned(),
            orig_method: caller_name.to_owned(),
            orig_descriptor: caller_desc.to_owned(),
            orig_line: call_line.unwrap_or(0),
            synthesized: caller.keep_flags.contains(KeepFlags::SYNTHESIZED),
        }]
    };

    let mut next_mapped_line = caller.max_line() + 1;
    let mut line_cache: FxHashMap<u32, u32> = FxHashMap::default();

    let mut alloc_mapped_line = |callee_line: Option<u32>, caller_ranges: &mut Vec<MappedLineRange>| -> u32 {
        let key = callee_line.unwrap_or(0);
        if let Some(&ml) = line_cache.get(&key) {
            return ml;
        }
        let ml = next_mapped_line;
        next_mapped_line += 1;
        line_cache.insert(key, ml);

        let prefix: Vec<InlineFrame> = if let Some(cl) = callee_line
            && let Some(inner_range) = callee
                .method
                .mapped_lines
                .iter()
                .find(|r| r.mapped_start <= cl && cl <= r.mapped_end)
        {
            inner_range.frames.clone()
        } else {
            vec![InlineFrame {
                orig_class: callee.owner_cls.clone(),
                orig_method: callee.method.name.clone(),
                orig_descriptor: callee.method.descriptor.clone(),
                orig_line: key,
                synthesized: callee.method.keep_flags.contains(KeepFlags::SYNTHESIZED),
            }]
        };
        let mut frames = prefix;
        frames.extend(call_suffix.iter().cloned());
        caller_ranges.push(MappedLineRange {
            mapped_start: ml,
            mapped_end: ml,
            frames,
            outline_callsite: None,
        });
        ml
    };

    // Split caller block `bi` into pre + callee blocks + post block.
    let block_base = caller.blocks.len() as u32;
    let mut bb_remap: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for (ci, cblk) in callee.method.blocks.iter().enumerate() {
        bb_remap.insert(cblk.id, BlockId(block_base + ci as u32));
    }
    let post_bb = BlockId(block_base + callee.method.blocks.len() as u32);
    let callee_entry_bb = bb_remap[&callee.method.blocks[0].id];

    let caller_handlers = caller.blocks[bi].catch_handlers.clone();
    let post_insns = caller.blocks[bi].insns.split_off(si + 1);
    caller.blocks[bi].insns.pop(); // remove the Invoke itself
    let orig_term = std::mem::replace(
        &mut caller.blocks[bi].terminator,
        Terminator::Goto(callee_entry_bb),
    );

    let mut caller_mapped_ranges = std::mem::take(&mut caller.mapped_lines);
    let mut cloned_blocks = Vec::with_capacity(callee.method.blocks.len() + 1);

    for cblk in &callee.method.blocks {
        let mut insns = Vec::with_capacity(cblk.insns.len() + 1);
        for stmt in &cblk.insns {
            match &stmt.insn {
                IrInsn::Param {
                    dst,
                    slot_offset,
                    ty,
                } => {
                    if let Some(&arg_v) = slot_to_arg.get(slot_offset) {
                        insns.push(Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: remap_val(*dst),
                                src: arg_v,
                                kind: ty.reg_kind(),
                            },
                        });
                    }
                }
                other => {
                    let mut cloned = other.clone();
                    if let Some(d) = super::insn_def_mut_helper(&mut cloned) {
                        *d = remap_val(*d);
                    }
                    visit_insn_uses_mut(&mut cloned, |v| *v = remap_val(*v));
                    let ml = alloc_mapped_line(stmt.line, &mut caller_mapped_ranges);
                    insns.push(Stmt {
                        line: Some(ml),
                        insn: cloned,
                    });
                }
            }
        }

        let term = match &cblk.terminator {
            Terminator::Return(val_opt, rline) => {
                let ml = alloc_mapped_line(*rline, &mut caller_mapped_ranges);
                if let (Some(cdst), Some(rv)) = (call_dst, val_opt) {
                    let kind = caller.value_types[cdst.0 as usize].reg_kind();
                    insns.push(Stmt {
                        line: Some(ml),
                        insn: IrInsn::Copy {
                            dst: cdst,
                            src: remap_val(*rv),
                            kind,
                        },
                    });
                }
                Terminator::Goto(post_bb)
            }
            other => {
                let mut t = other.clone();
                visit_term_uses_mut(&mut t, |v| *v = remap_val(*v));
                rewrite_block_targets(&mut t, &bb_remap);
                let new_ml = match &t {
                    Terminator::Throw(_, l)
                    | Terminator::IfZero { line: l, .. }
                    | Terminator::IfCmp { line: l, .. }
                    | Terminator::Switch { line: l, .. } => {
                        Some(alloc_mapped_line(*l, &mut caller_mapped_ranges))
                    }
                    _ => None,
                };
                if let Some(ml) = new_ml {
                    set_term_line(&mut t, Some(ml));
                }
                t
            }
        };

        let mut handlers: Vec<_> = cblk
            .catch_handlers
            .iter()
            .map(|ch| {
                let mut ch2 = ch.clone();
                if let Some(&tb) = bb_remap.get(&ch2.target_bb) {
                    ch2.target_bb = tb;
                }
                ch2
            })
            .collect();
        handlers.extend(caller_handlers.iter().cloned());

        cloned_blocks.push(BasicBlock {
            id: bb_remap[&cblk.id],
            insns,
            terminator: term,
            catch_handlers: handlers,
        });
    }

    cloned_blocks.push(BasicBlock {
        id: post_bb,
        insns: post_insns,
        terminator: orig_term,
        catch_handlers: caller_handlers,
    });

    caller.blocks.extend(cloned_blocks);
    caller.mapped_lines = caller_mapped_ranges;
}

fn set_term_line(term: &mut Terminator, line: Option<u32>) {
    match term {
        Terminator::Return(_, l)
        | Terminator::Throw(_, l)
        | Terminator::IfZero { line: l, .. }
        | Terminator::IfCmp { line: l, .. }
        | Terminator::Switch { line: l, .. } => *l = line,
        Terminator::Goto(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{IrClass, IrType};

    #[test]
    fn inlines_single_caller_lambda_target_despite_enclosing_impure_clinit() {
        // OwnerKt has an impure <clinit> (e.g. an opaque Invoke), instantiates MyLambda once,
        // and defines private/public static $lambda$0()I.
        let mut owner = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/OwnerKt".to_owned(),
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
                IrMethod {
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
                        insns: vec![Stmt {
                            line: Some(1),
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Static,
                                owner: "java/lang/System".to_owned(),
                                name: "gc".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: Vec::new(),
                            },
                        }],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: Vec::new(),
                    ins_size: 0,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "run$lambda$0".to_owned(),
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
                        insns: vec![IrInsn::ConstInt {
                            dst: ValueId(0),
                            value: 42,
                        }]
                        .into_iter()
                        .map(|insn| Stmt {
                            line: Some(10),
                            insn,
                        })
                        .collect(),
                        terminator: Terminator::Return(Some(ValueId(0)), Some(11)),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Int],
                    ins_size: 0,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "make".to_owned(),
                    descriptor: "()Lapp/MyLambda;".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![Stmt {
                            line: Some(20),
                            insn: IrInsn::NewInstance {
                                dst: ValueId(0),
                                class_desc: "Lapp/MyLambda;".to_owned(),
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(0)), Some(21)),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lapp/MyLambda;".to_owned())],
                    ins_size: 0,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "otherStatic".to_owned(),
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
                            line: Some(30),
                            insn: IrInsn::ConstInt {
                                dst: ValueId(0),
                                value: 9,
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(0)), Some(31)),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Int],
                    ins_size: 0,
                },
            ],
        };
        let _ = &mut owner;

        let lambda = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/MyLambda".to_owned(),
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
                access_flags: ACC_PUBLIC,
                name: "invoke".to_owned(),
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
                            line: Some(40),
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lapp/MyLambda;".to_owned()),
                            },
                        },
                        Stmt {
                            line: Some(41),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Static,
                                owner: "app/OwnerKt".to_owned(),
                                name: "run$lambda$0".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: Vec::new(),
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), Some(42)),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lapp/MyLambda;".to_owned()), IrType::Int],
                ins_size: 1,
            }],
        };

        // Unrelated third-party class NOT created by OwnerKt must NOT inline OwnerKt.otherStatic()
        // when OwnerKt has an impure <clinit>.
        let unrelated = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/Unrelated".to_owned(),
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
                access_flags: ACC_PUBLIC,
                name: "call".to_owned(),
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
                            line: Some(50),
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lapp/Unrelated;".to_owned()),
                            },
                        },
                        Stmt {
                            line: Some(51),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Static,
                                owner: "app/OwnerKt".to_owned(),
                                name: "otherStatic".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: Vec::new(),
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), Some(52)),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lapp/Unrelated;".to_owned()), IrType::Int],
                ins_size: 1,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![owner, lambda, unrelated],
        };
        inline_program(&mut prog, &ExternalHierarchy::default(), &FxHashSet::default());

        let lambda_invoke = &prog.classes[1].methods[0];
        assert!(
            !lambda_invoke.blocks.iter().any(|b| {
                b.insns.iter().any(|s| {
                    matches!(s.insn, IrInsn::Invoke { ref name, .. } if name == "run$lambda$0")
                })
            }),
            "MyLambda.invoke must inline OwnerKt.run$lambda$0 despite impure <clinit>"
        );
        assert!(lambda_invoke.blocks.iter().any(|b| {
            b.insns
                .iter()
                .any(|s| matches!(s.insn, IrInsn::ConstInt { value: 42, .. }))
        }));

        let unrelated_call = &prog.classes[2].methods[0];
        assert!(
            unrelated_call.blocks.iter().any(|b| {
                b.insns.iter().any(|s| {
                    matches!(s.insn, IrInsn::Invoke { ref name, .. } if name == "otherStatic")
                })
            }),
            "Unrelated.call must NOT bypass OwnerKt impure <clinit> guard"
        );
    }

    #[test]
    fn inlines_nested_lambda_via_transitive_unique_creator() {
        // OwnerKt -> creates L1 -> creates L2 -> calls OwnerKt.nested$lambda$0 despite OwnerKt impure <clinit>.
        let owner = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/OwnerKt".to_owned(),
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
                IrMethod {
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
                        insns: vec![Stmt {
                            line: Some(1),
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Static,
                                owner: "java/lang/System".to_owned(),
                                name: "gc".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: Vec::new(),
                            },
                        }],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: Vec::new(),
                    ins_size: 0,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "nested$lambda$0".to_owned(),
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
                                value: 99,
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(0)), Some(11)),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Int],
                    ins_size: 0,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "make1".to_owned(),
                    descriptor: "()Lapp/L1;".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![Stmt {
                            line: Some(20),
                            insn: IrInsn::NewInstance {
                                dst: ValueId(0),
                                class_desc: "Lapp/L1;".to_owned(),
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(0)), Some(21)),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lapp/L1;".to_owned())],
                    ins_size: 0,
                },
            ],
        };

        let l1 = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/L1".to_owned(),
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
                access_flags: ACC_PUBLIC,
                name: "make2".to_owned(),
                descriptor: "()Lapp/L2;".to_owned(),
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
                            line: Some(30),
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lapp/L1;".to_owned()),
                            },
                        },
                        Stmt {
                            line: Some(31),
                            insn: IrInsn::NewInstance {
                                dst: ValueId(1),
                                class_desc: "Lapp/L2;".to_owned(),
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), Some(32)),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lapp/L1;".to_owned()), IrType::Ref("Lapp/L2;".to_owned())],
                ins_size: 1,
            }],
        };

        let l2 = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/L2".to_owned(),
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
                access_flags: ACC_PUBLIC,
                name: "invoke".to_owned(),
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
                            line: Some(40),
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lapp/L2;".to_owned()),
                            },
                        },
                        Stmt {
                            line: Some(41),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Static,
                                owner: "app/OwnerKt".to_owned(),
                                name: "nested$lambda$0".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: Vec::new(),
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), Some(42)),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lapp/L2;".to_owned()), IrType::Int],
                ins_size: 1,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![owner, l1, l2],
        };
        inline_program(&mut prog, &ExternalHierarchy::default(), &FxHashSet::default());

        let l2_invoke = &prog.classes[2].methods[0];
        assert!(
            !l2_invoke.blocks.iter().any(|b| {
                b.insns.iter().any(|s| {
                    matches!(s.insn, IrInsn::Invoke { ref name, .. } if name == "nested$lambda$0")
                })
            }),
            "L2 must inline OwnerKt.nested$lambda$0 via transitive unique_creator"
        );
        assert!(l2_invoke.blocks.iter().any(|b| {
            b.insns
                .iter()
                .any(|s| matches!(s.insn, IrInsn::ConstInt { value: 99, .. }))
        }));
    }

    #[test]
    fn multi_hop_single_caller_chain_deletes_intermediates() {
        let mk_static_invoker = |name: &str, target: &str| IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: name.to_owned(),
            descriptor: "()I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: if name == "entry" {
                KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT
            } else {
                KeepFlags::REACHABLE
            },
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: vec![Stmt {
                    line: Some(10),
                    insn: IrInsn::Invoke {
                        dst: Some(ValueId(0)),
                        kind: DexInvokeKind::Static,
                        owner: "p/Chain".to_owned(),
                        name: target.to_owned(),
                        descriptor: "()I".to_owned(),
                        args: Vec::new(),
                    },
                }],
                terminator: Terminator::Return(Some(ValueId(0)), Some(10)),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int],
            ins_size: 0,
        };
        let leaf = IrMethod {
            access_flags: ACC_PRIVATE | ACC_STATIC,
            name: "leafC".to_owned(),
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
                    line: Some(30),
                    insn: IrInsn::ConstInt {
                        dst: ValueId(0),
                        value: 123,
                    },
                }],
                terminator: Terminator::Return(Some(ValueId(0)), Some(30)),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int],
            ins_size: 0,
        };
        let mut prog = IrProgram {
            classes: vec![IrClass {
                access_flags: ACC_PUBLIC,
                name: "p/Chain".to_owned(),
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
                    mk_static_invoker("entry", "hopB"),
                    mk_static_invoker("hopB", "leafC"),
                    leaf,
                ],
            }],
        };

        inline_program(&mut prog, &ExternalHierarchy::default(), &FxHashSet::default());

        let ms = &prog.classes[0].methods;
        assert_eq!(ms.len(), 1, "both single-caller hopB and leafC must be deleted: {:?}", ms.iter().map(|m| &m.name).collect::<Vec<_>>());
        assert_eq!(ms[0].name, "entry");
        assert!(ms[0].blocks[0]
            .insns
            .iter()
            .any(|s| matches!(s.insn, IrInsn::ConstInt { value: 123, .. })));
    }

    #[test]
    fn multi_caller_post_inline_opt_accepts_fold_and_rolls_back_bloat() {
        use crate::ir::CmpCond;

        // `callee(I)I` (10 effective insns, 3 callers -> THREE_CALLER_LIMIT=10, limit=2 in R0 / 4 in R1):
        let mut true_insns = Vec::new();
        let mut vtypes = vec![IrType::Int]; // ValueId(0) = param flag
        let mut prev = ValueId(0);
        for i in 1..=9u32 {
            vtypes.push(IrType::Int);
            true_insns.push(Stmt {
                line: None,
                insn: IrInsn::Invoke {
                    dst: Some(ValueId(i)),
                    kind: DexInvokeKind::Static,
                    owner: "p/Ext".to_owned(),
                    name: "sink".to_owned(),
                    descriptor: "(I)I".to_owned(),
                    args: vec![prev],
                },
            });
            prev = ValueId(i);
        }
        let fold_val = ValueId(10);
        vtypes.push(IrType::Int);

        let callee = IrMethod {
            access_flags: ACC_PRIVATE | ACC_STATIC,
            name: "choose".to_owned(),
            descriptor: "(I)I".to_owned(),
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
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Int,
                        },
                    }],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Ne,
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
                    insns: true_insns,
                    terminator: Terminator::Return(Some(prev), None),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: fold_val,
                            value: 77,
                        },
                    }],
                    terminator: Terminator::Return(Some(fold_val), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vtypes,
            ins_size: 1,
        };

        let const_caller = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "callConst".to_owned(),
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
                        insn: IrInsn::ConstInt {
                            dst: ValueId(0),
                            value: 0,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(1)),
                            kind: DexInvokeKind::Static,
                            owner: "p/Test".to_owned(),
                            name: "choose".to_owned(),
                            descriptor: "(I)I".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(1)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int, IrType::Int],
            ins_size: 0,
        };

        let dyn_caller = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "callDyn".to_owned(),
            descriptor: "(I)I".to_owned(),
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
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(1)),
                            kind: DexInvokeKind::Static,
                            owner: "p/Test".to_owned(),
                            name: "choose".to_owned(),
                            descriptor: "(I)I".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(1)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int, IrType::Int],
            ins_size: 1,
        };

        let dyn_caller2 = IrMethod {
            name: "callDyn2".to_owned(),
            ..dyn_caller.clone()
        };

        let mut prog = IrProgram {
            classes: vec![IrClass {
                access_flags: ACC_PUBLIC,
                name: "p/Test".to_owned(),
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
                methods: vec![const_caller, dyn_caller, dyn_caller2, callee],
            }],
        };

        inline_program(&mut prog, &ExternalHierarchy::default(), &FxHashSet::default());

        let m_const = prog.classes[0].methods.iter().find(|m| m.name == "callConst").unwrap();
        let m_dyn = prog.classes[0].methods.iter().find(|m| m.name == "callDyn").unwrap();
        let m_dyn2 = prog.classes[0].methods.iter().find(|m| m.name == "callDyn2").unwrap();
        assert!(
            !m_const.blocks.iter().flat_map(|b| &b.insns).any(|s| matches!(s.insn, IrInsn::Invoke { .. })),
            "constant-folded callConst must accept inline and prune dead sink calls"
        );
        assert!(
            m_const.blocks.iter().flat_map(|b| &b.insns).any(|s| matches!(s.insn, IrInsn::ConstInt { value: 77, .. })),
            "callConst must fold directly to 77"
        );
        assert!(
            m_dyn.blocks.iter().flat_map(|b| &b.insns).any(|s| matches!(s.insn, IrInsn::Invoke { ref name, .. } if name == "choose")),
            "non-folding callDyn must roll back bloated multi-caller inline"
        );
        assert!(
            m_dyn2.blocks.iter().flat_map(|b| &b.insns).any(|s| matches!(s.insn, IrInsn::Invoke { ref name, .. } if name == "choose")),
            "non-folding callDyn2 must roll back bloated multi-caller inline"
        );
    }

    #[test]
    fn inlines_same_class_this_init_delegation_only() {
        let delegated_init = IrMethod {
            access_flags: ACC_PUBLIC,
            name: "<init>".to_owned(),
            descriptor: "(I)V".to_owned(),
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
                            ty: IrType::Ref("Lp/Box;".to_owned()),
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
                            owner: "p/Box".to_owned(),
                            name: "x".to_owned(),
                            descriptor: "I".to_owned(),
                            kind: crate::ir::RegKind::Prim32,
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Ref("Lp/Box;".to_owned()), IrType::Int],
            ins_size: 2,
        };
        let zero_init = IrMethod {
            access_flags: ACC_PUBLIC,
            name: "<init>".to_owned(),
            descriptor: "()V".to_owned(),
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
                            ty: IrType::Ref("Lp/Box;".to_owned()),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 7,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "p/Box".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "(I)V".to_owned(),
                            args: vec![ValueId(0), ValueId(1)],
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Ref("Lp/Box;".to_owned()), IrType::Int],
            ins_size: 1,
        };
        // Non-init method creating new p/Box (via direct call to kept `()V` or non-same-class)
        // must NOT inline `<init>`.
        let small_kept_init = IrMethod {
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            descriptor: "(J)V".to_owned(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Ref("Lp/Box;".to_owned()),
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
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Ref("Lp/Box;".to_owned()), IrType::Long],
            ins_size: 3,
            ..delegated_init.clone()
        };
        let factory = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "make".to_owned(),
            descriptor: "()Lp/Box;".to_owned(),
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
                        insn: IrInsn::NewInstance {
                            dst: ValueId(0),
                            class_desc: "Lp/Box;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstLong {
                            dst: ValueId(1),
                            value: 1,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "p/Box".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "(J)V".to_owned(),
                            args: vec![ValueId(0), ValueId(1)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(0)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Ref("Lp/Box;".to_owned()), IrType::Long],
            ins_size: 0,
        };

        let mut prog = IrProgram {
            classes: vec![IrClass {
                access_flags: ACC_PUBLIC,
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
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                fields: Vec::new(),
                methods: vec![zero_init, delegated_init, small_kept_init, factory],
            }],
        };

        inline_program(&mut prog, &ExternalHierarchy::default(), &FxHashSet::default());

        let box_zero = prog.classes[0]
            .methods
            .iter()
            .find(|m| m.name == "<init>" && m.descriptor == "()V")
            .unwrap();
        assert!(
            box_zero
                .blocks
                .iter()
                .flat_map(|b| &b.insns)
                .any(|s| matches!(s.insn, IrInsn::PutField { ref name, .. } if name == "x")),
            "this(7) delegation must inline into Box.<init>()V"
        );
        assert!(
            prog.classes[0]
                .methods
                .iter()
                .all(|m| !(m.name == "<init>" && m.descriptor == "(I)V")),
            "single-caller delegated Box.<init>(I)V must be deleted"
        );
        let mk = prog.classes[0].methods.iter().find(|m| m.name == "make").unwrap();
        assert!(
            mk.blocks.iter().flat_map(|b| &b.insns).any(|s| matches!(s.insn, IrInsn::Invoke { ref name, .. } if name == "<init>")),
            "non-init factory must NOT inline Box.<init>(J)V"
        );
    }

    #[test]
    fn inlines_tiny_single_caller_into_huge_or_merged_caller() {
        let mk_class = |name: &str, methods: Vec<IrMethod>| IrClass {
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
            methods,
        };
        let tiny_single = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "tinyGetter".to_owned(),
            descriptor: "(I)I".to_owned(),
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
                            ty: IrType::Int,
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
                        insn: IrInsn::Binary {
                            dst: ValueId(2),
                            op: crate::ir::BinOp::Add,
                            kind: crate::ir::PrimKind::Int,
                            lhs: ValueId(0),
                            rhs: ValueId(1),
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(2)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int, IrType::Int, IrType::Int],
            ins_size: 1,
        };

        // Also a 15-insn impure single-caller that MUST remain un-inlined in a merged group caller (> 12).
        let mut medium_insns = Vec::with_capacity(16);
        medium_insns.push(Stmt {
            line: None,
            insn: IrInsn::ConstInt {
                dst: ValueId(0),
                value: 1,
            },
        });
        for i in 1..=15u32 {
            medium_insns.push(Stmt {
                line: None,
                insn: IrInsn::PutStatic {
                    src: ValueId(0),
                    owner: "p/UnknownExt".to_owned(),
                    name: format!("s{i}"),
                    descriptor: "I".to_owned(),
                    kind: crate::ir::RegKind::Prim32,
                },
            });
        }
        let medium_single = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "mediumHelper".to_owned(),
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
                insns: medium_insns,
                terminator: Terminator::Return(Some(ValueId(0)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int],
            ins_size: 0,
        };

        let mut helper_cls = mk_class("p/Helpers", Vec::new());
        helper_cls.methods = vec![tiny_single, medium_single];

        // 1. Huge Compose-like caller > HARD_MAX_CALLER_INSNS (6000) calling tinyGetter.
        let mut huge_insns = Vec::with_capacity(6102);
        let huge_vtypes = vec![IrType::Int; 6101];
        for i in 0..6100u32 {
            huge_insns.push(Stmt {
                line: None,
                insn: IrInsn::ConstInt {
                    dst: ValueId(i),
                    value: i as i32,
                },
            });
        }
        huge_insns.push(Stmt {
            line: Some(10),
            insn: IrInsn::Invoke {
                dst: Some(ValueId(6100)),
                kind: DexInvokeKind::Static,
                owner: "p/Helpers".to_owned(),
                name: "tinyGetter".to_owned(),
                descriptor: "(I)I".to_owned(),
                args: vec![ValueId(0)],
            },
        });
        let huge_method = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "hugeCompose".to_owned(),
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
                insns: huge_insns,
                terminator: Terminator::Return(Some(ValueId(6100)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: huge_vtypes,
            ins_size: 0,
        };
        let mut huge_cls = mk_class("p/Huge", vec![huge_method]);
        huge_cls.keep_flags = KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT;

        // 2. Merged group caller (> 350 insns) calling ultra-tiny 2-insn wrapper AND 15-insn mediumHelper.
        let mut ultra_tiny = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "ultraWrap".to_owned(),
            descriptor: "(I)I".to_owned(),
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
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 3,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: ValueId(2),
                            op: crate::ir::BinOp::Add,
                            kind: crate::ir::PrimKind::Int,
                            lhs: ValueId(0),
                            rhs: ValueId(1),
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(2)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int; 3],
            ins_size: 1,
        };
        ultra_tiny.access_flags = ACC_PUBLIC | ACC_STATIC;
        helper_cls.methods.push(ultra_tiny);

        let mut merged_insns: Vec<Stmt> = (0..360u32)
            .map(|i| Stmt {
                line: None,
                insn: IrInsn::ConstInt {
                    dst: ValueId(i),
                    value: i as i32,
                },
            })
            .collect();
        merged_insns.push(Stmt {
            line: Some(20),
            insn: IrInsn::Invoke {
                dst: Some(ValueId(360)),
                kind: DexInvokeKind::Static,
                owner: "p/Helpers".to_owned(),
                name: "ultraWrap".to_owned(),
                descriptor: "(I)I".to_owned(),
                args: vec![ValueId(0)],
            },
        });
        merged_insns.push(Stmt {
            line: Some(21),
            insn: IrInsn::Invoke {
                dst: Some(ValueId(361)),
                kind: DexInvokeKind::Static,
                owner: "p/Helpers".to_owned(),
                name: "mediumHelper".to_owned(),
                descriptor: "()I".to_owned(),
                args: vec![],
            },
        });
        let merged_method = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "dispatch".to_owned(),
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
                insns: merged_insns,
                terminator: Terminator::Return(Some(ValueId(361)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int; 362],
            ins_size: 0,
        };
        let mut merged_cls = mk_class("p/$r8x$HorizGroup$0", vec![merged_method]);
        merged_cls.keep_flags = KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT;

        let mut prog = IrProgram {
            classes: vec![helper_cls, huge_cls, merged_cls],
        };
        inline_program(&mut prog, &ExternalHierarchy::default(), &FxHashSet::default());

        let huge_out = &prog.classes[1].methods[0];
        assert!(
            !huge_out.blocks.iter().flat_map(|b| &b.insns).any(
                |s| matches!(&s.insn, IrInsn::Invoke { name, .. } if name == "tinyGetter")
            ),
            "tinyGetter (1 caller, <=10 insns) must inline into >6000 insn caller"
        );
        let merged_out = &prog.classes[2].methods[0];
        assert!(
            !merged_out.blocks.iter().flat_map(|b| &b.insns).any(
                |s| matches!(&s.insn, IrInsn::Invoke { name, .. } if name == "ultraWrap")
            ),
            "ultraWrap (<=3 insns) must inline into merged group caller >350 insns"
        );
        assert!(
            merged_out.blocks.iter().flat_map(|b| &b.insns).any(
                |s| matches!(&s.insn, IrInsn::Invoke { name, .. } if name == "mediumHelper")
            ),
            "15-insn mediumHelper must remain un-inlined inside merged group caller"
        );
    }

    #[test]
    fn inlines_static_callee_that_triggers_owner_clinit_first_into_any_caller() {
        let mk_class = |flags: u16, name: &str, methods: Vec<IrMethod>| IrClass {
            access_flags: flags,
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
            fields: vec![crate::ir::IrField {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "VAL".to_owned(),
                descriptor: "I".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods,
        };

        let mut owner = mk_class(
            ACC_PUBLIC,
            "p/ImpureOwner",
            vec![
                IrMethod {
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
                        insns: vec![Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Static,
                                owner: "java/lang/System".to_owned(),
                                name: "gc".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: Vec::new(),
                            },
                        }],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: Vec::new(),
                    ins_size: 0,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "getVal".to_owned(),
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
                            line: Some(1),
                            insn: IrInsn::GetStatic {
                                dst: ValueId(0),
                                owner: "p/ImpureOwner".to_owned(),
                                name: "VAL".to_owned(),
                                descriptor: "I".to_owned(),
                                kind: crate::ir::RegKind::Prim32,
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(0)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Int],
                    ins_size: 0,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "constOnly".to_owned(),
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
                            line: Some(2),
                            insn: IrInsn::ConstInt {
                                dst: ValueId(0),
                                value: 5,
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(0)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Int],
                    ins_size: 0,
                },
            ],
        );
        owner.keep_flags = KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT;

        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Other".to_owned(),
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
                            line: Some(10),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(0)),
                                kind: DexInvokeKind::Static,
                                owner: "p/ImpureOwner".to_owned(),
                                name: "getVal".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: Vec::new(),
                            },
                        },
                        Stmt {
                            line: Some(11),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Static,
                                owner: "p/ImpureOwner".to_owned(),
                                name: "constOnly".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: Vec::new(),
                            },
                        },
                        Stmt {
                            line: Some(12),
                            insn: IrInsn::Binary {
                                dst: ValueId(2),
                                op: crate::ir::BinOp::Add,
                                kind: crate::ir::PrimKind::Int,
                                lhs: ValueId(0),
                                rhs: ValueId(1),
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(2)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Int, IrType::Int, IrType::Int],
                ins_size: 0,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![owner, caller],
        };
        inline_program(&mut prog, &ExternalHierarchy::default(), &FxHashSet::default());

        let run = &prog.classes[1].methods[0];
        assert!(
            run.blocks[0]
                .insns
                .iter()
                .any(|s| matches!(&s.insn, IrInsn::GetStatic { name, .. } if name == "VAL")),
            "getVal() triggers p/ImpureOwner.<clinit> first so it must inline into p/Other"
        );
        assert!(
            run.blocks[0]
                .insns
                .iter()
                .any(|s| matches!(&s.insn, IrInsn::Invoke { name, .. } if name == "constOnly")),
            "constOnly() does NOT trigger p/ImpureOwner.<clinit> and must NOT inline into p/Other"
        );
    }

    #[test]
    fn inlines_suspend_lambda_with_self_create_into_impure_clinit_owner() {
        let mk_class = |name: &str, methods: Vec<IrMethod>| IrClass {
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
            methods,
        };
        let mut owner = mk_class(
            "p/HostKt",
            vec![
                IrMethod {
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
                        insns: vec![Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Static,
                                owner: "java/lang/System".to_owned(),
                                name: "gc".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: Vec::new(),
                            },
                        }],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: Vec::new(),
                    ins_size: 0,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "helper".to_owned(),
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
                                value: 99,
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(0)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Int],
                    ins_size: 0,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "start".to_owned(),
                    descriptor: "()Lp/HostKt$1;".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(0),
                                class_desc: "Lp/HostKt$1;".to_owned(),
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(0)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lp/HostKt$1;".to_owned())],
                    ins_size: 0,
                },
            ],
        );
        owner.keep_flags = KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT;

        let mut lambda = mk_class(
            "p/HostKt$1",
            vec![
                // Kotlin SuspendLambda.create() instantiates self inside an instance method
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "create".to_owned(),
                    descriptor: "()Ljava/lang/Object;".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(1),
                                class_desc: "Lp/HostKt$1;".to_owned(),
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref("Lp/HostKt$1;".to_owned()),
                        IrType::Ref("Lp/HostKt$1;".to_owned()),
                    ],
                    ins_size: 1,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "invokeSuspend".to_owned(),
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
                        insns: vec![Stmt {
                            line: Some(20),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Static,
                                owner: "p/HostKt".to_owned(),
                                name: "helper".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: Vec::new(),
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lp/HostKt$1;".to_owned()), IrType::Int],
                    ins_size: 1,
                },
            ],
        );
        lambda.keep_flags = KeepFlags::REACHABLE;

        let mut prog = IrProgram {
            classes: vec![owner, lambda],
        };
        inline_program(&mut prog, &ExternalHierarchy::default(), &FxHashSet::default());

        let invoke_suspend = &prog.classes[1].methods[1];
        assert!(
            invoke_suspend.blocks[0]
                .insns
                .iter()
                .any(|s| matches!(s.insn, IrInsn::ConstInt { value: 99, .. })),
            "SuspendLambda with self-instantiating instance create() must keep unique_creator=HostKt and inline helper()"
        );
    }

    #[test]
    fn inlines_and_deletes_non_overridden_superclass_and_subclass_virtuals_safely() {
        let mk_ret_method = |flags: u16, owner_desc: &str, name: &str, ret_val: i32| IrMethod {
            access_flags: flags,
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
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Ref(owner_desc.to_owned()),
                        },
                    },
                    Stmt {
                        line: Some(1),
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: ret_val,
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(1)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Ref(owner_desc.to_owned()), IrType::Int],
            ins_size: 1,
        };

        let mut iface = IrClass {
            access_flags: ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            name: "p/Iface".to_owned(),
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
                name: "ifaceMethod".to_owned(),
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

        let hidden_iface = IrClass {
            access_flags: ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            name: "p/HiddenIface".to_owned(),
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
                name: "exposedViaSub".to_owned(),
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

        let _ = &mut iface;

        let base = IrClass {
            access_flags: ACC_PUBLIC,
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
            fields: Vec::new(),
            methods: vec![
                mk_ret_method(ACC_PUBLIC, "Lp/Base;", "onlyBase", 11),
                mk_ret_method(ACC_PUBLIC, "Lp/Base;", "poly", 22),
                mk_ret_method(ACC_PUBLIC, "Lp/Base;", "inheritedCall", 33),
                mk_ret_method(ACC_PUBLIC, "Lp/Base;", "exposedViaSub", 44),
            ],
        };

        let sub = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Sub".to_owned(),
            super_name: Some("p/Base".to_owned()),
            interfaces: vec!["p/Iface".to_owned(), "p/HiddenIface".to_owned()],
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
                mk_ret_method(ACC_PUBLIC, "Lp/Sub;", "subHelper", 55),
                mk_ret_method(ACC_PUBLIC, "Lp/Sub;", "ifaceMethod", 66),
                mk_ret_method(ACC_PUBLIC, "Lp/Sub;", "poly", 77),
            ],
        };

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
                name: "test".to_owned(),
                descriptor: "(Lp/Base;Lp/Sub;)I".to_owned(),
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
                                ty: IrType::Ref("Lp/Base;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Lp/Sub;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(2),
                                class_desc: "Lp/Base;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(3),
                                class_desc: "Lp/Sub;".to_owned(),
                            },
                        },
                        // 1. Base.onlyBase() -> monomorphic, single caller -> inlined & deleted!
                        Stmt {
                            line: Some(1),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(4)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Base".to_owned(),
                                name: "onlyBase".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(2)],
                            },
                        },
                        // 2. Base.poly() -> overridden by Sub.poly -> NOT inlined, NOT deleted!
                        Stmt {
                            line: Some(2),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(5)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Base".to_owned(),
                                name: "poly".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(2)],
                            },
                        },
                        // 3. Base.inheritedCall() + un-rebound Sub.inheritedCall() -> NOT deleted!
                        Stmt {
                            line: Some(3),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(6)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Base".to_owned(),
                                name: "inheritedCall".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(2)],
                            },
                        },
                        Stmt {
                            line: Some(4),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(7)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Sub".to_owned(),
                                name: "inheritedCall".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(3)],
                            },
                        },
                        // 4. Base.exposedViaSub() -> Sub implements HiddenIface -> NOT deleted!
                        Stmt {
                            line: Some(5),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(8)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Base".to_owned(),
                                name: "exposedViaSub".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(2)],
                            },
                        },
                        // 5. Sub.subHelper() -> non-overriding -> inlined & deleted!
                        Stmt {
                            line: Some(6),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(9)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Sub".to_owned(),
                                name: "subHelper".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(3)],
                            },
                        },
                        // 6. Sub.ifaceMethod() -> implements p/Iface -> NOT deleted!
                        Stmt {
                            line: Some(7),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(10)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Sub".to_owned(),
                                name: "ifaceMethod".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(3)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(4)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/Base;".to_owned()),
                    IrType::Ref("Lp/Sub;".to_owned()),
                    IrType::Ref("Lp/Base;".to_owned()),
                    IrType::Ref("Lp/Sub;".to_owned()),
                    IrType::Int,
                    IrType::Int,
                    IrType::Int,
                    IrType::Int,
                    IrType::Int,
                    IrType::Int,
                    IrType::Int,
                ],
                ins_size: 2,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![iface, hidden_iface, base, sub, caller],
        };
        inline_program(&mut prog, &ExternalHierarchy::default(), &FxHashSet::default());

        let base_out = prog.classes.iter().find(|c| c.name == "p/Base").unwrap();
        let base_names: Vec<&str> = base_out.methods.iter().map(|m| m.name.as_str()).collect();
        assert!(!base_names.contains(&"onlyBase"), "non-overridden Base.onlyBase must be deleted after single-caller inline: {base_names:?}");
        assert!(base_names.contains(&"poly"), "overridden Base.poly must remain: {base_names:?}");
        assert!(base_names.contains(&"inheritedCall"), "descendant-called Base.inheritedCall must remain: {base_names:?}");
        assert!(base_names.contains(&"exposedViaSub"), "HiddenIface-exposed Base.exposedViaSub must remain: {base_names:?}");

        let sub_out = prog.classes.iter().find(|c| c.name == "p/Sub").unwrap();
        let sub_names: Vec<&str> = sub_out.methods.iter().map(|m| m.name.as_str()).collect();
        assert!(!sub_names.contains(&"subHelper"), "non-overriding Sub.subHelper must be deleted after single-caller inline: {sub_names:?}");
        assert!(sub_names.contains(&"ifaceMethod"), "interface-overriding Sub.ifaceMethod must remain: {sub_names:?}");
    }
}
