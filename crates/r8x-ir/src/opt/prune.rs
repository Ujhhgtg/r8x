//! Post-optimization IR reachability pruning (`KEPT_ROOT` -> live classes/fields/methods).

use super::{
    ACC_ABSTRACT, ACC_INTERFACE, ACC_NATIVE, ACC_PRIVATE, ACC_PROTECTED, ACC_PUBLIC, ACC_STATIC,
    ACC_SYNCHRONIZED, build_class_index, count_value_defs, descriptor_to_internal_opt, insn_def,
};
use crate::ir::{
    AnnotationValue, BasicBlock, BlockId, DexInvokeKind, ExternalHierarchy, IrInsn, IrProgram,
    IrType, RawAnnotation, Stmt, Terminator, ValueId, for_each_method_descriptor_type,
};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

struct ProgMemberIndex<'a> {
    cls_map: FxHashMap<&'a str, usize>,
    super_idx: Vec<Option<usize>>,
    iface_idxs: Vec<Vec<usize>>,
    fields: Vec<FxHashMap<(&'a str, &'a str), (usize, Option<usize>)>>,
    methods: Vec<FxHashMap<(&'a str, &'a str), usize>>,
}

impl<'a> ProgMemberIndex<'a> {
    fn build(program: &'a IrProgram) -> Self {
        let cls_map = build_class_index(program);
        let super_idx: Vec<Option<usize>> = program
            .classes
            .iter()
            .map(|cls| {
                cls.super_name
                    .as_deref()
                    .and_then(|s| cls_map.get(s).copied())
            })
            .collect();
        let iface_idxs: Vec<Vec<usize>> = program
            .classes
            .iter()
            .map(|cls| {
                cls.interfaces
                    .iter()
                    .filter_map(|i| cls_map.get(i.as_str()).copied())
                    .collect()
            })
            .collect();
        let (fields, methods): (Vec<_>, Vec<_>) = program
            .classes
            .par_iter()
            .map(|cls| {
                let mut f_map: FxHashMap<(&'a str, &'a str), (usize, Option<usize>)> =
                    FxHashMap::with_capacity_and_hasher(cls.fields.len(), Default::default());
                for (fi, f) in cls.fields.iter().enumerate() {
                    let key = (f.name.as_str(), f.descriptor.as_str());
                    f_map
                        .entry(key)
                        .and_modify(|e| {
                            if e.1.is_none() {
                                e.1 = Some(fi);
                            }
                        })
                        .or_insert((fi, None));
                }
                let mut m_map: FxHashMap<(&'a str, &'a str), usize> =
                    FxHashMap::with_capacity_and_hasher(cls.methods.len(), Default::default());
                for (mi, m) in cls.methods.iter().enumerate() {
                    m_map.insert((m.name.as_str(), m.descriptor.as_str()), mi);
                }
                (f_map, m_map)
            })
            .unzip();
        Self {
            cls_map,
            super_idx,
            iface_idxs,
            fields,
            methods,
        }
    }
}

/// Prune classes, fields, and methods that became unreachable after optimization/inlining/merging.
pub fn prune_dead_ir(program: &mut IrProgram, ext: &ExternalHierarchy) {
    prune_dead_ir_with_pure_clinits(program, ext, &FxHashSet::default());
}

/// Prune unreachable classes/members and write-only static/instance fields whose stores have no
/// observable `<clinit>` or null-check side effects.
pub fn prune_dead_ir_with_pure_clinits(
    program: &mut IrProgram,
    ext: &ExternalHierarchy,
    pure_clinits: &FxHashSet<String>,
) {
    let n = program.classes.len();
    let idx = ProgMemberIndex::build(program);
    let cls_map = &idx.cls_map;

    let mut subtypes: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, cls) in program.classes.iter().enumerate() {
        if let Some(sup) = &cls.super_name
            && let Some(&si) = cls_map.get(sup.as_str())
        {
            subtypes[si].push(idx);
        }
        for iface in &cls.interfaces {
            if let Some(&ii) = cls_map.get(iface.as_str()) {
                subtypes[ii].push(idx);
            }
        }
    }

    let mut reachable_cls = vec![false; n];
    let mut instantiated_cls = vec![false; n];
    let mut triggered_clinit = vec![false; n];
    let mut live_fields: Vec<Vec<bool>> = program
        .classes
        .iter()
        .map(|c| vec![false; c.fields.len()])
        .collect();
    let mut live_methods: Vec<Vec<bool>> = program
        .classes
        .iter()
        .map(|c| vec![false; c.methods.len()])
        .collect();
    let mut stub_methods: Vec<Vec<bool>> = program
        .classes
        .iter()
        .map(|c| vec![false; c.methods.len()])
        .collect();

    let mut cls_queue = VecDeque::new();
    let mut inst_queue = VecDeque::new();
    let mut field_queue: VecDeque<(usize, usize)> = VecDeque::new();
    let mut method_queue: VecDeque<(usize, usize)> = VecDeque::new();
    let mut active_selectors: FxHashMap<usize, Vec<(String, String)>> = FxHashMap::default();
    let mut seen_selectors: FxHashSet<(usize, String, String)> = FxHashSet::default();
    let mut active_prog_abstract: FxHashMap<usize, Vec<(String, String)>> = FxHashMap::default();
    let mut seen_prog_abstract: FxHashSet<(usize, String, String)> = FxHashSet::default();
    let mut deferred_anns: FxHashMap<usize, Vec<RawAnnotation>> = FxHashMap::default();

    // Memoize transitive external virtual & abstract methods per external root class (borrowing
    // `&str` from `ext`) to avoid repeating full `android.jar` BFS + String clones per class.
    type ExtVaEntry<'e> = (FxHashSet<(&'e str, &'e str)>, Vec<(&'e str, &'e str)>);
    let mut ext_va_cache: FxHashMap<&str, ExtVaEntry<'_>> = FxHashMap::default();
    let mut ancestors_cache: Vec<Option<(Vec<usize>, Vec<&str>)>> = vec![None; n];
    let mut non_null: FxHashSet<ValueId> = FxHashSet::default();
    let mut known_null: FxHashSet<ValueId> = FxHashSet::default();

    fn get_or_build_ext_va<'e>(
        cache: &mut FxHashMap<&'e str, ExtVaEntry<'e>>,
        ext: &'e ExternalHierarchy,
        start: &'e str,
    ) {
        if cache.contains_key(start) {
            return;
        }
        let mut virt: FxHashSet<(&'e str, &'e str)> = FxHashSet::default();
        let mut abs_set: FxHashSet<(&'e str, &'e str)> = FxHashSet::default();
        let mut queue = VecDeque::from([start]);
        let mut visited: FxHashSet<&'e str> = FxHashSet::default();
        while let Some(cur) = queue.pop_front() {
            if !visited.insert(cur) {
                continue;
            }
            if let Some(info) = ext.classes.get(cur) {
                for (n, d) in &info.virtual_methods {
                    virt.insert((n.as_str(), d.as_str()));
                }
                for (n, d) in &info.abstract_methods {
                    abs_set.insert((n.as_str(), d.as_str()));
                }
                if let Some(sup) = &info.super_name {
                    queue.push_back(sup.as_str());
                }
                for iface in &info.interfaces {
                    queue.push_back(iface.as_str());
                }
            }
        }
        let abs: Vec<(&'e str, &'e str)> = abs_set.into_iter().collect();
        cache.insert(start, (virt, abs));
    }

    let mark_cls = |ci: usize,
                    reachable_cls: &mut Vec<bool>,
                    cls_queue: &mut VecDeque<usize>| {
        if !reachable_cls[ci] {
            reachable_cls[ci] = true;
            cls_queue.push_back(ci);
        }
    };
    let mark_desc = |desc: &str,
                     reachable_cls: &mut Vec<bool>,
                     cls_queue: &mut VecDeque<usize>| {
        if let Some(internal) = descriptor_to_internal_opt(desc.trim_start_matches('['))
            && let Some(&idx) = cls_map.get(internal)
        {
            mark_cls(idx, reachable_cls, cls_queue);
        }
    };
    let mark_method_sig_types = |desc: &str,
                                 reachable_cls: &mut Vec<bool>,
                                 cls_queue: &mut VecDeque<usize>| {
        if !desc.as_bytes().contains(&b'L') {
            return;
        }
        for_each_method_descriptor_type(desc, |ty| {
            mark_desc(ty, reachable_cls, cls_queue);
        });
    };
    let mark_field = |ci: usize,
                      fi: usize,
                      reachable_cls: &mut Vec<bool>,
                      live_fields: &mut Vec<Vec<bool>>,
                      cls_queue: &mut VecDeque<usize>,
                      field_queue: &mut VecDeque<(usize, usize)>| {
        mark_cls(ci, reachable_cls, cls_queue);
        if !live_fields[ci][fi] {
            live_fields[ci][fi] = true;
            field_queue.push_back((ci, fi));
        }
    };
    let mark_method = |ci: usize,
                       mi: usize,
                       reachable_cls: &mut Vec<bool>,
                       live_methods: &mut Vec<Vec<bool>>,
                       cls_queue: &mut VecDeque<usize>,
                       method_queue: &mut VecDeque<(usize, usize)>| {
        mark_cls(ci, reachable_cls, cls_queue);
        if !live_methods[ci][mi] {
            live_methods[ci][mi] = true;
            method_queue.push_back((ci, mi));
        }
    };
    let mark_stub_method = |ci: usize,
                            mi: usize,
                            reachable_cls: &mut Vec<bool>,
                            stub_methods: &mut Vec<Vec<bool>>,
                            cls_queue: &mut VecDeque<usize>| {
        mark_cls(ci, reachable_cls, cls_queue);
        if !stub_methods[ci][mi] {
            stub_methods[ci][mi] = true;
            let m = &program.classes[ci].methods[mi];
            mark_method_sig_types(&m.descriptor, reachable_cls, cls_queue);
            for ex in &m.exceptions {
                if let Some(&ei) = cls_map.get(ex.as_str()) {
                    mark_cls(ei, reachable_cls, cls_queue);
                }
            }
        }
    };
    let trigger_clinit = |start_ci: usize,
                          triggered_clinit: &mut Vec<bool>,
                          reachable_cls: &mut Vec<bool>,
                          live_methods: &mut Vec<Vec<bool>>,
                          cls_queue: &mut VecDeque<usize>,
                          method_queue: &mut VecDeque<(usize, usize)>| {
        let mut q = VecDeque::from([start_ci]);
        while let Some(ci) = q.pop_front() {
            if triggered_clinit[ci] {
                continue;
            }
            triggered_clinit[ci] = true;
            mark_cls(ci, reachable_cls, cls_queue);
            let cls = &program.classes[ci];
            if let Some(clinit_idx) = cls.methods.iter().position(|m| m.name == "<clinit>") {
                mark_method(
                    ci,
                    clinit_idx,
                    reachable_cls,
                    live_methods,
                    cls_queue,
                    method_queue,
                );
            }
            if let Some(sup) = &cls.super_name
                && let Some(&si) = cls_map.get(sup.as_str())
            {
                q.push_back(si);
            }
            for iface in &cls.interfaces {
                if let Some(&ii) = cls_map.get(iface.as_str())
                    && program.classes[ii]
                        .methods
                        .iter()
                        .any(|m| m.name == "<clinit>")
                {
                    q.push_back(ii);
                }
            }
        }
    };
    let mark_inst = |ci: usize,
                     reachable_cls: &mut Vec<bool>,
                     instantiated_cls: &mut Vec<bool>,
                     triggered_clinit: &mut Vec<bool>,
                     live_methods: &mut Vec<Vec<bool>>,
                     cls_queue: &mut VecDeque<usize>,
                     inst_queue: &mut VecDeque<usize>,
                     method_queue: &mut VecDeque<(usize, usize)>| {
        mark_cls(ci, reachable_cls, cls_queue);
        trigger_clinit(
            ci,
            triggered_clinit,
            reachable_cls,
            live_methods,
            cls_queue,
            method_queue,
        );
        if !instantiated_cls[ci] {
            instantiated_cls[ci] = true;
            inst_queue.push_back(ci);
        }
    };

    // 1. Seed from `KEPT_ROOT`.
    for (ci, cls) in program.classes.iter().enumerate() {
        if cls.keep_flags.contains(KeepFlags::KEPT_ROOT) {
            mark_cls(ci, &mut reachable_cls, &mut cls_queue);
            trigger_clinit(
                ci,
                &mut triggered_clinit,
                &mut reachable_cls,
                &mut live_methods,
                &mut cls_queue,
                &mut method_queue,
            );
        }
        if cls.keep_flags.contains(KeepFlags::INSTANTIATED)
            && cls.keep_flags.contains(KeepFlags::KEPT_ROOT)
        {
            mark_inst(
                ci,
                &mut reachable_cls,
                &mut instantiated_cls,
                &mut triggered_clinit,
                &mut live_methods,
                &mut cls_queue,
                &mut inst_queue,
                &mut method_queue,
            );
        }
        for (fi, f) in cls.fields.iter().enumerate() {
            if f.keep_flags
                .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            {
                mark_field(
                    ci,
                    fi,
                    &mut reachable_cls,
                    &mut live_fields,
                    &mut cls_queue,
                    &mut field_queue,
                );
                if (f.access_flags & ACC_STATIC) != 0 {
                    trigger_clinit(
                        ci,
                        &mut triggered_clinit,
                        &mut reachable_cls,
                        &mut live_methods,
                        &mut cls_queue,
                        &mut method_queue,
                    );
                }
            }
        }
        for (mi, m) in cls.methods.iter().enumerate() {
            if m.keep_flags.contains(KeepFlags::KEPT_ROOT) {
                mark_method(
                    ci,
                    mi,
                    &mut reachable_cls,
                    &mut live_methods,
                    &mut cls_queue,
                    &mut method_queue,
                );
                if (m.access_flags & ACC_STATIC) != 0 {
                    trigger_clinit(
                        ci,
                        &mut triggered_clinit,
                        &mut reachable_cls,
                        &mut live_methods,
                        &mut cls_queue,
                        &mut method_queue,
                    );
                }
                if m.name == "<init>" {
                    mark_inst(
                        ci,
                        &mut reachable_cls,
                        &mut instantiated_cls,
                        &mut triggered_clinit,
                        &mut live_methods,
                        &mut cls_queue,
                        &mut inst_queue,
                        &mut method_queue,
                    );
                }
            }
        }
    }

    // 2. Fixpoint propagation over IR graph.
    loop {
        let mut progressed = false;

        while let Some(ci) = cls_queue.pop_front() {
            progressed = true;
            if let Some(def_list) = deferred_anns.remove(&ci) {
                for ann in def_list {
                    trace_ann_values(
                        &ann,
                        program,
                        &idx,
                        &mut reachable_cls,
                        &mut live_fields,
                        &mut live_methods,
                        &mut cls_queue,
                        &mut field_queue,
                        &mut method_queue,
                        &mut deferred_anns,
                    );
                }
            }
            let cls = &program.classes[ci];
            if let Some(sup) = &cls.super_name
                && let Some(&si) = cls_map.get(sup.as_str())
            {
                mark_cls(si, &mut reachable_cls, &mut cls_queue);
            }
            for iface in &cls.interfaces {
                if let Some(&ii) = cls_map.get(iface.as_str()) {
                    mark_cls(ii, &mut reachable_cls, &mut cls_queue);
                }
            }
            let is_concrete = (program.classes[ci].access_flags & (ACC_INTERFACE | ACC_ABSTRACT)) == 0;
            if is_concrete {
                let (prog_ancs, ext_ancs) = ancestors_cache[ci]
                    .get_or_insert_with(|| collect_prog_and_ext_ancestors(ci, program, cls_map));
                for &ea in ext_ancs.iter() {
                    get_or_build_ext_va(&mut ext_va_cache, ext, ea);
                    for &(m_name, m_desc) in &ext_va_cache[ea].1 {
                        if let Some((impl_c, impl_m)) =
                            resolve_concrete_prog_impl(ci, m_name, m_desc, program, &idx)
                        {
                            if instantiated_cls[ci] {
                                mark_method(
                                    impl_c,
                                    impl_m,
                                    &mut reachable_cls,
                                    &mut live_methods,
                                    &mut cls_queue,
                                    &mut method_queue,
                                );
                            } else {
                                mark_stub_method(
                                    impl_c,
                                    impl_m,
                                    &mut reachable_cls,
                                    &mut stub_methods,
                                    &mut cls_queue,
                                );
                            }
                        }
                    }
                }
                for &anc in prog_ancs.iter() {
                    if let Some(abs_list) = active_prog_abstract.get(&anc).cloned() {
                        for (m_name, m_desc) in abs_list {
                            if let Some((impl_c, impl_m)) =
                                resolve_concrete_prog_impl(ci, &m_name, &m_desc, program, &idx)
                            {
                                if instantiated_cls[ci] {
                                    mark_method(
                                        impl_c,
                                        impl_m,
                                        &mut reachable_cls,
                                        &mut live_methods,
                                        &mut cls_queue,
                                        &mut method_queue,
                                    );
                                } else {
                                    mark_stub_method(
                                        impl_c,
                                        impl_m,
                                        &mut reachable_cls,
                                        &mut stub_methods,
                                        &mut cls_queue,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            let cls = &program.classes[ci];
            for ann in &cls.annotations {
                handle_ann(
                    ann,
                    program,
                    &idx,
                    &mut reachable_cls,
                    &mut live_fields,
                    &mut live_methods,
                    &mut cls_queue,
                    &mut field_queue,
                    &mut method_queue,
                    &mut deferred_anns,
                );
            }
        }

        while let Some((ci, fi)) = field_queue.pop_front() {
            progressed = true;
            let f = &program.classes[ci].fields[fi];
            if (f.access_flags & ACC_STATIC) != 0 {
                trigger_clinit(
                    ci,
                    &mut triggered_clinit,
                    &mut reachable_cls,
                    &mut live_methods,
                    &mut cls_queue,
                    &mut method_queue,
                );
            }
            let f = &program.classes[ci].fields[fi];
            mark_desc(&f.descriptor, &mut reachable_cls, &mut cls_queue);
            for ann in &f.annotations {
                handle_ann(
                    ann,
                    program,
                    &idx,
                    &mut reachable_cls,
                    &mut live_fields,
                    &mut live_methods,
                    &mut cls_queue,
                    &mut field_queue,
                    &mut method_queue,
                    &mut deferred_anns,
                );
            }
        }

        while let Some(ci) = inst_queue.pop_front() {
            progressed = true;
            let is_concrete = (program.classes[ci].access_flags & (ACC_INTERFACE | ACC_ABSTRACT)) == 0;
            let (ancestors, ext_ancs) = ancestors_cache[ci]
                .get_or_insert_with(|| collect_prog_and_ext_ancestors(ci, program, cls_map));
            if !ext_ancs.is_empty() {
                for &ea in ext_ancs.iter() {
                    get_or_build_ext_va(&mut ext_va_cache, ext, ea);
                }
                for &pa in ancestors.iter() {
                    let m_len = program.classes[pa].methods.len();
                    for mi in 0..m_len {
                        let m = &program.classes[pa].methods[mi];
                        if m.name != "<init>"
                            && m.name != "<clinit>"
                            && (m.access_flags & (ACC_STATIC | ACC_PRIVATE | ACC_ABSTRACT)) == 0
                            && ext_ancs
                                .iter()
                                .any(|&ea| ext_va_cache[ea].0.contains(&(m.name.as_str(), m.descriptor.as_str())))
                        {
                            mark_method(
                                pa,
                                mi,
                                &mut reachable_cls,
                                &mut live_methods,
                                &mut cls_queue,
                                &mut method_queue,
                            );
                        }
                    }
                }
                if is_concrete {
                    for &ea in ext_ancs.iter() {
                        for &(m_name, m_desc) in &ext_va_cache[ea].1 {
                            if let Some((impl_c, impl_m)) =
                                resolve_concrete_prog_impl(ci, m_name, m_desc, program, &idx)
                            {
                                mark_method(
                                    impl_c,
                                    impl_m,
                                    &mut reachable_cls,
                                    &mut live_methods,
                                    &mut cls_queue,
                                    &mut method_queue,
                                );
                            }
                        }
                    }
                }
            }

            for &anc in ancestors.iter() {
                if let Some(sels) = active_selectors.get(&anc).cloned() {
                    for (name, desc) in sels {
                        if let Some((impl_c, impl_m)) =
                            resolve_virtual_dispatch(ci, anc, &name, &desc, program, &idx)
                        {
                            mark_method(
                                impl_c,
                                impl_m,
                                &mut reachable_cls,
                                &mut live_methods,
                                &mut cls_queue,
                                &mut method_queue,
                            );
                        }
                    }
                }
                if is_concrete && let Some(abs_list) = active_prog_abstract.get(&anc).cloned() {
                    for (m_name, m_desc) in abs_list {
                        if let Some((impl_c, impl_m)) =
                            resolve_concrete_prog_impl(ci, &m_name, &m_desc, program, &idx)
                        {
                            mark_method(
                                impl_c,
                                impl_m,
                                &mut reachable_cls,
                                &mut live_methods,
                                &mut cls_queue,
                                &mut method_queue,
                            );
                        }
                    }
                }
            }
        }

        while let Some((ci, mi)) = method_queue.pop_front() {
            progressed = true;
            let m = &program.classes[ci].methods[mi];
            mark_method_sig_types(&m.descriptor, &mut reachable_cls, &mut cls_queue);
            for ex in &m.exceptions {
                if let Some(&ei) = cls_map.get(ex.as_str()) {
                    mark_cls(ei, &mut reachable_cls, &mut cls_queue);
                }
            }
            for ann in &m.annotations {
                handle_ann(
                    ann,
                    program,
                    &idx,
                    &mut reachable_cls,
                    &mut live_fields,
                    &mut live_methods,
                    &mut cls_queue,
                    &mut field_queue,
                    &mut method_queue,
                    &mut deferred_anns,
                );
            }
            for slot in &m.parameter_annotations {
                for ann in slot {
                    handle_ann(
                        ann,
                        program,
                        &idx,
                        &mut reachable_cls,
                        &mut live_fields,
                        &mut live_methods,
                        &mut cls_queue,
                        &mut field_queue,
                        &mut method_queue,
                        &mut deferred_anns,
                    );
                }
            }
            if let Some(def) = &m.annotation_default {
                trace_ann_val(
                    def,
                    program,
                    &idx,
                    &mut reachable_cls,
                    &mut live_fields,
                    &mut live_methods,
                    &mut cls_queue,
                    &mut field_queue,
                    &mut method_queue,
                    &mut deferred_anns,
                );
            }
            let has_put_field = m.blocks.iter().any(|blk| {
                blk.insns
                    .iter()
                    .any(|s| matches!(s.insn, IrInsn::PutField { .. }))
            });
            let this_v: Option<ValueId> = if has_put_field && (m.access_flags & ACC_STATIC) == 0 {
                let defs = count_value_defs(m);
                m.blocks.first().and_then(|b| {
                    b.insns.iter().find_map(|s| {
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
                })
            } else {
                None
            };
            for blk in &m.blocks {
                for ch in &blk.catch_handlers {
                    if let Some(ct) = &ch.catch_type
                        && let Some(&ei) = cls_map.get(ct.as_str())
                    {
                        mark_cls(ei, &mut reachable_cls, &mut cls_queue);
                    }
                }
                if has_put_field {
                    non_null.clear();
                    known_null.clear();
                    if let Some(tv) = this_v {
                        non_null.insert(tv);
                    }
                }
                for stmt in &blk.insns {
                    match &stmt.insn {
                        IrInsn::NewInstance { class_desc, .. } => {
                            if let Some(internal) = descriptor_to_internal_opt(class_desc)
                                && let Some(&ti) = cls_map.get(internal)
                            {
                                mark_inst(
                                    ti,
                                    &mut reachable_cls,
                                    &mut instantiated_cls,
                                    &mut triggered_clinit,
                                    &mut live_methods,
                                    &mut cls_queue,
                                    &mut inst_queue,
                                    &mut method_queue,
                                );
                            }
                        }
                        IrInsn::ConstClass { descriptor, .. }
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
                            mark_desc(descriptor, &mut reachable_cls, &mut cls_queue);
                        }
                        IrInsn::GetStatic {
                            owner,
                            name,
                            descriptor,
                            ..
                        } => {
                            if let Some(&oi) = cls_map.get(owner.as_str()) {
                                trigger_clinit(
                                    oi,
                                    &mut triggered_clinit,
                                    &mut reachable_cls,
                                    &mut live_methods,
                                    &mut cls_queue,
                                    &mut method_queue,
                                );
                            }
                            if let Some((fc, ff)) = resolve_field_prog(
                                owner,
                                name,
                                descriptor,
                                Some(true),
                                program,
                                &idx,
                            ) {
                                trigger_clinit(
                                    fc,
                                    &mut triggered_clinit,
                                    &mut reachable_cls,
                                    &mut live_methods,
                                    &mut cls_queue,
                                    &mut method_queue,
                                );
                                mark_field(
                                    fc,
                                    ff,
                                    &mut reachable_cls,
                                    &mut live_fields,
                                    &mut cls_queue,
                                    &mut field_queue,
                                );
                            }
                        }
                        IrInsn::PutStatic {
                            owner,
                            name,
                            descriptor,
                            ..
                        } => {
                            let same_or_pure_owner = owner == &program.classes[ci].name
                                || pure_clinits.contains(owner.as_str());
                            if let Some((fc, ff)) = resolve_field_prog(
                                owner,
                                name,
                                descriptor,
                                Some(true),
                                program,
                                &idx,
                            ) {
                                let same_or_pure_holder = fc == ci
                                    || pure_clinits.contains(&program.classes[fc].name);
                                if !(same_or_pure_owner && same_or_pure_holder) {
                                    if let Some(&oi) = cls_map.get(owner.as_str()) {
                                        trigger_clinit(
                                            oi,
                                            &mut triggered_clinit,
                                            &mut reachable_cls,
                                            &mut live_methods,
                                            &mut cls_queue,
                                            &mut method_queue,
                                        );
                                    }
                                    trigger_clinit(
                                        fc,
                                        &mut triggered_clinit,
                                        &mut reachable_cls,
                                        &mut live_methods,
                                        &mut cls_queue,
                                        &mut method_queue,
                                    );
                                    mark_field(
                                        fc,
                                        ff,
                                        &mut reachable_cls,
                                        &mut live_fields,
                                        &mut cls_queue,
                                        &mut field_queue,
                                    );
                                }
                            } else if !same_or_pure_owner
                                && let Some(&oi) = cls_map.get(owner.as_str())
                            {
                                trigger_clinit(
                                    oi,
                                    &mut triggered_clinit,
                                    &mut reachable_cls,
                                    &mut live_methods,
                                    &mut cls_queue,
                                    &mut method_queue,
                                );
                            }
                        }
                        IrInsn::ConstMethodType { descriptor, .. } => {
                            mark_method_sig_types(descriptor, &mut reachable_cls, &mut cls_queue);
                        }
                        IrInsn::ConstMethodHandle { handle, .. } => {
                            use r8x_classfile::MethodHandleKind;
                            if let Some(&oi) = cls_map.get(handle.owner.as_str()) {
                                mark_cls(oi, &mut reachable_cls, &mut cls_queue);
                            }
                            match handle.kind {
                                MethodHandleKind::GetField
                                | MethodHandleKind::GetStatic
                                | MethodHandleKind::PutField
                                | MethodHandleKind::PutStatic => {
                                    mark_desc(&handle.descriptor, &mut reachable_cls, &mut cls_queue);
                                    let is_static = matches!(
                                        handle.kind,
                                        MethodHandleKind::GetStatic | MethodHandleKind::PutStatic
                                    );
                                    if let Some((fc, ff)) = resolve_field_prog(
                                        &handle.owner,
                                        &handle.name,
                                        &handle.descriptor,
                                        Some(is_static),
                                        program,
                                        &idx,
                                    ) {
                                        mark_field(
                                            fc,
                                            ff,
                                            &mut reachable_cls,
                                            &mut live_fields,
                                            &mut cls_queue,
                                            &mut field_queue,
                                        );
                                        if is_static {
                                            trigger_clinit(
                                                fc,
                                                &mut triggered_clinit,
                                                &mut reachable_cls,
                                                &mut live_methods,
                                                &mut cls_queue,
                                                &mut method_queue,
                                            );
                                        }
                                    }
                                }
                                _ => {
                                    mark_method_sig_types(
                                        &handle.descriptor,
                                        &mut reachable_cls,
                                        &mut cls_queue,
                                    );
                                    if let Some((tc, tm)) = resolve_virtual_by_name(
                                        &handle.owner,
                                        &handle.name,
                                        &handle.descriptor,
                                        program,
                                        &idx,
                                    ) {
                                        mark_method(
                                            tc,
                                            tm,
                                            &mut reachable_cls,
                                            &mut live_methods,
                                            &mut cls_queue,
                                            &mut method_queue,
                                        );
                                        if handle.kind == MethodHandleKind::InvokeStatic {
                                            trigger_clinit(
                                                tc,
                                                &mut triggered_clinit,
                                                &mut reachable_cls,
                                                &mut live_methods,
                                                &mut cls_queue,
                                                &mut method_queue,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        IrInsn::GetField {
                            owner,
                            name,
                            descriptor,
                            ..
                        } => {
                            if let Some((fc, ff)) = resolve_field_prog(
                                owner,
                                name,
                                descriptor,
                                Some(false),
                                program,
                                &idx,
                            ) {
                                mark_field(
                                    fc,
                                    ff,
                                    &mut reachable_cls,
                                    &mut live_fields,
                                    &mut cls_queue,
                                    &mut field_queue,
                                );
                            }
                        }
                        IrInsn::PutField {
                            object,
                            owner,
                            name,
                            descriptor,
                            ..
                        } => {
                            if let Some((fc, ff)) = resolve_field_prog(
                                owner,
                                name,
                                descriptor,
                                Some(false),
                                program,
                                &idx,
                            ) && !non_null.contains(object)
                            {
                                mark_field(
                                    fc,
                                    ff,
                                    &mut reachable_cls,
                                    &mut live_fields,
                                    &mut cls_queue,
                                    &mut field_queue,
                                );
                            }
                        }
                        IrInsn::Invoke {
                            kind,
                            owner,
                            name,
                            descriptor,
                            ..
                        } => {
                            mark_method_sig_types(descriptor, &mut reachable_cls, &mut cls_queue);
                            if let Some(&oi) = cls_map.get(owner.as_str()) {
                                mark_cls(oi, &mut reachable_cls, &mut cls_queue);
                                if *kind == DexInvokeKind::Static {
                                    trigger_clinit(
                                        oi,
                                        &mut triggered_clinit,
                                        &mut reachable_cls,
                                        &mut live_methods,
                                        &mut cls_queue,
                                        &mut method_queue,
                                    );
                                }
                            }
                            let resolved = resolve_virtual_by_name(owner, name, descriptor, program, &idx);
                            match kind {
                                DexInvokeKind::Static | DexInvokeKind::Direct | DexInvokeKind::Super => {
                                    if let Some((tc, tm)) = resolved {
                                        if *kind == DexInvokeKind::Static {
                                            trigger_clinit(
                                                tc,
                                                &mut triggered_clinit,
                                                &mut reachable_cls,
                                                &mut live_methods,
                                                &mut cls_queue,
                                                &mut method_queue,
                                            );
                                        }
                                        mark_method(
                                            tc,
                                            tm,
                                            &mut reachable_cls,
                                            &mut live_methods,
                                            &mut cls_queue,
                                            &mut method_queue,
                                        );
                                    }
                                }
                                DexInvokeKind::Virtual
                                | DexInvokeKind::Interface
                                | DexInvokeKind::Polymorphic => {
                                    if let Some((dc, dm)) = resolved {
                                        let is_abstract = (program.classes[dc].methods[dm]
                                            .access_flags
                                            & ACC_ABSTRACT)
                                            != 0;
                                        if instantiated_cls[dc] || is_abstract {
                                            mark_method(
                                                dc,
                                                dm,
                                                &mut reachable_cls,
                                                &mut live_methods,
                                                &mut cls_queue,
                                                &mut method_queue,
                                            );
                                        } else {
                                            mark_stub_method(
                                                dc,
                                                dm,
                                                &mut reachable_cls,
                                                &mut stub_methods,
                                                &mut cls_queue,
                                            );
                                        }
                                    }
                                    if let Some(&oi) = cls_map.get(owner.as_str())
                                        && seen_selectors.insert((oi, name.clone(), descriptor.clone()))
                                    {
                                        active_selectors
                                            .entry(oi)
                                            .or_default()
                                            .push((name.clone(), descriptor.clone()));
                                        let subs = collect_prog_subtypes(oi, &subtypes);
                                        for sub_ci in subs {
                                            if instantiated_cls[sub_ci]
                                                && let Some((ic, im)) = resolve_virtual_dispatch(
                                                    sub_ci,
                                                    oi,
                                                    name,
                                                    descriptor,
                                                    program,
                                                    &idx,
                                                )
                                            {
                                                mark_method(
                                                    ic,
                                                    im,
                                                    &mut reachable_cls,
                                                    &mut live_methods,
                                                    &mut cls_queue,
                                                    &mut method_queue,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        IrInsn::InvokeDynamic { descriptor, .. } => {
                            mark_method_sig_types(descriptor, &mut reachable_cls, &mut cls_queue);
                        }
                        _ => {}
                    }
                    if !has_put_field {
                        continue;
                    }
                    match &stmt.insn {
                        IrInsn::GetField { object, .. }
                        | IrInsn::PutField { object, .. }
                        | IrInsn::ArrayLength { array: object, .. }
                        | IrInsn::ArrayGet { array: object, .. }
                        | IrInsn::ArrayPut { array: object, .. }
                        | IrInsn::MonitorEnter { object }
                            if !known_null.contains(object) =>
                        {
                            non_null.insert(*object);
                        }
                        IrInsn::Invoke { kind, args, .. }
                            if *kind != DexInvokeKind::Static
                                && args.first().is_some_and(|v| !known_null.contains(v)) =>
                        {
                            non_null.insert(args[0]);
                        }
                        _ => {}
                    }
                    if let Some(d) = insn_def(&stmt.insn) {
                        match &stmt.insn {
                            IrInsn::ConstNull { .. } => {
                                non_null.remove(&d);
                                known_null.insert(d);
                            }
                            IrInsn::NewInstance { .. }
                            | IrInsn::NewArray { .. }
                            | IrInsn::ConstString { .. }
                            | IrInsn::ConstClass { .. }
                            | IrInsn::MoveException { .. } => {
                                known_null.remove(&d);
                                non_null.insert(d);
                            }
                            IrInsn::Copy { src, .. } => {
                                let s_nn = non_null.contains(src);
                                let s_kn = known_null.contains(src);
                                if s_nn {
                                    non_null.insert(d);
                                } else {
                                    non_null.remove(&d);
                                }
                                if s_kn {
                                    known_null.insert(d);
                                } else {
                                    known_null.remove(&d);
                                }
                            }
                            IrInsn::Param { slot_offset, .. }
                                if this_v == Some(d) && *slot_offset == 0 =>
                            {
                                known_null.remove(&d);
                                non_null.insert(d);
                            }
                            _ => {
                                known_null.remove(&d);
                                non_null.remove(&d);
                            }
                        }
                    }
                }
            }
            let (m_name, m_desc, m_acc) = {
                let m = &program.classes[ci].methods[mi];
                (m.name.clone(), m.descriptor.clone(), m.access_flags)
            };
            if (m_acc & ACC_ABSTRACT) != 0
                && (m_acc & (ACC_STATIC | ACC_PRIVATE)) == 0
                && m_name != "<init>"
                && m_name != "<clinit>"
                && seen_prog_abstract.insert((ci, m_name.clone(), m_desc.clone()))
            {
                active_prog_abstract
                    .entry(ci)
                    .or_default()
                    .push((m_name.clone(), m_desc.clone()));
                for sub_ci in collect_prog_subtypes(ci, &subtypes) {
                    if reachable_cls[sub_ci]
                        && (program.classes[sub_ci].access_flags
                            & (ACC_INTERFACE | ACC_ABSTRACT))
                            == 0
                        && let Some((impl_c, impl_m)) = resolve_concrete_prog_impl(
                            sub_ci,
                            &m_name,
                            &m_desc,
                            program,
                            &idx,
                        )
                    {
                        if instantiated_cls[sub_ci] {
                            mark_method(
                                impl_c,
                                impl_m,
                                &mut reachable_cls,
                                &mut live_methods,
                                &mut cls_queue,
                                &mut method_queue,
                            );
                        } else {
                            mark_stub_method(
                                impl_c,
                                impl_m,
                                &mut reachable_cls,
                                &mut stub_methods,
                                &mut cls_queue,
                            );
                        }
                    }
                }
            }
        }

        if !progressed {
            break;
        }
    }

    // 3. Collect and remove dead-store `PutStatic` / `PutField` statements targeting un-read
    // write-only fields, then remove unreachable classes, fields, and methods.
    let any_dead_field = live_fields
        .iter()
        .enumerate()
        .any(|(ci, lf)| reachable_cls[ci] && lf.iter().any(|&live| !live));
    let dead_store_drops: Vec<(usize, usize, usize, Vec<bool>)> = if any_dead_field {
        program
            .classes
            .par_iter()
            .enumerate()
            .filter(|(ci, _)| reachable_cls[*ci])
            .flat_map_iter(|(ci, cls)| {
                let live_methods_ci = &live_methods[ci];
                let live_fields_ref = &live_fields;
                let idx_ref = &idx;
                let program_ref: &IrProgram = program;
                cls.methods.iter().enumerate().filter_map(move |(mi, m)| {
                    if !live_methods_ci[mi] {
                        return None;
                    }
                    let mut drops = Vec::new();
                    for (bi, blk) in m.blocks.iter().enumerate() {
                        let has_dead = blk.insns.iter().any(|stmt| match &stmt.insn {
                            IrInsn::PutStatic {
                                owner,
                                name,
                                descriptor,
                                ..
                            } => resolve_field_prog(
                                owner,
                                name,
                                descriptor,
                                Some(true),
                                program_ref,
                                idx_ref,
                            )
                            .is_some_and(|(fc, ff)| !live_fields_ref[fc][ff]),
                            IrInsn::PutField {
                                owner,
                                name,
                                descriptor,
                                ..
                            } => resolve_field_prog(
                                owner,
                                name,
                                descriptor,
                                Some(false),
                                program_ref,
                                idx_ref,
                            )
                            .is_some_and(|(fc, ff)| !live_fields_ref[fc][ff]),
                            _ => false,
                        });
                        if has_dead {
                            let keep_mask: Vec<bool> = blk
                                .insns
                                .iter()
                                .map(|stmt| match &stmt.insn {
                                    IrInsn::PutStatic {
                                        owner,
                                        name,
                                        descriptor,
                                        ..
                                    } => !resolve_field_prog(
                                        owner,
                                        name,
                                        descriptor,
                                        Some(true),
                                        program_ref,
                                        idx_ref,
                                    )
                                    .is_some_and(|(fc, ff)| !live_fields_ref[fc][ff]),
                                    IrInsn::PutField {
                                        owner,
                                        name,
                                        descriptor,
                                        ..
                                    } => !resolve_field_prog(
                                        owner,
                                        name,
                                        descriptor,
                                        Some(false),
                                        program_ref,
                                        idx_ref,
                                    )
                                    .is_some_and(|(fc, ff)| !live_fields_ref[fc][ff]),
                                    _ => true,
                                })
                                .collect();
                            drops.push((ci, mi, bi, keep_mask));
                        }
                    }
                    (!drops.is_empty()).then_some(drops)
                })
                .flatten()
            })
            .collect()
    } else {
        Vec::new()
    };

    let pruned_classes: FxHashSet<String> = (0..n)
        .filter(|&ci| !reachable_cls[ci])
        .map(|ci| program.classes[ci].name.clone())
        .collect();
    let _ = idx;
    for (ci, mi, bi, keep_mask) in dead_store_drops {
        let mut ki = 0usize;
        program.classes[ci].methods[mi].blocks[bi].insns.retain(|_| {
            let k = keep_mask[ki];
            ki += 1;
            k
        });
    }
    let mut out_classes = Vec::with_capacity(program.classes.len());
    for (ci, mut cls) in program.classes.drain(..).enumerate() {
        if !reachable_cls[ci] {
            continue;
        }
        let lf = &live_fields[ci];
        let mut fi = 0usize;
        cls.fields.retain(|_| {
            let k = lf[fi];
            fi += 1;
            k
        });
        let lm = &live_methods[ci];
        let sm = &stub_methods[ci];
        let mut kept_methods = Vec::with_capacity(cls.methods.len());
        for (mi, mut m) in cls.methods.drain(..).enumerate() {
            let is_live = lm[mi];
            let is_stub = sm[mi] && !is_live;
            if !is_live && !is_stub {
                continue;
            }
            if is_stub
                && m.name != "<init>"
                && m.name != "<clinit>"
                && (m.access_flags & (ACC_ABSTRACT | ACC_NATIVE)) == 0
                && !m.blocks.is_empty()
            {
                m.access_flags &= !ACC_SYNCHRONIZED;
                m.blocks = vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::ConstNull { dst: ValueId(0) },
                    }],
                    terminator: Terminator::Throw(ValueId(0), None),
                    catch_handlers: Vec::new(),
                }];
                m.value_types = vec![IrType::Ref("Ljava/lang/Throwable;".to_owned())];
                m.mapped_lines.clear();
                m.annotations.clear();
                m.parameter_annotations.clear();
            } else if !pruned_classes.is_empty() {
                for ty in &mut m.value_types {
                    if let IrType::Ref(d) = ty {
                        let trimmed = d.trim_start_matches('[');
                        if let Some(internal) = descriptor_to_internal_opt(trimmed)
                            && pruned_classes.contains(internal)
                        {
                            let dims = d.len() - trimmed.len();
                            *d = format!("{}Ljava/lang/Object;", "[".repeat(dims));
                        }
                    }
                }
            }
            kept_methods.push(m);
        }
        cls.methods = kept_methods;
        out_classes.push(cls);
    }
    program.classes = out_classes;
}

#[allow(clippy::too_many_arguments)]
fn handle_ann(
    ann: &RawAnnotation,
    program: &IrProgram,
    idx: &ProgMemberIndex<'_>,
    reachable_cls: &mut Vec<bool>,
    live_fields: &mut Vec<Vec<bool>>,
    live_methods: &mut Vec<Vec<bool>>,
    cls_queue: &mut VecDeque<usize>,
    field_queue: &mut VecDeque<(usize, usize)>,
    method_queue: &mut VecDeque<(usize, usize)>,
    deferred_anns: &mut FxHashMap<usize, Vec<RawAnnotation>>,
) {
    if let Some(internal) = descriptor_to_internal_opt(&ann.descriptor)
        && let Some(&ci) = idx.cls_map.get(internal)
        && !reachable_cls[ci]
    {
        deferred_anns.entry(ci).or_default().push(ann.clone());
        return;
    }
    trace_ann_values(
        ann,
        program,
        idx,
        reachable_cls,
        live_fields,
        live_methods,
        cls_queue,
        field_queue,
        method_queue,
        deferred_anns,
    );
}

#[allow(clippy::too_many_arguments)]
fn trace_ann_values(
    ann: &RawAnnotation,
    program: &IrProgram,
    idx: &ProgMemberIndex<'_>,
    reachable_cls: &mut Vec<bool>,
    live_fields: &mut Vec<Vec<bool>>,
    live_methods: &mut Vec<Vec<bool>>,
    cls_queue: &mut VecDeque<usize>,
    field_queue: &mut VecDeque<(usize, usize)>,
    method_queue: &mut VecDeque<(usize, usize)>,
    deferred_anns: &mut FxHashMap<usize, Vec<RawAnnotation>>,
) {
    for elem in &ann.elements {
        trace_ann_val(
            &elem.value,
            program,
            idx,
            reachable_cls,
            live_fields,
            live_methods,
            cls_queue,
            field_queue,
            method_queue,
            deferred_anns,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_ann_val(
    val: &AnnotationValue,
    program: &IrProgram,
    idx: &ProgMemberIndex<'_>,
    reachable_cls: &mut Vec<bool>,
    live_fields: &mut Vec<Vec<bool>>,
    live_methods: &mut Vec<Vec<bool>>,
    cls_queue: &mut VecDeque<usize>,
    field_queue: &mut VecDeque<(usize, usize)>,
    method_queue: &mut VecDeque<(usize, usize)>,
    deferred_anns: &mut FxHashMap<usize, Vec<RawAnnotation>>,
) {
    match val {
        AnnotationValue::Class(desc) => {
            if let Some(internal) = descriptor_to_internal_opt(desc.trim_start_matches('['))
                && let Some(&ci) = idx.cls_map.get(internal)
                && !reachable_cls[ci]
            {
                reachable_cls[ci] = true;
                cls_queue.push_back(ci);
            }
        }
        AnnotationValue::Enum {
            type_desc,
            const_name,
        } => {
            if let Some(owner) = descriptor_to_internal_opt(type_desc)
                && let Some((fc, ff)) =
                    resolve_field_prog(owner, const_name, type_desc, Some(true), program, idx)
            {
                if !reachable_cls[fc] {
                    reachable_cls[fc] = true;
                    cls_queue.push_back(fc);
                }
                if !live_fields[fc][ff] {
                    live_fields[fc][ff] = true;
                    field_queue.push_back((fc, ff));
                }
            }
        }
        AnnotationValue::Method {
            owner,
            name,
            descriptor,
        } => {
            if let Some((mc, mm)) = resolve_virtual_by_name(owner, name, descriptor, program, idx) {
                if !reachable_cls[mc] {
                    reachable_cls[mc] = true;
                    cls_queue.push_back(mc);
                }
                if !live_methods[mc][mm] {
                    live_methods[mc][mm] = true;
                    method_queue.push_back((mc, mm));
                }
            }
        }
        AnnotationValue::Annotation(nested) => {
            handle_ann(
                nested,
                program,
                idx,
                reachable_cls,
                live_fields,
                live_methods,
                cls_queue,
                field_queue,
                method_queue,
                deferred_anns,
            );
        }
        AnnotationValue::Array(items) => {
            for item in items {
                trace_ann_val(
                    item,
                    program,
                    idx,
                    reachable_cls,
                    live_fields,
                    live_methods,
                    cls_queue,
                    field_queue,
                    method_queue,
                    deferred_anns,
                );
            }
        }
        _ => {}
    }
}

fn collect_prog_and_ext_ancestors<'a>(
    start: usize,
    program: &'a IrProgram,
    cls_map: &FxHashMap<&str, usize>,
) -> (Vec<usize>, Vec<&'a str>) {
    let mut prog_ancs = Vec::new();
    let mut ext_ancs = Vec::new();
    let mut q = VecDeque::from([start]);
    let mut seen_prog = FxHashSet::default();
    let mut seen_ext = FxHashSet::default();
    while let Some(ci) = q.pop_front() {
        if !seen_prog.insert(ci) {
            continue;
        }
        prog_ancs.push(ci);
        let c = &program.classes[ci];
        if let Some(sup) = &c.super_name {
            if let Some(&si) = cls_map.get(sup.as_str()) {
                q.push_back(si);
            } else if seen_ext.insert(sup.as_str()) {
                ext_ancs.push(sup.as_str());
            }
        }
        for i in &c.interfaces {
            if let Some(&ii) = cls_map.get(i.as_str()) {
                q.push_back(ii);
            } else if seen_ext.insert(i.as_str()) {
                ext_ancs.push(i.as_str());
            }
        }
    }
    (prog_ancs, ext_ancs)
}

fn collect_prog_subtypes(start: usize, subtypes: &[Vec<usize>]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut q = VecDeque::from([start]);
    let mut seen = FxHashSet::default();
    while let Some(ci) = q.pop_front() {
        if !seen.insert(ci) {
            continue;
        }
        out.push(ci);
        for &sub in &subtypes[ci] {
            q.push_back(sub);
        }
    }
    out
}

#[inline]
fn resolve_field_prog(
    owner: &str,
    name: &str,
    desc: &str,
    want_static: Option<bool>,
    program: &IrProgram,
    idx: &ProgMemberIndex<'_>,
) -> Option<(usize, usize)> {
    let &start = idx.cls_map.get(owner)?;
    // Fast path: check `start` directly with zero heap allocations (hits >95% of accesses).
    if let Some(&(fi, alt_fi)) = idx.fields[start].get(&(name, desc)) {
        let cls = &program.classes[start];
        let f = &cls.fields[fi];
        if want_static.is_none_or(|ws| ((f.access_flags & ACC_STATIC) != 0) == ws) {
            return Some((start, fi));
        }
        if let Some(fi2) = alt_fi {
            let f2 = &cls.fields[fi2];
            if want_static.is_none_or(|ws| ((f2.access_flags & ACC_STATIC) != 0) == ws) {
                return Some((start, fi2));
            }
        }
    }
    if idx.iface_idxs[start].is_empty() && idx.super_idx[start].is_none() {
        return None;
    }
    let mut visited = FxHashSet::default();
    if let Some(found) = resolve_field_prog_rec(start, name, desc, want_static, program, idx, &mut visited) {
        return Some(found);
    }
    if want_static.is_some() {
        let mut visited_any = FxHashSet::default();
        return resolve_field_prog_rec(start, name, desc, None, program, idx, &mut visited_any);
    }
    None
}

fn resolve_field_prog_rec(
    cur: usize,
    name: &str,
    desc: &str,
    want_static: Option<bool>,
    program: &IrProgram,
    idx: &ProgMemberIndex<'_>,
    visited: &mut FxHashSet<usize>,
) -> Option<(usize, usize)> {
    if !visited.insert(cur) {
        return None;
    }
    let cls = &program.classes[cur];
    if let Some(&(fi, alt_fi)) = idx.fields[cur].get(&(name, desc)) {
        let f = &cls.fields[fi];
        if want_static.is_none_or(|ws| ((f.access_flags & ACC_STATIC) != 0) == ws) {
            return Some((cur, fi));
        }
        if let Some(fi2) = alt_fi {
            let f2 = &cls.fields[fi2];
            if want_static.is_none_or(|ws| ((f2.access_flags & ACC_STATIC) != 0) == ws) {
                return Some((cur, fi2));
            }
        }
    }
    for &ii in &idx.iface_idxs[cur] {
        if let Some(found) =
            resolve_field_prog_rec(ii, name, desc, want_static, program, idx, visited)
        {
            return Some(found);
        }
    }
    if let Some(si) = idx.super_idx[cur] {
        return resolve_field_prog_rec(si, name, desc, want_static, program, idx, visited);
    }
    None
}

fn resolve_concrete_prog_impl(
    start: usize,
    name: &str,
    desc: &str,
    program: &IrProgram,
    idx: &ProgMemberIndex<'_>,
) -> Option<(usize, usize)> {
    let mut cur = Some(start);
    let mut has_any_iface = false;
    let mut steps = 0usize;
    while let Some(ci) = cur {
        if let Some(&mi) = idx.methods[ci].get(&(name, desc)) {
            let m = &program.classes[ci].methods[mi];
            if (m.access_flags & (ACC_STATIC | ACC_PRIVATE | ACC_ABSTRACT)) == 0 {
                return Some((ci, mi));
            }
        }
        if !idx.iface_idxs[ci].is_empty() {
            has_any_iface = true;
        }
        steps += 1;
        if steps > 64 {
            break;
        }
        cur = idx.super_idx[ci];
    }
    if !has_any_iface {
        return None;
    }
    let mut q = VecDeque::from([start]);
    let mut seen = FxHashSet::default();
    while let Some(ci) = q.pop_front() {
        if !seen.insert(ci) {
            continue;
        }
        if let Some(&mi) = idx.methods[ci].get(&(name, desc)) {
            let m = &program.classes[ci].methods[mi];
            if (m.access_flags & (ACC_STATIC | ACC_PRIVATE | ACC_ABSTRACT)) == 0 {
                return Some((ci, mi));
            }
        }
        for &ii in &idx.iface_idxs[ci] {
            q.push_back(ii);
        }
        if let Some(si) = idx.super_idx[ci] {
            q.push_back(si);
        }
    }
    None
}

fn resolve_virtual_by_name(
    owner: &str,
    name: &str,
    desc: &str,
    program: &IrProgram,
    idx: &ProgMemberIndex<'_>,
) -> Option<(usize, usize)> {
    let &ci = idx.cls_map.get(owner)?;
    resolve_virtual_prog(ci, name, desc, program, idx)
}

fn pkg_of(internal_name: &str) -> &str {
    internal_name.rsplit_once('/').map_or("", |(p, _)| p)
}

/// JVMS §5.4.5 virtual dispatch resolution on runtime class `sub_ci` for a call whose static
/// target class is `target_ci`. Respects package-private non-override boundaries across packages.
fn resolve_virtual_dispatch(
    sub_ci: usize,
    target_ci: usize,
    name: &str,
    desc: &str,
    program: &IrProgram,
    idx: &ProgMemberIndex<'_>,
) -> Option<(usize, usize)> {
    if let Some((decl_c, decl_m)) = resolve_virtual_prog(target_ci, name, desc, program, idx) {
        let decl_flags = program.classes[decl_c].methods[decl_m].access_flags;
        if (decl_flags & (ACC_PUBLIC | ACC_PROTECTED | ACC_PRIVATE)) == 0 {
            // Package-private method declared on `decl_c`: walk down superclass chain from
            // `decl_c` to `sub_ci` and only accept legitimate overrides per JVMS §5.4.5.
            let mut chain = Vec::new();
            let mut cur = Some(sub_ci);
            let mut reached_decl = false;
            while let Some(ci) = cur {
                chain.push(ci);
                if ci == decl_c {
                    reached_decl = true;
                    break;
                }
                cur = program.classes[ci]
                    .super_name
                    .as_deref()
                    .and_then(|s| idx.cls_map.get(s).copied());
            }
            if reached_decl {
                chain.reverse();
                let mut active = (decl_c, decl_m);
                let mut active_flags = decl_flags;
                let mut active_pkg = pkg_of(&program.classes[decl_c].name);
                for &ci in chain.iter().skip(1) {
                    if let Some(&mi) = idx.methods[ci].get(&(name, desc)) {
                        let mflags = program.classes[ci].methods[mi].access_flags;
                        if (mflags & (ACC_STATIC | ACC_PRIVATE)) == 0
                            && ((active_flags & (ACC_PUBLIC | ACC_PROTECTED)) != 0
                                || pkg_of(&program.classes[ci].name) == active_pkg)
                        {
                            active = (ci, mi);
                            active_flags = mflags;
                            active_pkg = pkg_of(&program.classes[ci].name);
                        }
                    }
                }
                return Some(active);
            }
        }
    }
    resolve_virtual_prog(sub_ci, name, desc, program, idx)
}

fn resolve_virtual_prog(
    start: usize,
    name: &str,
    desc: &str,
    _program: &IrProgram,
    idx: &ProgMemberIndex<'_>,
) -> Option<(usize, usize)> {
    let mut cur = Some(start);
    let mut has_any_iface = false;
    while let Some(ci) = cur {
        if let Some(&mi) = idx.methods[ci].get(&(name, desc)) {
            return Some((ci, mi));
        }
        if !idx.iface_idxs[ci].is_empty() {
            has_any_iface = true;
        }
        cur = idx.super_idx[ci];
    }
    if !has_any_iface {
        return None;
    }
    let mut q = VecDeque::from([start]);
    let mut seen = FxHashSet::default();
    while let Some(ci) = q.pop_front() {
        if !seen.insert(ci) {
            continue;
        }
        if let Some(&mi) = idx.methods[ci].get(&(name, desc)) {
            return Some((ci, mi));
        }
        if let Some(si) = idx.super_idx[ci] {
            q.push_back(si);
        }
        for &ii in &idx.iface_idxs[ci] {
            q.push_back(ii);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{IrClass, IrField, IrMethod};

    fn empty_void_method(flags: u16, name: &str, desc: &str, insns: Vec<IrInsn>) -> IrMethod {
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
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: insns
                    .into_iter()
                    .map(|insn| Stmt {
                        line: Some(1),
                        insn,
                    })
                    .collect(),
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Ref("Ljava/lang/Object;".to_owned()); 4],
            ins_size: if (flags & ACC_STATIC) != 0 { 0 } else { 1 },
        }
    }

    #[test]
    fn stubs_uninstantiated_virtual_method_and_prunes_its_dead_subtree() {
        use super::super::ACC_PUBLIC;

        // Dead helper referenced only inside UninstantiatedView.animate() and UninstantiatedView.<clinit>()
        let dead_helper = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/DeadSubtree".to_owned(),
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
            methods: vec![empty_void_method(
                ACC_PUBLIC | ACC_STATIC,
                "boom",
                "()V",
                Vec::new(),
            )],
        };

        // UninstantiatedView has animate() calling DeadSubtree.boom() and <clinit>() calling DeadSubtree.boom().
        let uninst = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/UninstantiatedView".to_owned(),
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
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "UNUSED_S".to_owned(),
                descriptor: "I".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![
                empty_void_method(
                    ACC_STATIC,
                    "<clinit>",
                    "()V",
                    vec![IrInsn::Invoke {
                        dst: None,
                        kind: DexInvokeKind::Static,
                        owner: "app/DeadSubtree".to_owned(),
                        name: "boom".to_owned(),
                        descriptor: "()V".to_owned(),
                        args: Vec::new(),
                    }],
                ),
                empty_void_method(
                    ACC_PUBLIC,
                    "animate",
                    "()V",
                    vec![IrInsn::Invoke {
                        dst: None,
                        kind: DexInvokeKind::Static,
                        owner: "app/DeadSubtree".to_owned(),
                        name: "boom".to_owned(),
                        descriptor: "()V".to_owned(),
                        args: Vec::new(),
                    }],
                ),
            ],
        };

        // Entry does: UninstantiatedView v = (UninstantiatedView) null; v.animate(); (never instantiated!)
        // AND instantiates InstantiatedHelper and calls h.liveCall().
        let mut entry_main = empty_void_method(
            ACC_PUBLIC | ACC_STATIC,
            "main",
            "()V",
            vec![
                IrInsn::ConstNull { dst: ValueId(0) },
                IrInsn::CheckCast {
                    dst: ValueId(1),
                    value: ValueId(0),
                    type_desc: "Lapp/UninstantiatedView;".to_owned(),
                },
                IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Virtual,
                    owner: "app/UninstantiatedView".to_owned(),
                    name: "animate".to_owned(),
                    descriptor: "()V".to_owned(),
                    args: vec![ValueId(1)],
                },
                IrInsn::NewInstance {
                    dst: ValueId(2),
                    class_desc: "Lapp/LiveSub;".to_owned(),
                },
                IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Virtual,
                    owner: "app/LiveSub".to_owned(),
                    name: "run".to_owned(),
                    descriptor: "()V".to_owned(),
                    args: vec![ValueId(2)],
                },
            ],
        );
        entry_main.keep_flags |= KeepFlags::KEPT_ROOT;

        let mut entry = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/Entry".to_owned(),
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
            methods: vec![entry_main],
        };
        entry.methods[0].value_types = vec![
            IrType::Null,
            IrType::Ref("Lapp/UninstantiatedView;".to_owned()),
            IrType::Ref("Lapp/LiveSub;".to_owned()),
        ];

        let live_sub = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/LiveSub".to_owned(),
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
            methods: vec![empty_void_method(
                ACC_PUBLIC,
                "run",
                "()V",
                vec![IrInsn::ConstInt {
                    dst: ValueId(1),
                    value: 7,
                }],
            )],
        };

        let mut prog = IrProgram {
            classes: vec![entry, uninst, dead_helper, live_sub],
        };
        prune_dead_ir(&mut prog, &ExternalHierarchy::default());

        assert!(
            !prog.classes.iter().any(|c| c.name == "app/DeadSubtree"),
            "DeadSubtree only referenced from uninstantiated virtual/clinit must be pruned"
        );
        let uninst_out = prog
            .classes
            .iter()
            .find(|c| c.name == "app/UninstantiatedView")
            .expect("UninstantiatedView kept for check-cast & virtual sig");
        assert_eq!(uninst_out.methods.len(), 1, "dead <clinit> must be pruned");
        let stub = &uninst_out.methods[0];
        assert_eq!(stub.name, "animate");
        assert!(matches!(
            &stub.blocks[0].insns[..],
            [Stmt {
                insn: IrInsn::ConstNull { .. },
                ..
            }]
        ));
        assert!(matches!(stub.blocks[0].terminator, Terminator::Throw(..)));

        let live_out = prog
            .classes
            .iter()
            .find(|c| c.name == "app/LiveSub")
            .unwrap();
        assert!(matches!(
            live_out.methods[0].blocks[0].terminator,
            Terminator::Return(None, None)
        ));
    }

    #[test]
    fn abstract_interface_method_marks_uninstantiated_concrete_impl_as_stub() {
        use super::super::ACC_PUBLIC;

        let iface = IrClass {
            access_flags: ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            name: "app/Spec".to_owned(),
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
                name: "compute".to_owned(),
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

        let dead_only_in_impl = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/DeadImplDep".to_owned(),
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
            methods: vec![empty_void_method(
                ACC_PUBLIC | ACC_STATIC,
                "unused",
                "()V",
                Vec::new(),
            )],
        };

        // Concrete class implementing Spec, reachable via CheckCast, NEVER instantiated.
        let uninst_impl = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/UninstImpl".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: vec!["app/Spec".to_owned()],
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![empty_void_method(
                ACC_PUBLIC,
                "compute",
                "()V",
                vec![IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Static,
                    owner: "app/DeadImplDep".to_owned(),
                    name: "unused".to_owned(),
                    descriptor: "()V".to_owned(),
                    args: Vec::new(),
                }],
            )],
        };

        let mut entry_m = empty_void_method(
            ACC_PUBLIC | ACC_STATIC,
            "main",
            "()V",
            vec![
                IrInsn::ConstNull { dst: ValueId(0) },
                IrInsn::CheckCast {
                    dst: ValueId(1),
                    value: ValueId(0),
                    type_desc: "Lapp/UninstImpl;".to_owned(),
                },
                IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Interface,
                    owner: "app/Spec".to_owned(),
                    name: "compute".to_owned(),
                    descriptor: "()V".to_owned(),
                    args: vec![ValueId(1)],
                },
            ],
        );
        entry_m.keep_flags |= KeepFlags::KEPT_ROOT;
        entry_m.value_types = vec![
            IrType::Null,
            IrType::Ref("Lapp/UninstImpl;".to_owned()),
        ];

        let entry = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/Entry".to_owned(),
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
            methods: vec![entry_m],
        };

        let mut prog = IrProgram {
            classes: vec![entry, iface, uninst_impl, dead_only_in_impl],
        };
        prune_dead_ir(&mut prog, &ExternalHierarchy::default());

        assert!(
            !prog.classes.iter().any(|c| c.name == "app/DeadImplDep"),
            "DeadImplDep inside stubbed interface impl must be pruned"
        );
        let impl_out = prog
            .classes
            .iter()
            .find(|c| c.name == "app/UninstImpl")
            .expect("UninstImpl kept");
        assert_eq!(impl_out.methods.len(), 1);
        assert_eq!(impl_out.methods[0].name, "compute");
        assert!(matches!(
            impl_out.methods[0].blocks[0].terminator,
            Terminator::Throw(..)
        ));
    }

    #[test]
    fn drops_write_only_static_and_instance_fields_preserving_npe_and_impure_clinit() {
        use crate::ir::RegKind;
        use crate::opt::ACC_PUBLIC;

        let mk_field = |flags: u16, name: &str| crate::ir::IrField {
            access_flags: flags,
            name: name.to_owned(),
            descriptor: "I".to_owned(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
        };

        // Impure <clinit> class whose static field is written cross-class (must stay live + trigger <clinit>).
        let mut impure_target = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/ImpureCls".to_owned(),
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
            fields: vec![mk_field(ACC_PUBLIC | ACC_STATIC, "extWritten")],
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
            }],
        };
        let _ = &mut impure_target;

        let pure_holder = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/PureStatic".to_owned(),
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
            fields: vec![mk_field(ACC_PUBLIC | ACC_STATIC, "deadStatic")],
            methods: Vec::new(),
        };

        let mut box_cls = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/Box".to_owned(),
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
            fields: vec![
                mk_field(ACC_PUBLIC, "woKnownNonNull"),
                mk_field(ACC_PUBLIC, "woNullableNpe"),
            ],
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC,
                name: "<init>".to_owned(),
                descriptor: "(Lapp/Box;I)V".to_owned(),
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
                                ty: IrType::Ref("Lapp/Box;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Lapp/Box;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(2),
                                slot_offset: 2,
                                ty: IrType::Int,
                            },
                        },
                        // Write to `this.woKnownNonNull` -> proven non-null, unread -> drop!
                        Stmt {
                            line: None,
                            insn: IrInsn::PutField {
                                src: ValueId(2),
                                object: ValueId(0),
                                owner: "app/Box".to_owned(),
                                name: "woKnownNonNull".to_owned(),
                                descriptor: "I".to_owned(),
                                kind: RegKind::Prim32,
                            },
                        },
                        // Write to `arg1.woNullableNpe` -> nullable param -> keep for NPE!
                        Stmt {
                            line: None,
                            insn: IrInsn::PutField {
                                src: ValueId(2),
                                object: ValueId(1),
                                owner: "app/Box".to_owned(),
                                name: "woNullableNpe".to_owned(),
                                descriptor: "I".to_owned(),
                                kind: RegKind::Prim32,
                            },
                        },
                        // Write to pure-clinit static `PureStatic.deadStatic` -> drop!
                        Stmt {
                            line: None,
                            insn: IrInsn::PutStatic {
                                src: ValueId(2),
                                owner: "app/PureStatic".to_owned(),
                                name: "deadStatic".to_owned(),
                                descriptor: "I".to_owned(),
                                kind: RegKind::Prim32,
                            },
                        },
                        // Write to impure-clinit static `ImpureCls.extWritten` -> keep!
                        Stmt {
                            line: None,
                            insn: IrInsn::PutStatic {
                                src: ValueId(2),
                                owner: "app/ImpureCls".to_owned(),
                                name: "extWritten".to_owned(),
                                descriptor: "I".to_owned(),
                                kind: RegKind::Prim32,
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lapp/Box;".to_owned()),
                    IrType::Ref("Lapp/Box;".to_owned()),
                    IrType::Int,
                ],
                ins_size: 3,
            }],
        };
        box_cls.keep_flags = KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT;

        let mut pure_clinits = FxHashSet::default();
        pure_clinits.insert("app/PureStatic".to_owned());

        let mut prog = IrProgram {
            classes: vec![impure_target, pure_holder, box_cls],
        };
        prune_dead_ir_with_pure_clinits(&mut prog, &ExternalHierarchy::default(), &pure_clinits);

        assert!(
            !prog.classes.iter().any(|c| c.name == "app/PureStatic"),
            "PureStatic with only deadStatic PutStatic must be pruned"
        );
        let imp = prog.classes.iter().find(|c| c.name == "app/ImpureCls").unwrap();
        assert_eq!(imp.fields.len(), 1, "ImpureCls.extWritten must remain live");
        assert_eq!(imp.methods.len(), 1, "ImpureCls.<clinit> must remain live");

        let bx = prog.classes.iter().find(|c| c.name == "app/Box").unwrap();
        let fnames: Vec<&str> = bx.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(fnames, vec!["woNullableNpe"]);
        let put_fields: Vec<&str> = bx.methods[0].blocks[0]
            .insns
            .iter()
            .filter_map(|s| match &s.insn {
                IrInsn::PutField { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(put_fields, vec!["woNullableNpe"]);
        assert!(!bx.methods[0].blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::PutStatic { name, .. } if name == "deadStatic"
        )));
    }

    #[test]
    fn package_private_cross_package_non_override_keeps_base_method() {
        use crate::ir::{IrClass, IrMethod};
        // p1.Base has package-private `who()` and public `callBase()` calling `this.who()`.
        // p2.Sub extends p1.Base and defines its own `who()` (does NOT override p1.Base.who()).
        let base = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p1/Base".to_owned(),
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
                IrMethod {
                    access_flags: 0, // package-private
                    name: "who".to_owned(),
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
                                value: 1,
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lp1/Base;".to_owned()), IrType::Int],
                    ins_size: 1,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "callBase".to_owned(),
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
                                    ty: IrType::Ref("Lp1/Base;".to_owned()),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: Some(ValueId(1)),
                                    kind: DexInvokeKind::Virtual,
                                    owner: "p1/Base".to_owned(),
                                    name: "who".to_owned(),
                                    descriptor: "()I".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                        ],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lp1/Base;".to_owned()), IrType::Int],
                    ins_size: 1,
                },
            ],
        };
        let sub = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p2/Sub".to_owned(),
            super_name: Some("p1/Base".to_owned()),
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
                name: "who".to_owned(),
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
                            value: 2,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lp2/Sub;".to_owned()), IrType::Int],
                ins_size: 1,
            }],
        };
        let main = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p2/Main".to_owned(),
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
                            insn: IrInsn::NewInstance {
                                dst: ValueId(0),
                                class_desc: "Lp2/Sub;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p1/Base".to_owned(),
                                name: "callBase".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lp2/Sub;".to_owned()), IrType::Int],
                ins_size: 0,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![base, sub, main],
        };
        prune_dead_ir_with_pure_clinits(
            &mut prog,
            &ExternalHierarchy::default(),
            &FxHashSet::default(),
        );
        let base_out = prog.classes.iter().find(|c| c.name == "p1/Base").unwrap();
        let who = base_out.methods.iter().find(|m| m.name == "who").unwrap();
        assert!(
            matches!(who.blocks[0].terminator, Terminator::Return(Some(_), _)),
            "p1/Base.who() must NOT be stubified to throw null"
        );
    }
}
