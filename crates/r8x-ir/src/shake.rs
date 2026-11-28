//! Phase-2 index-only R8 Full Mode tree shaker (`ClassSkeleton` + `MethodRefs`, `-if` backreferences, ServiceLoader).

use crate::ir::parse_method_descriptor;
use r8x_classfile::{
    AnnotationValue, AnnotationVisibility, ClassSkeleton, ClasspathRole, ConstValue, InvokeKind,
    MethodHandleKind, RawAnnotation, unwrap_array_internal_name,
};
use r8x_proguard::{
    AccessConstraint, ClassKindFilter, ClassSpec, KeepKind, KeepRule, RuleSet, descriptor_to_dot,
    instantiate_keep_rule, jvm_type_to_dot, matches_class_header, matches_extends_candidate,
    matches_member_spec, parse_jvm_method_signature,
};
use r8x_symbols::KeepFlags;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

const ACC_PRIVATE: u16 = 0x0002;
const ACC_STATIC: u16 = 0x0008;
const ACC_NATIVE: u16 = 0x0100;
const ACC_INTERFACE: u16 = 0x0200;
const ACC_ABSTRACT: u16 = 0x0400;

/// Options controlling R8-compatible keep-rule and reachability semantics in Phase-2 shaking.
#[derive(Clone, Copy, Debug)]
pub struct ShakeOptions {
    pub full_mode: bool,
    pub strict_full_mode_for_keep_rules: bool,
    pub disable_tree_shaking: bool,
    pub collect_diagnostics: bool,
}

impl Default for ShakeOptions {
    fn default() -> Self {
        Self {
            full_mode: true,
            strict_full_mode_for_keep_rules: false,
            disable_tree_shaking: false,
            collect_diagnostics: false,
        }
    }
}

/// Result of Phase-2 tree shaking: surviving program class indices, their live members, and `KeepFlags`.
#[derive(Clone, Debug, Default)]
pub struct ShakenSet {
    pub classes: Vec<ShakenClass>,
    pub seeds: Vec<String>,
    pub usage: Vec<String>,
    pub missing_classes: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ShakenClass {
    pub class_idx: usize,
    pub keep_flags: KeepFlags,
    pub keep_fields: Vec<(usize, KeepFlags)>,
    pub keep_methods: Vec<(usize, KeepFlags)>,
}

#[derive(Clone, Copy)]
pub struct LoadedSkeleton<'a> {
    pub role: ClasspathRole,
    pub skeleton: &'a ClassSkeleton,
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct MethodSelector {
    owner: String,
    name: String,
    descriptor: String,
}

struct ShakeState<'a> {
    loaded: &'a [LoadedSkeleton<'a>],
    name_to_idx: FxHashMap<&'a str, usize>,
    subtypes: Vec<Vec<usize>>,
    service_map: FxHashMap<&'a str, &'a [String]>,
    class_ann_dots: Vec<Vec<String>>,
    field_ann_dots: Vec<Vec<Vec<String>>>,
    method_ann_dots: Vec<Vec<Vec<String>>>,
    global_access_mod: bool,
    keep_rt_anns: bool,
    keep_build_anns: bool,
    keep_rt_param_anns: bool,
    keep_build_param_anns: bool,
    keep_ann_default: bool,
    keep_default_init_on_empty_keep: bool,
    has_enum_class_reflective_call: bool,
    live_const_class_enums: FxHashSet<usize>,
    pinned_enum_values: FxHashSet<usize>,
    collect_missing: bool,
    missing_internal: FxHashSet<String>,

    reachable_class: Vec<bool>,
    instantiated_class: Vec<bool>,
    live_fields: Vec<Vec<bool>>,
    live_methods: Vec<Vec<bool>>,
    class_flags: Vec<KeepFlags>,
    field_flags: Vec<Vec<KeepFlags>>,
    method_flags: Vec<Vec<KeepFlags>>,

    live_selectors: FxHashSet<MethodSelector>,
    active_selectors_by_owner: FxHashMap<usize, Vec<(String, String)>>,
    active_prog_abstract_by_owner: FxHashMap<usize, Vec<(String, String)>>,
    seen_prog_abstract: FxHashSet<(usize, String, String)>,
    deferred_anns: FxHashMap<usize, Vec<&'a RawAnnotation>>,
    class_queue: VecDeque<usize>,
    field_queue: VecDeque<(usize, usize)>,
    inst_queue: VecDeque<usize>,
    method_queue: VecDeque<(usize, usize)>,
    dirty_classes: FxHashSet<usize>,
    newly_reachable_classes: Vec<usize>,
}

impl<'a> ShakeState<'a> {
    fn mark_class_reachable(&mut self, idx: usize) {
        if !self.reachable_class[idx] {
            self.reachable_class[idx] = true;
            self.class_flags[idx] |= KeepFlags::REACHABLE;
            if self.global_access_mod {
                self.class_flags[idx] |= KeepFlags::ALLOW_ACCESS_MOD;
            }
            self.class_queue.push_back(idx);
            self.dirty_classes.insert(idx);
            self.newly_reachable_classes.push(idx);
        }
    }

    fn mark_class_instantiated(&mut self, idx: usize) {
        self.mark_class_reachable(idx);
        if !self.instantiated_class[idx] {
            self.instantiated_class[idx] = true;
            self.class_flags[idx] |= KeepFlags::INSTANTIATED;
            self.inst_queue.push_back(idx);
            self.dirty_classes.insert(idx);
        }
    }

    fn mark_field_live(&mut self, c_idx: usize, f_idx: usize) {
        self.mark_class_reachable(c_idx);
        if !self.live_fields[c_idx][f_idx] {
            self.live_fields[c_idx][f_idx] = true;
            self.field_flags[c_idx][f_idx] |= KeepFlags::REACHABLE;
            if self.global_access_mod {
                self.field_flags[c_idx][f_idx] |= KeepFlags::ALLOW_ACCESS_MOD;
            }
            if self.loaded[c_idx].role == ClasspathRole::Program {
                self.field_queue.push_back((c_idx, f_idx));
                self.dirty_classes.insert(c_idx);
            }
            let f_desc = self.loaded[c_idx].skeleton.fields[f_idx].descriptor.as_str();
            mark_descriptor_types_in(self, f_desc);
        }
    }

    fn mark_method_live(&mut self, c_idx: usize, m_idx: usize) {
        self.mark_class_reachable(c_idx);
        if !self.live_methods[c_idx][m_idx] {
            self.live_methods[c_idx][m_idx] = true;
            self.method_flags[c_idx][m_idx] |= KeepFlags::REACHABLE;
            if self.global_access_mod {
                self.method_flags[c_idx][m_idx] |= KeepFlags::ALLOW_ACCESS_MOD;
            }
            if self.loaded[c_idx].role == ClasspathRole::Program {
                self.method_queue.push_back((c_idx, m_idx));
                self.dirty_classes.insert(c_idx);
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ReflectiveLookupFlags {
    atomic_ref: bool,
    atomic_int: bool,
    atomic_long: bool,
    get_declared_field: bool,
    get_field: bool,
    get_declared_method: bool,
    get_method: bool,
}

impl ReflectiveLookupFlags {
    fn any(self) -> bool {
        self.atomic_ref
            || self.atomic_int
            || self.atomic_long
            || self.get_declared_field
            || self.get_field
            || self.get_declared_method
            || self.get_method
    }
}

fn collect_program_ancestors(st: &ShakeState<'_>, root: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut q = VecDeque::from([root]);
    let mut visited = FxHashSet::default();
    while let Some(cur) = q.pop_front() {
        if !visited.insert(cur) {
            continue;
        }
        if st.loaded[cur].role == ClasspathRole::Program {
            out.push(cur);
        }
        let skel = st.loaded[cur].skeleton;
        if let Some(sup) = skel.super_class.as_deref()
            && let Some(&sup_idx) = st.name_to_idx.get(sup)
        {
            q.push_back(sup_idx);
        }
        for iface in &skel.interfaces {
            if let Some(&iface_idx) = st.name_to_idx.get(iface.as_str()) {
                q.push_back(iface_idx);
            }
        }
    }
    out
}

fn pin_reflective_members(
    st: &mut ShakeState<'_>,
    caller_this_class: &str,
    referenced_classes: &[String],
    string_constants: &[String],
    refl: ReflectiveLookupFlags,
) {
    let str_set: FxHashSet<&str> = string_constants.iter().map(String::as_str).collect();
    let mut seen_targets: FxHashSet<usize> = FxHashSet::default();

    for cls_name in referenced_classes
        .iter()
        .map(String::as_str)
        .chain(std::iter::once(caller_this_class))
    {
        let Some(&target_idx) = st.name_to_idx.get(cls_name) else {
            continue;
        };
        if st.loaded[target_idx].role != ClasspathRole::Program || !seen_targets.insert(target_idx) {
            continue;
        }

        if refl.atomic_ref || refl.atomic_int || refl.atomic_long || refl.get_declared_field {
            let field_count = st.loaded[target_idx].skeleton.fields.len();
            for fi in 0..field_count {
                let f = &st.loaded[target_idx].skeleton.fields[fi];
                if !str_set.contains(f.name.as_str()) {
                    continue;
                }
                let is_non_static_volatile =
                    (f.access_flags & 0x0008) == 0 && (f.access_flags & 0x0040) != 0;
                let matches_atomic = is_non_static_volatile
                    && ((refl.atomic_int && f.descriptor == "I")
                        || (refl.atomic_long && f.descriptor == "J")
                        || (refl.atomic_ref
                            && (f.descriptor.starts_with('L') || f.descriptor.starts_with('['))));
                if matches_atomic || refl.get_declared_field {
                    st.mark_field_live(target_idx, fi);
                    st.field_flags[target_idx][fi] |= KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME;
                }
            }
        }

        if refl.get_field {
            let ancestors = collect_program_ancestors(st, target_idx);
            for anc_idx in ancestors {
                let field_count = st.loaded[anc_idx].skeleton.fields.len();
                for fi in 0..field_count {
                    let f = &st.loaded[anc_idx].skeleton.fields[fi];
                    if (f.access_flags & 0x0001) != 0 && str_set.contains(f.name.as_str()) {
                        st.mark_field_live(anc_idx, fi);
                        st.field_flags[anc_idx][fi] |= KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME;
                    }
                }
            }
        }

        if refl.get_declared_method {
            let method_count = st.loaded[target_idx].skeleton.methods.len();
            for mi in 0..method_count {
                let m = &st.loaded[target_idx].skeleton.methods[mi];
                if m.name != "<init>"
                    && m.name != "<clinit>"
                    && str_set.contains(m.name.as_str())
                {
                    st.mark_method_live(target_idx, mi);
                    st.method_flags[target_idx][mi] |= KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME;
                }
            }
        }

        if refl.get_method {
            let ancestors = collect_program_ancestors(st, target_idx);
            for anc_idx in ancestors {
                let method_count = st.loaded[anc_idx].skeleton.methods.len();
                for mi in 0..method_count {
                    let m = &st.loaded[anc_idx].skeleton.methods[mi];
                    if (m.access_flags & 0x0001) != 0
                        && m.name != "<init>"
                        && m.name != "<clinit>"
                        && str_set.contains(m.name.as_str())
                    {
                        st.mark_method_live(anc_idx, mi);
                        st.method_flags[anc_idx][mi] |= KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME;
                    }
                }
            }
        }
    }
}

fn collect_ann_dots(anns: &[RawAnnotation]) -> Vec<String> {
    anns.iter().map(|a| descriptor_to_dot(&a.descriptor)).collect()
}

/// Perform index-only reachability analysis over parsed skeletons (never decodes `Code` bytes).
pub fn shake_program(
    loaded: &[LoadedSkeleton<'_>],
    rules: &RuleSet,
    service_providers: &[(String, Vec<String>)],
) -> ShakenSet {
    shake_program_with_options(loaded, rules, service_providers, ShakeOptions::default())
}

/// Perform index-only reachability analysis with explicit R8/driver mode flags.
pub fn shake_program_with_options(
    loaded: &[LoadedSkeleton<'_>],
    rules: &RuleSet,
    service_providers: &[(String, Vec<String>)],
    opts: ShakeOptions,
) -> ShakenSet {
    let n = loaded.len();
    let mut name_to_idx: FxHashMap<&str, usize> =
        FxHashMap::with_capacity_and_hasher(n, Default::default());
    for (idx, item) in loaded.iter().enumerate() {
        name_to_idx.insert(item.skeleton.this_class.as_str(), idx);
    }

    let mut subtypes: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, item) in loaded.iter().enumerate() {
        if let Some(sup) = &item.skeleton.super_class
            && let Some(&sup_idx) = name_to_idx.get(sup.as_str())
        {
            subtypes[sup_idx].push(idx);
        }
        for iface in &item.skeleton.interfaces {
            if let Some(&iface_idx) = name_to_idx.get(iface.as_str()) {
                subtypes[iface_idx].push(idx);
            }
        }
    }

    let mut service_map: FxHashMap<&str, &[String]> = FxHashMap::default();
    for (svc, impls) in service_providers {
        service_map.insert(svc.as_str(), impls.as_slice());
    }

    use rayon::prelude::*;
    let per_cls: Vec<_> = loaded
        .par_iter()
        .map(|item| {
            let skel = item.skeleton;
            let c_anns = collect_ann_dots(&skel.annotations);
            if item.role == ClasspathRole::Program {
                let mut f_anns = Vec::with_capacity(skel.fields.len());
                let mut f_flgs = Vec::with_capacity(skel.fields.len());
                for f in &skel.fields {
                    let dots = collect_ann_dots(&f.annotations);
                    let mut fl = KeepFlags::empty();
                    if dots.iter().any(|a| a == "androidx.annotation.DoNotInline") {
                        fl |= KeepFlags::NO_INLINE;
                    }
                    f_anns.push(dots);
                    f_flgs.push(fl);
                }
                let mut m_anns = Vec::with_capacity(skel.methods.len());
                let mut m_flgs = Vec::with_capacity(skel.methods.len());
                for m in &skel.methods {
                    let dots = collect_ann_dots(&m.annotations);
                    let mut fl = KeepFlags::empty();
                    if (m.access_flags & ACC_NATIVE) != 0 {
                        fl |= KeepFlags::PIN_NAME | KeepFlags::NO_INLINE;
                    }
                    if dots.iter().any(|a| a == "androidx.annotation.DoNotInline") {
                        fl |= KeepFlags::NO_INLINE;
                    }
                    m_anns.push(dots);
                    m_flgs.push(fl);
                }
                (
                    c_anns,
                    f_anns,
                    m_anns,
                    f_flgs,
                    m_flgs,
                    FxHashSet::default(),
                    Vec::new(),
                )
            } else {
                let mut vset = FxHashSet::default();
                let mut alist = Vec::new();
                for m in &skel.methods {
                    if m.name != "<init>"
                        && m.name != "<clinit>"
                        && (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) == 0
                    {
                        let sig = (m.name.as_str(), m.descriptor.as_str());
                        if (m.access_flags & ACC_ABSTRACT) != 0 {
                            alist.push(sig);
                        }
                        vset.insert(sig);
                    }
                }
                (
                    c_anns,
                    Vec::new(),
                    Vec::new(),
                    vec![KeepFlags::empty(); skel.fields.len()],
                    vec![KeepFlags::empty(); skel.methods.len()],
                    vset,
                    alist,
                )
            }
        })
        .collect();

    let mut class_ann_dots = Vec::with_capacity(n);
    let mut field_ann_dots = Vec::with_capacity(n);
    let mut method_ann_dots = Vec::with_capacity(n);
    let mut field_flags = Vec::with_capacity(n);
    let mut method_flags = Vec::with_capacity(n);
    let mut ext_virtual_sets = Vec::with_capacity(n);
    let mut ext_abstract_lists = Vec::with_capacity(n);
    for (ca, fa, ma, ff, mf, ev, ea) in per_cls {
        class_ann_dots.push(ca);
        field_ann_dots.push(fa);
        method_ann_dots.push(ma);
        field_flags.push(ff);
        method_flags.push(mf);
        ext_virtual_sets.push(ev);
        ext_abstract_lists.push(ea);
    }

    let live_fields: Vec<Vec<bool>> = loaded
        .iter()
        .map(|l| vec![false; l.skeleton.fields.len()])
        .collect();
    let live_methods: Vec<Vec<bool>> = loaded
        .iter()
        .map(|l| vec![false; l.skeleton.methods.len()])
        .collect();

    let mut st = ShakeState {
        loaded,
        name_to_idx,
        subtypes,
        service_map,
        class_ann_dots,
        field_ann_dots,
        method_ann_dots,
        global_access_mod: rules.allow_access_modification,
        keep_rt_anns: rules.keeps_attribute("RuntimeVisibleAnnotations"),
        keep_build_anns: false,
        keep_rt_param_anns: rules.keeps_attribute("RuntimeVisibleParameterAnnotations"),
        keep_build_param_anns: false,
        keep_ann_default: rules.keeps_attribute("AnnotationDefault"),
        keep_default_init_on_empty_keep: !opts.full_mode || !opts.strict_full_mode_for_keep_rules,
        has_enum_class_reflective_call: false,
        live_const_class_enums: FxHashSet::default(),
        pinned_enum_values: FxHashSet::default(),
        collect_missing: opts.collect_diagnostics,
        missing_internal: FxHashSet::default(),
        reachable_class: vec![false; n],
        instantiated_class: vec![false; n],
        live_fields,
        live_methods,
        class_flags: vec![KeepFlags::empty(); n],
        field_flags,
        method_flags,
        live_selectors: FxHashSet::default(),
        active_selectors_by_owner: FxHashMap::default(),
        active_prog_abstract_by_owner: FxHashMap::default(),
        seen_prog_abstract: FxHashSet::default(),
        deferred_anns: FxHashMap::default(),
        class_queue: VecDeque::new(),
        field_queue: VecDeque::new(),
        inst_queue: VecDeque::new(),
        method_queue: VecDeque::new(),
        dirty_classes: FxHashSet::default(),
        newly_reachable_classes: Vec::new(),
    };

    let mut rule_index = RuleIndex::default();
    let mut fired_ifs: FxHashSet<(usize, Vec<String>)> = FxHashSet::default();
    let mut if_class_only: Vec<usize> = Vec::new();
    let mut if_with_members: Vec<usize> = Vec::new();
    for (idx, if_rule) in rules.if_rules.iter().enumerate() {
        if if_rule.condition.members.is_empty() {
            if_class_only.push(idx);
        } else {
            if_with_members.push(idx);
        }
    }

    // Keep static fields referenced by `-assumevalues ... return <Owner>.<FIELD>;` alive so
    // `opt::assume` can substitute their constant value or `GetStatic`.
    for arule in &rules.assume_rules {
        for ms in &arule.spec.members {
            if let Some(r8x_proguard::AssumeReturnValue::FieldRef { owner, name }) =
                &ms.assume_return
            {
                let internal = owner.replace('.', "/");
                if let Some(&ci) = st.name_to_idx.get(internal.as_str())
                    && st.loaded[ci].role == ClasspathRole::Program
                {
                    let fi_opt = st.loaded[ci]
                        .skeleton
                        .fields
                        .iter()
                        .position(|f| f.name == *name);
                    if let Some(fi) = fi_opt {
                        st.mark_field_live(ci, fi);
                    }
                }
            }
        }
    }

    // Prevent `const_dce` from constant-folding `-identifiernamestring` fields before
    // `obfuscate` rewrites their class-name string literals.
    for spec in &rules.identifier_name_strings {
        for c_idx in 0..n {
            if st.loaded[c_idx].role != ClasspathRole::Program {
                continue;
            }
            if matches_class_spec_header(&st, c_idx, spec).is_none() {
                continue;
            }
            let nf = st.loaded[c_idx].skeleton.fields.len();
            for fi in 0..nf {
                let f = &st.loaded[c_idx].skeleton.fields[fi];
                let matched = spec.members.iter().any(|ms| {
                    matches_member_spec(
                        ms,
                        false,
                        f.access_flags,
                        &f.name,
                        &f.descriptor,
                        &st.field_ann_dots[c_idx][fi],
                    )
                    .is_some()
                });
                if matched {
                    st.field_flags[c_idx][fi] |= KeepFlags::KEPT_ROOT;
                }
            }
        }
    }

    // 1. Seed initial keep rules across matching program classes and index reactive rules.
    for rule in &rules.keep_rules {
        register_and_apply_rule(&mut st, &mut rule_index, rule.clone());
    }

    // When tree shaking is disabled (`--no-tree-shaking` / `-dontshrink`), pin every program
    // class, field, and method as KEPT_ROOT so shaking/pruning keeps them all (without forcing PIN_NAME).
    if opts.disable_tree_shaking {
        for c_idx in 0..n {
            if st.loaded[c_idx].role != ClasspathRole::Program {
                continue;
            }
            if (st.loaded[c_idx].skeleton.access_flags & (ACC_INTERFACE | ACC_ABSTRACT)) == 0 {
                st.mark_class_instantiated(c_idx);
            } else {
                st.mark_class_reachable(c_idx);
            }
            st.class_flags[c_idx] |= KeepFlags::KEPT_ROOT | KeepFlags::KEEP_METADATA;
            let nf = st.loaded[c_idx].skeleton.fields.len();
            for f_idx in 0..nf {
                st.mark_field_live(c_idx, f_idx);
                st.field_flags[c_idx][f_idx] |= KeepFlags::KEPT_ROOT;
            }
            let nm = st.loaded[c_idx].skeleton.methods.len();
            for m_idx in 0..nm {
                st.mark_method_live(c_idx, m_idx);
                st.method_flags[c_idx][m_idx] |= KeepFlags::KEPT_ROOT;
            }
        }
    }

    // 2. Fixpoint loop: reachability propagation + keep rule reactions + `-if` triggers.
    loop {
        let mut progressed = false;

        while let Some(c_idx) = st.class_queue.pop_front() {
            progressed = true;
            if let Some(deferred) = st.deferred_anns.remove(&c_idx) {
                for ann in deferred {
                    trace_annotation_elements(&mut st, ann);
                }
            }
            let skel = st.loaded[c_idx].skeleton;
            if st.loaded[c_idx].role == ClasspathRole::Program {
                for ann in &skel.annotations {
                    process_annotation(&mut st, ann, false);
                }
            }
            if let Some(sup) = &skel.super_class
                && let Some(&sup_idx) = st.name_to_idx.get(sup.as_str())
            {
                st.mark_class_reachable(sup_idx);
            }
            for iface in &skel.interfaces {
                if let Some(&iface_idx) = st.name_to_idx.get(iface.as_str()) {
                    st.mark_class_reachable(iface_idx);
                }
            }
            if st.loaded[c_idx].role == ClasspathRole::Program {
                for (m_idx, m) in skel.methods.iter().enumerate() {
                    if m.name == "<clinit>" {
                        st.mark_method_live(c_idx, m_idx);
                    }
                }
                if (skel.access_flags & (ACC_INTERFACE | ACC_ABSTRACT)) == 0 {
                    let ancs = collect_ancestors(c_idx, st.loaded, &st.name_to_idx);
                    for anc_idx in ancs {
                        if st.loaded[anc_idx].role != ClasspathRole::Program {
                            for &(m_name, m_desc) in &ext_abstract_lists[anc_idx] {
                                if let Some((impl_c, impl_m)) = resolve_concrete_method_impl(
                                    c_idx,
                                    m_name,
                                    m_desc,
                                    st.loaded,
                                    &st.name_to_idx,
                                ) {
                                    st.mark_method_live(impl_c, impl_m);
                                }
                            }
                        } else if let Some(abs_list) =
                            st.active_prog_abstract_by_owner.get(&anc_idx).cloned()
                        {
                            for (m_name, m_desc) in abs_list {
                                if let Some((impl_c, impl_m)) = resolve_concrete_method_impl(
                                    c_idx,
                                    &m_name,
                                    &m_desc,
                                    st.loaded,
                                    &st.name_to_idx,
                                ) {
                                    st.mark_method_live(impl_c, impl_m);
                                }
                            }
                        }
                    }
                }
            }
            if let Some(&providers) = st.service_map.get(skel.this_class.as_str()) {
                st.class_flags[c_idx] |= KeepFlags::KEPT_ROOT;
                for impl_internal in providers {
                    if let Some(&p_idx) = st.name_to_idx.get(impl_internal.as_str())
                        && st.loaded[p_idx].role == ClasspathRole::Program
                    {
                        st.mark_class_instantiated(p_idx);
                        st.class_flags[p_idx] |= KeepFlags::KEPT_ROOT;
                        if let Some(init_idx) = st.loaded[p_idx]
                            .skeleton
                            .methods
                            .iter()
                            .position(|m| m.name == "<init>" && m.descriptor == "()V")
                            .or_else(|| {
                                st.loaded[p_idx]
                                    .skeleton
                                    .methods
                                    .iter()
                                    .position(|m| m.name == "<init>")
                            })
                        {
                            st.mark_method_live(p_idx, init_idx);
                            st.method_flags[p_idx][init_idx] |= KeepFlags::KEPT_ROOT;
                        }
                    }
                }
            }
        }

        while let Some(c_idx) = st.inst_queue.pop_front() {
            progressed = true;
            let ancestors = collect_ancestors(c_idx, st.loaded, &st.name_to_idx);
            let ext_ancs: Vec<usize> = ancestors
                .iter()
                .copied()
                .filter(|&a| a != c_idx && st.loaded[a].role != ClasspathRole::Program)
                .collect();
            if !ext_ancs.is_empty() {
                for &pa_idx in &ancestors {
                    if st.loaded[pa_idx].role != ClasspathRole::Program {
                        continue;
                    }
                    for (m_idx, m) in st.loaded[pa_idx].skeleton.methods.iter().enumerate() {
                        if m.name != "<init>"
                            && m.name != "<clinit>"
                            && (m.access_flags & (ACC_STATIC | ACC_PRIVATE | ACC_ABSTRACT)) == 0
                            && ext_ancs.iter().any(|&ea| {
                                ext_virtual_sets[ea].contains(&(m.name.as_str(), m.descriptor.as_str()))
                            })
                        {
                            st.mark_method_live(pa_idx, m_idx);
                        }
                    }
                }
            }

            for anc_idx in ancestors {
                if let Some(sels) = st.active_selectors_by_owner.get(&anc_idx).cloned() {
                    for (name, desc) in sels {
                        if let Some((impl_c, impl_m)) =
                            resolve_virtual_method(c_idx, &name, &desc, st.loaded, &st.name_to_idx)
                        {
                            st.mark_method_live(impl_c, impl_m);
                        }
                    }
                }
            }
        }

        while let Some((c_idx, f_idx)) = st.field_queue.pop_front() {
            progressed = true;
            let f = &st.loaded[c_idx].skeleton.fields[f_idx];
            for ann in &f.annotations {
                process_annotation(&mut st, ann, false);
            }
        }

        while let Some((c_idx, m_idx)) = st.method_queue.pop_front() {
            progressed = true;
            let skel = st.loaded[c_idx].skeleton;
            let meth = &skel.methods[m_idx];
            for ann in &meth.annotations {
                process_annotation(&mut st, ann, false);
            }
            for param_anns in &meth.parameter_annotations {
                for ann in param_anns {
                    process_annotation(&mut st, ann, true);
                }
            }
            if st.keep_ann_default
                && let Some(def_val) = &meth.annotation_default
            {
                trace_annotation_value(&mut st, def_val);
            }
            let refs = &meth.refs;

            for cls_name in &refs.referenced_classes {
                if let Some(&target_idx) = st.name_to_idx.get(cls_name.as_str()) {
                    st.mark_class_reachable(target_idx);
                } else if st.collect_missing && !cls_name.starts_with('[') {
                    st.missing_internal.insert(cls_name.clone());
                }
            }
            for cls_name in &refs.instantiated_classes {
                if let Some(&target_idx) = st.name_to_idx.get(cls_name.as_str()) {
                    st.mark_class_instantiated(target_idx);
                }
            }

            for f_ref in &refs.field_refs {
                if let Some((fc, ff)) = resolve_field(
                    &f_ref.owner,
                    &f_ref.name,
                    &f_ref.descriptor,
                    st.loaded,
                    &st.name_to_idx,
                ) {
                    st.mark_field_live(fc, ff);
                }
            }

            let is_enum_synthetic_value_of = meth.name == "valueOf"
                && skel
                    .super_class
                    .as_deref()
                    .is_some_and(|s| s == "java/lang/Enum")
                && meth.descriptor == format!("(Ljava/lang/String;)L{};", skel.this_class);
            if is_enum_synthetic_value_of {
                mark_enum_values_as_reachable(&mut st, c_idx);
            }

            let mut calls_for_name = false;
            let mut calls_reflective_ctor = false;
            let mut refl = ReflectiveLookupFlags::default();
            let mut calls_enum_values_api = false;
            let mut calls_generic_enum_class_api = false;
            for (kind, m_ref) in &refs.method_refs {
                if !is_enum_synthetic_value_of {
                    if is_enum_class_reflective_method(m_ref.owner.as_str(), m_ref.name.as_str())
                    {
                        calls_enum_values_api = true;
                        calls_generic_enum_class_api = true;
                    } else if is_enum_arg_reflective_method(
                        m_ref.owner.as_str(),
                        m_ref.name.as_str(),
                    ) {
                        calls_enum_values_api = true;
                    }
                }
                if m_ref.owner == "java/lang/Class" {
                    match m_ref.name.as_str() {
                        "forName" => calls_for_name = true,
                        "newInstance" | "getDeclaredConstructor" | "getConstructor" => {
                            calls_reflective_ctor = true;
                        }
                        "getDeclaredField" => refl.get_declared_field = true,
                        "getField" => refl.get_field = true,
                        "getDeclaredMethod" => refl.get_declared_method = true,
                        "getMethod" => refl.get_method = true,
                        "getEnumConstants" => {
                            calls_enum_values_api = true;
                            calls_generic_enum_class_api = true;
                        }
                        _ => {}
                    }
                } else if m_ref.owner == "java/lang/reflect/Constructor" && m_ref.name == "newInstance" {
                    calls_reflective_ctor = true;
                } else if m_ref.name == "newUpdater" {
                    match m_ref.owner.as_str() {
                        "java/util/concurrent/atomic/AtomicReferenceFieldUpdater" => {
                            refl.atomic_ref = true;
                        }
                        "java/util/concurrent/atomic/AtomicIntegerFieldUpdater" => {
                            refl.atomic_int = true;
                        }
                        "java/util/concurrent/atomic/AtomicLongFieldUpdater" => {
                            refl.atomic_long = true;
                        }
                        _ => {}
                    }
                }

                match kind {
                    InvokeKind::Static | InvokeKind::Special => {
                        if let Some((mc, mm)) = resolve_method_hierarchy(
                            &m_ref.owner,
                            &m_ref.name,
                            &m_ref.descriptor,
                            st.loaded,
                            &st.name_to_idx,
                        ) {
                            st.mark_method_live(mc, mm);
                        }
                    }
                    InvokeKind::Virtual | InvokeKind::Interface => {
                        if let Some((dc, dm)) = resolve_method_hierarchy(
                            &m_ref.owner,
                            &m_ref.name,
                            &m_ref.descriptor,
                            st.loaded,
                            &st.name_to_idx,
                        ) {
                            st.mark_method_live(dc, dm);
                        }

                        if let Some(&owner_idx) = st.name_to_idx.get(m_ref.owner.as_str()) {
                            let sel = MethodSelector {
                                owner: m_ref.owner.clone(),
                                name: m_ref.name.clone(),
                                descriptor: m_ref.descriptor.clone(),
                            };
                            if st.live_selectors.insert(sel) {
                                st.active_selectors_by_owner
                                    .entry(owner_idx)
                                    .or_default()
                                    .push((m_ref.name.clone(), m_ref.descriptor.clone()));

                                let subs = collect_subtypes(owner_idx, &st.subtypes);
                                for sub_idx in subs {
                                    if st.instantiated_class[sub_idx]
                                        && let Some((impl_c, impl_m)) = resolve_virtual_method(
                                            sub_idx,
                                            &m_ref.name,
                                            &m_ref.descriptor,
                                            st.loaded,
                                            &st.name_to_idx,
                                        )
                                    {
                                        st.mark_method_live(impl_c, impl_m);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut for_name_targets: Vec<String> = Vec::new();
            if calls_for_name {
                for s in &refs.string_constants {
                    let internal = s.replace('.', "/");
                    if let Some(&target_idx) = st.name_to_idx.get(internal.as_str()) {
                        st.mark_class_reachable(target_idx);
                        if st.loaded[target_idx].role == ClasspathRole::Program {
                            st.class_flags[target_idx] |= KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME;
                            for_name_targets.push(internal.clone());
                        }
                        if calls_reflective_ctor
                            && st.loaded[target_idx].role == ClasspathRole::Program
                        {
                            st.mark_class_instantiated(target_idx);
                            let keep_all_ctors = refs.method_refs.iter().any(|(_, mr)| {
                                mr.owner == "java/lang/Class"
                                    && matches!(
                                        mr.name.as_str(),
                                        "getDeclaredConstructor"
                                            | "getConstructor"
                                            | "getDeclaredConstructors"
                                            | "getConstructors"
                                    )
                            });
                            let ctor_indices: Vec<usize> = st.loaded[target_idx]
                                .skeleton
                                .methods
                                .iter()
                                .enumerate()
                                .filter_map(|(mi, m)| {
                                    (m.name == "<init>"
                                        && (keep_all_ctors || m.descriptor == "()V"))
                                        .then_some(mi)
                                })
                                .collect();
                            for init_idx in ctor_indices {
                                st.mark_method_live(target_idx, init_idx);
                                st.method_flags[target_idx][init_idx] |= KeepFlags::KEPT_ROOT;
                            }
                        }
                    }
                }
            }

            if refl.any() && !refs.string_constants.is_empty() {
                if for_name_targets.is_empty() {
                    pin_reflective_members(
                        &mut st,
                        skel.this_class.as_str(),
                        &refs.referenced_classes,
                        &refs.string_constants,
                        refl,
                    );
                } else {
                    let mut combined = refs.referenced_classes.clone();
                    combined.extend(for_name_targets);
                    pin_reflective_members(
                        &mut st,
                        skel.this_class.as_str(),
                        &combined,
                        &refs.string_constants,
                        refl,
                    );
                }
            }

            // Record ConstClass enum literals and mark Enum.values() when reflective enum APIs are invoked.
            let mut found_local_const_enum = false;
            for cls_name in &refs.const_classes {
                if let Some(&target_idx) = st.name_to_idx.get(cls_name.as_str())
                    && let Some(enum_idx) = resolve_program_enum_idx(&st, target_idx)
                {
                    st.live_const_class_enums.insert(enum_idx);
                    found_local_const_enum = true;
                    if st.has_enum_class_reflective_call || calls_enum_values_api {
                        mark_enum_values_as_reachable(&mut st, enum_idx);
                    }
                }
            }
            if calls_enum_values_api {
                for cls_name in &refs.referenced_classes {
                    if let Some(&target_idx) = st.name_to_idx.get(cls_name.as_str())
                        && let Some(enum_idx) = resolve_program_enum_idx(&st, target_idx)
                    {
                        mark_enum_values_as_reachable(&mut st, enum_idx);
                    }
                }
                mark_descriptor_enums(&mut st, &skel.methods[m_idx].descriptor);
                for f_ref in &refs.field_refs {
                    mark_descriptor_enums(&mut st, &f_ref.descriptor);
                }
                for (_, m_ref) in &refs.method_refs {
                    mark_descriptor_enums(&mut st, &m_ref.descriptor);
                }
                if calls_generic_enum_class_api && !found_local_const_enum {
                    st.has_enum_class_reflective_call = true;
                    let pending: Vec<usize> =
                        st.live_const_class_enums.iter().copied().collect();
                    for enum_idx in pending {
                        mark_enum_values_as_reachable(&mut st, enum_idx);
                    }
                }
            }

            for indy in &refs.indy_calls {
                if let Some(bsm) = skel.bootstrap_methods.get(indy.bsm_index as usize) {
                    if let Some(&bsm_owner) = st.name_to_idx.get(bsm.handle.owner.as_str()) {
                        st.mark_class_reachable(bsm_owner);
                    }
                    if let Some((_, ret_desc)) = parse_method_descriptor(&indy.descriptor)
                        && let Some(ret_cls) = unwrap_array_internal_name(ret_desc)
                        && let Some(&ret_idx) = st.name_to_idx.get(ret_cls)
                    {
                        st.mark_class_instantiated(ret_idx);
                    }

                    for arg in &bsm.args {
                        match arg {
                            ConstValue::MethodHandle(mh) => {
                                match mh.kind {
                                    MethodHandleKind::GetField
                                    | MethodHandleKind::GetStatic
                                    | MethodHandleKind::PutField
                                    | MethodHandleKind::PutStatic => {
                                        if let Some((fc, ff)) = resolve_field(
                                            &mh.owner,
                                            &mh.name,
                                            &mh.descriptor,
                                            st.loaded,
                                            &st.name_to_idx,
                                        ) {
                                            st.mark_field_live(fc, ff);
                                        }
                                    }
                                    _ => {
                                        if let Some((mc, mm)) = resolve_method_hierarchy(
                                            &mh.owner,
                                            &mh.name,
                                            &mh.descriptor,
                                            st.loaded,
                                            &st.name_to_idx,
                                        ) {
                                            st.mark_method_live(mc, mm);
                                            if mh.kind == MethodHandleKind::NewInvokeSpecial {
                                                st.mark_class_instantiated(mc);
                                            }
                                        }
                                    }
                                }
                            }
                            ConstValue::Class(cls) => {
                                if let Some(inner) = unwrap_array_internal_name(cls)
                                    && let Some(&c) = st.name_to_idx.get(inner)
                                {
                                    st.mark_class_reachable(c);
                                }
                            }
                            ConstValue::EnumDesc { enum_class, .. } => {
                                if let Some(&c) = st.name_to_idx.get(enum_class.as_str()) {
                                    st.mark_class_reachable(c);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }

            let meth_name = meth.name.clone();
            let meth_desc = meth.descriptor.clone();
            let meth_acc = meth.access_flags;
            if (meth_acc & ACC_ABSTRACT) != 0
                && (meth_acc & (ACC_STATIC | ACC_PRIVATE)) == 0
                && meth_name != "<init>"
                && meth_name != "<clinit>"
                && st
                    .seen_prog_abstract
                    .insert((c_idx, meth_name.clone(), meth_desc.clone()))
            {
                st.active_prog_abstract_by_owner
                    .entry(c_idx)
                    .or_default()
                    .push((meth_name.clone(), meth_desc.clone()));
                for sub_idx in collect_subtypes(c_idx, &st.subtypes) {
                    if st.loaded[sub_idx].role == ClasspathRole::Program
                        && st.reachable_class[sub_idx]
                        && (st.loaded[sub_idx].skeleton.access_flags
                            & (ACC_INTERFACE | ACC_ABSTRACT))
                            == 0
                        && let Some((impl_c, impl_m)) = resolve_concrete_method_impl(
                            sub_idx,
                            &meth_name,
                            &meth_desc,
                            st.loaded,
                            &st.name_to_idx,
                        )
                    {
                        st.mark_method_live(impl_c, impl_m);
                    }
                }
            }

            let m_desc = &skel.methods[m_idx].descriptor;
            mark_descriptor_types_in(&mut st, m_desc);
        }

        // Re-evaluate reactive keep rules and `-if` rules over newly reached / dirty classes.
        if !st.newly_reachable_classes.is_empty() || !st.dirty_classes.is_empty() {
            progressed = true;
            let newly_reached: Vec<usize> = st.newly_reachable_classes.drain(..).collect();
            for &c_idx in &newly_reached {
                if st.loaded[c_idx].role != ClasspathRole::Program {
                    continue;
                }
                for rule in &rule_index.on_reach_wild {
                    apply_keep_rule_to_class(&mut st, c_idx, rule);
                }
                let cls_name = st.loaded[c_idx].skeleton.this_class.as_str();
                if let Some(exact_rules) = rule_index.on_reach_exact.get(cls_name) {
                    for rule in exact_rules {
                        apply_keep_rule_to_class(&mut st, c_idx, rule);
                    }
                }
            }

            let mut dirty: Vec<usize> = st.dirty_classes.drain().collect();
            dirty.sort_unstable();
            for &c_idx in &dirty {
                if st.loaded[c_idx].role != ClasspathRole::Program || !st.reachable_class[c_idx] {
                    continue;
                }
                for rule in &rule_index.on_dirty_wild {
                    apply_keep_rule_to_class(&mut st, c_idx, rule);
                }
                let cls_name = st.loaded[c_idx].skeleton.this_class.as_str();
                if let Some(exact_rules) = rule_index.on_dirty_exact.get(cls_name) {
                    for rule in exact_rules {
                        apply_keep_rule_to_class(&mut st, c_idx, rule);
                    }
                }
            }

            let mut newly_instantiated = Vec::new();
            for &c_idx in &newly_reached {
                if st.loaded[c_idx].role != ClasspathRole::Program || !st.reachable_class[c_idx] {
                    continue;
                }
                for &if_idx in &if_class_only {
                    let if_rule = &rules.if_rules[if_idx];
                    let bindings = evaluate_if_condition_on_class(&st, c_idx, &if_rule.condition);
                    for caps in bindings {
                        if fired_ifs.insert((if_idx, caps.clone())) {
                            newly_instantiated
                                .push(instantiate_keep_rule(&if_rule.consequent, &caps));
                        }
                    }
                }
            }
            for &c_idx in &dirty {
                if st.loaded[c_idx].role != ClasspathRole::Program || !st.reachable_class[c_idx] {
                    continue;
                }
                for &if_idx in &if_with_members {
                    let if_rule = &rules.if_rules[if_idx];
                    let bindings = evaluate_if_condition_on_class(&st, c_idx, &if_rule.condition);
                    for caps in bindings {
                        if fired_ifs.insert((if_idx, caps.clone())) {
                            newly_instantiated
                                .push(instantiate_keep_rule(&if_rule.consequent, &caps));
                        }
                    }
                }
            }

            for new_rule in newly_instantiated {
                register_and_apply_rule(&mut st, &mut rule_index, new_rule);
            }
        }

        if !progressed
            && st.class_queue.is_empty()
            && st.field_queue.is_empty()
            && st.inst_queue.is_empty()
            && st.method_queue.is_empty()
            && st.dirty_classes.is_empty()
            && st.newly_reachable_classes.is_empty()
        {
            break;
        }
    }

    let mut classes = Vec::new();
    for (c_idx, item) in loaded.iter().enumerate() {
        if item.role != ClasspathRole::Program || !st.reachable_class[c_idx] {
            continue;
        }
        let keep_fields: Vec<(usize, KeepFlags)> = st.live_fields[c_idx]
            .iter()
            .enumerate()
            .filter_map(|(idx, &kept)| kept.then_some((idx, st.field_flags[c_idx][idx])))
            .collect();
        let keep_methods: Vec<(usize, KeepFlags)> = st.live_methods[c_idx]
            .iter()
            .enumerate()
            .filter_map(|(idx, &kept)| kept.then_some((idx, st.method_flags[c_idx][idx])))
            .collect();
        classes.push(ShakenClass {
            class_idx: c_idx,
            keep_flags: st.class_flags[c_idx],
            keep_fields,
            keep_methods,
        });
    }

    let (seeds, usage, missing_classes) = if opts.collect_diagnostics {
        build_shake_diagnostics(loaded, &st, rules)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    ShakenSet {
        classes,
        seeds,
        usage,
        missing_classes,
    }
}

fn build_shake_diagnostics(
    loaded: &[LoadedSkeleton<'_>],
    st: &ShakeState<'_>,
    rules: &RuleSet,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut seeds = Vec::new();
    let mut usage = Vec::new();

    for (c_idx, item) in loaded.iter().enumerate() {
        if item.role != ClasspathRole::Program {
            continue;
        }
        let skel = item.skeleton;
        let dot_cls = skel.this_class.replace('/', ".");
        if !st.reachable_class[c_idx] {
            usage.push(dot_cls);
            continue;
        }

        if st.class_flags[c_idx].contains(KeepFlags::KEPT_ROOT) {
            seeds.push(dot_cls.clone());
        }

        let mut dead_members = Vec::new();
        for (fi, f) in skel.fields.iter().enumerate() {
            let f_ty = jvm_type_to_dot(&f.descriptor);
            if st.live_fields[c_idx][fi] {
                if st.field_flags[c_idx][fi].contains(KeepFlags::KEPT_ROOT) {
                    seeds.push(format!("{dot_cls}: {f_ty} {}", f.name));
                }
            } else {
                dead_members.push(format!("    {f_ty} {}", f.name));
            }
        }
        for (mi, m) in skel.methods.iter().enumerate() {
            let (params, ret) = parse_jvm_method_signature(&m.descriptor);
            let sig = if m.name == "<init>" || m.name == "<clinit>" {
                format!("{}({})", m.name, params.join(","))
            } else {
                format!("{ret} {}({})", m.name, params.join(","))
            };
            if st.live_methods[c_idx][mi] {
                if st.method_flags[c_idx][mi].contains(KeepFlags::KEPT_ROOT) {
                    seeds.push(format!("{dot_cls}: {sig}"));
                }
            } else {
                dead_members.push(format!("    {sig}"));
            }
        }
        if !dead_members.is_empty() {
            usage.push(format!("{dot_cls}:"));
            usage.extend(dead_members);
        }
    }

    let mut missing_classes: Vec<String> = st
        .missing_internal
        .iter()
        .map(|s| s.replace('/', "."))
        .filter(|dot| !rules.suppresses_warning(dot))
        .map(|dot| format!("-dontwarn {dot}"))
        .collect();
    missing_classes.sort_unstable();
    missing_classes.dedup();
    seeds.sort_unstable();
    seeds.dedup();

    (seeds, usage, missing_classes)
}

fn rule_flags_for(rule: &KeepRule, global_allow_access_mod: bool) -> (KeepFlags, KeepFlags) {
    let mut fl = KeepFlags::REACHABLE | KeepFlags::KEEP_METADATA;
    if rule.modifiers.allow_shrinking {
        fl |= KeepFlags::ALLOW_SHRINKING;
    } else {
        fl |= KeepFlags::KEPT_ROOT;
    }
    if rule.modifiers.allow_obfuscation {
        fl |= KeepFlags::ALLOW_OBFUSCATION;
    } else {
        fl |= KeepFlags::PIN_NAME;
    }
    if rule.modifiers.allow_optimization {
        fl |= KeepFlags::ALLOW_OPTIMIZATION;
    } else {
        fl |= KeepFlags::NO_INLINE;
    }
    if rule.modifiers.allow_access_modification || global_allow_access_mod {
        fl |= KeepFlags::ALLOW_ACCESS_MOD;
    }
    if rule.modifiers.include_descriptor_classes {
        fl |= KeepFlags::PIN_DESCRIPTOR;
    }
    (fl, fl)
}

#[derive(Default)]
struct RuleIndex {
    on_reach_exact: FxHashMap<String, Vec<KeepRule>>,
    on_reach_wild: Vec<KeepRule>,
    on_dirty_exact: FxHashMap<String, Vec<KeepRule>>,
    on_dirty_wild: Vec<KeepRule>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RuleBucketKind {
    Static,
    OnReach,
    OnDirty,
}

fn rule_bucket_kind(rule: &KeepRule) -> RuleBucketKind {
    if rule.modifiers.allow_shrinking {
        RuleBucketKind::OnDirty
    } else if rule.kind == KeepKind::KeepClassMembers {
        RuleBucketKind::OnReach
    } else {
        RuleBucketKind::Static
    }
}

fn exact_target_internal_names(spec: &ClassSpec) -> Option<Vec<String>> {
    if spec.extends_names.is_some()
        || spec.extends_annotation.is_some()
        || spec.class_names.items.is_empty()
    {
        return None;
    }
    let mut out = Vec::with_capacity(spec.class_names.items.len());
    for item in &spec.class_names.items {
        if item.negated || item.pattern.contains(['*', '?', '<', '>', '%']) {
            return None;
        }
        let internal = item.pattern.replace('.', "/");
        if !out.contains(&internal) {
            out.push(internal);
        }
    }
    Some(out)
}

fn push_unique_rule(list: &mut Vec<KeepRule>, rule: KeepRule) {
    let dup = list
        .iter()
        .any(|r| r.kind == rule.kind && r.modifiers == rule.modifiers && r.spec == rule.spec);
    if !dup {
        list.push(rule);
    }
}

fn register_and_apply_rule(st: &mut ShakeState<'_>, index: &mut RuleIndex, rule: KeepRule) {
    let exact_targets = exact_target_internal_names(&rule.spec);
    if let Some(ref targets) = exact_targets {
        for t in targets {
            if let Some(&c_idx) = st.name_to_idx.get(t.as_str())
                && st.loaded[c_idx].role == ClasspathRole::Program
            {
                apply_keep_rule_to_class(st, c_idx, &rule);
            }
        }
    } else {
        let n = st.loaded.len();
        for c_idx in 0..n {
            if st.loaded[c_idx].role == ClasspathRole::Program {
                apply_keep_rule_to_class(st, c_idx, &rule);
            }
        }
    }

    match rule_bucket_kind(&rule) {
        RuleBucketKind::Static => {}
        RuleBucketKind::OnReach => {
            if let Some(targets) = exact_targets {
                for t in targets {
                    push_unique_rule(index.on_reach_exact.entry(t).or_default(), rule.clone());
                }
            } else {
                push_unique_rule(&mut index.on_reach_wild, rule);
            }
        }
        RuleBucketKind::OnDirty => {
            if let Some(targets) = exact_targets {
                for t in targets {
                    push_unique_rule(index.on_dirty_exact.entry(t).or_default(), rule.clone());
                }
            } else {
                push_unique_rule(&mut index.on_dirty_wild, rule);
            }
        }
    }
}

fn matches_class_spec_header(st: &ShakeState<'_>, c_idx: usize, spec: &ClassSpec) -> Option<Vec<String>> {
    let skel = st.loaded[c_idx].skeleton;
    let mut caps = matches_class_header(
        spec,
        skel.access_flags,
        &skel.this_class,
        &st.class_ann_dots[c_idx],
    )?;
    if spec.extends_annotation.is_some() || spec.extends_names.is_some() {
        let ext_caps =
            matches_any_super_spec(c_idx, spec, st.loaded, &st.name_to_idx, &st.class_ann_dots)?;
        caps.extend(ext_caps);
    }
    Some(caps)
}

fn apply_keep_rule_to_class(st: &mut ShakeState<'_>, c_idx: usize, rule: &KeepRule) {
    let is_reachable = st.reachable_class[c_idx];
    if !is_reachable && (rule.kind == KeepKind::KeepClassMembers || rule.modifiers.allow_shrinking) {
        return;
    }
    if matches_class_spec_header(st, c_idx, &rule.spec).is_none() {
        return;
    }

    match rule.kind {
        KeepKind::Keep => {
            if rule.modifiers.allow_shrinking && !is_reachable {
                return;
            }
        }
        KeepKind::KeepClassMembers => {
            if !is_reachable {
                return;
            }
        }
        KeepKind::KeepClassesWithMembers => {
            if rule.modifiers.allow_shrinking && !is_reachable {
                return;
            }
            let skel = st.loaded[c_idx].skeleton;
            let all_members_satisfied = rule.spec.members.iter().all(|ms| {
                let f_match = skel.fields.iter().enumerate().any(|(fi, f)| {
                    (!rule.modifiers.allow_shrinking || st.live_fields[c_idx][fi])
                        && matches_member_spec(
                            ms,
                            false,
                            f.access_flags,
                            &f.name,
                            &f.descriptor,
                            &st.field_ann_dots[c_idx][fi],
                        )
                        .is_some()
                });
                let m_match = skel.methods.iter().enumerate().any(|(mi, m)| {
                    (!rule.modifiers.allow_shrinking || st.live_methods[c_idx][mi])
                        && matches_member_spec(
                            ms,
                            true,
                            m.access_flags,
                            &m.name,
                            &m.descriptor,
                            &st.method_ann_dots[c_idx][mi],
                        )
                        .is_some()
                });
                f_match || m_match
            });
            if !all_members_satisfied {
                return;
            }
        }
    }

    let (cls_bits, mem_bits) = rule_flags_for(rule, st.global_access_mod);
    let keep_allowed = !rule.modifiers.allow_shrinking;
    if matches!(rule.kind, KeepKind::Keep | KeepKind::KeepClassesWithMembers) {
        if keep_allowed {
            if (st.loaded[c_idx].skeleton.access_flags & (ACC_INTERFACE | ACC_ABSTRACT)) == 0 {
                st.mark_class_instantiated(c_idx);
            } else {
                st.mark_class_reachable(c_idx);
            }
        }
        if st.reachable_class[c_idx] {
            st.class_flags[c_idx] |= cls_bits;
        }
    }

    apply_member_rules_to_class(st, c_idx, rule, mem_bits, false);

    // Per R8 RootSetBuilder (`markMatchingVisibleFields` / `markMatchingVisibleMethods` +
    // `SynthesizeMissingInterfaceMethodsForMemberRules`): non-trivial keep rules with member specs
    // also match visible inherited members on program superclasses and superinterfaces.
    if !rule.spec.members.is_empty() && !is_trivial_all_class_match(&rule.spec) {
        let mut cur_sup = st.loaded[c_idx]
            .skeleton
            .super_class
            .as_deref()
            .and_then(|s| st.name_to_idx.get(s).copied());
        let mut seen_sups: FxHashSet<usize> = FxHashSet::default();
        seen_sups.insert(c_idx);
        while let Some(sup_idx) = cur_sup {
            if !seen_sups.insert(sup_idx) {
                break;
            }
            if st.loaded[sup_idx].role != ClasspathRole::Program {
                break;
            }
            apply_member_rules_to_class(st, sup_idx, rule, mem_bits, true);
            cur_sup = st.loaded[sup_idx]
                .skeleton
                .super_class
                .as_deref()
                .and_then(|s| st.name_to_idx.get(s).copied());
        }

        // Also walk superinterfaces of `c_idx` and its superclasses.
        let mut iface_q: VecDeque<usize> = VecDeque::new();
        for &cls_i in &seen_sups {
            if st.loaded[cls_i].role != ClasspathRole::Program {
                continue;
            }
            for iface in &st.loaded[cls_i].skeleton.interfaces {
                if let Some(&ii) = st.name_to_idx.get(iface.as_str()) {
                    iface_q.push_back(ii);
                }
            }
        }
        let mut seen_ifaces: FxHashSet<usize> = FxHashSet::default();
        while let Some(ii) = iface_q.pop_front() {
            if !seen_ifaces.insert(ii) || st.loaded[ii].role != ClasspathRole::Program {
                continue;
            }
            apply_member_rules_to_class(st, ii, rule, mem_bits, true);
            for sup_i in &st.loaded[ii].skeleton.interfaces {
                if let Some(&ni) = st.name_to_idx.get(sup_i.as_str()) {
                    iface_q.push_back(ni);
                }
            }
        }
    }

    // Legacy / compat `-keep class X` (empty members) and Externalizable keep parameterless `<init>()V`.
    if matches!(rule.kind, KeepKind::Keep | KeepKind::KeepClassesWithMembers)
        && (st.loaded[c_idx].skeleton.access_flags & (ACC_INTERFACE | ACC_ABSTRACT)) == 0
    {
        let keep_default_from_empty = st.keep_default_init_on_empty_keep
            && matches!(rule.kind, KeepKind::Keep | KeepKind::KeepClassesWithMembers);
        let is_ext = keep_allowed && implements_externalizable(st, c_idx);
        if (keep_default_from_empty || is_ext)
            && let Some(init_idx) = st.loaded[c_idx]
                .skeleton
                .methods
                .iter()
                .position(|m| m.name == "<init>" && m.descriptor == "()V")
        {
            if keep_allowed {
                st.mark_method_live(c_idx, init_idx);
            }
            if st.live_methods[c_idx][init_idx] {
                if keep_default_from_empty {
                    st.method_flags[c_idx][init_idx] |= mem_bits;
                }
                if is_ext {
                    st.method_flags[c_idx][init_idx] |= KeepFlags::KEPT_ROOT;
                }
            }
        }
    }
}

fn is_trivial_all_class_match(spec: &ClassSpec) -> bool {
    spec.annotation.is_none()
        && spec.access == AccessConstraint::default()
        && spec.kind == ClassKindFilter::default()
        && spec.extends_annotation.is_none()
        && spec.extends_names.is_none()
        && spec.class_names.items.len() == 1
        && !spec.class_names.items[0].negated
        && matches!(spec.class_names.items[0].pattern.as_str(), "*" | "**")
}

fn apply_member_rules_to_class(
    st: &mut ShakeState<'_>,
    c_idx: usize,
    rule: &KeepRule,
    mem_bits: KeepFlags,
    inherited_only: bool,
) {
    let allow_shrinking = rule.modifiers.allow_shrinking;
    let num_fields = st.loaded[c_idx].skeleton.fields.len();
    for f_idx in 0..num_fields {
        if allow_shrinking && !st.live_fields[c_idx][f_idx] {
            continue;
        }
        let matched = {
            let f = &st.loaded[c_idx].skeleton.fields[f_idx];
            (!inherited_only || (f.access_flags & ACC_PRIVATE) == 0)
                && rule.spec.members.iter().any(|ms| {
                    matches_member_spec(
                        ms,
                        false,
                        f.access_flags,
                        &f.name,
                        &f.descriptor,
                        &st.field_ann_dots[c_idx][f_idx],
                    )
                    .is_some()
                })
        };
        if matched {
            if !allow_shrinking {
                st.mark_field_live(c_idx, f_idx);
            }
            if st.live_fields[c_idx][f_idx] {
                st.field_flags[c_idx][f_idx] |= mem_bits;
                if rule.modifiers.include_descriptor_classes {
                    let f_desc = st.loaded[c_idx].skeleton.fields[f_idx].descriptor.clone();
                    pin_descriptor_classes(st, &f_desc, !allow_shrinking, !rule.modifiers.allow_obfuscation);
                }
            }
        }
    }

    let num_methods = st.loaded[c_idx].skeleton.methods.len();
    for m_idx in 0..num_methods {
        if allow_shrinking && !st.live_methods[c_idx][m_idx] {
            continue;
        }
        let (matched, is_init, m_desc) = {
            let m = &st.loaded[c_idx].skeleton.methods[m_idx];
            let visible_on_super = !inherited_only
                || ((m.access_flags & ACC_PRIVATE) == 0
                    && m.name != "<init>"
                    && m.name != "<clinit>");
            let ok = visible_on_super
                && rule.spec.members.iter().any(|ms| {
                    matches_member_spec(
                        ms,
                        true,
                        m.access_flags,
                        &m.name,
                        &m.descriptor,
                        &st.method_ann_dots[c_idx][m_idx],
                    )
                    .is_some()
                });
            (ok, m.name == "<init>", m.descriptor.clone())
        };
        if matched {
            if !allow_shrinking {
                st.mark_method_live(c_idx, m_idx);
                if is_init && !inherited_only {
                    st.mark_class_instantiated(c_idx);
                }
            }
            if st.live_methods[c_idx][m_idx] {
                st.method_flags[c_idx][m_idx] |= mem_bits;
                if rule.modifiers.include_descriptor_classes {
                    pin_descriptor_classes(st, &m_desc, !allow_shrinking, !rule.modifiers.allow_obfuscation);
                }
            }
        }
    }
}

fn implements_externalizable(st: &ShakeState<'_>, c_idx: usize) -> bool {
    let mut q = VecDeque::from([c_idx]);
    let mut seen: FxHashSet<usize> = FxHashSet::default();
    while let Some(ci) = q.pop_front() {
        if !seen.insert(ci) {
            continue;
        }
        let skel = st.loaded[ci].skeleton;
        if let Some(sup) = &skel.super_class {
            if sup == "java/io/Externalizable" {
                return true;
            }
            if let Some(&si) = st.name_to_idx.get(sup.as_str()) {
                q.push_back(si);
            }
        }
        for iface in &skel.interfaces {
            if iface == "java/io/Externalizable" {
                return true;
            }
            if let Some(&ii) = st.name_to_idx.get(iface.as_str()) {
                q.push_back(ii);
            }
        }
    }
    false
}

fn is_enum_class_reflective_method(owner: &str, name: &str) -> bool {
    matches!(
        (owner, name),
        ("java/lang/Enum", "valueOf")
            | ("java/util/EnumSet", "allOf" | "noneOf" | "copyOf")
            | ("java/util/EnumMap", "<init>")
            | ("android/content/Intent", "getSerializableExtra")
            | ("android/os/Bundle", "getSerializable")
            | ("android/os/Parcel", "readSerializable")
    )
}

fn is_enum_arg_reflective_method(owner: &str, name: &str) -> bool {
    matches!(
        (owner, name),
        ("java/util/EnumSet", "of" | "range" | "complementOf")
    )
}

fn resolve_program_enum_idx(st: &ShakeState<'_>, candidate_idx: usize) -> Option<usize> {
    if st.loaded[candidate_idx].role != ClasspathRole::Program {
        return None;
    }
    let sup = st.loaded[candidate_idx].skeleton.super_class.as_deref()?;
    if sup == "java/lang/Enum" {
        return Some(candidate_idx);
    }
    if let Some(&sup_idx) = st.name_to_idx.get(sup)
        && st.loaded[sup_idx].role == ClasspathRole::Program
        && st.loaded[sup_idx].skeleton.super_class.as_deref() == Some("java/lang/Enum")
    {
        return Some(sup_idx);
    }
    None
}

fn mark_enum_values_as_reachable(st: &mut ShakeState<'_>, idx: usize) {
    let Some(enum_idx) = resolve_program_enum_idx(st, idx) else {
        return;
    };
    if !st.pinned_enum_values.insert(enum_idx) {
        return;
    }
    let skel = st.loaded[enum_idx].skeleton;
    let values_desc = format!("()[L{};", skel.this_class);
    if let Some(mi) = skel.methods.iter().position(|m| {
        (m.access_flags & ACC_STATIC) != 0 && m.name == "values" && m.descriptor == values_desc
    }) {
        st.mark_method_live(enum_idx, mi);
        st.method_flags[enum_idx][mi] |= KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME;
    }
}

fn mark_descriptor_enums(st: &mut ShakeState<'_>, desc: &str) {
    let mut rest = desc;
    while let Some(pos) = rest.find('L') {
        let after = &rest[pos + 1..];
        let Some(semi) = after.find(';') else {
            break;
        };
        let internal = &after[..semi];
        if let Some(&idx) = st.name_to_idx.get(internal) {
            mark_enum_values_as_reachable(st, idx);
        }
        rest = &after[semi + 1..];
    }
}

fn pin_descriptor_classes(
    st: &mut ShakeState<'_>,
    desc: &str,
    keep_reachable: bool,
    pin_name: bool,
) {
    let mut rest = desc;
    while let Some(pos) = rest.find('L') {
        let after = &rest[pos + 1..];
        if let Some(semi) = after.find(';') {
            let internal = &after[..semi];
            if let Some(&idx) = st.name_to_idx.get(internal)
                && st.loaded[idx].role == ClasspathRole::Program
            {
                if keep_reachable {
                    st.mark_class_reachable(idx);
                    st.class_flags[idx] |= KeepFlags::KEPT_ROOT;
                }
                if pin_name && st.reachable_class[idx] {
                    st.class_flags[idx] |= KeepFlags::PIN_NAME;
                }
            }
            rest = &after[semi + 1..];
        } else {
            break;
        }
    }
}

fn evaluate_if_condition_on_class(
    st: &ShakeState<'_>,
    c_idx: usize,
    cond: &ClassSpec,
) -> Vec<Vec<String>> {
    let Some(base_caps) = matches_class_spec_header(st, c_idx, cond) else {
        return Vec::new();
    };
    if cond.members.is_empty() {
        return vec![base_caps];
    }

    let skel = st.loaded[c_idx].skeleton;
    let mut per_spec_matches: Vec<Vec<Vec<String>>> = Vec::with_capacity(cond.members.len());
    for ms_orig in &cond.members {
        let mut ms_buf;
        let ms = if !base_caps.is_empty() {
            ms_buf = ms_orig.clone();
            r8x_proguard::substitute_member_spec(&mut ms_buf, &base_caps);
            &ms_buf
        } else {
            ms_orig
        };
        let mut spec_caps = Vec::new();
        for (fi, f) in skel.fields.iter().enumerate() {
            if !st.live_fields[c_idx][fi] {
                continue;
            }
            if let Some(caps) = matches_member_spec(
                ms,
                false,
                f.access_flags,
                &f.name,
                &f.descriptor,
                &st.field_ann_dots[c_idx][fi],
            ) {
                spec_caps.push(caps);
            }
        }
        for (mi, m) in skel.methods.iter().enumerate() {
            if !st.live_methods[c_idx][mi] {
                continue;
            }
            if let Some(caps) = matches_member_spec(
                ms,
                true,
                m.access_flags,
                &m.name,
                &m.descriptor,
                &st.method_ann_dots[c_idx][mi],
            ) {
                spec_caps.push(caps);
            }
        }
        if spec_caps.is_empty() {
            return Vec::new();
        }
        per_spec_matches.push(spec_caps);
    }

    let mut out = Vec::new();
    let mut cur = base_caps;
    collect_member_bindings(&per_spec_matches, 0, &mut cur, &mut out);
    out
}

fn collect_member_bindings(
    per_spec: &[Vec<Vec<String>>],
    idx: usize,
    cur: &mut Vec<String>,
    out: &mut Vec<Vec<String>>,
) {
    if idx == per_spec.len() {
        out.push(cur.clone());
        return;
    }
    for m_caps in &per_spec[idx] {
        let prev_len = cur.len();
        cur.extend(m_caps.iter().cloned());
        collect_member_bindings(per_spec, idx + 1, cur, out);
        cur.truncate(prev_len);
    }
}

fn mark_descriptor_types_in(st: &mut ShakeState<'_>, desc: &str) {
    let mut rest = desc;
    while let Some(pos) = rest.find('L') {
        let after = &rest[pos + 1..];
        if let Some(semi) = after.find(';') {
            let internal = &after[..semi];
            if let Some(&idx) = st.name_to_idx.get(internal) {
                st.mark_class_reachable(idx);
            }
            rest = &after[semi + 1..];
        } else {
            break;
        }
    }
}

fn matches_any_super_spec(
    c_idx: usize,
    spec: &ClassSpec,
    loaded: &[LoadedSkeleton<'_>],
    name_to_idx: &FxHashMap<&str, usize>,
    class_ann_dots: &[Vec<String>],
) -> Option<Vec<String>> {
    let mut stack = vec![c_idx];
    let mut visited = FxHashSet::default();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let skel = loaded[cur].skeleton;
        if cur != c_idx
            && let Some(caps) = matches_extends_candidate(spec, &skel.this_class, &class_ann_dots[cur])
        {
            return Some(caps);
        }
        if let Some(sup) = &skel.super_class
            && let Some(&sup_idx) = name_to_idx.get(sup.as_str())
        {
            stack.push(sup_idx);
        }
        for iface in &skel.interfaces {
            if let Some(&iface_idx) = name_to_idx.get(iface.as_str()) {
                stack.push(iface_idx);
            }
        }
    }
    None
}

fn collect_ancestors(
    c_idx: usize,
    loaded: &[LoadedSkeleton<'_>],
    name_to_idx: &FxHashMap<&str, usize>,
) -> Vec<usize> {
    let mut out = Vec::new();
    let mut stack = vec![c_idx];
    let mut visited = FxHashSet::default();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        out.push(cur);
        let skel = loaded[cur].skeleton;
        if let Some(sup) = &skel.super_class
            && let Some(&sup_idx) = name_to_idx.get(sup.as_str())
        {
            stack.push(sup_idx);
        }
        for iface in &skel.interfaces {
            if let Some(&iface_idx) = name_to_idx.get(iface.as_str()) {
                stack.push(iface_idx);
            }
        }
    }
    out
}

fn collect_subtypes(root: usize, subtypes: &[Vec<usize>]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    let mut visited = FxHashSet::default();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        out.push(cur);
        for &child in &subtypes[cur] {
            stack.push(child);
        }
    }
    out
}

fn resolve_concrete_method_impl(
    start: usize,
    name: &str,
    descriptor: &str,
    loaded: &[LoadedSkeleton<'_>],
    name_to_idx: &FxHashMap<&str, usize>,
) -> Option<(usize, usize)> {
    let mut cur = Some(start);
    let mut seen_super = FxHashSet::default();
    while let Some(idx) = cur {
        if !seen_super.insert(idx) {
            break;
        }
        let skel = loaded[idx].skeleton;
        if let Some((m_idx, m)) = skel.methods.iter().enumerate().find(|(_, m)| {
            m.name == name
                && m.descriptor == descriptor
                && (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) == 0
        }) && (m.access_flags & ACC_ABSTRACT) == 0
        {
            return (loaded[idx].role == ClasspathRole::Program).then_some((idx, m_idx));
        }
        cur = skel
            .super_class
            .as_deref()
            .and_then(|s| name_to_idx.get(s).copied());
    }

    let mut queue = VecDeque::from([start]);
    let mut visited = FxHashSet::default();
    while let Some(idx) = queue.pop_front() {
        if !visited.insert(idx) {
            continue;
        }
        let skel = loaded[idx].skeleton;
        if let Some((m_idx, m)) = skel.methods.iter().enumerate().find(|(_, m)| {
            m.name == name
                && m.descriptor == descriptor
                && (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) == 0
        }) && (m.access_flags & ACC_ABSTRACT) == 0
        {
            return (loaded[idx].role == ClasspathRole::Program).then_some((idx, m_idx));
        }
        for iface in &skel.interfaces {
            if let Some(&i_idx) = name_to_idx.get(iface.as_str()) {
                queue.push_back(i_idx);
            }
        }
        if let Some(sup) = &skel.super_class
            && let Some(&s_idx) = name_to_idx.get(sup.as_str())
        {
            queue.push_back(s_idx);
        }
    }
    None
}

fn resolve_field(
    owner: &str,
    name: &str,
    descriptor: &str,
    loaded: &[LoadedSkeleton<'_>],
    name_to_idx: &FxHashMap<&str, usize>,
) -> Option<(usize, usize)> {
    let start = *name_to_idx.get(owner)?;
    let mut visited = FxHashSet::default();
    resolve_field_rec(start, name, descriptor, loaded, name_to_idx, &mut visited)
}

fn resolve_field_rec(
    cur: usize,
    name: &str,
    descriptor: &str,
    loaded: &[LoadedSkeleton<'_>],
    name_to_idx: &FxHashMap<&str, usize>,
    visited: &mut FxHashSet<usize>,
) -> Option<(usize, usize)> {
    if !visited.insert(cur) {
        return None;
    }
    let skel = loaded[cur].skeleton;
    if let Some(f_idx) = skel
        .fields
        .iter()
        .position(|f| f.name == name && f.descriptor == descriptor)
    {
        return Some((cur, f_idx));
    }
    for iface in &skel.interfaces {
        if let Some(&i_idx) = name_to_idx.get(iface.as_str())
            && let Some(found) =
                resolve_field_rec(i_idx, name, descriptor, loaded, name_to_idx, visited)
        {
            return Some(found);
        }
    }
    if let Some(sup) = &skel.super_class
        && let Some(&s_idx) = name_to_idx.get(sup.as_str())
    {
        return resolve_field_rec(s_idx, name, descriptor, loaded, name_to_idx, visited);
    }
    None
}

fn resolve_method_hierarchy(
    owner: &str,
    name: &str,
    descriptor: &str,
    loaded: &[LoadedSkeleton<'_>],
    name_to_idx: &FxHashMap<&str, usize>,
) -> Option<(usize, usize)> {
    let start = *name_to_idx.get(owner)?;
    resolve_virtual_method(start, name, descriptor, loaded, name_to_idx)
}

fn resolve_virtual_method(
    start: usize,
    name: &str,
    descriptor: &str,
    loaded: &[LoadedSkeleton<'_>],
    name_to_idx: &FxHashMap<&str, usize>,
) -> Option<(usize, usize)> {
    let mut cur = Some(start);
    while let Some(idx) = cur {
        let skel = loaded[idx].skeleton;
        if let Some(m_idx) = skel
            .methods
            .iter()
            .position(|m| m.name == name && m.descriptor == descriptor)
        {
            return Some((idx, m_idx));
        }
        cur = skel
            .super_class
            .as_deref()
            .and_then(|s| name_to_idx.get(s).copied());
    }
    let mut queue = VecDeque::from([start]);
    let mut visited = FxHashSet::default();
    while let Some(idx) = queue.pop_front() {
        if !visited.insert(idx) {
            continue;
        }
        let skel = loaded[idx].skeleton;
        if let Some(m_idx) = skel
            .methods
            .iter()
            .position(|m| m.name == name && m.descriptor == descriptor)
        {
            return Some((idx, m_idx));
        }
        if let Some(sup) = &skel.super_class
            && let Some(&s_idx) = name_to_idx.get(sup.as_str())
        {
            queue.push_back(s_idx);
        }
        for iface in &skel.interfaces {
            if let Some(&i_idx) = name_to_idx.get(iface.as_str()) {
                queue.push_back(i_idx);
            }
        }
    }
    None
}

fn is_ann_kept_by_rules(st: &ShakeState<'_>, ann: &RawAnnotation, is_param: bool) -> bool {
    match (is_param, ann.visibility) {
        (false, AnnotationVisibility::Runtime) => st.keep_rt_anns,
        (false, AnnotationVisibility::Build) => st.keep_build_anns,
        (true, AnnotationVisibility::Runtime) => st.keep_rt_param_anns,
        (true, AnnotationVisibility::Build) => st.keep_build_param_anns,
        (_, AnnotationVisibility::System) => true,
    }
}

fn process_annotation<'a>(st: &mut ShakeState<'a>, ann: &'a RawAnnotation, is_param: bool) {
    if !is_ann_kept_by_rules(st, ann, is_param) {
        return;
    }
    trace_or_defer_annotation(st, ann);
}

fn trace_or_defer_annotation<'a>(st: &mut ShakeState<'a>, ann: &'a RawAnnotation) {
    if let Some(internal) = unwrap_array_internal_name(&ann.descriptor)
        && let Some(&idx) = st.name_to_idx.get(internal)
        && st.loaded[idx].role == ClasspathRole::Program
        && !st.reachable_class[idx]
    {
        st.deferred_anns.entry(idx).or_default().push(ann);
        return;
    }
    trace_annotation_elements(st, ann);
}

fn trace_annotation_elements<'a>(st: &mut ShakeState<'a>, ann: &'a RawAnnotation) {
    for elem in &ann.elements {
        trace_annotation_value(st, &elem.value);
    }
}

fn trace_annotation_value<'a>(st: &mut ShakeState<'a>, val: &'a AnnotationValue) {
    match val {
        AnnotationValue::Class(desc) => {
            mark_descriptor_types_in(st, desc);
        }
        AnnotationValue::Enum {
            type_desc,
            const_name,
        } => {
            mark_descriptor_types_in(st, type_desc);
            if let Some(owner) = unwrap_array_internal_name(type_desc)
                && let Some((fc, ff)) =
                    resolve_field(owner, const_name, type_desc, st.loaded, &st.name_to_idx)
            {
                st.mark_field_live(fc, ff);
            }
        }
        AnnotationValue::Method {
            owner,
            name,
            descriptor,
        } => {
            if let Some((mc, mm)) =
                resolve_method_hierarchy(owner, name, descriptor, st.loaded, &st.name_to_idx)
            {
                st.mark_method_live(mc, mm);
            }
        }
        AnnotationValue::Annotation(nested) => {
            trace_or_defer_annotation(st, nested);
        }
        AnnotationValue::Array(items) => {
            for item in items {
                trace_annotation_value(st, item);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use r8x_classfile::{
        BootstrapMethod, FieldSkeleton, InvokeDynamicRef, MemberRef, MethodRefs, MethodSkeleton,
    };
    use r8x_proguard::parse_rules_str;

    fn empty_skel(name: &str) -> ClassSkeleton {
        ClassSkeleton {
            minor_version: 0,
            major_version: 65,
            access_flags: 0x0001,
            this_class: name.to_owned(),
            super_class: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            source_file: None,
            signature: None,
            bootstrap_methods: Vec::new(),
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
        }
    }

    #[test]
    fn evaluates_if_backrefs_serviceloader_allowshrinking_and_record_field_handles() {
        let mut entry = empty_skel("app/Entry");
        entry.methods.push(MethodSkeleton {
            access_flags: 0x0009,
            name: "main".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: vec![RawAnnotation {
                descriptor: "Landroidx/annotation/DoNotInline;".to_owned(),
                visibility: AnnotationVisibility::Build,
                elements: Vec::new(),
            }],
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs {
                referenced_classes: vec!["app/MyService".to_owned(), "dto/UserDto".to_owned()],
                instantiated_classes: vec!["app/Rec".to_owned()],
                field_refs: vec![MemberRef {
                    owner: "dto/UserDto".to_owned(),
                    name: "Companion".to_owned(),
                    descriptor: "Ldto/UserDto$Companion;".to_owned(),
                    is_interface: false,
                }],
                method_refs: vec![(
                    InvokeKind::Virtual,
                    MemberRef {
                        owner: "app/Rec".to_owned(),
                        name: "toString".to_owned(),
                        descriptor: "()Ljava/lang/String;".to_owned(),
                        is_interface: false,
                    },
                )],
                ..Default::default()
            },
        });

        let mut dto = empty_skel("dto/UserDto");
        dto.annotations.push(RawAnnotation {
            descriptor: "Lkotlinx/serialization/Serializable;".to_owned(),
            visibility: AnnotationVisibility::Runtime,
            elements: Vec::new(),
        });
        dto.fields.push(FieldSkeleton {
            access_flags: 0x0019,
            name: "Companion".to_owned(),
            descriptor: "Ldto/UserDto$Companion;".to_owned(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
        });

        let mut dto_comp = empty_skel("dto/UserDto$Companion");
        dto_comp.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "serializer".to_owned(),
            descriptor: "()Ljava/lang/Object;".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let mut dead_dto = empty_skel("dto/UnusedDto");
        dead_dto.annotations.push(RawAnnotation {
            descriptor: "Lkotlinx/serialization/Serializable;".to_owned(),
            visibility: AnnotationVisibility::Runtime,
            elements: Vec::new(),
        });
        dead_dto.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "dead".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let svc_iface = empty_skel("app/MyService");
        let mut svc_impl = empty_skel("app/ServiceImpl");
        svc_impl.interfaces.push("app/MyService".to_owned());
        svc_impl.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "<init>".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let mut rec = empty_skel("app/Rec");
        rec.fields.push(FieldSkeleton {
            access_flags: 0x0012,
            name: "val".to_owned(),
            descriptor: "I".to_owned(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
        });
        rec.bootstrap_methods.push(BootstrapMethod {
            handle: r8x_classfile::MethodHandleRef {
                kind: MethodHandleKind::InvokeStatic,
                owner: "java/lang/runtime/ObjectMethods".to_owned(),
                name: "bootstrap".to_owned(),
                descriptor: "()Ljava/lang/Object;".to_owned(),
                is_interface: false,
            },
            args: vec![
                ConstValue::Class("app/Rec".to_owned()),
                ConstValue::String("val".to_owned()),
                ConstValue::MethodHandle(r8x_classfile::MethodHandleRef {
                    kind: MethodHandleKind::GetField,
                    owner: "app/Rec".to_owned(),
                    name: "val".to_owned(),
                    descriptor: "I".to_owned(),
                    is_interface: false,
                }),
            ],
        });
        rec.methods.push(MethodSkeleton {
            access_flags: 0x0011,
            name: "toString".to_owned(),
            descriptor: "()Ljava/lang/String;".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs {
                indy_calls: vec![InvokeDynamicRef {
                    bsm_index: 0,
                    name: "toString".to_owned(),
                    descriptor: "(Lapp/Rec;)Ljava/lang/String;".to_owned(),
                }],
                ..Default::default()
            },
        });

        let mut keep_if_all = empty_skel("app/KeepIfAll");
        keep_if_all.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "alpha".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let skels = [
            entry,
            dto,
            dto_comp,
            dead_dto,
            svc_iface,
            svc_impl,
            rec,
            keep_if_all,
        ];
        let loaded: Vec<LoadedSkeleton<'_>> = skels
            .iter()
            .map(|s| LoadedSkeleton {
                role: ClasspathRole::Program,
                skeleton: s,
            })
            .collect();

        let rules = parse_rules_str(
            r#"
            -keep class app.Entry { public static void main(); }
            -keepnames class dto.UnusedDto { *; }
            -keepclasseswithmembers class * {
                void alpha();
                int missingField;
            }
            -if @kotlinx.serialization.Serializable class ** {
                static **$* *;
            }
            -keepclassmembers class <2>$<3> {
                java.lang.Object serializer(...);
            }
            "#,
        )
        .unwrap();

        let services = vec![("app/MyService".to_owned(), vec!["app/ServiceImpl".to_owned()])];
        let shaken = shake_program(&loaded, &rules, &services);

        let name_of = |sc: &ShakenClass| skels[sc.class_idx].this_class.as_str();
        let kept_names: Vec<&str> = shaken.classes.iter().map(name_of).collect();

        assert!(kept_names.contains(&"app/Entry"));
        assert!(kept_names.contains(&"dto/UserDto"));
        assert!(kept_names.contains(&"dto/UserDto$Companion"));
        assert!(kept_names.contains(&"app/ServiceImpl"));
        assert!(kept_names.contains(&"app/MyService"));
        let svc_cls = shaken
            .classes
            .iter()
            .find(|c| name_of(c) == "app/MyService")
            .unwrap();
        assert!(svc_cls.keep_flags.contains(KeepFlags::KEPT_ROOT));
        assert!(kept_names.contains(&"app/Rec"));
        // UnusedDto has -keepnames (`allowshrinking`) and KeepIfAll is missing `missingField`: both shrunk!
        assert!(!kept_names.contains(&"dto/UnusedDto"));
        assert!(!kept_names.contains(&"app/KeepIfAll"));

        let comp = shaken.classes.iter().find(|c| name_of(c) == "dto/UserDto$Companion").unwrap();
        assert_eq!(comp.keep_methods.len(), 1);

        let rec_cls = shaken.classes.iter().find(|c| name_of(c) == "app/Rec").unwrap();
        assert_eq!(rec_cls.keep_fields.len(), 1);

        let entry_cls = shaken.classes.iter().find(|c| name_of(c) == "app/Entry").unwrap();
        assert!(entry_cls.keep_methods[0].1.contains(KeepFlags::NO_INLINE));
    }

    #[test]
    fn indexed_if_exact_target_allowshrinking_and_on_reach_rules_work() {
        let mut entry = empty_skel("app/Main");
        entry.methods.push(MethodSkeleton {
            access_flags: 0x0009,
            name: "run".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs {
                referenced_classes: vec!["app/LazyTarget".to_owned(), "app/FlagTarget".to_owned()],
                method_refs: vec![(
                    InvokeKind::Static,
                    MemberRef {
                        owner: "app/FlagTarget".to_owned(),
                        name: "ping".to_owned(),
                        descriptor: "()V".to_owned(),
                        is_interface: false,
                    },
                )],
                ..Default::default()
            },
        });

        let mut lazy = empty_skel("app/LazyTarget");
        lazy.annotations.push(RawAnnotation {
            descriptor: "Lapp/Trigger;".to_owned(),
            visibility: AnnotationVisibility::Runtime,
            elements: Vec::new(),
        });
        lazy.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "onTrigger".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let mut flag_target = empty_skel("app/FlagTarget");
        flag_target.methods.push(MethodSkeleton {
            access_flags: 0x0009,
            name: "ping".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let mut dead_target = empty_skel("app/Unreached");
        dead_target.annotations.push(RawAnnotation {
            descriptor: "Lapp/Trigger;".to_owned(),
            visibility: AnnotationVisibility::Runtime,
            elements: Vec::new(),
        });
        dead_target.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "onTrigger".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let skels = [entry, lazy, flag_target, dead_target];
        let loaded: Vec<LoadedSkeleton<'_>> = skels
            .iter()
            .map(|s| LoadedSkeleton {
                role: ClasspathRole::Program,
                skeleton: s,
            })
            .collect();
        let rules = parse_rules_str(
            r#"
            -keep class app.Main { public static void run(); }
            -if @app.Trigger class **
            -keepclassmembers class <1> {
                void onTrigger();
            }
            -if class app.Main
            -keepnames class app.FlagTarget {
                public static void ping();
            }
            "#,
        )
        .unwrap();

        let shaken = shake_program(&loaded, &rules, &[]);
        let name_of = |sc: &ShakenClass| skels[sc.class_idx].this_class.as_str();
        let lazy_cls = shaken.classes.iter().find(|c| name_of(c) == "app/LazyTarget").unwrap();
        assert_eq!(lazy_cls.keep_methods.len(), 1);
        assert!(lazy_cls.keep_methods[0].1.contains(KeepFlags::PIN_NAME));

        let flag_cls = shaken.classes.iter().find(|c| name_of(c) == "app/FlagTarget").unwrap();
        assert!(flag_cls.keep_flags.contains(KeepFlags::PIN_NAME));
        assert!(flag_cls.keep_methods[0].1.contains(KeepFlags::PIN_NAME));

        assert!(!shaken.classes.iter().any(|c| name_of(c) == "app/Unreached"));
    }

    #[test]
    fn keeps_inherited_external_interface_impl_on_uninstantiated_superclass_and_live_abstract_impl() {
        let mut ext_cb = empty_skel("android/app/Application$ActivityLifecycleCallbacks");
        ext_cb.access_flags = 0x0601; // public interface abstract
        ext_cb.super_class = Some("java/lang/Object".to_owned());
        ext_cb.methods.push(MethodSkeleton {
            access_flags: 0x0401, // public abstract
            name: "onActivityCreated".to_owned(),
            descriptor: "(Ljava/lang/Object;Ljava/lang/Object;)V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let mut base = empty_skel("androidx/lifecycle/EmptyActivityLifecycleCallbacks");
        base.access_flags = 0x0001; // concrete class
        base.interfaces.push("android/app/Application$ActivityLifecycleCallbacks".to_owned());
        base.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "<init>".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });
        base.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "onActivityCreated".to_owned(),
            descriptor: "(Ljava/lang/Object;Ljava/lang/Object;)V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let mut sub = empty_skel("androidx/lifecycle/ProcessCallback");
        sub.super_class = Some("androidx/lifecycle/EmptyActivityLifecycleCallbacks".to_owned());
        sub.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "<init>".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let mut prog_iface = empty_skel("app/LiveIface");
        prog_iface.access_flags = 0x0601;
        prog_iface.methods.push(MethodSkeleton {
            access_flags: 0x0401,
            name: "ping".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let mut prog_impl = empty_skel("app/LiveImpl");
        prog_impl.interfaces.push("app/LiveIface".to_owned());
        prog_impl.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "ping".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let mut main_cls = empty_skel("app/Entry");
        main_cls.methods.push(MethodSkeleton {
            access_flags: 0x0009,
            name: "main".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs {
                instantiated_classes: vec!["androidx/lifecycle/ProcessCallback".to_owned()],
                referenced_classes: vec!["app/LiveImpl".to_owned()],
                method_refs: vec![
                    (
                        InvokeKind::Special,
                        MemberRef {
                            owner: "androidx/lifecycle/ProcessCallback".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "()V".to_owned(),
                            is_interface: false,
                        },
                    ),
                    (
                        InvokeKind::Interface,
                        MemberRef {
                            owner: "app/LiveIface".to_owned(),
                            name: "ping".to_owned(),
                            descriptor: "()V".to_owned(),
                            is_interface: true,
                        },
                    ),
                ],
                ..Default::default()
            },
        });

        let skels = [ext_cb, base, sub, prog_iface, prog_impl, main_cls];
        let loaded = vec![
            LoadedSkeleton { role: ClasspathRole::Boot, skeleton: &skels[0] },
            LoadedSkeleton { role: ClasspathRole::Program, skeleton: &skels[1] },
            LoadedSkeleton { role: ClasspathRole::Program, skeleton: &skels[2] },
            LoadedSkeleton { role: ClasspathRole::Program, skeleton: &skels[3] },
            LoadedSkeleton { role: ClasspathRole::Program, skeleton: &skels[4] },
            LoadedSkeleton { role: ClasspathRole::Program, skeleton: &skels[5] },
        ];
        let rules = parse_rules_str("-keep class app.Entry { public static void main(); }").unwrap();
        let shaken = shake_program(&loaded, &rules, &[]);
        let base_kept = shaken
            .classes
            .iter()
            .find(|c| skels[c.class_idx].this_class == "androidx/lifecycle/EmptyActivityLifecycleCallbacks")
            .unwrap();
        assert!(
            base_kept
                .keep_methods
                .iter()
                .any(|(mi, _)| skels[1].methods[*mi].name == "onActivityCreated")
        );
        let impl_kept = shaken
            .classes
            .iter()
            .find(|c| skels[c.class_idx].this_class == "app/LiveImpl")
            .unwrap();
        assert!(
            impl_kept
                .keep_methods
                .iter()
                .any(|(mi, _)| skels[4].methods[*mi].name == "ping")
        );
    }

    #[test]
    fn atomic_field_updater_and_get_declared_field_pin_target_fields() {
        let mut waiter = empty_skel("app/Waiter");
        waiter.fields.push(FieldSkeleton {
            access_flags: 0x0040, // volatile package-private
            name: "thread".to_owned(),
            descriptor: "Ljava/lang/Thread;".to_owned(),
            signature: None,
            constant_value: None,
            annotations: Vec::new(),
        });
        waiter.fields.push(FieldSkeleton {
            access_flags: 0x0002, // non-volatile secret field read via getDeclaredField
            name: "secret".to_owned(),
            descriptor: "Ljava/lang/String;".to_owned(),
            signature: None,
            constant_value: None,
            annotations: Vec::new(),
        });
        waiter.fields.push(FieldSkeleton {
            access_flags: 0x0002, // unreferenced private field
            name: "unused".to_owned(),
            descriptor: "I".to_owned(),
            signature: None,
            constant_value: None,
            annotations: Vec::new(),
        });

        let mut main_cls = empty_skel("app/Main");
        main_cls.methods.push(MethodSkeleton {
            access_flags: 0x0009,
            name: "main".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs {
                referenced_classes: vec!["app/Waiter".to_owned()],
                string_constants: vec!["thread".to_owned(), "secret".to_owned()],
                method_refs: vec![
                    (
                        InvokeKind::Static,
                        MemberRef {
                            owner: "java/util/concurrent/atomic/AtomicReferenceFieldUpdater".to_owned(),
                            name: "newUpdater".to_owned(),
                            descriptor: "(Ljava/lang/Class;Ljava/lang/Class;Ljava/lang/String;)Ljava/util/concurrent/atomic/AtomicReferenceFieldUpdater;".to_owned(),
                            is_interface: false,
                        },
                    ),
                    (
                        InvokeKind::Virtual,
                        MemberRef {
                            owner: "java/lang/Class".to_owned(),
                            name: "getDeclaredField".to_owned(),
                            descriptor: "(Ljava/lang/String;)Ljava/lang/reflect/Field;".to_owned(),
                            is_interface: false,
                        },
                    ),
                ],
                ..Default::default()
            },
        });

        let skels = [waiter, main_cls];
        let loaded = vec![
            LoadedSkeleton { role: ClasspathRole::Program, skeleton: &skels[0] },
            LoadedSkeleton { role: ClasspathRole::Program, skeleton: &skels[1] },
        ];
        let rules = parse_rules_str("-keep class app.Main { public static void main(); }").unwrap();
        let shaken = shake_program(&loaded, &rules, &[]);
        let waiter_kept = shaken
            .classes
            .iter()
            .find(|c| skels[c.class_idx].this_class == "app/Waiter")
            .expect("app/Waiter should be reachable");
        let thread_flags = waiter_kept
            .keep_fields
            .iter()
            .find(|(fi, _)| skels[0].fields[*fi].name == "thread")
            .map(|(_, fl)| *fl)
            .expect("volatile field 'thread' must be kept");
        assert!(thread_flags.contains(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME));
        let secret_flags = waiter_kept
            .keep_fields
            .iter()
            .find(|(fi, _)| skels[0].fields[*fi].name == "secret")
            .map(|(_, fl)| *fl)
            .expect("getDeclaredField target 'secret' must be kept");
        assert!(secret_flags.contains(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME));
        assert!(
            !waiter_kept
                .keep_fields
                .iter()
                .any(|(fi, _)| skels[0].fields[*fi].name == "unused")
        );
    }

    #[test]
    fn enum_values_method_is_kept_and_pinned_for_reflective_enum_apis() {
        let mk_enum = |name: &str| {
            let mut e = empty_skel(name);
            e.access_flags = 0x4011; // public final enum
            e.super_class = Some("java/lang/Enum".to_owned());
            let desc = format!("L{name};");
            let arr_desc = format!("[{desc}");
            e.fields.push(FieldSkeleton {
                access_flags: 0x4019,
                name: "A".to_owned(),
                descriptor: desc.clone(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
            });
            e.methods.push(MethodSkeleton {
                access_flags: 0x0009,
                name: "values".to_owned(),
                descriptor: format!("(){arr_desc}"),
                code_range: None,
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                refs: MethodRefs::default(),
            });
            e.methods.push(MethodSkeleton {
                access_flags: 0x0009,
                name: "valueOf".to_owned(),
                descriptor: format!("(Ljava/lang/String;){desc}"),
                code_range: None,
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                refs: MethodRefs {
                    referenced_classes: vec!["java/lang/Enum".to_owned(), name.to_owned()],
                    const_classes: vec![name.to_owned()],
                    method_refs: vec![(
                        InvokeKind::Static,
                        MemberRef {
                            owner: "java/lang/Enum".to_owned(),
                            name: "valueOf".to_owned(),
                            descriptor: "(Ljava/lang/Class;Ljava/lang/String;)Ljava/lang/Enum;"
                                .to_owned(),
                            is_interface: false,
                        },
                    )],
                    ..Default::default()
                },
            });
            e
        };

        let e_valof = mk_enum("p/EnumValOf");
        let e_const = mk_enum("p/EnumConsts");
        let e_set = mk_enum("p/EnumInSet");
        let e_unrel = mk_enum("p/EnumDirectOnly");

        let mut main_cls = empty_skel("p/Main");
        main_cls.methods.push(MethodSkeleton {
            access_flags: 0x0009,
            name: "main".to_owned(),
            descriptor: "([Ljava/lang/String;)V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs {
                referenced_classes: vec![
                    "p/EnumValOf".to_owned(),
                    "p/EnumConsts".to_owned(),
                    "p/EnumInSet".to_owned(),
                    "java/lang/Class".to_owned(),
                    "java/util/EnumSet".to_owned(),
                ],
                const_classes: vec!["p/EnumConsts".to_owned()],
                field_refs: vec![MemberRef {
                    owner: "p/EnumInSet".to_owned(),
                    name: "A".to_owned(),
                    descriptor: "Lp/EnumInSet;".to_owned(),
                    is_interface: false,
                }],
                method_refs: vec![
                    (
                        InvokeKind::Static,
                        MemberRef {
                            owner: "p/EnumValOf".to_owned(),
                            name: "valueOf".to_owned(),
                            descriptor: "(Ljava/lang/String;)Lp/EnumValOf;".to_owned(),
                            is_interface: false,
                        },
                    ),
                    (
                        InvokeKind::Virtual,
                        MemberRef {
                            owner: "java/lang/Class".to_owned(),
                            name: "getEnumConstants".to_owned(),
                            descriptor: "()[Ljava/lang/Object;".to_owned(),
                            is_interface: false,
                        },
                    ),
                    (
                        InvokeKind::Static,
                        MemberRef {
                            owner: "java/util/EnumSet".to_owned(),
                            name: "of".to_owned(),
                            descriptor: "(Ljava/lang/Enum;)Ljava/util/EnumSet;".to_owned(),
                            is_interface: false,
                        },
                    ),
                    (
                        InvokeKind::Static,
                        MemberRef {
                            owner: "p/Helper".to_owned(),
                            name: "clsLit".to_owned(),
                            descriptor: "()Ljava/lang/Class;".to_owned(),
                            is_interface: false,
                        },
                    ),
                ],
                ..Default::default()
            },
        });

        let mut helper_cls = empty_skel("p/Helper");
        helper_cls.methods.push(MethodSkeleton {
            access_flags: 0x0009,
            name: "clsLit".to_owned(),
            descriptor: "()Ljava/lang/Class;".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs {
                const_classes: vec!["p/EnumDirectOnly".to_owned()],
                referenced_classes: vec!["p/EnumDirectOnly".to_owned()],
                ..Default::default()
            },
        });

        let skels = [e_valof, e_const, e_set, e_unrel, main_cls, helper_cls];
        let loaded: Vec<LoadedSkeleton<'_>> = skels
            .iter()
            .map(|s| LoadedSkeleton {
                role: ClasspathRole::Program,
                skeleton: s,
            })
            .collect();
        let rules = parse_rules_str("-keep class p.Main { public static void main(java.lang.String[]); }").unwrap();
        let shaken = shake_program(&loaded, &rules, &[]);
        for expected_pinned in ["p/EnumValOf", "p/EnumConsts", "p/EnumInSet"] {
            let idx = skels.iter().position(|s| s.this_class == expected_pinned).unwrap();
            let sc = shaken
                .classes
                .iter()
                .find(|c| c.class_idx == idx)
                .unwrap_or_else(|| panic!("expected {expected_pinned} kept"));
            let val_fl = sc
                .keep_methods
                .iter()
                .find(|(mi, _)| skels[idx].methods[*mi].name == "values")
                .map(|(_, fl)| *fl)
                .unwrap_or_else(|| panic!("expected {expected_pinned}.values() kept"));
            assert!(val_fl.contains(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME));
        }
        let unrel_idx = skels.iter().position(|s| s.this_class == "p/EnumDirectOnly").unwrap();
        if let Some(sc) = shaken.classes.iter().find(|c| c.class_idx == unrel_idx) {
            assert!(!sc.keep_methods.iter().any(|(mi, _)| skels[unrel_idx].methods[*mi].name == "values"));
        }
    }

    #[test]
    fn keep_extends_pins_inherited_members_and_empty_keep_honors_strict_mode() {
        let mut alpha = empty_skel("p/Alpha");
        alpha.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "am".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });
        alpha.methods.push(MethodSkeleton {
            access_flags: 0x0009,
            name: "as".to_owned(),
            descriptor: "()I".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });
        alpha.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "<init>".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let mut beta = empty_skel("p/Beta");
        beta.super_class = Some("p/Alpha".to_owned());
        beta.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "bm".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let mut plug = empty_skel("p/Plug");
        plug.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "<init>".to_owned(),
            descriptor: "()V".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });
        plug.methods.push(MethodSkeleton {
            access_flags: 0x0001,
            name: "v".to_owned(),
            descriptor: "()I".to_owned(),
            code_range: None,
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            refs: MethodRefs::default(),
        });

        let skels = [alpha, beta, plug];
        let loaded: Vec<LoadedSkeleton<'_>> = skels
            .iter()
            .map(|s| LoadedSkeleton {
                role: ClasspathRole::Program,
                skeleton: s,
            })
            .collect();
        let rules = parse_rules_str(
            "-keep class * extends p.Alpha { *; }\n-keep class p.Plug\n",
        )
        .unwrap();

        let compat = shake_program_with_options(
            &loaded,
            &rules,
            &[],
            ShakeOptions {
                full_mode: true,
                strict_full_mode_for_keep_rules: false,
                disable_tree_shaking: false,
                ..Default::default()
            },
        );
        let alpha_sc = compat.classes.iter().find(|c| c.class_idx == 0).unwrap();
        assert!(alpha_sc.keep_methods.iter().any(|(mi, _)| skels[0].methods[*mi].name == "am"));
        assert!(alpha_sc.keep_methods.iter().any(|(mi, _)| skels[0].methods[*mi].name == "as"));
        let plug_compat = compat.classes.iter().find(|c| c.class_idx == 2).unwrap();
        assert!(plug_compat.keep_flags.contains(KeepFlags::INSTANTIATED));
        assert!(
            plug_compat.keep_methods.iter().any(|(mi, _)| skels[2].methods[*mi].name == "<init>"),
            "legacy/compat keep class X must retain <init>()V"
        );

        let strict = shake_program_with_options(
            &loaded,
            &rules,
            &[],
            ShakeOptions {
                full_mode: true,
                strict_full_mode_for_keep_rules: true,
                disable_tree_shaking: false,
                ..Default::default()
            },
        );
        let plug_strict = strict.classes.iter().find(|c| c.class_idx == 2).unwrap();
        assert!(plug_strict.keep_flags.contains(KeepFlags::INSTANTIATED));
        assert!(
            !plug_strict.keep_methods.iter().any(|(mi, _)| skels[2].methods[*mi].name == "<init>"),
            "strict_full_mode_for_keep_rules=true removes unreferenced <init>()V matching R8"
        );
    }
}
