//! Class Staticizer: promotes non-escaping `$Companion` and stateless singleton `object`
//! instance methods onto their host class as `public static` methods, eliminating singleton
//! fields, allocations, and dead singleton classes.

use super::{
    ACC_ABSTRACT, ACC_ANNOTATION, ACC_FINAL, ACC_INTERFACE, ACC_NATIVE, ACC_PRIVATE,
    ACC_PROTECTED, ACC_PUBLIC, ACC_STATIC, ACC_SYNCHRONIZED, count_value_defs, count_value_uses,
    descriptor_to_internal_opt, insn_may_throw, package_of, visit_insn_uses, visit_term_uses,
};
use crate::ir::{
    DexInvokeKind, ExternalHierarchy, IrClass, IrInsn, IrMethod, IrProgram, IrType, Terminator,
    ValueId, parse_method_descriptor,
};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

const ACC_ENUM: u16 = 0x4000;

#[derive(Clone)]
struct ClinitRemoval {
    ni_si: usize,
    init_si: usize,
    ps_si: usize,
    has_other_side_effects: bool,
}

#[derive(Clone)]
struct ValidatedSingleton {
    cls_idx: usize,
    host_cls_idx: usize,
    host_cls_name: String,
    host_field_idx: usize,
    host_field_name: String,
    self_hosted: bool,
    clinit_removal: ClinitRemoval,
    candidate_method_idxs: Vec<usize>,
    method_sigs: FxHashSet<(String, String)>,
}

struct AccessLookup<'a> {
    cls_flags: FxHashMap<&'a str, u16>,
    members: FxHashMap<&'a str, FxHashMap<&'a str, Vec<(&'a str, u16)>>>,
}

impl<'a> AccessLookup<'a> {
    fn build(program: &'a IrProgram) -> Self {
        let mut cls_flags =
            FxHashMap::with_capacity_and_hasher(program.classes.len(), Default::default());
        let mut members: FxHashMap<&'a str, FxHashMap<&'a str, Vec<(&'a str, u16)>>> =
            FxHashMap::with_capacity_and_hasher(program.classes.len(), Default::default());
        for cls in &program.classes {
            cls_flags.insert(cls.name.as_str(), cls.access_flags);
            let mut by_name: FxHashMap<&'a str, Vec<(&'a str, u16)>> = FxHashMap::default();
            for f in &cls.fields {
                by_name
                    .entry(f.name.as_str())
                    .or_default()
                    .push((f.descriptor.as_str(), f.access_flags));
            }
            for m in &cls.methods {
                by_name
                    .entry(m.name.as_str())
                    .or_default()
                    .push((m.descriptor.as_str(), m.access_flags));
            }
            if !by_name.is_empty() {
                members.insert(cls.name.as_str(), by_name);
            }
        }
        Self { cls_flags, members }
    }

    fn member_flags(&self, owner: &str, name: &str, descriptor: &str) -> Option<u16> {
        self.members
            .get(owner)?
            .get(name)?
            .iter()
            .find(|&&(d, _)| d == descriptor)
            .map(|&(_, flags)| flags)
    }

    fn cls_references_non_public(&self, cls: &IrClass, ext: &ExternalHierarchy) -> bool {
        let is_cls_non_pub = |c: &str| -> bool {
            if c == cls.name {
                return false;
            }
            if let Some(&cf) = self.cls_flags.get(c) {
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

        if cls.interfaces.iter().any(|iface| is_cls_non_pub(iface))
            || cls.fields.iter().any(|f| check_desc(&f.descriptor))
        {
            return true;
        }
        for m in &cls.methods {
            if let Some((params, ret)) = crate::ir::parse_method_descriptor(&m.descriptor)
                && (params.into_iter().any(check_desc) || check_desc(ret))
            {
                return true;
            }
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
                            if owner != &cls.name {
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
        }
        false
    }
}

/// Staticize eligible non-escaping `$Companion` and Kotlin `object` singletons onto their host
/// class as `public static` methods.
pub fn staticize_singletons(program: &mut IrProgram, ext: &ExternalHierarchy) {
    if program.classes.is_empty() {
        return;
    }

    let mut has_subclass: FxHashSet<&str> = FxHashSet::default();
    for cls in &program.classes {
        if let Some(sup) = &cls.super_name {
            has_subclass.insert(sup.as_str());
        }
        for iface in &cls.interfaces {
            has_subclass.insert(iface.as_str());
        }
    }

    // Map descriptor `LC;` -> all `(host_cls_idx, field_idx)` fields in program.
    let mut fields_by_desc: FxHashMap<&str, Vec<(usize, usize)>> = FxHashMap::default();
    for (ci, cls) in program.classes.iter().enumerate() {
        for (fi, f) in cls.fields.iter().enumerate() {
            if f.descriptor.starts_with('L') {
                fields_by_desc
                    .entry(f.descriptor.as_str())
                    .or_default()
                    .push((ci, fi));
            }
        }
    }

    let access = AccessLookup::build(program);
    let mut prelim: FxHashMap<&str, ValidatedSingleton> = FxHashMap::default();

    for (ci, cls) in program.classes.iter().enumerate() {
        let Some(cand) = analyze_singleton_candidate(ci, cls, &has_subclass, &fields_by_desc, program, &access, ext)
        else {
            continue;
        };
        prelim.insert(cls.name.as_str(), cand);
    }

    if prelim.is_empty() {
        return;
    }

    // Prevent chain rewriting where a host class itself is also a staticized singleton.
    let prelim_names: FxHashSet<String> = prelim.keys().map(|&s| s.to_owned()).collect();
    prelim.retain(|&c_name, v| v.host_cls_name == c_name || !prelim_names.contains(&v.host_cls_name));
    if prelim.is_empty() {
        return;
    }

    // Global parallel escape & GetStatic call-site verification.
    let rejected: FxHashSet<String> = program
        .classes
        .par_iter()
        .fold(FxHashSet::<String>::default, |mut bad, cls| {
            check_class_safety_for_staticize(cls, &prelim, &mut bad);
            bad
        })
        .reduce(FxHashSet::default, |mut a, b| {
            a.extend(b);
            a
        });

    let mut chosen: Vec<ValidatedSingleton> = prelim
        .into_values()
        .filter(|v| !rejected.contains(&program.classes[v.cls_idx].name))
        .collect();
    if chosen.is_empty() {
        return;
    }
    chosen.sort_by_key(|v| v.cls_idx);

    // Ensure at most one candidate removes/mutates per host `<clinit>` safely (if two different
    // Companions target the same `H`, support both cleanly via sorted statement deletions).
    let mut c_to_info: FxHashMap<String, usize> = FxHashMap::default();
    let mut field_to_c: FxHashMap<(String, String, String), String> = FxHashMap::default();
    for (vi, v) in chosen.iter().enumerate() {
        let c_name = program.classes[v.cls_idx].name.clone();
        c_to_info.insert(c_name.clone(), vi);
        let c_desc = format!("L{c_name};");
        field_to_c.insert(
            (
                v.host_cls_name.clone(),
                v.host_field_name.clone(),
                c_desc,
            ),
            c_name,
        );
    }

    // Compute collision-free static method names on each host class.
    let mut host_used_sigs: FxHashMap<usize, FxHashSet<(String, String)>> = FxHashMap::default();
    for v in &chosen {
        host_used_sigs
            .entry(v.host_cls_idx)
            .or_insert_with(|| {
                let mut set = FxHashSet::default();
                for (mi, m) in program.classes[v.host_cls_idx].methods.iter().enumerate() {
                    if v.self_hosted && v.candidate_method_idxs.contains(&mi) {
                        continue;
                    }
                    set.insert((m.name.clone(), m.descriptor.clone()));
                }
                set
            });
    }

    // `(c_name, orig_name, orig_desc) -> (host_name, new_static_name)`
    let mut call_redirects: FxHashMap<(String, String, String), (String, String)> =
        FxHashMap::default();
    let mut per_singleton_new_names: Vec<Vec<(usize, String)>> = vec![Vec::new(); chosen.len()];

    for (vi, v) in chosen.iter().enumerate() {
        let c_cls = &program.classes[v.cls_idx];
        let used = host_used_sigs.get_mut(&v.host_cls_idx).unwrap();
        for &mi in &v.candidate_method_idxs {
            let m = &c_cls.methods[mi];
            let new_name = if used.insert((m.name.clone(), m.descriptor.clone())) {
                m.name.clone()
            } else {
                let mut k = 0usize;
                loop {
                    let cand = if k == 0 {
                        format!("{}$st", m.name)
                    } else {
                        format!("{}$st_{k}", m.name)
                    };
                    k += 1;
                    if used.insert((cand.clone(), m.descriptor.clone())) {
                        break cand;
                    }
                }
            };
            call_redirects.insert(
                (c_cls.name.clone(), m.name.clone(), m.descriptor.clone()),
                (v.host_cls_name.clone(), new_name.clone()),
            );
            per_singleton_new_names[vi].push((mi, new_name));
        }
    }

    // 1. Update host `<clinit>` & remove host static fields, and move/convert methods onto hosts.
    let mut host_ops: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for (vi, v) in chosen.iter().enumerate() {
        host_ops.entry(v.host_cls_idx).or_default().push(vi);
    }

    let mut moved_methods_for_host: FxHashMap<usize, Vec<IrMethod>> = FxHashMap::default();
    for (vi, v) in chosen.iter().enumerate() {
        if v.self_hosted {
            continue;
        }
        let c_cls = &program.classes[v.cls_idx];
        let mut out = Vec::with_capacity(per_singleton_new_names[vi].len());
        for &(mi, ref new_name) in &per_singleton_new_names[vi] {
            let mut nm = c_cls.methods[mi].clone();
            convert_instance_to_static_method(
                &mut nm,
                &c_cls.name,
                new_name,
                &call_redirects,
            );
            out.push(nm);
        }
        moved_methods_for_host
            .entry(v.host_cls_idx)
            .or_default()
            .extend(out);
    }

    let mut remove_c_indices: FxHashSet<usize> = FxHashSet::default();
    let mut remove_c_names: FxHashSet<String> = FxHashSet::default();
    for v in &chosen {
        if !v.self_hosted {
            let profile = program.classes[v.cls_idx].keep_flags & KeepFlags::ART_PROFILE;
            program.classes[v.host_cls_idx].keep_flags |= profile;
            remove_c_indices.insert(v.cls_idx);
            remove_c_names.insert(program.classes[v.cls_idx].name.clone());
        }
    }

    for (host_idx, v_indices) in host_ops {
        // Delete singleton fields on `host_idx`.
        let drop_fields: FxHashSet<usize> = v_indices
            .iter()
            .map(|&vi| chosen[vi].host_field_idx)
            .collect();
        let mut fi = 0usize;
        program.classes[host_idx].fields.retain(|_| {
            let keep = !drop_fields.contains(&fi);
            fi += 1;
            keep
        });

        // Remove (NewInstance, <init>, PutStatic) statements from `host.<clinit>()`.
        let mut clinit_drop_stmts: FxHashSet<usize> = FxHashSet::default();
        for &vi in &v_indices {
            let cr = &chosen[vi].clinit_removal;
            clinit_drop_stmts.insert(cr.ni_si);
            clinit_drop_stmts.insert(cr.init_si);
            clinit_drop_stmts.insert(cr.ps_si);
        }
        if let Some(clinit_pos) = program.classes[host_idx]
            .methods
            .iter()
            .position(|m| m.name == "<clinit>")
        {
            let clinit = &mut program.classes[host_idx].methods[clinit_pos];
            if !clinit.blocks.is_empty() {
                let mut si = 0usize;
                clinit.blocks[0].insns.retain(|_| {
                    let keep = !clinit_drop_stmts.contains(&si);
                    si += 1;
                    keep
                });
            }
            if !clinit.keep_flags.contains(KeepFlags::KEPT_ROOT)
                && clinit.blocks.len() == 1
                && clinit.blocks[0].insns.is_empty()
                && matches!(clinit.blocks[0].terminator, Terminator::Return(None, _))
            {
                program.classes[host_idx].methods.remove(clinit_pos);
            }
        }

        // Handle self-hosted methods in-place vs external moved methods.
        for &vi in &v_indices {
            if !chosen[vi].self_hosted {
                continue;
            }
            let c_name = program.classes[host_idx].name.clone();
            for &(mi, ref new_name) in &per_singleton_new_names[vi] {
                convert_instance_to_static_method(
                    &mut program.classes[host_idx].methods[mi],
                    &c_name,
                    new_name,
                    &call_redirects,
                );
            }
        }
        if let Some(extra) = moved_methods_for_host.remove(&host_idx) {
            program.classes[host_idx].methods.extend(extra);
        }
    }

    // 2. Drop eliminated non-self-hosted singleton classes and rewrite all program call sites.
    if !remove_c_indices.is_empty() {
        let mut kept = Vec::with_capacity(program.classes.len() - remove_c_indices.len());
        for (ci, cls) in program.classes.drain(..).enumerate() {
            if !remove_c_indices.contains(&ci) {
                kept.push(cls);
            }
        }
        program.classes = kept;
    }

    program.classes.par_iter_mut().for_each(|cls| {
        if !remove_c_names.is_empty() {
            cls.inner_classes.retain(|ic| {
                !remove_c_names.contains(&ic.inner_class)
                    && ic
                        .outer_class
                        .as_ref()
                        .is_none_or(|oc| !remove_c_names.contains(oc))
            });
            cls.nest_members.retain(|nm| !remove_c_names.contains(nm));
        }

        for m in &mut cls.methods {
            if m.blocks.is_empty() {
                continue;
            }
            if !remove_c_names.is_empty() {
                for ty in &mut m.value_types {
                    if let IrType::Ref(d) = ty
                        && let Some(internal) = descriptor_to_internal_opt(d)
                        && remove_c_names.contains(internal)
                    {
                        *d = "Ljava/lang/Object;".to_owned();
                    }
                }
            }

            let has_match = m.blocks.iter().any(|b| {
                b.insns.iter().any(|s| match &s.insn {
                    IrInsn::GetStatic {
                        owner,
                        name,
                        descriptor,
                        ..
                    } => field_to_c.contains_key(&(
                        owner.clone(),
                        name.clone(),
                        descriptor.clone(),
                    )),
                    IrInsn::Invoke {
                        kind: DexInvokeKind::Virtual | DexInvokeKind::Direct,
                        owner,
                        name,
                        descriptor,
                        ..
                    } => call_redirects.contains_key(&(
                        owner.clone(),
                        name.clone(),
                        descriptor.clone(),
                    )),
                    _ => false,
                })
            });
            if !has_match {
                continue;
            }

            for blk in &mut m.blocks {
                let old_insns = std::mem::take(&mut blk.insns);
                let mut new_insns = Vec::with_capacity(old_insns.len());
                for mut stmt in old_insns {
                    match &mut stmt.insn {
                        IrInsn::GetStatic {
                            owner,
                            name,
                            descriptor,
                            ..
                        } if field_to_c.contains_key(&(
                            owner.clone(),
                            name.clone(),
                            descriptor.clone(),
                        )) =>
                        {
                            // Delete singleton field read; all uses were verified to be args[0] on C.
                            continue;
                        }
                        IrInsn::Invoke {
                            kind,
                            owner,
                            name,
                            descriptor,
                            args,
                            ..
                        } if matches!(kind, DexInvokeKind::Virtual | DexInvokeKind::Direct) => {
                            if let Some((new_owner, new_name)) = call_redirects.get(&(
                                owner.clone(),
                                name.clone(),
                                descriptor.clone(),
                            )) {
                                *kind = DexInvokeKind::Static;
                                *owner = new_owner.clone();
                                *name = new_name.clone();
                                if !args.is_empty() {
                                    args.remove(0);
                                }
                            }
                        }
                        _ => {}
                    }
                    new_insns.push(stmt);
                }
                blk.insns = new_insns;
            }
        }
    });
}

fn convert_instance_to_static_method(
    m: &mut IrMethod,
    orig_c_name: &str,
    new_name: &str,
    call_redirects: &FxHashMap<(String, String, String), (String, String)>,
) {
    let orig_c_desc = format!("L{orig_c_name};");
    m.name = new_name.to_owned();
    m.access_flags = (m.access_flags & !(ACC_PRIVATE | ACC_PROTECTED | ACC_FINAL))
        | ACC_PUBLIC
        | ACC_STATIC;
    m.ins_size = m.ins_size.saturating_sub(1);
    for ty in &mut m.value_types {
        if let IrType::Ref(d) = ty
            && d == &orig_c_desc
        {
            *d = "Ljava/lang/Object;".to_owned();
        }
    }
    for blk in &mut m.blocks {
        let old = std::mem::take(&mut blk.insns);
        let mut new_insns = Vec::with_capacity(old.len());
        for mut stmt in old {
            match &mut stmt.insn {
                IrInsn::Param { slot_offset, .. } => {
                    if *slot_offset == 0 {
                        continue;
                    }
                    *slot_offset -= 1;
                }
                IrInsn::Invoke {
                    kind,
                    owner,
                    name,
                    descriptor,
                    args,
                    ..
                } if matches!(kind, DexInvokeKind::Virtual | DexInvokeKind::Direct) => {
                    if let Some((new_owner, new_target_name)) = call_redirects.get(&(
                        owner.clone(),
                        name.clone(),
                        descriptor.clone(),
                    )) {
                        *kind = DexInvokeKind::Static;
                        *owner = new_owner.clone();
                        *name = new_target_name.clone();
                        if !args.is_empty() {
                            args.remove(0);
                        }
                    }
                }
                _ => {}
            }
            new_insns.push(stmt);
        }
        blk.insns = new_insns;
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_singleton_candidate<'a>(
    ci: usize,
    cls: &'a IrClass,
    has_subclass: &FxHashSet<&str>,
    fields_by_desc: &FxHashMap<&str, Vec<(usize, usize)>>,
    program: &IrProgram,
    access: &AccessLookup<'_>,
    ext: &ExternalHierarchy,
) -> Option<ValidatedSingleton> {
    if (cls.access_flags & (ACC_INTERFACE | ACC_ABSTRACT | ACC_ANNOTATION | ACC_ENUM)) != 0
        || cls
            .keep_flags
            .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
        || cls.super_name.as_deref() != Some("java/lang/Object")
        || !cls.interfaces.is_empty()
        || !cls.annotations.is_empty()
        || has_subclass.contains(cls.name.as_str())
    {
        return None;
    }

    let c_desc = format!("L{};", cls.name);
    if !cls.fields.iter().all(|f| (f.access_flags & ACC_STATIC) != 0) {
        return None;
    }
    let self_field_count = cls.fields.iter().filter(|f| f.descriptor == c_desc).count();
    let self_hosted = if cls.fields.is_empty() {
        false
    } else if self_field_count == 1 {
        true
    } else {
        return None;
    };

    let field_holders = fields_by_desc.get(c_desc.as_str())?;
    if field_holders.len() != 1 {
        return None;
    }
    let (host_cls_idx, host_field_idx) = field_holders[0];
    let host_cls = &program.classes[host_cls_idx];
    if (host_cls.access_flags & ACC_INTERFACE) != 0 {
        return None;
    }
    let host_field = &host_cls.fields[host_field_idx];
    if (host_field.access_flags & (ACC_STATIC | ACC_FINAL)) != (ACC_STATIC | ACC_FINAL)
        || host_field
            .keep_flags
            .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
        || !host_field.annotations.is_empty()
    {
        return None;
    }
    if !self_hosted && cls.methods.iter().any(|m| m.name == "<clinit>") {
        return None;
    }
    if self_hosted && host_cls_idx != ci {
        return None;
    }

    // Validate `<init>`(s) and candidate instance methods on `cls`.
    let mut has_init = false;
    let mut candidate_method_idxs = Vec::new();
    let mut method_sigs = FxHashSet::default();
    for (mi, m) in cls.methods.iter().enumerate() {
        if m.name == "<clinit>" {
            continue;
        }
        if m.name == "<init>" {
            has_init = true;
            if !validate_singleton_init(&cls.name, m) {
                return None;
            }
            continue;
        }
        if (m.access_flags & ACC_STATIC) != 0 {
            if self_hosted {
                continue;
            }
            return None;
        }
        if (m.access_flags & (ACC_SYNCHRONIZED | ACC_NATIVE | ACC_ABSTRACT)) != 0
            || m.keep_flags
                .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            || m.blocks.is_empty()
        {
            return None;
        }
        candidate_method_idxs.push(mi);
        method_sigs.insert((m.name.clone(), m.descriptor.clone()));
    }
    if !has_init {
        return None;
    }

    for &mi in &candidate_method_idxs {
        if !validate_candidate_method(&cls.name, &cls.methods[mi], &method_sigs) {
            return None;
        }
    }

    if !self_hosted
        && package_of(&host_cls.name) != package_of(&cls.name)
        && access.cls_references_non_public(cls, ext)
    {
        return None;
    }

    let clinit_removal = validate_host_clinit(
        host_cls,
        &c_desc,
        &cls.name,
        &host_field.name,
    )?;

    Some(ValidatedSingleton {
        cls_idx: ci,
        host_cls_idx,
        host_cls_name: host_cls.name.clone(),
        host_field_idx,
        host_field_name: host_field.name.clone(),
        self_hosted,
        clinit_removal,
        candidate_method_idxs,
        method_sigs,
    })
}

fn validate_singleton_init(c_name: &str, ctor: &IrMethod) -> bool {
    if (ctor.access_flags & (ACC_SYNCHRONIZED | ACC_NATIVE | ACC_ABSTRACT)) != 0
        || ctor
            .keep_flags
            .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
        || ctor.blocks.len() != 1
        || !ctor.blocks[0].catch_handlers.is_empty()
        || !matches!(ctor.blocks[0].terminator, Terminator::Return(None, _))
    {
        return false;
    }
    let defs = count_value_defs(ctor);
    let mut this_v = None;
    let mut seen_super_or_this = false;
    for stmt in &ctor.blocks[0].insns {
        match &stmt.insn {
            IrInsn::Param {
                dst, slot_offset, ..
            } => {
                if *slot_offset == 0 {
                    if defs.get(dst.0 as usize).copied().unwrap_or(0) != 1 || this_v.is_some() {
                        return false;
                    }
                    this_v = Some(*dst);
                }
            }
            IrInsn::Copy { .. }
            | IrInsn::ConstInt { .. }
            | IrInsn::ConstLong { .. }
            | IrInsn::ConstFloat { .. }
            | IrInsn::ConstDouble { .. }
            | IrInsn::ConstNull { .. }
            | IrInsn::ConstString { .. } => {}
            IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner,
                name,
                descriptor,
                args,
            } if !seen_super_or_this
                && name == "<init>"
                && ((owner == "java/lang/Object" && descriptor == "()V" && args.len() == 1)
                    || owner == c_name)
                && args.first().copied() == this_v =>
            {
                if args.iter().skip(1).any(|&a| Some(a) == this_v) {
                    return false;
                }
                seen_super_or_this = true;
            }
            _ => return false,
        }
    }
    if !seen_super_or_this {
        return false;
    }
    // `this` may only be used once (at that single `<init>` call).
    if let Some(tv) = this_v {
        let uses = count_value_uses(ctor);
        if uses.get(tv.0 as usize).copied().unwrap_or(0) > 1 {
            return false;
        }
    }
    true
}

fn validate_candidate_method(
    c_name: &str,
    m: &IrMethod,
    method_sigs: &FxHashSet<(String, String)>,
) -> bool {
    let defs = count_value_defs(m);
    let mut this_v = None;
    for blk in &m.blocks {
        for stmt in &blk.insns {
            if let IrInsn::Param {
                dst, slot_offset, ..
            } = stmt.insn
                && slot_offset == 0
            {
                if this_v.is_some() || defs.get(dst.0 as usize).copied().unwrap_or(0) != 1 {
                    return false;
                }
                this_v = Some(dst);
            }
        }
    }
    let Some(tv) = this_v else {
        return false;
    };

    for blk in &m.blocks {
        let mut term_uses_this = false;
        visit_term_uses(&blk.terminator, |u| {
            if u == tv {
                term_uses_this = true;
            }
        });
        if term_uses_this {
            return false;
        }
        for stmt in &blk.insns {
            match &stmt.insn {
                IrInsn::MonitorEnter { .. } | IrInsn::MonitorExit { .. } => return false,
                IrInsn::Invoke {
                    kind: DexInvokeKind::Super,
                    ..
                } => return false,
                IrInsn::Invoke {
                    kind: DexInvokeKind::Virtual | DexInvokeKind::Direct,
                    owner,
                    name,
                    descriptor,
                    args,
                    ..
                } => {
                    if args.iter().skip(1).any(|&a| a == tv) {
                        return false;
                    }
                    if args.first().copied() == Some(tv)
                        && (owner != c_name || !method_sigs.contains(&(name.clone(), descriptor.clone())))
                    {
                        return false;
                    }
                }
                other => {
                    let mut used = false;
                    visit_insn_uses(other, |u| {
                        if u == tv {
                            used = true;
                        }
                    });
                    if used {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn validate_host_clinit(
    host_cls: &IrClass,
    c_desc: &str,
    c_name: &str,
    host_field_name: &str,
) -> Option<ClinitRemoval> {
    let clinit = host_cls.methods.iter().find(|m| m.name == "<clinit>")?;
    if clinit.blocks.is_empty() || !clinit.blocks[0].catch_handlers.is_empty() {
        return None;
    }
    let b0_id = clinit.blocks[0].id;
    if clinit
        .blocks
        .iter()
        .any(|b| b.terminator.successors().contains(&b0_id))
    {
        return None;
    }

    let mut ni_hits = Vec::new();
    let mut ps_hits = Vec::new();
    for (bi, blk) in clinit.blocks.iter().enumerate() {
        for (si, stmt) in blk.insns.iter().enumerate() {
            match &stmt.insn {
                IrInsn::NewInstance { dst, class_desc } if class_desc == c_desc => {
                    ni_hits.push((bi, si, *dst));
                }
                IrInsn::PutStatic {
                    src,
                    owner,
                    name,
                    descriptor,
                    ..
                } if owner == &host_cls.name && name == host_field_name && descriptor == c_desc =>
                {
                    ps_hits.push((bi, si, *src));
                }
                _ => {}
            }
        }
    }
    if ni_hits.len() != 1 || ps_hits.len() != 1 {
        return None;
    }
    let (ni_bi, ni_si, obj_v) = ni_hits[0];
    let (ps_bi, ps_si, ps_src) = ps_hits[0];
    if ni_bi != 0 || ps_bi != 0 || ni_si >= ps_si || ps_src != obj_v {
        return None;
    }

    let defs = count_value_defs(clinit);
    let uses = count_value_uses(clinit);
    if defs.get(obj_v.0 as usize).copied().unwrap_or(0) != 1
        || uses.get(obj_v.0 as usize).copied().unwrap_or(0) != 2
    {
        return None;
    }

    let mut init_si_opt = None;
    for (si, stmt) in clinit.blocks[0].insns.iter().enumerate() {
        if si > ni_si
            && si < ps_si
            && let IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner,
                name,
                args,
                ..
            } = &stmt.insn
            && owner == c_name
            && name == "<init>"
            && args.first().copied() == Some(obj_v)
            && args.iter().skip(1).all(|&a| a != obj_v)
        {
            init_si_opt = Some(si);
            break;
        }
    }
    let init_si = init_si_opt?;

    // Check if H.<clinit>() has any side effects besides initializing (ni_si, init_si, ps_si).
    let mut has_other_side_effects = clinit.blocks.len() > 1;
    if !has_other_side_effects {
        for (si, stmt) in clinit.blocks[0].insns.iter().enumerate() {
            if si == ni_si || si == init_si || si == ps_si {
                continue;
            }
            let pure = matches!(
                stmt.insn,
                IrInsn::Param { .. }
                    | IrInsn::Copy { .. }
                    | IrInsn::ConstInt { .. }
                    | IrInsn::ConstLong { .. }
                    | IrInsn::ConstFloat { .. }
                    | IrInsn::ConstDouble { .. }
                    | IrInsn::ConstNull { .. }
                    | IrInsn::ConstString { .. }
            );
            if !pure {
                has_other_side_effects = true;
                break;
            }
        }
    }

    Some(ClinitRemoval {
        ni_si,
        init_si,
        ps_si,
        has_other_side_effects,
    })
}

fn check_class_safety_for_staticize(
    cls: &IrClass,
    prelim: &FxHashMap<&str, ValidatedSingleton>,
    bad: &mut FxHashSet<String>,
) {
    let check_internal = |internal: &str, bad: &mut FxHashSet<String>| {
        if prelim.contains_key(internal) {
            bad.insert(internal.to_owned());
        }
    };
    let check_desc = |desc: &str, bad: &mut FxHashSet<String>| {
        if let Some(internal) = descriptor_to_internal_opt(desc.trim_start_matches('[')) {
            check_internal(internal, bad);
        }
    };
    let check_method_desc = |desc: &str, bad: &mut FxHashSet<String>| {
        if let Some((ps, ret)) = parse_method_descriptor(desc) {
            for p in ps {
                check_desc(p, bad);
            }
            check_desc(ret, bad);
        }
    };

    if let Some(sup) = &cls.super_name {
        check_internal(sup, bad);
    }
    for iface in &cls.interfaces {
        check_internal(iface, bad);
    }

    for m in &cls.methods {
        let is_own_ctor = m.name == "<init>" && prelim.contains_key(cls.name.as_str());
        if !is_own_ctor {
            check_method_desc(&m.descriptor, bad);
        }
        let m_uses = count_value_uses(m);
        let m_defs = count_value_defs(m);

        // Track GetStatic H.F -> dst ValueIds per method for escape checking.
        // Map `dst -> (&ValidatedSingleton, block_idx, stmt_idx)`.
        let mut gs_vals: FxHashMap<ValueId, (&ValidatedSingleton, usize, usize)> =
            FxHashMap::default();

        for (bi, blk) in m.blocks.iter().enumerate() {
            for ch in &blk.catch_handlers {
                if let Some(ct) = &ch.catch_type {
                    check_internal(ct, bad);
                }
            }
            for (si, stmt) in blk.insns.iter().enumerate() {
                match &stmt.insn {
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
                    } => check_desc(descriptor, bad),
                    IrInsn::NewInstance { class_desc, .. } => {
                        if let Some(internal) = descriptor_to_internal_opt(class_desc)
                            && let Some(v) = prelim.get(internal)
                        {
                            let is_allowed_host_clinit = m.name == "<clinit>"
                                && cls.name == v.host_cls_name
                                && bi == 0
                                && si == v.clinit_removal.ni_si;
                            if !is_allowed_host_clinit {
                                bad.insert(internal.to_owned());
                            }
                        }
                    }
                    IrInsn::PutStatic {
                        owner,
                        name,
                        descriptor,
                        ..
                    } => {
                        if let Some(internal) = descriptor_to_internal_opt(descriptor)
                            && let Some(v) = prelim.get(internal)
                        {
                            let is_allowed = m.name == "<clinit>"
                                && cls.name == v.host_cls_name
                                && owner == &v.host_cls_name
                                && name == &v.host_field_name
                                && bi == 0
                                && si == v.clinit_removal.ps_si;
                            if !is_allowed {
                                bad.insert(internal.to_owned());
                            }
                        }
                    }
                    IrInsn::GetStatic {
                        dst,
                        owner,
                        name,
                        descriptor,
                        ..
                    } => {
                        if let Some(internal) = descriptor_to_internal_opt(descriptor)
                            && let Some(v) = prelim.get(internal)
                        {
                            if owner == &v.host_cls_name
                                && name == &v.host_field_name
                                && m_defs.get(dst.0 as usize).copied().unwrap_or(0) == 1
                                && m_uses.get(dst.0 as usize).copied().unwrap_or(0) >= 1
                            {
                                gs_vals.insert(*dst, (v, bi, si));
                            } else {
                                bad.insert(internal.to_owned());
                            }
                        }
                    }
                    IrInsn::Invoke {
                        kind,
                        owner,
                        name,
                        descriptor,
                        args,
                        ..
                    } => {
                        if let Some(v) = prelim.get(owner.as_str()) {
                            let is_host_clinit_new = m.name == "<clinit>"
                                && cls.name == v.host_cls_name
                                && *kind == DexInvokeKind::Direct
                                && name == "<init>"
                                && bi == 0
                                && si == v.clinit_removal.init_si;
                            let is_own_delegating_init = cls.name == owner.as_str()
                                && m.name == "<init>"
                                && *kind == DexInvokeKind::Direct
                                && name == "<init>";
                            let is_candidate_call = matches!(
                                kind,
                                DexInvokeKind::Virtual | DexInvokeKind::Direct
                            ) && v
                                .method_sigs
                                .contains(&(name.clone(), descriptor.clone()));
                            if !is_host_clinit_new && !is_own_delegating_init && !is_candidate_call
                            {
                                bad.insert(owner.clone());
                            }
                            let _ = args;
                        }
                    }
                    _ => {}
                }
            }
        }

        if gs_vals.is_empty() {
            continue;
        }

        // Verify every use of `gs_vals` is strictly `args[0]` of a valid candidate call on `C`,
        // AND if `cls.name != host_cls_name` and `host.<clinit>` has side effects, confirm a
        // same-block post-GetStatic call on `C` with no throwing insns in between.
        let mut same_blk_guaranteed: FxHashSet<ValueId> = FxHashSet::default();
        for (bi, blk) in m.blocks.iter().enumerate() {
            visit_term_uses(&blk.terminator, |u| {
                if let Some((v, _, _)) = gs_vals.get(&u) {
                    bad.insert(m_class_name_for_v(v, prelim).to_owned());
                }
            });

            for (si, stmt) in blk.insns.iter().enumerate() {
                match &stmt.insn {
                    IrInsn::GetStatic { .. } => {}
                    IrInsn::Invoke {
                        kind: DexInvokeKind::Virtual | DexInvokeKind::Direct,
                        owner,
                        name,
                        descriptor,
                        args,
                        ..
                    } => {
                        for (ai, &a) in args.iter().enumerate() {
                            if let Some((v, gs_bi, gs_si)) = gs_vals.get(&a) {
                                let c_name = &m_class_name_for_v(v, prelim);
                                let valid_recv = ai == 0
                                    && owner == c_name
                                    && v.method_sigs.contains(&(name.clone(), descriptor.clone()));
                                if !valid_recv {
                                    bad.insert((*c_name).to_owned());
                                } else if *gs_bi == bi && *gs_si < si {
                                    let no_throw_between = !blk.insns[*gs_si + 1..si]
                                        .iter()
                                        .any(|s| insn_may_throw(&s.insn));
                                    if no_throw_between {
                                        same_blk_guaranteed.insert(a);
                                    }
                                }
                            }
                        }
                    }
                    other => {
                        visit_insn_uses(other, |u| {
                            if let Some((v, _, _)) = gs_vals.get(&u) {
                                bad.insert(m_class_name_for_v(v, prelim).to_owned());
                            }
                        });
                    }
                }
            }
        }

        for (&val_id, &(v, _, _)) in &gs_vals {
            let c_name = m_class_name_for_v(v, prelim);
            let needs_same_block =
                cls.name != v.host_cls_name && v.clinit_removal.has_other_side_effects;
            if needs_same_block && !same_blk_guaranteed.contains(&val_id) {
                bad.insert(c_name.to_owned());
            }
        }
    }
}

#[inline]
fn m_class_name_for_v<'a>(
    v: &ValidatedSingleton,
    prelim: &FxHashMap<&'a str, ValidatedSingleton>,
) -> &'a str {
    prelim
        .iter()
        .find(|(_, pv)| pv.cls_idx == v.cls_idx)
        .map_or("", |(&k, _)| k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, BlockId, IrField, IrMethod, PrimKind, RegKind, Stmt};

    #[test]
    fn staticizes_kotlin_companion_into_host_class() {
        let companion = IrClass {
            access_flags: ACC_PUBLIC | ACC_FINAL,
            name: "app/Outer$Companion".to_owned(),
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
                    access_flags: ACC_PRIVATE,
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
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref("Lapp/Outer$Companion;".to_owned()),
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
                    value_types: vec![IrType::Ref("Lapp/Outer$Companion;".to_owned())],
                    ins_size: 1,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | super::super::ACC_SYNTHETIC,
                    name: "<init>".to_owned(),
                    descriptor: "(Lkotlin/jvm/internal/DefaultConstructorMarker;)V".to_owned(),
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
                                    ty: IrType::Ref("Lapp/Outer$Companion;".to_owned()),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(1),
                                    slot_offset: 1,
                                    ty: IrType::Ref(
                                        "Lkotlin/jvm/internal/DefaultConstructorMarker;".to_owned(),
                                    ),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Direct,
                                    owner: "app/Outer$Companion".to_owned(),
                                    name: "<init>".to_owned(),
                                    descriptor: "()V".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                        ],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref("Lapp/Outer$Companion;".to_owned()),
                        IrType::Ref("Lkotlin/jvm/internal/DefaultConstructorMarker;".to_owned()),
                    ],
                    ins_size: 2,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_FINAL,
                    name: "create".to_owned(),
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
                                line: Some(10),
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref("Lapp/Outer$Companion;".to_owned()),
                                },
                            },
                            Stmt {
                                line: Some(10),
                                insn: IrInsn::Param {
                                    dst: ValueId(1),
                                    slot_offset: 1,
                                    ty: IrType::Int,
                                },
                            },
                            Stmt {
                                line: Some(11),
                                insn: IrInsn::ConstInt {
                                    dst: ValueId(2),
                                    value: 1,
                                },
                            },
                            Stmt {
                                line: Some(11),
                                insn: IrInsn::Binary {
                                    dst: ValueId(3),
                                    op: crate::ir::BinOp::Add,
                                    kind: PrimKind::Int,
                                    lhs: ValueId(1),
                                    rhs: ValueId(2),
                                },
                            },
                        ],
                        terminator: Terminator::Return(Some(ValueId(3)), Some(12)),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref("Lapp/Outer$Companion;".to_owned()),
                        IrType::Int,
                        IrType::Int,
                        IrType::Int,
                    ],
                    ins_size: 2,
                },
            ],
        };

        let outer = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/Outer".to_owned(),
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
            fields: vec![IrField {
                access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL,
                name: "Companion".to_owned(),
                descriptor: "Lapp/Outer$Companion;".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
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
                            insn: IrInsn::NewInstance {
                                dst: ValueId(0),
                                class_desc: "Lapp/Outer$Companion;".to_owned(),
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
                                kind: DexInvokeKind::Direct,
                                owner: "app/Outer$Companion".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(Lkotlin/jvm/internal/DefaultConstructorMarker;)V"
                                    .to_owned(),
                                args: vec![ValueId(0), ValueId(1)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::PutStatic {
                                src: ValueId(0),
                                owner: "app/Outer".to_owned(),
                                name: "Companion".to_owned(),
                                descriptor: "Lapp/Outer$Companion;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lapp/Outer$Companion;".to_owned()),
                    IrType::Null,
                ],
                ins_size: 0,
            }],
        };

        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/Caller".to_owned(),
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
                            line: Some(1),
                            insn: IrInsn::GetStatic {
                                dst: ValueId(0),
                                owner: "app/Outer".to_owned(),
                                name: "Companion".to_owned(),
                                descriptor: "Lapp/Outer$Companion;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: Some(1),
                            insn: IrInsn::ConstInt {
                                dst: ValueId(1),
                                value: 5,
                            },
                        },
                        Stmt {
                            line: Some(1),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(2)),
                                kind: DexInvokeKind::Virtual,
                                owner: "app/Outer$Companion".to_owned(),
                                name: "create".to_owned(),
                                descriptor: "(I)I".to_owned(),
                                args: vec![ValueId(0), ValueId(1)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(2)), Some(2)),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lapp/Outer$Companion;".to_owned()),
                    IrType::Int,
                    IrType::Int,
                ],
                ins_size: 0,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![companion, outer, caller],
        };
        staticize_singletons(&mut prog, &ExternalHierarchy::default());

        assert!(
            !prog.classes.iter().any(|c| c.name == "app/Outer$Companion"),
            "Companion class must be eliminated"
        );
        let outer_out = prog.classes.iter().find(|c| c.name == "app/Outer").unwrap();
        assert!(outer_out.fields.is_empty(), "Companion field must be removed");
        let moved_create = outer_out
            .methods
            .iter()
            .find(|m| m.name == "create" && m.descriptor == "(I)I")
            .expect("create must move onto Outer as static");
        assert_ne!(moved_create.access_flags & ACC_STATIC, 0);
        assert_eq!(moved_create.ins_size, 1);

        let caller_insns = &prog
            .classes
            .iter()
            .find(|c| c.name == "app/Caller")
            .unwrap()
            .methods[0]
            .blocks[0]
            .insns;
        assert!(
            !caller_insns
                .iter()
                .any(|s| matches!(s.insn, IrInsn::GetStatic { .. }))
        );
        assert!(caller_insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Static,
                owner,
                name,
                args,
                ..
            } if owner == "app/Outer" && name == "create" && args.len() == 1
        )));
    }

    #[test]
    fn rejects_escaping_companion_passed_as_argument() {
        let mut companion = IrClass {
            access_flags: ACC_PUBLIC | ACC_FINAL,
            name: "app/Esc$Companion".to_owned(),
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
                    access_flags: ACC_PRIVATE,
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
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref("Lapp/Esc$Companion;".to_owned()),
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
                    value_types: vec![IrType::Ref("Lapp/Esc$Companion;".to_owned())],
                    ins_size: 1,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "ping".to_owned(),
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
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lapp/Esc$Companion;".to_owned()),
                            },
                        }],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lapp/Esc$Companion;".to_owned())],
                    ins_size: 1,
                },
            ],
        };
        let _ = &mut companion;

        let host = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/Esc".to_owned(),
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
            fields: vec![IrField {
                access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL,
                name: "Companion".to_owned(),
                descriptor: "Lapp/Esc$Companion;".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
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
                            insn: IrInsn::NewInstance {
                                dst: ValueId(0),
                                class_desc: "Lapp/Esc$Companion;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "app/Esc$Companion".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::PutStatic {
                                src: ValueId(0),
                                owner: "app/Esc".to_owned(),
                                name: "Companion".to_owned(),
                                descriptor: "Lapp/Esc$Companion;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lapp/Esc$Companion;".to_owned())],
                ins_size: 0,
            }],
        };

        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/Sink".to_owned(),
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
                            line: Some(1),
                            insn: IrInsn::GetStatic {
                                dst: ValueId(0),
                                owner: "app/Esc".to_owned(),
                                name: "Companion".to_owned(),
                                descriptor: "Lapp/Esc$Companion;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: Some(1),
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Static,
                                owner: "java/lang/System".to_owned(),
                                name: "identityHashCode".to_owned(),
                                descriptor: "(Ljava/lang/Object;)I".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lapp/Esc$Companion;".to_owned())],
                ins_size: 0,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![companion, host, caller],
        };
        staticize_singletons(&mut prog, &ExternalHierarchy::default());
        assert!(
            prog.classes.iter().any(|c| c.name == "app/Esc$Companion"),
            "escaping Companion must NOT be staticized"
        );
    }

    #[test]
    fn eliminates_empty_companion_class_and_field() {
        let companion = IrClass {
            access_flags: ACC_PUBLIC | ACC_FINAL,
            name: "app/EmptyHost$Companion".to_owned(),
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
                access_flags: ACC_PRIVATE,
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
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lapp/EmptyHost$Companion;".to_owned()),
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
                value_types: vec![IrType::Ref("Lapp/EmptyHost$Companion;".to_owned())],
                ins_size: 1,
            }],
        };

        let host = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/EmptyHost".to_owned(),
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
            fields: vec![IrField {
                access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL,
                name: "Companion".to_owned(),
                descriptor: "Lapp/EmptyHost$Companion;".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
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
                            insn: IrInsn::NewInstance {
                                dst: ValueId(0),
                                class_desc: "Lapp/EmptyHost$Companion;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "app/EmptyHost$Companion".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::PutStatic {
                                src: ValueId(0),
                                owner: "app/EmptyHost".to_owned(),
                                name: "Companion".to_owned(),
                                descriptor: "Lapp/EmptyHost$Companion;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lapp/EmptyHost$Companion;".to_owned())],
                ins_size: 0,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![companion, host],
        };
        staticize_singletons(&mut prog, &ExternalHierarchy::default());
        assert_eq!(prog.classes.len(), 1);
        assert_eq!(prog.classes[0].name, "app/EmptyHost");
        assert!(prog.classes[0].fields.is_empty());
        assert!(prog.classes[0].methods.is_empty());
    }

    #[test]
    fn staticizes_self_hosted_object_with_additional_static_fields() {
        // Models Compose `ComposableSingletons$ScreenKt`: has `static INSTANCE`, `static lambda$1`,
        // `<clinit>`, `<init>`, and instance getter `getLambda$1()Ljava/lang/Runnable;`.
        let cs = IrClass {
            access_flags: ACC_PUBLIC | ACC_FINAL,
            name: "app/ComposableSingletons$ScreenKt".to_owned(),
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
                    access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL,
                    name: "INSTANCE".to_owned(),
                    descriptor: "Lapp/ComposableSingletons$ScreenKt;".to_owned(),
                    constant_value: None,
                    signature: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                },
                IrField {
                    access_flags: ACC_PRIVATE | ACC_STATIC,
                    name: "lambda$1".to_owned(),
                    descriptor: "Ljava/lang/Runnable;".to_owned(),
                    constant_value: None,
                    signature: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                },
            ],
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
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::NewInstance {
                                    dst: ValueId(0),
                                    class_desc: "Lapp/ComposableSingletons$ScreenKt;".to_owned(),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Direct,
                                    owner: "app/ComposableSingletons$ScreenKt".to_owned(),
                                    name: "<init>".to_owned(),
                                    descriptor: "()V".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::PutStatic {
                                    src: ValueId(0),
                                    owner: "app/ComposableSingletons$ScreenKt".to_owned(),
                                    name: "INSTANCE".to_owned(),
                                    descriptor: "Lapp/ComposableSingletons$ScreenKt;".to_owned(),
                                    kind: RegKind::Ref,
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::ConstNull { dst: ValueId(1) },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::PutStatic {
                                    src: ValueId(1),
                                    owner: "app/ComposableSingletons$ScreenKt".to_owned(),
                                    name: "lambda$1".to_owned(),
                                    descriptor: "Ljava/lang/Runnable;".to_owned(),
                                    kind: RegKind::Ref,
                                },
                            },
                        ],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref("Lapp/ComposableSingletons$ScreenKt;".to_owned()),
                        IrType::Null,
                    ],
                    ins_size: 0,
                },
                IrMethod {
                    access_flags: ACC_PRIVATE,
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
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref("Lapp/ComposableSingletons$ScreenKt;".to_owned()),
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
                    value_types: vec![IrType::Ref("Lapp/ComposableSingletons$ScreenKt;".to_owned())],
                    ins_size: 1,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_FINAL,
                    name: "getLambda$1".to_owned(),
                    descriptor: "()Ljava/lang/Runnable;".to_owned(),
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
                                    ty: IrType::Ref("Lapp/ComposableSingletons$ScreenKt;".to_owned()),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::GetStatic {
                                    dst: ValueId(1),
                                    owner: "app/ComposableSingletons$ScreenKt".to_owned(),
                                    name: "lambda$1".to_owned(),
                                    descriptor: "Ljava/lang/Runnable;".to_owned(),
                                    kind: RegKind::Ref,
                                },
                            },
                        ],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref("Lapp/ComposableSingletons$ScreenKt;".to_owned()),
                        IrType::Ref("Ljava/lang/Runnable;".to_owned()),
                    ],
                    ins_size: 1,
                },
            ],
        };

        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/ScreenKt".to_owned(),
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
                name: "show".to_owned(),
                descriptor: "()Ljava/lang/Runnable;".to_owned(),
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
                            insn: IrInsn::GetStatic {
                                dst: ValueId(0),
                                owner: "app/ComposableSingletons$ScreenKt".to_owned(),
                                name: "INSTANCE".to_owned(),
                                descriptor: "Lapp/ComposableSingletons$ScreenKt;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Virtual,
                                owner: "app/ComposableSingletons$ScreenKt".to_owned(),
                                name: "getLambda$1".to_owned(),
                                descriptor: "()Ljava/lang/Runnable;".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lapp/ComposableSingletons$ScreenKt;".to_owned()),
                    IrType::Ref("Ljava/lang/Runnable;".to_owned()),
                ],
                ins_size: 0,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![cs, caller],
        };
        staticize_singletons(&mut prog, &ExternalHierarchy::default());

        let cs_out = &prog.classes[0];
        assert_eq!(cs_out.fields.len(), 1);
        assert_eq!(cs_out.fields[0].name, "lambda$1");
        let getter = cs_out
            .methods
            .iter()
            .find(|m| m.name == "getLambda$1")
            .unwrap();
        assert_ne!(getter.access_flags & ACC_STATIC, 0);
        assert_eq!(getter.ins_size, 0);

        let show = &prog.classes[1].methods[0];
        assert_eq!(show.blocks[0].insns.len(), 1);
        assert!(matches!(
            &show.blocks[0].insns[0].insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Static,
                name,
                args,
                ..
            } if name == "getLambda$1" && args.is_empty()
        ));
    }
}
