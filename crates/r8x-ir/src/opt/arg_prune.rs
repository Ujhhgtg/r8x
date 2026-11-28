//! Inter-procedural dead/constant parameter and return-value elimination (`arg_prune`).
//!
//! For eligible `static`, `private`, `<init>`, and closed-hierarchy isolated `virtual` methods:
//! - Removes parameters whose incoming `Param` value is unused (`0` uses).
//! - Replaces parameters whose call sites all pass the same compile-time constant with a local
//!   constant definition in entry block `0`, removing the argument from both the descriptor and
//!   all call sites (avoiding descriptor collisions, including `<init>` overloads and hierarchies).
//! - Voidifies return values when unused across all call sites or uniformly returning a
//!   non-throwing constant across all return paths.

use super::{
    ACC_ABSTRACT, ACC_ANNOTATION, ACC_INTERFACE, ACC_NATIVE, ACC_PRIVATE, ACC_STATIC,
    count_value_defs, count_value_uses, insn_def,
};
use crate::ir::{
    BlockId, DexInvokeKind, ExternalHierarchy, IrInsn, IrMethod, IrProgram, Stmt, Terminator,
    ValueId, parse_method_descriptor,
};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

const ACC_ENUM: u16 = 0x4000;

#[derive(Clone, Debug, PartialEq, Eq)]
enum ArgConst {
    Int(i32),
    Long(i64),
    Float(u32),
    Double(u64),
    Null,
    String(String),
}

impl ArgConst {
    fn is_compatible_with(&self, param_desc: &str) -> bool {
        match self {
            Self::Int(_) => matches!(param_desc, "Z" | "B" | "C" | "S" | "I"),
            Self::Long(_) => param_desc == "J",
            Self::Float(_) => param_desc == "F",
            Self::Double(_) => param_desc == "D",
            Self::Null => param_desc.starts_with('L') || param_desc.starts_with('['),
            Self::String(_) => matches!(
                param_desc,
                "Ljava/lang/String;"
                    | "Ljava/lang/CharSequence;"
                    | "Ljava/lang/Object;"
                    | "Ljava/io/Serializable;"
                    | "Ljava/lang/Comparable;"
            ),
        }
    }

    fn to_insn(&self, dst: ValueId) -> IrInsn {
        match self {
            Self::Int(value) => IrInsn::ConstInt { dst, value: *value },
            Self::Long(value) => IrInsn::ConstLong { dst, value: *value },
            Self::Float(bits) => IrInsn::ConstFloat { dst, bits: *bits },
            Self::Double(bits) => IrInsn::ConstDouble { dst, bits: *bits },
            Self::Null => IrInsn::ConstNull { dst },
            Self::String(value) => IrInsn::ConstString {
                dst,
                value: value.clone(),
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LatticeArg {
    Unseen,
    Const(ArgConst),
    Varying,
}

impl LatticeArg {
    fn merge(&mut self, incoming: Option<&ArgConst>) {
        match (&*self, incoming) {
            (_, None) | (Self::Varying, _) => {
                *self = Self::Varying;
            }
            (Self::Unseen, Some(c)) => {
                *self = Self::Const(c.clone());
            }
            (Self::Const(cur), Some(c)) => {
                if cur != c {
                    *self = Self::Varying;
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TargetKind {
    Static,
    Private,
    Ctor,
    Virtual,
}

impl TargetKind {
    #[inline]
    fn is_static(self) -> bool {
        self == Self::Static
    }
}

struct TargetInfo {
    cls_idx: usize,
    meth_idx: usize,
    kind: TargetKind,
    params: Vec<String>,
    ret: String,
    ext_closure_idx: Option<usize>,
}

struct MethodCallStats {
    call_count: usize,
    any_ret_used: bool,
    lats: Vec<LatticeArg>,
}

struct CallSummary {
    disqualified: FxHashSet<usize>,
    calls: FxHashMap<usize, MethodCallStats>,
}

#[derive(Clone)]
enum ParamAction {
    Keep,
    DropUnused,
    PropagateConst(ArgConst),
}

#[derive(Clone)]
enum RetAction {
    Keep,
    VoidifyUnused,
    VoidifyConst(ArgConst),
}

struct PruneRewrite {
    new_name: String,
    new_desc: String,
    keep_arg_mask: Vec<bool>,
    kind: TargetKind,
    ret_action: RetAction,
}

#[inline]
fn is_object_method_sig(name: &str, desc: &str) -> bool {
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

/// Prune unused and uniform-constant parameters and return values across `program`.
pub fn prune_dead_and_const_params(program: &mut IrProgram) {
    prune_dead_and_const_params_with_options(
        program,
        &ExternalHierarchy::default(),
        true,
        true,
        true,
    );
}

/// Prune unused and uniform-constant parameters (and optionally isolated virtual params / return values).
pub fn prune_dead_and_const_params_with_options(
    program: &mut IrProgram,
    ext: &ExternalHierarchy,
    include_ctors: bool,
    include_virtual: bool,
    prune_returns: bool,
) {
    let n = program.classes.len();
    if n == 0 {
        return;
    }

    let mut enclosing_refs: FxHashSet<(&str, &str, &str)> = FxHashSet::default();
    let mut cls_idx_map: FxHashMap<&str, usize> =
        FxHashMap::with_capacity_and_hasher(n, Default::default());
    let mut declared_static: FxHashSet<(&str, &str, &str)> = FxHashSet::default();
    let mut declared_virtual_or_abs: Vec<FxHashSet<(&str, &str)>> =
        vec![FxHashSet::default(); n];
    let mut declared_any_non_ctor: Vec<FxHashSet<(&str, &str)>> =
        vec![FxHashSet::default(); n];
    let mut declared_concrete_virtual: FxHashSet<(&str, &str, &str)> = FxHashSet::default();

    for (ci, cls) in program.classes.iter().enumerate() {
        cls_idx_map.insert(cls.name.as_str(), ci);
        if let Some(em) = &cls.enclosing_method
            && let (Some(mn), Some(md)) = (&em.method_name, &em.method_descriptor)
        {
            enclosing_refs.insert((em.class_name.as_str(), mn.as_str(), md.as_str()));
        }
        for m in &cls.methods {
            if m.name != "<init>" && m.name != "<clinit>" {
                declared_any_non_ctor[ci].insert((m.name.as_str(), m.descriptor.as_str()));
                if (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) == 0 {
                    declared_virtual_or_abs[ci].insert((m.name.as_str(), m.descriptor.as_str()));
                    if (m.access_flags & ACC_ABSTRACT) == 0 {
                        declared_concrete_virtual.insert((
                            cls.name.as_str(),
                            m.name.as_str(),
                            m.descriptor.as_str(),
                        ));
                    }
                }
            }
            if (m.access_flags & ACC_STATIC) != 0 {
                declared_static.insert((
                    cls.name.as_str(),
                    m.name.as_str(),
                    m.descriptor.as_str(),
                ));
            }
        }
    }

    // Build hierarchy neighbors & external ancestor metadata for virtual method isolation.
    let (ancestors, descendants) = build_hierarchy_neighbors(program, &cls_idx_map);
    let mut ext_ancestors: Vec<Vec<&str>> = vec![Vec::new(); n];
    let mut has_unknown_ext_ancestor: Vec<bool> = vec![false; n];
    for (ci, cls) in program.classes.iter().enumerate() {
        let mut q: VecDeque<&str> = VecDeque::new();
        if let Some(sup) = &cls.super_name {
            q.push_back(sup.as_str());
        }
        for iface in &cls.interfaces {
            q.push_back(iface.as_str());
        }
        let mut seen: FxHashSet<&str> = FxHashSet::default();
        while let Some(cur) = q.pop_front() {
            if !seen.insert(cur) {
                continue;
            }
            if let Some(&pi) = cls_idx_map.get(cur) {
                let pc = &program.classes[pi];
                if let Some(sup) = &pc.super_name {
                    q.push_back(sup.as_str());
                }
                for iface in &pc.interfaces {
                    q.push_back(iface.as_str());
                }
            } else if cur == "java/lang/Object" {
                if ext.classes.contains_key("java/lang/Object") {
                    ext_ancestors[ci].push(cur);
                }
            } else if let Some(info) = ext.classes.get(cur) {
                ext_ancestors[ci].push(cur);
                if let Some(sup) = &info.super_name {
                    q.push_back(sup.as_str());
                }
                for iface in &info.interfaces {
                    q.push_back(iface.as_str());
                }
            } else {
                has_unknown_ext_ancestor[ci] = true;
            }
        }
    }

    let mut targets: Vec<TargetInfo> = Vec::new();
    let mut target_map: FxHashMap<(String, String, String), usize> = FxHashMap::default();
    let mut ext_closure_methods: Vec<FxHashSet<(String, String)>> = Vec::new();

    for (ci, cls) in program.classes.iter().enumerate() {
        if (cls.access_flags & (ACC_INTERFACE | ACC_ANNOTATION)) != 0 {
            continue;
        }
        let is_enum = (cls.access_flags & ACC_ENUM) != 0;
        for (mi, m) in cls.methods.iter().enumerate() {
            if m.blocks.is_empty()
                || m.name == "<clinit>"
                || (m.access_flags & (ACC_ABSTRACT | ACC_NATIVE)) != 0
                || m.keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::NO_INLINE)
                || !m.parameter_annotations.iter().all(|v| v.is_empty())
                || enclosing_refs.contains(&(
                    cls.name.as_str(),
                    m.name.as_str(),
                    m.descriptor.as_str(),
                ))
            {
                continue;
            }
            let is_static = (m.access_flags & ACC_STATIC) != 0;
            let is_private = (m.access_flags & ACC_PRIVATE) != 0;
            let is_ctor = m.name == "<init>";
            let kind = if is_static {
                TargetKind::Static
            } else if is_ctor {
                if !include_ctors || is_enum {
                    continue;
                }
                TargetKind::Ctor
            } else if is_private {
                TargetKind::Private
            } else {
                if !include_virtual || is_object_method_sig(&m.name, &m.descriptor) {
                    continue;
                }
                TargetKind::Virtual
            };

            let Some((params, ret)) = parse_method_descriptor(&m.descriptor) else {
                continue;
            };
            if params.is_empty() && (!prune_returns || ret == "V") {
                continue;
            }

            let mut ext_closure_idx = None;
            if kind == TargetKind::Virtual {
                let sig_str = (m.name.as_str(), m.descriptor.as_str());
                let sig_owned = (m.name.clone(), m.descriptor.clone());
                let mut isolated = true;
                for sc in std::iter::once(ci).chain(descendants[ci].iter().copied()) {
                    if has_unknown_ext_ancestor[sc] {
                        isolated = false;
                        break;
                    }
                    if ext_ancestors[sc].iter().any(|&ea| {
                        ext.classes
                            .get(ea)
                            .is_some_and(|info| info.methods.contains_key(&sig_owned))
                    }) {
                        isolated = false;
                        break;
                    }
                    if ancestors[sc]
                        .iter()
                        .any(|&pa| pa != ci && declared_virtual_or_abs[pa].contains(&sig_str))
                    {
                        isolated = false;
                        break;
                    }
                    if sc != ci && declared_any_non_ctor[sc].contains(&sig_str) {
                        isolated = false;
                        break;
                    }
                }
                if !isolated {
                    continue;
                }
                // Cache ext methods in closure `{ci} ∪ descendants[ci]` for collision checks.
                let mut ext_set: FxHashSet<(String, String)> = FxHashSet::default();
                for sc in std::iter::once(ci).chain(descendants[ci].iter().copied()) {
                    for &ea in &ext_ancestors[sc] {
                        if let Some(info) = ext.classes.get(ea) {
                            for sig in info.methods.keys() {
                                ext_set.insert(sig.clone());
                            }
                        }
                    }
                }
                ext_closure_idx = Some(ext_closure_methods.len());
                ext_closure_methods.push(ext_set);
            }

            let tid = targets.len();
            targets.push(TargetInfo {
                cls_idx: ci,
                meth_idx: mi,
                kind,
                params: params.into_iter().map(str::to_owned).collect(),
                ret: ret.to_owned(),
                ext_closure_idx,
            });
            target_map.insert((cls.name.clone(), m.name.clone(), m.descriptor.clone()), tid);
        }
    }

    if targets.is_empty() {
        return;
    }

    // Parallel call-site argument lattice + return-use collection across all program methods.
    let summary = program
        .classes
        .par_iter()
        .fold(
            || CallSummary {
                disqualified: FxHashSet::default(),
                calls: FxHashMap::default(),
            },
            |mut acc, cls| {
                for m in &cls.methods {
                    if m.blocks.is_empty() {
                        continue;
                    }
                    let const_vals = extract_single_def_consts(m);
                    let caller_uses = count_value_uses(m);
                    for blk in &m.blocks {
                        for stmt in &blk.insns {
                            let IrInsn::Invoke {
                                dst,
                                kind,
                                owner,
                                name,
                                descriptor,
                                args,
                            } = &stmt.insn
                            else {
                                continue;
                            };
                            let tid_opt = match *kind {
                                DexInvokeKind::Static => {
                                    let key = (owner.clone(), name.clone(), descriptor.clone());
                                    target_map.get(&key).copied().or_else(|| {
                                        resolve_static_target(
                                            owner,
                                            name,
                                            descriptor,
                                            program,
                                            &cls_idx_map,
                                            &declared_static,
                                        )
                                        .and_then(|decl_o| {
                                            target_map
                                                .get(&(
                                                    decl_o.to_owned(),
                                                    name.clone(),
                                                    descriptor.clone(),
                                                ))
                                                .copied()
                                        })
                                        .inspect(|&resolved_tid| {
                                            acc.disqualified.insert(resolved_tid);
                                        })
                                    })
                                }
                                DexInvokeKind::Direct => {
                                    let key = (owner.clone(), name.clone(), descriptor.clone());
                                    target_map.get(&key).copied()
                                }
                                DexInvokeKind::Virtual | DexInvokeKind::Super => {
                                    resolve_virtual_target(
                                        owner,
                                        name,
                                        descriptor,
                                        program,
                                        &cls_idx_map,
                                        &declared_concrete_virtual,
                                        &declared_virtual_or_abs,
                                    )
                                    .and_then(|decl_o| {
                                        target_map
                                            .get(&(
                                                decl_o.to_owned(),
                                                name.clone(),
                                                descriptor.clone(),
                                            ))
                                            .copied()
                                    })
                                }
                                DexInvokeKind::Interface | DexInvokeKind::Polymorphic => {
                                    let key = (owner.clone(), name.clone(), descriptor.clone());
                                    if let Some(&tid) = target_map.get(&key) {
                                        acc.disqualified.insert(tid);
                                    }
                                    None
                                }
                            };
                            let Some(tid) = tid_opt else {
                                continue;
                            };
                            let t = &targets[tid];
                            let kind_matches = match t.kind {
                                TargetKind::Static => *kind == DexInvokeKind::Static,
                                TargetKind::Private | TargetKind::Ctor => {
                                    *kind == DexInvokeKind::Direct
                                }
                                TargetKind::Virtual => {
                                    matches!(
                                        *kind,
                                        DexInvokeKind::Virtual | DexInvokeKind::Super
                                    )
                                }
                            };
                            let arg_base = usize::from(!t.kind.is_static());
                            if !kind_matches || args.len() != arg_base + t.params.len() {
                                acc.disqualified.insert(tid);
                                continue;
                            }
                            let ret_used = dst.is_some_and(|v| {
                                caller_uses.get(v.0 as usize).copied().unwrap_or(0) > 0
                            });
                            let entry = acc.calls.entry(tid).or_insert_with(|| MethodCallStats {
                                call_count: 0,
                                any_ret_used: false,
                                lats: vec![LatticeArg::Unseen; t.params.len()],
                            });
                            entry.call_count += 1;
                            entry.any_ret_used |= ret_used;
                            for (pi, slot_lat) in entry.lats.iter_mut().enumerate() {
                                let av = args[arg_base + pi];
                                slot_lat.merge(const_vals.get(&av));
                            }
                        }
                    }
                }
                acc
            },
        )
        .reduce(
            || CallSummary {
                disqualified: FxHashSet::default(),
                calls: FxHashMap::default(),
            },
            |mut a, b| {
                a.disqualified.extend(b.disqualified);
                for (tid, st) in b.calls {
                    let entry = a.calls.entry(tid).or_insert_with(|| MethodCallStats {
                        call_count: 0,
                        any_ret_used: false,
                        lats: vec![LatticeArg::Unseen; st.lats.len()],
                    });
                    entry.call_count += st.call_count;
                    entry.any_ret_used |= st.any_ret_used;
                    for (dst, src) in entry.lats.iter_mut().zip(st.lats.iter()) {
                        match (&*dst, src) {
                            (_, LatticeArg::Unseen) | (LatticeArg::Varying, _) => {}
                            (LatticeArg::Unseen, _) => *dst = src.clone(),
                            (_, LatticeArg::Varying) => *dst = LatticeArg::Varying,
                            (LatticeArg::Const(c1), LatticeArg::Const(c2)) => {
                                if c1 != c2 {
                                    *dst = LatticeArg::Varying;
                                }
                            }
                        }
                    }
                }
                a
            },
        );

    // Build hierarchy signature occupancy maps to avoid static/virtual or overload collisions.
    let mut used_sigs_per_cls: Vec<FxHashSet<(String, String)>> = vec![FxHashSet::default(); n];
    for (ci, cls) in program.classes.iter().enumerate() {
        for m in &cls.methods {
            used_sigs_per_cls[ci].insert((m.name.clone(), m.descriptor.clone()));
        }
    }

    let mut chosen_plans: Vec<(usize, Vec<ParamAction>, RetAction, String, String, Vec<bool>)> =
        Vec::new();
    let mut ap_seq_per_cls = vec![0usize; n];

    // Group targets deterministically by (cls_idx, meth_idx).
    let mut ordered_tids: Vec<usize> = (0..targets.len()).collect();
    ordered_tids.sort_unstable_by_key(|&tid| (targets[tid].cls_idx, targets[tid].meth_idx));

    for tid in ordered_tids {
        if summary.disqualified.contains(&tid) {
            continue;
        }
        let Some(stats) = summary.calls.get(&tid) else {
            continue;
        };
        if stats.call_count == 0 {
            continue;
        }
        let t = &targets[tid];
        let cls = &program.classes[t.cls_idx];
        let m = &cls.methods[t.meth_idx];
        let mut actions = if t.params.is_empty() {
            Vec::new()
        } else {
            analyze_callee_params(m, t.kind.is_static(), &t.params, &stats.lats)
        };
        let mut ret_action = if prune_returns && t.kind != TargetKind::Ctor && t.ret != "V" {
            if !stats.any_ret_used {
                RetAction::VoidifyUnused
            } else if let Some(c) = analyze_callee_const_return(m, &t.ret) {
                RetAction::VoidifyConst(c)
            } else {
                RetAction::Keep
            }
        } else {
            RetAction::Keep
        };

        if actions.iter().all(|a| matches!(a, ParamAction::Keep))
            && matches!(ret_action, RetAction::Keep)
        {
            continue;
        }

        let mk_desc = |acts: &[ParamAction], ret_d: &str| -> String {
            let mut out = String::from("(");
            for (pi, act) in acts.iter().enumerate() {
                if matches!(act, ParamAction::Keep) {
                    out.push_str(&t.params[pi]);
                }
            }
            out.push(')');
            out.push_str(ret_d);
            out
        };

        let new_ret = if matches!(ret_action, RetAction::Keep) {
            t.ret.as_str()
        } else {
            "V"
        };
        let mut cand_desc = mk_desc(&actions, new_ret);
        let mut new_name = m.name.clone();

        if t.kind == TargetKind::Ctor {
            ret_action = RetAction::Keep;
            if used_sigs_per_cls[t.cls_idx].contains(&(new_name.clone(), cand_desc.clone())) {
                for act in &mut actions {
                    if matches!(act, ParamAction::PropagateConst(_)) {
                        *act = ParamAction::Keep;
                    }
                }
                if actions.iter().all(|a| matches!(a, ParamAction::Keep)) {
                    continue;
                }
                cand_desc = mk_desc(&actions, &t.ret);
                if used_sigs_per_cls[t.cls_idx].contains(&(new_name.clone(), cand_desc.clone())) {
                    continue;
                }
            }
            used_sigs_per_cls[t.cls_idx].insert((new_name.clone(), cand_desc.clone()));
        } else {
            let collides = |cand_n: &str, cand_d: &str| -> bool {
                let k = (cand_n.to_owned(), cand_d.to_owned());
                if used_sigs_per_cls[t.cls_idx].contains(&k) {
                    return true;
                }
                if matches!(t.kind, TargetKind::Static | TargetKind::Virtual)
                    && ancestors[t.cls_idx]
                        .iter()
                        .chain(descendants[t.cls_idx].iter())
                        .any(|&sc| used_sigs_per_cls[sc].contains(&k))
                {
                    return true;
                }
                if let Some(ext_idx) = t.ext_closure_idx
                    && ext_closure_methods[ext_idx].contains(&k)
                {
                    return true;
                }
                false
            };
            if collides(&new_name, &cand_desc) {
                let orig = m.name.clone();
                new_name = loop {
                    let seq = ap_seq_per_cls[t.cls_idx];
                    ap_seq_per_cls[t.cls_idx] += 1;
                    let cand = format!("$r8x$ap${seq}${orig}");
                    if !collides(&cand, &cand_desc) {
                        break cand;
                    }
                };
            }
            used_sigs_per_cls[t.cls_idx].insert((new_name.clone(), cand_desc.clone()));
        }

        let keep_mask: Vec<bool> = actions
            .iter()
            .map(|a| matches!(a, ParamAction::Keep))
            .collect();
        chosen_plans.push((tid, actions, ret_action, new_name, cand_desc, keep_mask));
    }

    if chosen_plans.is_empty() {
        return;
    }

    // Build owned superclass & original virtual-decl maps BEFORE mutating target method descriptors.
    let has_virtual_rewrite = chosen_plans
        .iter()
        .any(|(tid, ..)| targets[*tid].kind == TargetKind::Virtual);
    let cls_super_owned: FxHashMap<String, Option<String>> = if has_virtual_rewrite {
        program
            .classes
            .iter()
            .map(|c| (c.name.clone(), c.super_name.clone()))
            .collect()
    } else {
        FxHashMap::default()
    };
    let orig_virtual_abs_decls: FxHashSet<(String, String, String)> = if has_virtual_rewrite {
        declared_virtual_or_abs
            .iter()
            .enumerate()
            .flat_map(|(ci, sigs)| {
                let cname = &program.classes[ci].name;
                sigs.iter()
                    .map(move |&(n, d)| (cname.clone(), n.to_owned(), d.to_owned()))
            })
            .collect()
    } else {
        FxHashSet::default()
    };
    let orig_virtual_decls: FxHashSet<(String, String, String)> = if has_virtual_rewrite {
        declared_concrete_virtual
            .iter()
            .map(|&(c, n, d)| (c.to_owned(), n.to_owned(), d.to_owned()))
            .collect()
    } else {
        FxHashSet::default()
    };

    let mut rewrites: FxHashMap<(String, String, String), PruneRewrite> = FxHashMap::default();
    for (tid, actions, ret_action, new_name, new_desc, keep_arg_mask) in chosen_plans {
        let t = &targets[tid];
        let cls = &mut program.classes[t.cls_idx];
        let orig_name = cls.methods[t.meth_idx].name.clone();
        let orig_desc = cls.methods[t.meth_idx].descriptor.clone();
        apply_callee_prune(
            &mut cls.methods[t.meth_idx],
            t.kind.is_static(),
            &t.params,
            &actions,
            &ret_action,
            &new_name,
            &new_desc,
        );
        rewrites.insert(
            (cls.name.clone(), orig_name, orig_desc),
            PruneRewrite {
                new_name,
                new_desc,
                keep_arg_mask,
                kind: t.kind,
                ret_action,
            },
        );
    }

    // Rewrite all call sites in parallel.
    program.classes.par_iter_mut().for_each(|cls| {
        for m in &mut cls.methods {
            let caller_uses = count_value_uses(m);
            for blk in &mut m.blocks {
                let mut pending_const_inserts: Vec<(usize, ValueId, &ArgConst)> = Vec::new();
                for (si, stmt) in blk.insns.iter_mut().enumerate() {
                    let IrInsn::Invoke {
                        dst,
                        kind,
                        owner,
                        name,
                        descriptor,
                        args,
                    } = &mut stmt.insn
                    else {
                        continue;
                    };
                    let rw_opt = match *kind {
                        DexInvokeKind::Static | DexInvokeKind::Direct => rewrites
                            .get(&(owner.clone(), name.clone(), descriptor.clone()))
                            .filter(|rw| match rw.kind {
                                TargetKind::Static => *kind == DexInvokeKind::Static,
                                TargetKind::Private | TargetKind::Ctor => {
                                    *kind == DexInvokeKind::Direct
                                }
                                TargetKind::Virtual => false,
                            }),
                        DexInvokeKind::Virtual | DexInvokeKind::Super => {
                            if !has_virtual_rewrite {
                                None
                            } else {
                                resolve_virtual_target_owned(
                                    owner,
                                    name,
                                    descriptor,
                                    &cls_super_owned,
                                    &orig_virtual_decls,
                                    &orig_virtual_abs_decls,
                                )
                                .and_then(|decl_o| {
                                    rewrites.get(&(
                                        decl_o.to_owned(),
                                        name.clone(),
                                        descriptor.clone(),
                                    ))
                                })
                                .filter(|rw| rw.kind == TargetKind::Virtual)
                            }
                        }
                        DexInvokeKind::Interface | DexInvokeKind::Polymorphic => None,
                    };
                    let Some(rw) = rw_opt else {
                        continue;
                    };
                    *name = rw.new_name.clone();
                    *descriptor = rw.new_desc.clone();
                    let is_static = rw.kind.is_static();
                    let arg_base = usize::from(!is_static);
                    let mut new_args = Vec::with_capacity(args.len());
                    if !is_static && !args.is_empty() {
                        new_args.push(args[0]);
                    }
                    for (pi, &keep) in rw.keep_arg_mask.iter().enumerate() {
                        if keep {
                            new_args.push(args[arg_base + pi]);
                        }
                    }
                    *args = new_args;
                    match &rw.ret_action {
                        RetAction::Keep => {}
                        RetAction::VoidifyUnused => {
                            *dst = None;
                        }
                        RetAction::VoidifyConst(c) => {
                            if let Some(d) = dst.take()
                                && caller_uses.get(d.0 as usize).copied().unwrap_or(0) > 0
                            {
                                pending_const_inserts.push((si, d, c));
                            }
                        }
                    }
                }
                if !pending_const_inserts.is_empty() {
                    let old_insns = std::mem::take(&mut blk.insns);
                    let mut new_insns =
                        Vec::with_capacity(old_insns.len() + pending_const_inserts.len());
                    let mut p_idx = 0usize;
                    for (si, stmt) in old_insns.into_iter().enumerate() {
                        let line = stmt.line;
                        new_insns.push(stmt);
                        while p_idx < pending_const_inserts.len()
                            && pending_const_inserts[p_idx].0 == si
                        {
                            let (_, d, c) = pending_const_inserts[p_idx];
                            new_insns.push(Stmt {
                                line,
                                insn: c.to_insn(d),
                            });
                            p_idx += 1;
                        }
                    }
                    blk.insns = new_insns;
                }
            }
        }
    });
}

fn analyze_callee_const_return(m: &IrMethod, ret_desc: &str) -> Option<ArgConst> {
    let const_vals = extract_single_def_consts(m);
    let mut unified: Option<ArgConst> = None;
    for blk in &m.blocks {
        match blk.terminator {
            Terminator::Return(Some(v), _) => {
                let c = const_vals.get(&v)?;
                if matches!(c, ArgConst::String(_)) || !c.is_compatible_with(ret_desc) {
                    return None;
                }
                match &unified {
                    None => unified = Some(c.clone()),
                    Some(prev) if prev == c => {}
                    Some(_) => return None,
                }
            }
            Terminator::Return(None, _) => return None,
            _ => {}
        }
    }
    unified
}

fn param_slot_width(desc: &str) -> u16 {
    if matches!(desc, "J" | "D") { 2 } else { 1 }
}

fn analyze_callee_params(
    m: &IrMethod,
    is_static: bool,
    params: &[String],
    lats: &[LatticeArg],
) -> Vec<ParamAction> {
    let block0_has_preds = m.blocks.iter().any(|b| {
        b.terminator.successors().contains(&BlockId(0))
            || b.catch_handlers.iter().any(|ch| ch.target_bb == BlockId(0))
    });
    let defs = count_value_defs(m);
    let uses = count_value_uses(m);

    let mut slot_param_count: FxHashMap<u16, usize> = FxHashMap::default();
    let mut slot_single_param: FxHashMap<u16, (usize, ValueId)> = FxHashMap::default();
    for (bi, blk) in m.blocks.iter().enumerate() {
        for stmt in &blk.insns {
            if let IrInsn::Param {
                dst, slot_offset, ..
            } = &stmt.insn
            {
                let c = slot_param_count.entry(*slot_offset).or_insert(0);
                *c += 1;
                if *c == 1 {
                    slot_single_param.insert(*slot_offset, (bi, *dst));
                } else {
                    slot_single_param.remove(slot_offset);
                }
            }
        }
    }

    let mut actions = Vec::with_capacity(params.len());
    let mut cur_slot = u16::from(!is_static);
    for (pi, pdesc) in params.iter().enumerate() {
        let p_slot = cur_slot;
        cur_slot += param_slot_width(pdesc);

        let count = slot_param_count.get(&p_slot).copied().unwrap_or(0);
        if count == 0 {
            actions.push(ParamAction::DropUnused);
            continue;
        }
        if count == 1
            && let Some(&(bi, dst)) = slot_single_param.get(&p_slot)
            && defs.get(dst.0 as usize).copied().unwrap_or(0) == 1
        {
            if uses.get(dst.0 as usize).copied().unwrap_or(0) == 0 {
                actions.push(ParamAction::DropUnused);
                continue;
            }
            if bi == 0
                && !block0_has_preds
                && let LatticeArg::Const(c) = &lats[pi]
                && c.is_compatible_with(pdesc)
                && (!matches!(c, ArgConst::String(_)) || m.blocks[0].catch_handlers.is_empty())
            {
                actions.push(ParamAction::PropagateConst(c.clone()));
                continue;
            }
        }
        actions.push(ParamAction::Keep);
    }
    actions
}

fn apply_callee_prune(
    m: &mut IrMethod,
    is_static: bool,
    params: &[String],
    actions: &[ParamAction],
    ret_action: &RetAction,
    new_name: &str,
    new_desc: &str,
) {
    let mut old_to_new_slot: FxHashMap<u16, u16> = FxHashMap::default();
    let mut drop_slots: FxHashSet<u16> = FxHashSet::default();
    let mut const_slots: FxHashMap<u16, ArgConst> = FxHashMap::default();

    let mut old_slot = u16::from(!is_static);
    let mut new_slot = u16::from(!is_static);
    if !is_static {
        old_to_new_slot.insert(0, 0);
    }
    for (pi, pdesc) in params.iter().enumerate() {
        let w = param_slot_width(pdesc);
        match &actions[pi] {
            ParamAction::Keep => {
                old_to_new_slot.insert(old_slot, new_slot);
                new_slot += w;
            }
            ParamAction::DropUnused => {
                drop_slots.insert(old_slot);
            }
            ParamAction::PropagateConst(c) => {
                const_slots.insert(old_slot, c.clone());
            }
        }
        old_slot += w;
    }

    let voidify_ret = !matches!(ret_action, RetAction::Keep);
    for blk in &mut m.blocks {
        let old_insns = std::mem::take(&mut blk.insns);
        let mut new_insns = Vec::with_capacity(old_insns.len());
        for mut stmt in old_insns {
            if let IrInsn::Param {
                dst, slot_offset, ..
            } = &mut stmt.insn
            {
                if drop_slots.contains(slot_offset) {
                    continue;
                }
                if let Some(c) = const_slots.get(slot_offset) {
                    stmt.insn = c.to_insn(*dst);
                } else if let Some(&ns) = old_to_new_slot.get(slot_offset) {
                    *slot_offset = ns;
                }
            }
            new_insns.push(stmt);
        }
        blk.insns = new_insns;
        if voidify_ret && let Terminator::Return(Some(_), line) = blk.terminator {
            blk.terminator = Terminator::Return(None, line);
        }
    }

    m.name = new_name.to_owned();
    m.descriptor = new_desc.to_owned();
    m.signature = None;
    m.ins_size = new_slot;
}

fn resolve_virtual_target<'a>(
    owner: &'a str,
    name: &str,
    descriptor: &str,
    program: &'a IrProgram,
    cls_idx_map: &FxHashMap<&'a str, usize>,
    declared_concrete_virtual: &FxHashSet<(&'a str, &'a str, &'a str)>,
    declared_virtual_or_abs: &[FxHashSet<(&'a str, &'a str)>],
) -> Option<&'a str> {
    let mut cur = Some(owner);
    let mut seen: FxHashSet<&'a str> = FxHashSet::default();
    while let Some(c) = cur {
        if !seen.insert(c) {
            break;
        }
        if declared_concrete_virtual.contains(&(c, name, descriptor)) {
            return Some(c);
        }
        if let Some(&ci) = cls_idx_map.get(c)
            && declared_virtual_or_abs[ci].contains(&(name, descriptor))
        {
            return None;
        }
        cur = cls_idx_map
            .get(c)
            .and_then(|&ci| program.classes[ci].super_name.as_deref());
    }
    None
}

fn resolve_virtual_target_owned<'a>(
    owner: &'a str,
    name: &str,
    descriptor: &str,
    cls_super_owned: &'a FxHashMap<String, Option<String>>,
    orig_virtual_decls: &FxHashSet<(String, String, String)>,
    orig_virtual_abs_decls: &FxHashSet<(String, String, String)>,
) -> Option<&'a str> {
    let mut cur = Some(owner);
    let mut seen: FxHashSet<&'a str> = FxHashSet::default();
    while let Some(c) = cur {
        if !seen.insert(c) {
            break;
        }
        let key = (c.to_owned(), name.to_owned(), descriptor.to_owned());
        if orig_virtual_decls.contains(&key) {
            return Some(c);
        }
        if orig_virtual_abs_decls.contains(&key) {
            return None;
        }
        cur = cls_super_owned.get(c).and_then(|o| o.as_deref());
    }
    None
}

fn extract_single_def_consts(m: &IrMethod) -> FxHashMap<ValueId, ArgConst> {
    let n_vals = m.value_types.len();
    let mut defs = vec![0u8; n_vals];
    let mut direct_consts: Vec<Option<ArgConst>> = vec![None; n_vals];
    let mut copy_edges: Vec<(ValueId, ValueId)> = Vec::new();

    for blk in &m.blocks {
        for stmt in &blk.insns {
            if let Some(d) = insn_def(&stmt.insn) {
                let di = d.0 as usize;
                if di < n_vals {
                    defs[di] = defs[di].saturating_add(1);
                }
            }
            match &stmt.insn {
                IrInsn::ConstInt { dst, value } => {
                    if let Some(s) = direct_consts.get_mut(dst.0 as usize) {
                        *s = Some(ArgConst::Int(*value));
                    }
                }
                IrInsn::ConstLong { dst, value } => {
                    if let Some(s) = direct_consts.get_mut(dst.0 as usize) {
                        *s = Some(ArgConst::Long(*value));
                    }
                }
                IrInsn::ConstFloat { dst, bits } => {
                    if let Some(s) = direct_consts.get_mut(dst.0 as usize) {
                        *s = Some(ArgConst::Float(*bits));
                    }
                }
                IrInsn::ConstDouble { dst, bits } => {
                    if let Some(s) = direct_consts.get_mut(dst.0 as usize) {
                        *s = Some(ArgConst::Double(*bits));
                    }
                }
                IrInsn::ConstNull { dst } => {
                    if let Some(s) = direct_consts.get_mut(dst.0 as usize) {
                        *s = Some(ArgConst::Null);
                    }
                }
                IrInsn::ConstString { dst, value } => {
                    if let Some(s) = direct_consts.get_mut(dst.0 as usize) {
                        *s = Some(ArgConst::String(value.clone()));
                    }
                }
                IrInsn::Copy { dst, src, .. } => {
                    copy_edges.push((*dst, *src));
                }
                _ => {}
            }
        }
    }

    let mut out: FxHashMap<ValueId, ArgConst> = FxHashMap::default();
    for (vi, c_opt) in direct_consts.into_iter().enumerate() {
        if defs[vi] == 1
            && let Some(c) = c_opt
        {
            out.insert(ValueId(vi as u32), c);
        }
    }
    for _ in 0..2 {
        let mut changed = false;
        for &(d, s) in &copy_edges {
            let di = d.0 as usize;
            let si = s.0 as usize;
            if di < n_vals
                && si < n_vals
                && defs[di] == 1
                && defs[si] == 1
                && !out.contains_key(&d)
                && let Some(c) = out.get(&s).cloned()
            {
                out.insert(d, c);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    out
}

fn resolve_static_target<'a>(
    owner: &'a str,
    name: &str,
    descriptor: &str,
    program: &'a IrProgram,
    cls_idx_map: &FxHashMap<&'a str, usize>,
    declared_static: &FxHashSet<(&'a str, &'a str, &'a str)>,
) -> Option<&'a str> {
    let mut q = VecDeque::from([owner]);
    let mut seen: FxHashSet<&'a str> = FxHashSet::default();
    while let Some(cur) = q.pop_front() {
        if !seen.insert(cur) {
            continue;
        }
        if declared_static.contains(&(cur, name, descriptor)) {
            return Some(cur);
        }
        if let Some(&ci) = cls_idx_map.get(cur) {
            let c = &program.classes[ci];
            if let Some(sup) = &c.super_name {
                q.push_back(sup.as_str());
            }
            for iface in &c.interfaces {
                q.push_back(iface.as_str());
            }
        }
    }
    None
}

fn build_hierarchy_neighbors(
    program: &IrProgram,
    cls_idx_map: &FxHashMap<&str, usize>,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = program.classes.len();
    let mut parents: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ci, cls) in program.classes.iter().enumerate() {
        if let Some(sup) = &cls.super_name
            && let Some(&si) = cls_idx_map.get(sup.as_str())
        {
            parents[ci].push(si);
            children[si].push(ci);
        }
        for iface in &cls.interfaces {
            if let Some(&ii) = cls_idx_map.get(iface.as_str()) {
                parents[ci].push(ii);
                children[ii].push(ci);
            }
        }
    }

    let collect_reach = |start: usize, adj: &[Vec<usize>]| -> Vec<usize> {
        let mut out = Vec::new();
        let mut seen = FxHashSet::default();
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

    let ancs = (0..n).map(|ci| collect_reach(ci, &parents)).collect();
    let descs = (0..n).map(|ci| collect_reach(ci, &children)).collect();
    (ancs, descs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, BinOp, IrClass, IrType, PrimKind, RegKind, Stmt, Terminator};
    use crate::opt::ACC_PUBLIC;

    #[test]
    fn prunes_unused_and_constant_params_on_static_private_and_init_without_collision() {
        // Test 1: Static Kotlin-$default-like helper with constant `mask = 2` and unused `marker = null`.
        let static_callee = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "render$default".to_owned(),
            descriptor: "(IIIJLjava/lang/Object;)I".to_owned(),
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
                        insn: IrInsn::Param {
                            dst: ValueId(1),
                            slot_offset: 1,
                            ty: IrType::Int, // unused!
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(2),
                            slot_offset: 2,
                            ty: IrType::Int, // constant mask = 2!
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(3),
                            slot_offset: 3, // after two ints
                            ty: IrType::Long, // wide, keep!
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(4),
                            slot_offset: 5, // unused Object marker!
                            ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: ValueId(5),
                            op: BinOp::Add,
                            kind: PrimKind::Int,
                            lhs: ValueId(0),
                            rhs: ValueId(2),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Unary {
                            dst: ValueId(6),
                            op: crate::ir::UnOp::LongToInt,
                            src: ValueId(3),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: ValueId(7),
                            op: BinOp::Add,
                            kind: PrimKind::Int,
                            lhs: ValueId(5),
                            rhs: ValueId(6),
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(7)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Long,
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Int,
                IrType::Int,
                IrType::Int,
            ],
            ins_size: 6,
        };

        // Test 2: `<init>(I)V` already exists AND `<init>(ILkotlin/jvm/internal/DefaultConstructorMarker;)V`
        // collides ONLY if dropped to `<init>(I)V` -> wait, if `<init>(ILkotlin/jvm/internal/DefaultConstructorMarker;)V`
        // also exists alongside `<init>(I)V`, collision avoidance must keep it distinct; meanwhile
        // `<init>(IILkotlin/jvm/internal/DefaultConstructorMarker;)V` (where mask is varying? no, marker is unused and no `(II)V` exists!) drops cleanly to `(II)V`!
        let existing_ctor = IrMethod {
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
                            ty: IrType::Ref("Lp/Host;".to_owned()),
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
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Ref("Lp/Host;".to_owned()), IrType::Int],
            ins_size: 2,
        };

        let synthetic_ctor_colliding_if_const_pruned = IrMethod {
            access_flags: ACC_PUBLIC,
            name: "<init>".to_owned(),
            descriptor: "(IILjava/lang/Object;)V".to_owned(),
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
                            ty: IrType::Ref("Lp/Host;".to_owned()),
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
                        insn: IrInsn::Param {
                            dst: ValueId(2),
                            slot_offset: 2,
                            ty: IrType::Int, // const 7, used via Return/Invoke, Wait: let's use v1+v2 so v2 is used!
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(3),
                            slot_offset: 3, // unused marker!
                            ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: ValueId(4),
                            op: BinOp::Add,
                            kind: PrimKind::Int,
                            lhs: ValueId(1),
                            rhs: ValueId(2),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "Lp/Host;".strip_prefix('L').unwrap().strip_suffix(';').unwrap().to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "(I)V".to_owned(),
                            args: vec![ValueId(0), ValueId(4)],
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Lp/Host;".to_owned()),
                IrType::Int,
                IrType::Int,
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Int,
            ],
            ins_size: 4,
        };

        // Callers with 2 call sites to render$default (both passing unused int, mask=2, non-const long param, null)
        // and 1 call site to synthetic_ctor (passing x, const 7, null).
        let caller = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "main".to_owned(),
            descriptor: "(IIJ)V".to_owned(),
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
                        insn: IrInsn::Param {
                            dst: ValueId(1),
                            slot_offset: 1,
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(2),
                            value: 2,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(3),
                            slot_offset: 2,
                            ty: IrType::Long,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstNull { dst: ValueId(4) },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(5)),
                            kind: DexInvokeKind::Static,
                            owner: "p/Host".to_owned(),
                            name: "render$default".to_owned(),
                            descriptor: "(IIIJLjava/lang/Object;)I".to_owned(),
                            args: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(6),
                            value: 7,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Copy {
                            dst: ValueId(7),
                            src: ValueId(2),
                            kind: RegKind::Prim32,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(8)),
                            kind: DexInvokeKind::Static,
                            owner: "p/Host".to_owned(),
                            name: "render$default".to_owned(),
                            descriptor: "(IIIJLjava/lang/Object;)I".to_owned(),
                            args: vec![ValueId(1), ValueId(6), ValueId(7), ValueId(3), ValueId(4)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::NewInstance {
                            dst: ValueId(9),
                            class_desc: "Lp/Host;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "p/Host".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "(IILjava/lang/Object;)V".to_owned(),
                            args: vec![ValueId(9), ValueId(5), ValueId(6), ValueId(4)],
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Long,
                IrType::Null,
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Ref("Lp/Host;".to_owned()),
            ],
            ins_size: 4,
        };

        let host = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Host".to_owned(),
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
                static_callee,
                existing_ctor,
                synthetic_ctor_colliding_if_const_pruned,
                caller,
            ],
        };

        let mut prog = IrProgram {
            classes: vec![host],
        };
        prune_dead_and_const_params(&mut prog);

        let h = &prog.classes[0];
        let r_m = &h.methods[0];
        assert_eq!(r_m.descriptor, "(IJ)I", "unused int, const mask=2, and unused marker must be pruned");
        assert_eq!(r_m.ins_size, 3, "I(1) + J(2) = 3 slots");
        assert!(r_m.blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::ConstInt { dst, value: 2 } if *dst == ValueId(2)
        )));
        assert!(r_m.blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Param { dst, slot_offset: 1, .. } if *dst == ValueId(3)
        )), "wide Long parameter must renumber from slot 3 -> slot 1");

        // Second <init> would collide with `<init>(I)V` if const `7` were also pruned, so it falls
        // back to dropping only the unused Object marker (`(II)V`).
        let ctor2 = &h.methods[2];
        assert_eq!(ctor2.descriptor, "(II)V");
        assert_eq!(ctor2.ins_size, 3);

        // Call sites updated cleanly!
        let main_m = &h.methods[3];
        let static_calls: Vec<_> = main_m.blocks[0]
            .insns
            .iter()
            .filter_map(|s| match &s.insn {
                IrInsn::Invoke {
                    kind: DexInvokeKind::Static,
                    descriptor,
                    args,
                    ..
                } => Some((descriptor.as_str(), args.len())),
                _ => None,
            })
            .collect();
        assert_eq!(static_calls, vec![("(IJ)I", 2), ("(IJ)I", 2)]);
        assert!(main_m.blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Direct,
                name,
                descriptor,
                args,
                ..
            } if name == "<init>" && descriptor == "(II)V" && args.len() == 3
        )));
    }

    #[test]
    fn prunes_isolated_virtual_method_params_and_skips_overridden_or_interface_impl() {
        let mk_virt_method = |owner: &str, name: &str, desc: &str, used_param: usize| {
            let mut insns = vec![
                Stmt {
                    line: None,
                    insn: IrInsn::Param {
                        dst: ValueId(0),
                        slot_offset: 0,
                        ty: IrType::Ref(format!("L{owner};")),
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
                    insn: IrInsn::Param {
                        dst: ValueId(2),
                        slot_offset: 2,
                        ty: IrType::Int,
                    },
                },
            ];
            let ret_v = ValueId(used_param as u32 + 1);
            let _ = &mut insns;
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
                    insns,
                    terminator: Terminator::Return(Some(ret_v), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref(format!("L{owner};")),
                    IrType::Int,
                    IrType::Int,
                ],
                ins_size: 3,
            }
        };

        let iface = IrClass {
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
                name: "ifaceM".to_owned(),
                descriptor: "(II)I".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: Vec::new(),
                value_types: Vec::new(),
                ins_size: 3,
            }],
        };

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
                // Isolated virtual method: constant first arg `7`, unused second arg!
                // Wait: uses only first arg via sum of both? Let's use arg0 (`used_param=0`), arg1 unused!
                mk_virt_method("p/Base", "isoM", "(II)I", 0),
                // Overridden by Sub: MUST NOT prune!
                mk_virt_method("p/Base", "overM", "(II)I", 0),
                // Not implementing `Iface` on Base itself, ONLY on Sub -> Sub implements Iface.ifaceM! MUST NOT prune!
                mk_virt_method("p/Base", "ifaceM", "(II)I", 0),
            ],
        };

        let sub = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Sub".to_owned(),
            super_name: Some("p/Base".to_owned()),
            interfaces: vec!["p/Iface".to_owned()],
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![mk_virt_method("p/Sub", "overM", "(II)I", 0)],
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
                name: "main".to_owned(),
                descriptor: "(Lp/Base;Lp/Sub;II)I".to_owned(),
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
                            insn: IrInsn::Param {
                                dst: ValueId(2),
                                slot_offset: 2,
                                ty: IrType::Int,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(3),
                                slot_offset: 3,
                                ty: IrType::Int,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(4)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Sub".to_owned(), // called via Sub, resolves upward to Base!
                                name: "isoM".to_owned(),
                                descriptor: "(II)I".to_owned(),
                                args: vec![ValueId(1), ValueId(2), ValueId(3)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(5)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Base".to_owned(),
                                name: "overM".to_owned(),
                                descriptor: "(II)I".to_owned(),
                                args: vec![ValueId(0), ValueId(2), ValueId(3)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(6)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Sub".to_owned(),
                                name: "ifaceM".to_owned(),
                                descriptor: "(II)I".to_owned(),
                                args: vec![ValueId(1), ValueId(2), ValueId(3)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Binary {
                                dst: ValueId(7),
                                op: BinOp::Add,
                                kind: PrimKind::Int,
                                lhs: ValueId(4),
                                rhs: ValueId(5),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Binary {
                                dst: ValueId(8),
                                op: BinOp::Add,
                                kind: PrimKind::Int,
                                lhs: ValueId(7),
                                rhs: ValueId(6),
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(8)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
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
                ins_size: 4,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![iface, base, sub, caller],
        };
        prune_dead_and_const_params(&mut prog);

        let b = &prog.classes[1];
        assert_eq!(b.methods[0].descriptor, "(I)I", "isolated virtual isoM must prune unused param");
        assert_eq!(b.methods[1].descriptor, "(II)I", "overridden overM must stay unchanged");
        assert_eq!(b.methods[2].descriptor, "(II)I", "indirectly iface-implemented ifaceM must stay unchanged");

        let main_m = &prog.classes[3].methods[0];
        assert!(main_m.blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Virtual,
                owner,
                name,
                descriptor,
                args,
                ..
            } if owner == "p/Sub" && name == "isoM" && descriptor == "(I)I" && args.len() == 2
        )), "inherited virtual call via p/Sub must be rewritten preserving owner p/Sub");
    }

    #[test]
    fn voidifies_unused_return_and_propagates_constant_return_value() {
        let unused_ret_m = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "sideEffect".to_owned(),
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
                insns: vec![Stmt {
                    line: None,
                    insn: IrInsn::Param {
                        dst: ValueId(0),
                        slot_offset: 0,
                        ty: IrType::Int,
                    },
                }],
                terminator: Terminator::Return(Some(ValueId(0)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int],
            ins_size: 1,
        };

        let const_ret_m = IrMethod {
            access_flags: ACC_PUBLIC,
            name: "alwaysTrue".to_owned(),
            descriptor: "()Z".to_owned(),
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
                            ty: IrType::Ref("Lp/Host;".to_owned()),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 1,
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(1)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Ref("Lp/Host;".to_owned()), IrType::Int],
            ins_size: 1,
        };

        let caller_m = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "run".to_owned(),
            descriptor: "(Lp/Host;I)Z".to_owned(),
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
                            ty: IrType::Ref("Lp/Host;".to_owned()),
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
                            dst: Some(ValueId(2)), // unused!
                            kind: DexInvokeKind::Static,
                            owner: "p/Host".to_owned(),
                            name: "sideEffect".to_owned(),
                            descriptor: "(I)I".to_owned(),
                            args: vec![ValueId(1)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(3)), // used in Return!
                            kind: DexInvokeKind::Virtual,
                            owner: "p/Host".to_owned(),
                            name: "alwaysTrue".to_owned(),
                            descriptor: "()Z".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(3)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Lp/Host;".to_owned()),
                IrType::Int,
                IrType::Int,
                IrType::Int,
            ],
            ins_size: 2,
        };

        let host = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Host".to_owned(),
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
            methods: vec![unused_ret_m, const_ret_m, caller_m],
        };

        let mut prog = IrProgram {
            classes: vec![host],
        };
        prune_dead_and_const_params(&mut prog);

        let h = &prog.classes[0];
        assert_eq!(h.methods[0].descriptor, "(I)V");
        assert!(matches!(h.methods[0].blocks[0].terminator, Terminator::Return(None, _)));
        assert_eq!(h.methods[1].descriptor, "()V");
        assert!(matches!(h.methods[1].blocks[0].terminator, Terminator::Return(None, _)));

        let run_insns = &h.methods[2].blocks[0].insns;
        assert!(matches!(
            &run_insns[2].insn,
            IrInsn::Invoke { dst: None, name, descriptor, .. } if name == "sideEffect" && descriptor == "(I)V"
        ));
        assert!(matches!(
            &run_insns[3].insn,
            IrInsn::Invoke { dst: None, name, descriptor, .. } if name == "alwaysTrue" && descriptor == "()V"
        ));
        assert!(matches!(
            &run_insns[4].insn,
            IrInsn::ConstInt { dst, value: 1 } if *dst == ValueId(3)
        ));
    }
}
