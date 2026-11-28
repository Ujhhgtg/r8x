//! `-assumenosideeffects` and `-assumevalues` rule matcher & IR folding.

use super::{
    ACC_PUBLIC, ACC_STATIC, ACC_SYNCHRONIZED, alloc_ir_val, const_value_to_insn, insn_def,
    insn_may_throw,
};
use crate::ir::{
    ConstValue, DexInvokeKind, ExternalHierarchy, IrClass, IrInsn, IrMethod, IrProgram, IrType,
    Stmt, Terminator, parse_method_descriptor,
};
use r8x_proguard::{
    AssumeKind, AssumeReturnValue, AssumeRule, ClassSpec, RuleSet, descriptor_to_dot,
    internal_to_dot, match_class_pattern_list, matches_class_header, matches_extends_candidate,
    matches_member, matches_member_spec,
};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

struct ProgramClassView<'a> {
    cls: &'a IrClass,
    ann_dots: Vec<String>,
    field_anns: Vec<Vec<String>>,
    method_anns: Vec<Vec<String>>,
}

#[derive(Clone)]
struct MatchedAssume {
    kind: AssumeKind,
    assume_return: Option<AssumeReturnValue>,
}

struct AssumeRuleIndex<'a> {
    exact_rules: FxHashMap<String, Vec<&'a AssumeRule>>,
    wild_rules: Vec<&'a AssumeRule>,
}

impl<'a> AssumeRuleIndex<'a> {
    fn build(rules: &'a [AssumeRule]) -> Self {
        let mut exact_rules: FxHashMap<String, Vec<&'a AssumeRule>> = FxHashMap::default();
        let mut wild_rules = Vec::new();
        for rule in rules {
            if let Some(targets) = exact_assume_targets(&rule.spec) {
                for t in targets {
                    exact_rules.entry(t).or_default().push(rule);
                }
            } else {
                wild_rules.push(rule);
            }
        }
        Self {
            exact_rules,
            wild_rules,
        }
    }
}

fn exact_assume_targets(spec: &ClassSpec) -> Option<Vec<String>> {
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
        out.push(item.pattern.replace('.', "/"));
    }
    Some(out)
}

type AssumeNestedMap = FxHashMap<String, FxHashMap<String, Vec<(String, MatchedAssume)>>>;

fn lookup_nested_assume<'a>(
    map: &'a AssumeNestedMap,
    owner: &str,
    name: &str,
    descriptor: &str,
) -> Option<&'a MatchedAssume> {
    map.get(owner)?
        .get(name)?
        .iter()
        .find(|(d, _)| d == descriptor)
        .map(|(_, hit)| hit)
}

/// Apply `-assumenosideeffects` and `-assumevalues` across `program` and return the set of
/// classes whose `<clinit>` is explicitly declared side-effect-free.
pub fn fold_assume_rules(
    program: &mut IrProgram,
    rules: &RuleSet,
    ext: &ExternalHierarchy,
) -> FxHashSet<String> {
    if rules.assume_rules.is_empty() {
        return FxHashSet::default();
    }

    let views: Vec<ProgramClassView<'_>> = program
        .classes
        .par_iter()
        .map(|cls| ProgramClassView {
            cls,
            ann_dots: cls
                .annotations
                .iter()
                .map(|a| descriptor_to_dot(&a.descriptor))
                .collect(),
            field_anns: cls
                .fields
                .iter()
                .map(|f| {
                    f.annotations
                        .iter()
                        .map(|a| descriptor_to_dot(&a.descriptor))
                        .collect()
                })
                .collect(),
            method_anns: cls
                .methods
                .iter()
                .map(|m| {
                    m.annotations
                        .iter()
                        .map(|a| descriptor_to_dot(&a.descriptor))
                        .collect()
                })
                .collect(),
        })
        .collect();

    let name_to_view: FxHashMap<&str, usize> = views
        .iter()
        .enumerate()
        .map(|(i, v)| (v.cls.name.as_str(), i))
        .collect();

    let rule_index = AssumeRuleIndex::build(&rules.assume_rules);
    let side_effect_free_clinits: FxHashSet<String> = views
        .par_iter()
        .enumerate()
        .filter_map(|(ci, v)| {
            v.cls
                .methods
                .iter()
                .enumerate()
                .find_map(|(mi, m)| {
                    (m.name == "<clinit>"
                        && match_assume_member(
                            &views,
                            &name_to_view,
                            ext,
                            &rule_index,
                            &v.cls.name,
                            true,
                            true,
                            &m.name,
                            &m.descriptor,
                            Some((ci, mi)),
                        )
                        .is_some_and(|hit| hit.kind == AssumeKind::NoSideEffects))
                    .then(|| v.cls.name.clone())
                })
        })
        .collect();

    let (field_queries_set, method_queries_set) = program
        .classes
        .par_iter()
        .fold(
            || {
                (
                    FxHashSet::<(&str, &str, &str, bool)>::default(),
                    FxHashSet::<(&str, &str, &str, bool)>::default(),
                )
            },
            |(mut fq, mut mq), cls| {
                for m in &cls.methods {
                    for blk in &m.blocks {
                        for stmt in &blk.insns {
                            match &stmt.insn {
                                IrInsn::GetStatic {
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                } => {
                                    fq.insert((
                                        owner.as_str(),
                                        name.as_str(),
                                        descriptor.as_str(),
                                        true,
                                    ));
                                }
                                IrInsn::GetField {
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                } => {
                                    fq.insert((
                                        owner.as_str(),
                                        name.as_str(),
                                        descriptor.as_str(),
                                        false,
                                    ));
                                }
                                IrInsn::Invoke {
                                    kind,
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                } => {
                                    mq.insert((
                                        owner.as_str(),
                                        name.as_str(),
                                        descriptor.as_str(),
                                        *kind == DexInvokeKind::Static,
                                    ));
                                }
                                _ => {}
                            }
                        }
                    }
                }
                (fq, mq)
            },
        )
        .reduce(
            || (FxHashSet::default(), FxHashSet::default()),
            |(mut fq1, mut mq1), (fq2, mq2)| {
                fq1.extend(fq2);
                mq1.extend(mq2);
                (fq1, mq1)
            },
        );

    let mut field_queries: Vec<(&str, &str, &str, bool)> = field_queries_set.into_iter().collect();
    field_queries.sort_unstable();
    let matched_fields: Vec<((String, String, String), MatchedAssume)> = field_queries
        .par_iter()
        .filter_map(|&(owner, name, descriptor, is_static)| {
            let idx_pair = resolve_field_idx(&views, &name_to_view, owner, name, descriptor);
            match_assume_member(
                &views,
                &name_to_view,
                ext,
                &rule_index,
                owner,
                false,
                is_static,
                name,
                descriptor,
                idx_pair,
            )
            .map(|hit| ((owner.to_owned(), name.to_owned(), descriptor.to_owned()), hit))
        })
        .collect();

    let mut method_queries: Vec<(&str, &str, &str, bool)> = method_queries_set.into_iter().collect();
    method_queries.sort_unstable();
    let matched_methods: Vec<((String, String, String), MatchedAssume)> = method_queries
        .par_iter()
        .filter_map(|&(owner, name, descriptor, is_static)| {
            let idx_pair = resolve_method_idx(&views, &name_to_view, owner, name, descriptor);
            match_assume_member(
                &views,
                &name_to_view,
                ext,
                &rule_index,
                owner,
                true,
                is_static,
                name,
                descriptor,
                idx_pair,
            )
            .map(|hit| ((owner.to_owned(), name.to_owned(), descriptor.to_owned()), hit))
        })
        .collect();

    drop(views);

    if matched_fields.is_empty() && matched_methods.is_empty() {
        return side_effect_free_clinits;
    }

    let mut field_hits: AssumeNestedMap = FxHashMap::default();
    for ((o, n, d), hit) in matched_fields {
        let list = field_hits.entry(o).or_default().entry(n).or_default();
        if !list.iter().any(|(ed, _)| ed == &d) {
            list.push((d, hit));
        }
    }
    let mut replacements: AssumeNestedMap = FxHashMap::default();
    for ((o, n, d), hit) in matched_methods {
        let list = replacements.entry(o).or_default().entry(n).or_default();
        if !list.iter().any(|(ed, _)| ed == &d) {
            list.push((d, hit));
        }
    }

    let pure_clinit_classes = if !replacements.is_empty() || !field_hits.is_empty() {
        super::compute_pure_clinit_classes(program, &side_effect_free_clinits)
    } else {
        FxHashSet::default()
    };

    let pure_program_methods: FxHashSet<(String, String, String)> = if !replacements.is_empty() {
        program
            .classes
            .par_iter()
            .flat_map_iter(|cls| {
                let clinit_pure = pure_clinit_classes.contains(&cls.name);
                cls.methods.iter().filter_map(move |m| {
                    let is_static = (m.access_flags & ACC_STATIC) != 0;
                    ((!is_static || clinit_pure) && is_method_pure_side_effect_free(m))
                        .then(|| (cls.name.clone(), m.name.clone(), m.descriptor.clone()))
                })
            })
            .collect()
    } else {
        FxHashSet::default()
    };

    let static_field_types: FxHashMap<(String, String), (String, Option<crate::ir::ConstValue>)> =
        if !field_hits.is_empty() || !replacements.is_empty() {
            let mut m = FxHashMap::default();
            for cls in &program.classes {
                for f in &cls.fields {
                    if (f.access_flags & ACC_STATIC) != 0 {
                        m.insert(
                            (cls.name.clone(), f.name.clone()),
                            (f.descriptor.clone(), f.constant_value.clone()),
                        );
                    }
                }
            }
            m
        } else {
            FxHashMap::default()
        };

    program.classes.par_iter_mut().for_each(|cls| {
        for m in &mut cls.methods {
            if m.blocks.is_empty() {
                continue;
            }
            rewrite_method_assumes(
                m,
                &field_hits,
                &replacements,
                &pure_program_methods,
                &pure_clinit_classes,
                &static_field_types,
            );
        }
    });

    side_effect_free_clinits
}

fn rewrite_method_assumes(
    m: &mut IrMethod,
    field_hits: &AssumeNestedMap,
    invoke_hits: &AssumeNestedMap,
    pure_program_methods: &FxHashSet<(String, String, String)>,
    pure_clinit_classes: &FxHashSet<String>,
    static_field_types: &FxHashMap<(String, String), (String, Option<crate::ir::ConstValue>)>,
) {
    let mut pure_unused_candidates = FxHashSet::default();
    let mut assumed_ranges: FxHashMap<crate::ir::ValueId, (i64, i64)> = FxHashMap::default();
    let mut assumed_non_null: FxHashSet<crate::ir::ValueId> = FxHashSet::default();
    let mut const_ints: FxHashMap<crate::ir::ValueId, i64> = FxHashMap::default();

    let this_id = (m.access_flags & ACC_STATIC) == 0;
    let mut this_val = None;
    if this_id && let Some(b0) = m.blocks.first() {
        for stmt in &b0.insns {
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
    }

    for blk in &mut m.blocks {
        let needs_rewrite = blk.insns.iter().any(|stmt| match &stmt.insn {
            IrInsn::GetStatic {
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
            } => lookup_nested_assume(field_hits, owner, name, descriptor).is_some(),
            IrInsn::Invoke {
                owner,
                name,
                descriptor,
                ..
            } => lookup_nested_assume(invoke_hits, owner, name, descriptor).is_some(),
            _ => false,
        });
        if !needs_rewrite {
            continue;
        }

        let old_insns = std::mem::take(&mut blk.insns);
        let mut new_insns = Vec::with_capacity(old_insns.len());
        for stmt in old_insns {
            match &stmt.insn {
                IrInsn::ConstInt { dst, value } => {
                    const_ints.insert(*dst, i64::from(*value));
                    new_insns.push(stmt);
                }
                IrInsn::ConstLong { dst, value } => {
                    const_ints.insert(*dst, *value);
                    new_insns.push(stmt);
                }
                IrInsn::Copy { dst, src, .. } => {
                    if let Some(&r) = assumed_ranges.get(src) {
                        assumed_ranges.insert(*dst, r);
                    }
                    if assumed_non_null.contains(src) {
                        assumed_non_null.insert(*dst);
                    }
                    if let Some(&v) = const_ints.get(src) {
                        const_ints.insert(*dst, v);
                    }
                    new_insns.push(stmt);
                }
                IrInsn::GetStatic {
                    dst,
                    owner,
                    name,
                    descriptor,
                    ..
                } => {
                    if let Some(hit) = lookup_nested_assume(field_hits, owner, name, descriptor) {
                        match hit.assume_return.as_ref() {
                            Some(AssumeReturnValue::IntRange(lo, hi)) if lo < hi => {
                                assumed_ranges.insert(*dst, (*lo, *hi));
                            }
                            Some(AssumeReturnValue::NonNull) => {
                                assumed_non_null.insert(*dst);
                            }
                            _ => {}
                        }
                        if let Some(const_insn) = assume_ret_to_insn(
                            *dst,
                            descriptor,
                            hit.assume_return.as_ref(),
                            static_field_types,
                        ) {
                            if hit.kind != AssumeKind::NoSideEffects
                                && !pure_clinit_classes.contains(owner.as_str())
                            {
                                let tmp = alloc_ir_val(
                                    m.value_types[dst.0 as usize].clone(),
                                    &mut m.value_types,
                                );
                                new_insns.push(Stmt {
                                    line: stmt.line,
                                    insn: IrInsn::GetStatic {
                                        dst: tmp,
                                        owner: owner.clone(),
                                        name: name.clone(),
                                        descriptor: descriptor.clone(),
                                        kind: m.value_types[dst.0 as usize].reg_kind(),
                                    },
                                });
                            }
                            if matches!(const_insn, IrInsn::ConstString { .. }) {
                                m.value_types[dst.0 as usize] =
                                    IrType::Ref("Ljava/lang/String;".to_owned());
                            }
                            new_insns.push(Stmt {
                                line: stmt.line,
                                insn: const_insn,
                            });
                            continue;
                        }
                    }
                    new_insns.push(stmt);
                }
                IrInsn::GetField {
                    dst,
                    object,
                    owner,
                    name,
                    descriptor,
                    ..
                } => {
                    if let Some(hit) = lookup_nested_assume(field_hits, owner, name, descriptor) {
                        match hit.assume_return.as_ref() {
                            Some(AssumeReturnValue::IntRange(lo, hi)) if lo < hi => {
                                assumed_ranges.insert(*dst, (*lo, *hi));
                            }
                            Some(AssumeReturnValue::NonNull) => {
                                assumed_non_null.insert(*dst);
                            }
                            _ => {}
                        }
                        if let Some(const_insn) = assume_ret_to_insn(
                            *dst,
                            descriptor,
                            hit.assume_return.as_ref(),
                            static_field_types,
                        ) {
                            if hit.kind == AssumeKind::NoSideEffects || Some(*object) == this_val {
                                new_insns.push(Stmt {
                                    line: stmt.line,
                                    insn: const_insn,
                                });
                                continue;
                            }
                            let tmp = alloc_ir_val(
                                m.value_types[dst.0 as usize].clone(),
                                &mut m.value_types,
                            );
                            new_insns.push(Stmt {
                                line: stmt.line,
                                insn: IrInsn::GetField {
                                    dst: tmp,
                                    object: *object,
                                    owner: owner.clone(),
                                    name: name.clone(),
                                    descriptor: descriptor.clone(),
                                    kind: m.value_types[dst.0 as usize].reg_kind(),
                                },
                            });
                            new_insns.push(Stmt {
                                line: stmt.line,
                                insn: const_insn,
                            });
                            continue;
                        }
                    }
                    new_insns.push(stmt);
                }
                IrInsn::Invoke {
                    dst,
                    kind,
                    owner,
                    name,
                    descriptor,
                    args,
                } => {
                    if let Some(hit) = lookup_nested_assume(invoke_hits, owner, name, descriptor) {
                        let ret_desc = parse_method_descriptor(descriptor)
                            .map(|(_, r)| r)
                            .unwrap_or("V");
                        if let Some(d) = *dst {
                            match hit.assume_return.as_ref() {
                                Some(AssumeReturnValue::IntRange(lo, hi)) if lo < hi => {
                                    assumed_ranges.insert(d, (*lo, *hi));
                                }
                                Some(AssumeReturnValue::NonNull) => {
                                    assumed_non_null.insert(d);
                                }
                                _ => {}
                            }
                        }
                        match (hit.kind, *dst) {
                            (AssumeKind::NoSideEffects, None) => {
                                // Preserve receiver null-check semantics on instance calls
                                // (redundant getClass() checks on known non-null values are
                                // eliminated by `const_dce`).
                                if *kind != DexInvokeKind::Static
                                    && let Some(&recv) = args.first()
                                    && Some(recv) != this_val
                                {
                                    new_insns.push(Stmt {
                                        line: stmt.line,
                                        insn: IrInsn::Invoke {
                                            dst: None,
                                            kind: DexInvokeKind::Virtual,
                                            owner: "java/lang/Object".to_owned(),
                                            name: "getClass".to_owned(),
                                            descriptor: "()Ljava/lang/Class;".to_owned(),
                                            args: vec![recv],
                                        },
                                    });
                                }
                                continue;
                            }
                            (AssumeKind::NoSideEffects, Some(d)) => {
                                if let Some(const_insn) = assume_ret_to_insn(
                                    d,
                                    ret_desc,
                                    hit.assume_return.as_ref(),
                                    static_field_types,
                                ) {
                                    if *kind != DexInvokeKind::Static
                                        && let Some(&recv) = args.first()
                                        && Some(recv) != this_val
                                    {
                                        new_insns.push(Stmt {
                                            line: stmt.line,
                                            insn: IrInsn::Invoke {
                                                dst: None,
                                                kind: DexInvokeKind::Virtual,
                                                owner: "java/lang/Object".to_owned(),
                                                name: "getClass".to_owned(),
                                                descriptor: "()Ljava/lang/Class;".to_owned(),
                                                args: vec![recv],
                                            },
                                        });
                                    }
                                    new_insns.push(Stmt {
                                        line: stmt.line,
                                        insn: const_insn,
                                    });
                                } else {
                                    pure_unused_candidates.insert(d);
                                    new_insns.push(stmt);
                                }
                                continue;
                            }
                            (AssumeKind::Values, Some(d)) => {
                                if let Some(const_insn) = assume_ret_to_insn(
                                    d,
                                    ret_desc,
                                    hit.assume_return.as_ref(),
                                    static_field_types,
                                ) {
                                    let is_pure_call = *kind == DexInvokeKind::Static
                                        && !pure_program_methods.is_empty()
                                        && pure_program_methods.contains(&(
                                            owner.clone(),
                                            name.clone(),
                                            descriptor.clone(),
                                        ));
                                    if !is_pure_call {
                                        new_insns.push(Stmt {
                                            line: stmt.line,
                                            insn: IrInsn::Invoke {
                                                dst: None,
                                                kind: *kind,
                                                owner: owner.clone(),
                                                name: name.clone(),
                                                descriptor: descriptor.clone(),
                                                args: args.clone(),
                                            },
                                        });
                                    }
                                    new_insns.push(Stmt {
                                        line: stmt.line,
                                        insn: const_insn,
                                    });
                                    continue;
                                }
                            }
                            (AssumeKind::Values, None) => {}
                        }
                    }
                    new_insns.push(stmt);
                }
                _ => new_insns.push(stmt),
            }
        }
        blk.insns = new_insns;
    }

    // Fold conditional branches whose outcome is guaranteed by `-assumevalues` `IntRange` / `_NONNULL_`.
    if !assumed_ranges.is_empty() || !assumed_non_null.is_empty() {
        for blk in &mut m.blocks {
            // Re-scan local constants in case block wasn't rewritten above
            for stmt in &blk.insns {
                match stmt.insn {
                    IrInsn::ConstInt { dst, value } => {
                        const_ints.insert(dst, i64::from(value));
                    }
                    IrInsn::ConstLong { dst, value } => {
                        const_ints.insert(dst, value);
                    }
                    IrInsn::Copy { dst, src, .. } => {
                        if let Some(&r) = assumed_ranges.get(&src) {
                            assumed_ranges.insert(dst, r);
                        }
                        if assumed_non_null.contains(&src) {
                            assumed_non_null.insert(dst);
                        }
                    }
                    _ => {}
                }
            }
            match blk.terminator {
                Terminator::IfZero {
                    cond,
                    value,
                    is_ref,
                    true_bb,
                    false_bb,
                    ..
                } => {
                    if is_ref && assumed_non_null.contains(&value) {
                        let taken = match cond {
                            crate::ir::CmpCond::Eq => Some(false_bb),
                            crate::ir::CmpCond::Ne => Some(true_bb),
                            _ => None,
                        };
                        if let Some(bb) = taken {
                            blk.terminator = Terminator::Goto(bb);
                        }
                    } else if !is_ref
                        && let Some(&(lo, hi)) = assumed_ranges.get(&value)
                        && let Some(is_true) = eval_range_cmp(cond, lo, hi, 0, 0)
                    {
                        blk.terminator = Terminator::Goto(if is_true { true_bb } else { false_bb });
                    }
                }
                Terminator::IfCmp {
                    cond,
                    lhs,
                    rhs,
                    is_ref: false,
                    true_bb,
                    false_bb,
                    ..
                } => {
                    let lrange = assumed_ranges
                        .get(&lhs)
                        .copied()
                        .or_else(|| const_ints.get(&lhs).map(|&v| (v, v)));
                    let rrange = assumed_ranges
                        .get(&rhs)
                        .copied()
                        .or_else(|| const_ints.get(&rhs).map(|&v| (v, v)));
                    if let (Some((l_lo, l_hi)), Some((r_lo, r_hi))) = (lrange, rrange)
                        && let Some(is_true) = eval_range_cmp(cond, l_lo, l_hi, r_lo, r_hi)
                    {
                        blk.terminator = Terminator::Goto(if is_true { true_bb } else { false_bb });
                    }
                }
                _ => {}
            }
        }
    }

    if !pure_unused_candidates.is_empty() {
        let uses = super::count_value_uses(m);
        for blk in &mut m.blocks {
            let old_insns = std::mem::take(&mut blk.insns);
            let mut next_insns = Vec::with_capacity(old_insns.len());
            for stmt in old_insns {
                if let IrInsn::Invoke {
                    dst: Some(d),
                    kind,
                    ref args,
                    ..
                } = stmt.insn
                    && pure_unused_candidates.contains(&d)
                    && uses.get(d.0 as usize).copied().unwrap_or(0) == 0
                {
                    if kind != DexInvokeKind::Static
                        && let Some(&recv) = args.first()
                        && Some(recv) != this_val
                    {
                        next_insns.push(Stmt {
                            line: stmt.line,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Virtual,
                                owner: "java/lang/Object".to_owned(),
                                name: "getClass".to_owned(),
                                descriptor: "()Ljava/lang/Class;".to_owned(),
                                args: vec![recv],
                            },
                        });
                    }
                    continue;
                }
                next_insns.push(stmt);
            }
            blk.insns = next_insns;
        }
    }
}

fn eval_range_cmp(
    cond: crate::ir::CmpCond,
    l_lo: i64,
    l_hi: i64,
    r_lo: i64,
    r_hi: i64,
) -> Option<bool> {
    use crate::ir::CmpCond;
    match cond {
        CmpCond::Eq => {
            if l_lo == l_hi && r_lo == r_hi && l_lo == r_lo {
                Some(true)
            } else if l_hi < r_lo || r_hi < l_lo {
                Some(false)
            } else {
                None
            }
        }
        CmpCond::Ne => {
            if l_hi < r_lo || r_hi < l_lo {
                Some(true)
            } else if l_lo == l_hi && r_lo == r_hi && l_lo == r_lo {
                Some(false)
            } else {
                None
            }
        }
        CmpCond::Lt => {
            if l_hi < r_lo {
                Some(true)
            } else if l_lo >= r_hi {
                Some(false)
            } else {
                None
            }
        }
        CmpCond::Le => {
            if l_hi <= r_lo {
                Some(true)
            } else if l_lo > r_hi {
                Some(false)
            } else {
                None
            }
        }
        CmpCond::Gt => {
            if l_lo > r_hi {
                Some(true)
            } else if l_hi <= r_lo {
                Some(false)
            } else {
                None
            }
        }
        CmpCond::Ge => {
            if l_lo >= r_hi {
                Some(true)
            } else if l_hi < r_lo {
                Some(false)
            } else {
                None
            }
        }
    }
}

fn assume_ret_to_insn(
    dst: crate::ir::ValueId,
    desc: &str,
    ret: Option<&AssumeReturnValue>,
    static_field_types: &FxHashMap<(String, String), (String, Option<crate::ir::ConstValue>)>,
) -> Option<IrInsn> {
    let val = ret?;
    match val {
        AssumeReturnValue::Bool(b) if desc == "Z" => Some(IrInsn::ConstInt {
            dst,
            value: i32::from(*b),
        }),
        AssumeReturnValue::Null if desc.starts_with('L') || desc.starts_with('[') => {
            Some(IrInsn::ConstNull { dst })
        }
        AssumeReturnValue::Int(v) => match desc {
            "J" => Some(IrInsn::ConstLong { dst, value: *v }),
            "F" => Some(IrInsn::ConstFloat {
                dst,
                bits: (*v as i32) as u32,
            }),
            "D" => Some(IrInsn::ConstDouble {
                dst,
                bits: *v as u64,
            }),
            "Z" | "B" | "C" | "S" | "I" => Some(IrInsn::ConstInt {
                dst,
                value: *v as i32,
            }),
            _ => None,
        },
        AssumeReturnValue::IntRange(lo, hi) if lo == hi => match desc {
            "J" => Some(IrInsn::ConstLong { dst, value: *lo }),
            "F" => Some(IrInsn::ConstFloat {
                dst,
                bits: (*lo as i32) as u32,
            }),
            "D" => Some(IrInsn::ConstDouble {
                dst,
                bits: *lo as u64,
            }),
            "Z" | "B" | "C" | "S" | "I" => Some(IrInsn::ConstInt {
                dst,
                value: *lo as i32,
            }),
            _ => None,
        },
        AssumeReturnValue::String(s)
            if desc == "Ljava/lang/String;"
                || desc == "Ljava/lang/CharSequence;"
                || desc == "Ljava/lang/Object;" =>
        {
            Some(IrInsn::ConstString {
                dst,
                value: s.clone(),
            })
        }
        AssumeReturnValue::FieldRef { owner, name } => {
            let owner_internal = owner.replace('.', "/");
            if let Some((fdesc, cval)) = static_field_types.get(&(owner_internal.clone(), name.clone())) {
                if let Some(cv) = cval {
                    match (cv, desc) {
                        (crate::ir::ConstValue::Int(v), "Z" | "B" | "C" | "S" | "I") => {
                            return Some(IrInsn::ConstInt { dst, value: *v });
                        }
                        (crate::ir::ConstValue::Long(v), "J") => {
                            return Some(IrInsn::ConstLong { dst, value: *v });
                        }
                        (crate::ir::ConstValue::Float(b), "F") => {
                            return Some(IrInsn::ConstFloat { dst, bits: *b });
                        }
                        (crate::ir::ConstValue::Double(b), "D") => {
                            return Some(IrInsn::ConstDouble { dst, bits: *b });
                        }
                        (crate::ir::ConstValue::String(s), "Ljava/lang/String;" | "Ljava/lang/CharSequence;" | "Ljava/lang/Object;") => {
                            return Some(IrInsn::ConstString { dst, value: s.clone() });
                        }
                        _ => {}
                    }
                }
                if fdesc == desc {
                    let kind = IrType::from_descriptor(fdesc)?.reg_kind();
                    return Some(IrInsn::GetStatic {
                        dst,
                        owner: owner_internal,
                        name: name.clone(),
                        descriptor: fdesc.clone(),
                        kind,
                    });
                }
            } else {
                let kind = IrType::from_descriptor(desc)?.reg_kind();
                return Some(IrInsn::GetStatic {
                    dst,
                    owner: owner_internal,
                    name: name.clone(),
                    descriptor: desc.to_owned(),
                    kind,
                });
            }
            None
        }
        AssumeReturnValue::Bool(_)
        | AssumeReturnValue::Null
        | AssumeReturnValue::String(_)
        | AssumeReturnValue::NonNull
        | AssumeReturnValue::IntRange(_, _) => None,
    }
}

fn is_method_pure_side_effect_free(m: &IrMethod) -> bool {
    if m.blocks.len() != 1 || (m.access_flags & ACC_SYNCHRONIZED) != 0 {
        return false;
    }
    let blk = &m.blocks[0];
    blk.catch_handlers.is_empty()
        && matches!(blk.terminator, Terminator::Return(_, _))
        && blk.insns.iter().all(|s| !insn_may_throw(&s.insn))
}

#[allow(clippy::too_many_arguments)]
fn match_assume_member(
    views: &[ProgramClassView<'_>],
    name_to_view: &FxHashMap<&str, usize>,
    ext: &ExternalHierarchy,
    rule_index: &AssumeRuleIndex<'_>,
    owner: &str,
    is_method: bool,
    is_static_access: bool,
    member_name: &str,
    member_desc: &str,
    program_member_idx: Option<(usize, usize)>,
) -> Option<MatchedAssume> {
    let mut best: Option<MatchedAssume> = None;

    let decl_owner: Option<&str> = program_member_idx.map(|(ci, _)| views[ci].cls.name.as_str());
    let exact_owner_iter = rule_index
        .exact_rules
        .get(owner)
        .into_iter()
        .flat_map(|v| v.iter().copied());
    let exact_decl_iter = decl_owner
        .filter(|&d| d != owner)
        .and_then(|d| rule_index.exact_rules.get(d))
        .into_iter()
        .flat_map(|v| v.iter().copied());
    for rule in exact_owner_iter
        .chain(exact_decl_iter)
        .chain(rule_index.wild_rules.iter().copied())
    {
        let owner_matches = if let Some(&c_idx) = name_to_view.get(owner) {
            let v = &views[c_idx];
            matches_class_header(&rule.spec, v.cls.access_flags, owner, &v.ann_dots).is_some()
                && matches_spec_extends(views, name_to_view, ext, owner, &rule.spec)
        } else {
            // Unloaded/external target class (e.g. android.util.Log, java.io.ByteArrayOutputStream)
            rule.spec.annotation.is_none()
                && rule.spec.extends_annotation.is_none()
                && match_class_pattern_list(&rule.spec.class_names, &internal_to_dot(owner))
                    .is_some()
                && matches_spec_extends(views, name_to_view, ext, owner, &rule.spec)
        };
        let decl_matches = !owner_matches
            && program_member_idx.is_some_and(|(c_idx, _)| {
                let v = &views[c_idx];
                let dname = v.cls.name.as_str();
                dname != owner
                    && matches_class_header(&rule.spec, v.cls.access_flags, dname, &v.ann_dots)
                        .is_some()
                    && matches_spec_extends(views, name_to_view, ext, dname, &rule.spec)
            });
        if !owner_matches && !decl_matches {
            continue;
        }

        let members = if rule.spec.members.is_empty() {
            continue;
        } else {
            &rule.spec.members
        };

        for ms in members {
            let matched = if let Some((ci, mi)) = program_member_idx {
                let v = &views[ci];
                if is_method {
                    let m = &v.cls.methods[mi];
                    matches_member_spec(
                        ms,
                        true,
                        m.access_flags,
                        &m.name,
                        &m.descriptor,
                        &v.method_anns[mi],
                    )
                    .is_some()
                } else {
                    let f = &v.cls.fields[mi];
                    matches_member_spec(
                        ms,
                        false,
                        f.access_flags,
                        &f.name,
                        &f.descriptor,
                        &v.field_anns[mi],
                    )
                    .is_some()
                }
            } else {
                let syn_flags = ACC_PUBLIC | if is_static_access { ACC_STATIC } else { 0 };
                ms.annotation.is_none()
                    && ms.access.matches(syn_flags)
                    && matches_member(&ms.kind, is_method, member_name, member_desc)
            };

            if matched {
                let replace = match (&best, rule.kind, &ms.assume_return) {
                    (None, _, _) => true,
                    (Some(cur), AssumeKind::NoSideEffects, _)
                        if cur.kind == AssumeKind::Values =>
                    {
                        true
                    }
                    (Some(cur), _, Some(_)) if cur.assume_return.is_none() => true,
                    _ => false,
                };
                if replace {
                    best = Some(MatchedAssume {
                        kind: rule.kind,
                        assume_return: ms.assume_return.clone(),
                    });
                }
            }
        }
    }

    best
}

fn matches_spec_extends(
    views: &[ProgramClassView<'_>],
    name_to_view: &FxHashMap<&str, usize>,
    ext: &ExternalHierarchy,
    start_owner: &str,
    spec: &ClassSpec,
) -> bool {
    if spec.extends_annotation.is_none() && spec.extends_names.is_none() {
        return true;
    }
    let mut queue = VecDeque::new();
    let mut visited = FxHashSet::default();
    if let Some(&idx) = name_to_view.get(start_owner) {
        let c = views[idx].cls;
        if let Some(sup) = &c.super_name {
            queue.push_back(sup.as_str());
        }
        for i in &c.interfaces {
            queue.push_back(i.as_str());
        }
    } else if let Some(info) = ext.classes.get(start_owner) {
        if let Some(sup) = &info.super_name {
            queue.push_back(sup.as_str());
        }
        for i in &info.interfaces {
            queue.push_back(i.as_str());
        }
    }
    while let Some(cur) = queue.pop_front() {
        if !visited.insert(cur) {
            continue;
        }
        if let Some(&idx) = name_to_view.get(cur) {
            let v = &views[idx];
            if matches_extends_candidate(spec, cur, &v.ann_dots).is_some() {
                return true;
            }
            if let Some(sup) = &v.cls.super_name {
                queue.push_back(sup.as_str());
            }
            for i in &v.cls.interfaces {
                queue.push_back(i.as_str());
            }
        } else if let Some(info) = ext.classes.get(cur) {
            if matches_extends_candidate(spec, cur, &[]).is_some() {
                return true;
            }
            if let Some(sup) = &info.super_name {
                queue.push_back(sup.as_str());
            }
            for i in &info.interfaces {
                queue.push_back(i.as_str());
            }
        } else if matches_extends_candidate(spec, cur, &[]).is_some() {
            return true;
        }
    }
    false
}

fn resolve_field_idx(
    views: &[ProgramClassView<'_>],
    name_to_view: &FxHashMap<&str, usize>,
    owner: &str,
    name: &str,
    descriptor: &str,
) -> Option<(usize, usize)> {
    let &start = name_to_view.get(owner)?;
    let mut visited = FxHashSet::default();
    resolve_field_idx_rec(views, name_to_view, start, name, descriptor, &mut visited)
}

fn resolve_field_idx_rec(
    views: &[ProgramClassView<'_>],
    name_to_view: &FxHashMap<&str, usize>,
    cur: usize,
    name: &str,
    descriptor: &str,
    visited: &mut FxHashSet<usize>,
) -> Option<(usize, usize)> {
    if !visited.insert(cur) {
        return None;
    }
    let cls = views[cur].cls;
    if let Some(fi) = cls
        .fields
        .iter()
        .position(|f| f.name == name && f.descriptor == descriptor)
    {
        return Some((cur, fi));
    }
    for iface in &cls.interfaces {
        if let Some(&ii) = name_to_view.get(iface.as_str())
            && let Some(found) =
                resolve_field_idx_rec(views, name_to_view, ii, name, descriptor, visited)
        {
            return Some(found);
        }
    }
    if let Some(sup) = &cls.super_name
        && let Some(&si) = name_to_view.get(sup.as_str())
    {
        return resolve_field_idx_rec(views, name_to_view, si, name, descriptor, visited);
    }
    None
}

fn resolve_method_idx(
    views: &[ProgramClassView<'_>],
    name_to_view: &FxHashMap<&str, usize>,
    owner: &str,
    name: &str,
    descriptor: &str,
) -> Option<(usize, usize)> {
    let &start = name_to_view.get(owner)?;
    let mut visited = FxHashSet::default();
    resolve_method_idx_rec(views, name_to_view, start, name, descriptor, &mut visited)
}

fn resolve_method_idx_rec(
    views: &[ProgramClassView<'_>],
    name_to_view: &FxHashMap<&str, usize>,
    cur: usize,
    name: &str,
    descriptor: &str,
    visited: &mut FxHashSet<usize>,
) -> Option<(usize, usize)> {
    if !visited.insert(cur) {
        return None;
    }
    let cls = views[cur].cls;
    if let Some(mi) = cls
        .methods
        .iter()
        .position(|m| m.name == name && m.descriptor == descriptor)
    {
        return Some((cur, mi));
    }
    if let Some(sup) = &cls.super_name
        && let Some(&si) = name_to_view.get(sup.as_str())
        && let Some(hit) = resolve_method_idx_rec(views, name_to_view, si, name, descriptor, visited)
    {
        return Some(hit);
    }
    for iface in &cls.interfaces {
        if let Some(&ii) = name_to_view.get(iface.as_str())
            && let Some(hit) =
                resolve_method_idx_rec(views, name_to_view, ii, name, descriptor, visited)
        {
            return Some(hit);
        }
    }
    None
}

#[allow(dead_code)]
fn _const_unused(_: &ConstValue, _: &IrInsn, _: &IrMethod) {
    let _ = (insn_def, alloc_ir_val, const_value_to_insn);
}
