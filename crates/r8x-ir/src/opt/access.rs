//! `-allowaccessmodification` visibility widening honoring DEX direct/virtual invariants.

use super::{ACC_ABSTRACT, ACC_ANNOTATION, ACC_INTERFACE, ACC_PRIVATE, ACC_PROTECTED, ACC_PUBLIC, ACC_STATIC};
use crate::ir::{ExternalHierarchy, IrProgram};
use r8x_proguard::RuleSet;
use r8x_symbols::KeepFlags;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

const VIS_MASK: u16 = ACC_PUBLIC | ACC_PRIVATE | ACC_PROTECTED;

/// Widen accessible program classes, fields, and non-private/static/constructor methods to `public`.
pub fn widen_access(program: &mut IrProgram, rules: &RuleSet, ext: &ExternalHierarchy) {
    let _ = (ACC_INTERFACE, ACC_ABSTRACT, ext);
    let n = program.classes.len();
    let cls_map: FxHashMap<&str, usize> = program
        .classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.as_str(), i))
        .collect();

    let mut subclasses: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, cls) in program.classes.iter().enumerate() {
        if let Some(sup) = &cls.super_name
            && let Some(&si) = cls_map.get(sup.as_str())
        {
            subtypes_push(&mut subclasses, si, idx);
        }
        for iface in &cls.interfaces {
            if let Some(&ii) = cls_map.get(iface.as_str()) {
                subtypes_push(&mut subclasses, ii, idx);
            }
        }
    }

    // Never widen a package-private virtual method to `public` if a class in a different package
    // along its inheritance chain declares a method with the same `(name, descriptor)` — widening
    // would turn an unrelated method into an illegal/accidental override (`LinkageError` or silent
    // dispatch hijacking).
    fn pkg_of(name: &str) -> &str {
        name.rsplit_once('/').map_or("", |(p, _)| p)
    }
    let mut forbidden_pkg_priv_widen: Vec<FxHashSet<(String, String)>> =
        vec![FxHashSet::default(); n];
    {
        let mut declared_virtuals: Vec<FxHashSet<(&str, &str)>> = Vec::with_capacity(n);
        for cls in &program.classes {
            let mut set = FxHashSet::default();
            for m in &cls.methods {
                if m.name != "<init>"
                    && m.name != "<clinit>"
                    && (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) == 0
                {
                    set.insert((m.name.as_str(), m.descriptor.as_str()));
                }
            }
            declared_virtuals.push(set);
        }
        for (ci, cls) in program.classes.iter().enumerate() {
            let my_pkg = pkg_of(&cls.name);
            for m in &cls.methods {
                if m.name == "<init>"
                    || m.name == "<clinit>"
                    || (m.access_flags & (ACC_STATIC | ACC_PRIVATE | ACC_PUBLIC | ACC_PROTECTED))
                        != 0
                {
                    continue;
                }
                let sig = (m.name.as_str(), m.descriptor.as_str());
                let mut conflict = false;
                // Check descendants
                let mut q = VecDeque::from([ci]);
                let mut seen = FxHashSet::default();
                while let Some(cur) = q.pop_front() {
                    if !seen.insert(cur) {
                        continue;
                    }
                    if cur != ci
                        && pkg_of(&program.classes[cur].name) != my_pkg
                        && declared_virtuals[cur].contains(&sig)
                    {
                        conflict = true;
                        break;
                    }
                    for &sub in &subclasses[cur] {
                        q.push_back(sub);
                    }
                }
                // Check ancestors (program + external)
                if !conflict {
                    let mut aq = VecDeque::from([ci]);
                    let mut aseen = FxHashSet::default();
                    while let Some(cur) = aq.pop_front() {
                        if !aseen.insert(cur) {
                            continue;
                        }
                        if cur != ci
                            && pkg_of(&program.classes[cur].name) != my_pkg
                            && declared_virtuals[cur].contains(&sig)
                        {
                            conflict = true;
                            break;
                        }
                        if let Some(sup) = &program.classes[cur].super_name {
                            if let Some(&si) = cls_map.get(sup.as_str()) {
                                aq.push_back(si);
                            } else if pkg_of(sup) != my_pkg
                                && ext.has_virtual_method(sup, sig.0, sig.1)
                            {
                                conflict = true;
                                break;
                            }
                        }
                        for iface in &program.classes[cur].interfaces {
                            if let Some(&ii) = cls_map.get(iface.as_str()) {
                                aq.push_back(ii);
                            } else if pkg_of(iface) != my_pkg
                                && ext.has_virtual_method(iface, sig.0, sig.1)
                            {
                                conflict = true;
                                break;
                            }
                        }
                    }
                }
                if conflict {
                    forbidden_pkg_priv_widen[ci].insert((m.name.clone(), m.descriptor.clone()));
                }
            }
        }
    }

    if rules.allow_access_modification {
        for (ci, cls) in program.classes.iter_mut().enumerate() {
            cls.access_flags = (cls.access_flags & !VIS_MASK) | ACC_PUBLIC;
            for f in &mut cls.fields {
                f.access_flags = (f.access_flags & !VIS_MASK) | ACC_PUBLIC;
            }
            let is_ann = (cls.access_flags & ACC_ANNOTATION) != 0;
            for m in &mut cls.methods {
                if m.name == "<clinit>" {
                    continue;
                }
                let is_static_or_ctor = (m.access_flags & ACC_STATIC) != 0 || m.name == "<init>";
                let is_private_instance = (m.access_flags & ACC_PRIVATE) != 0 && !is_static_or_ctor;
                if is_private_instance || (!is_static_or_ctor && is_ann) {
                    continue;
                }
                if !is_static_or_ctor
                    && (m.access_flags & (ACC_PUBLIC | ACC_PROTECTED | ACC_PRIVATE)) == 0
                    && forbidden_pkg_priv_widen[ci]
                        .contains(&(m.name.clone(), m.descriptor.clone()))
                {
                    continue;
                }
                m.access_flags = (m.access_flags & !VIS_MASK) | ACC_PUBLIC;
            }
        }
        return;
    }

    // Track virtual `(name, descriptor)` methods widened on superclasses so overriding subclasses
    // also become `public` and never trigger ART `VerifyError` / `IncompatibleClassChangeError`.
    let mut widen_virtual_targets: Vec<FxHashSet<(String, String)>> = vec![FxHashSet::default(); n];
    for (ci, cls) in program.classes.iter().enumerate() {
        if (cls.access_flags & ACC_ANNOTATION) != 0 {
            continue;
        }
        for m in &cls.methods {
            if m.name == "<init>"
                || m.name == "<clinit>"
                || (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) != 0
            {
                continue;
            }
            if rules.allow_access_modification || m.keep_flags.contains(KeepFlags::ALLOW_ACCESS_MOD) {
                widen_virtual_targets[ci].insert((m.name.clone(), m.descriptor.clone()));
            }
        }
    }

    // Propagate widened virtual signatures downwards to all program subtypes.
    for start_ci in 0..n {
        if widen_virtual_targets[start_ci].is_empty() {
            continue;
        }
        let sigs: Vec<(String, String)> = widen_virtual_targets[start_ci].iter().cloned().collect();
        let mut queue = VecDeque::from([start_ci]);
        let mut visited = FxHashSet::default();
        while let Some(ci) = queue.pop_front() {
            if !visited.insert(ci) {
                continue;
            }
            for sig in &sigs {
                widen_virtual_targets[ci].insert(sig.clone());
            }
            for &sub in &subclasses[ci] {
                queue.push_back(sub);
            }
        }
    }

    // Apply class, field, and method widening.
    let _ = (ACC_INTERFACE, ACC_ABSTRACT, ext);
    for (ci, cls) in program.classes.iter_mut().enumerate() {
        if rules.allow_access_modification || cls.keep_flags.contains(KeepFlags::ALLOW_ACCESS_MOD) {
            cls.access_flags = (cls.access_flags & !VIS_MASK) | ACC_PUBLIC;
        }
        for f in &mut cls.fields {
            if rules.allow_access_modification || f.keep_flags.contains(KeepFlags::ALLOW_ACCESS_MOD) {
                f.access_flags = (f.access_flags & !VIS_MASK) | ACC_PUBLIC;
            }
        }
        for m in &mut cls.methods {
            if m.name == "<clinit>" {
                continue;
            }
            let is_static_or_ctor = (m.access_flags & ACC_STATIC) != 0 || m.name == "<init>";
            let is_private_instance = (m.access_flags & ACC_PRIVATE) != 0 && !is_static_or_ctor;
            if is_private_instance {
                // Keep private instance methods direct so ART never hits invoke-direct/override collisions.
                continue;
            }
            let allow_m = if is_static_or_ctor {
                rules.allow_access_modification || m.keep_flags.contains(KeepFlags::ALLOW_ACCESS_MOD)
            } else {
                widen_virtual_targets[ci].contains(&(m.name.clone(), m.descriptor.clone()))
            };
            if allow_m {
                m.access_flags = (m.access_flags & !VIS_MASK) | ACC_PUBLIC;
            }
        }
    }
}

fn subtypes_push(subclasses: &mut [Vec<usize>], parent: usize, child: usize) {
    if !subclasses[parent].contains(&child) {
        subclasses[parent].push(child);
    }
}
