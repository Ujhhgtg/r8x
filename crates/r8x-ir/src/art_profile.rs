//! Advisory ART rules on IR definitions, independent of reachability and debug information.

use crate::{IrClass, IrProgram, parse_method_descriptor, parse_single_type_descriptor};
use anyhow::{Result, ensure};
use r8x_symbols::KeepFlags;
use rustc_hash::FxHashMap;

#[derive(Default)]
struct ClassRules<'a> {
    include: bool,
    methods: FxHashMap<(&'a str, &'a str), KeepFlags>,
}

#[derive(Default)]
pub struct ArtProfile<'a> {
    classes: FxHashMap<&'a str, ClassRules<'a>>,
}

impl<'a> ArtProfile<'a> {
    pub fn parse(text: &'a str) -> Result<Self> {
        let mut profile = Self::default();
        for (index, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or_default().trim();
            if !line.is_empty() {
                profile.parse_rule(line).map_err(|error| {
                    anyhow::anyhow!("ART profile line {}: {error}: {line}", index + 1)
                })?;
            }
        }
        Ok(profile)
    }

    /// Parse a human-readable ART profile leniently (matching R8 `--art-profile`): skip wildcard
    /// or unrecognized lines with warnings instead of aborting compilation.
    pub fn parse_lenient(text: &'a str) -> (Self, Vec<String>) {
        let mut profile = Self::default();
        let mut warnings = Vec::new();
        for (index, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or_default().trim();
            if !line.is_empty()
                && let Err(error) = profile.parse_rule(line)
            {
                warnings.push(format!("line {}: {error}: {line}", index + 1));
            }
        }
        (profile, warnings)
    }

    fn parse_rule(&mut self, mut rule: &'a str) -> Result<()> {
        let mut flags = KeepFlags::ART_PROFILE;
        while let Some(flag) = rule.as_bytes().first().and_then(|prefix| match prefix {
            b'H' => Some(KeepFlags::ART_HOT),
            b'S' => Some(KeepFlags::ART_STARTUP),
            b'P' => Some(KeepFlags::ART_POST_STARTUP),
            _ => None,
        }) {
            ensure!(!flags.contains(flag), "duplicate H/S/P flag");
            flags |= flag;
            rule = &rule[1..];
        }
        let (holder, method) = rule
            .split_once("->")
            .map_or((rule, None), |(holder, method)| (holder, Some(method)));
        let holder = if method.is_none() {
            holder.trim_start_matches('[')
        } else {
            holder
        };
        ensure!(!holder.contains(['*', '?']), "expected a wildcard-expanded ART profile");
        let owner = holder
            .strip_prefix('L')
            .and_then(|name| name.strip_suffix(';'))
            .filter(|name| valid_class_name(name))
            .ok_or_else(|| anyhow::anyhow!("invalid class descriptor"))?;
        let rules = self.classes.entry(owner).or_default();
        if let Some(method) = method {
            ensure!(
                flags.intersects(KeepFlags::ART_HSP),
                "method rules must specify at least one of H, S, P"
            );
            let signature = method.split('+').next().unwrap_or_default();
            ensure!(!signature.contains(['*', '?']), "expected a wildcard-expanded ART profile");
            let paren = signature.find('(').ok_or_else(|| anyhow::anyhow!("missing method prototype"))?;
            let (name, descriptor) = signature.split_at(paren);
            ensure!(!name.is_empty() && !name.contains(['/', ';', '.', '[', ')']), "invalid method name");
            let (parameters, result) = parse_method_descriptor(descriptor)
                .ok_or_else(|| anyhow::anyhow!("invalid method prototype"))?;
            ensure!(
                parameters.iter().all(|parameter| valid_type(parameter))
                    && (result == "V" || valid_type(result)),
                "invalid method prototype"
            );
            *rules.methods.entry((name, descriptor)).or_default() |= flags;
        } else {
            ensure!(flags == KeepFlags::ART_PROFILE, "class rules cannot have H/S/P flags");
            rules.include = true;
        }
        Ok(())
    }

    pub fn mark(&self, program: &mut IrProgram) {
        for class in &mut program.classes {
            let Some(rules) = self.classes.get(class.name.as_str()) else {
                continue;
            };
            if rules.include {
                class.keep_flags |= KeepFlags::ART_PROFILE;
            }
            for method in &mut class.methods {
                if let Some(flags) = rules.methods.get(&(method.name.as_str(), method.descriptor.as_str())) {
                    method.keep_flags |= *flags;
                }
            }
        }
    }
}

fn valid_class_name(name: &str) -> bool {
    !name.is_empty() && !name.contains([';', '[', '.', '(', ')'])
        && !name.split('/').any(str::is_empty)
}

fn valid_type(descriptor: &str) -> bool {
    if !matches!(parse_single_type_descriptor(descriptor), Some((_, ""))) {
        return false;
    }
    let base = descriptor.trim_start_matches('[');
    if let Some(name) = base.strip_prefix('L').and_then(|name| name.strip_suffix(';')) {
        valid_class_name(name)
    } else {
        base != "V"
    }
}

pub(crate) fn merge_class_profile(source: &IrClass, target: &mut IrClass, constructor: Option<&str>) {
    target.keep_flags |= source.keep_flags & KeepFlags::ART_PROFILE;
    for original in &source.methods {
        if !original.keep_flags.intersects(KeepFlags::ART_HSP) {
            continue;
        }
        let descriptor = if original.name == "<init>" {
            let Some(descriptor) = constructor else { continue };
            descriptor
        } else {
            if original.access_flags & (crate::opt::ACC_STATIC | crate::opt::ACC_PRIVATE) != 0
                && original.name != "<clinit>"
            {
                continue;
            }
            &original.descriptor
        };
        if let Some(residual) = target.methods.iter_mut().find(|method|
            method.name == original.name && method.descriptor == descriptor)
        {
            residual.keep_flags |= original.keep_flags & KeepFlags::ART_METHOD_FLAGS;
        }
    }
}

pub fn residual_art_profile(program: &IrProgram) -> Vec<String> {
    let mut rules = Vec::new();
    for class in &program.classes {
        let has_profiled_method = class
            .methods
            .iter()
            .any(|m| m.keep_flags.intersects(KeepFlags::ART_HSP));
        if class.keep_flags.contains(KeepFlags::ART_PROFILE) || has_profiled_method {
            rules.push(format!("L{};", class.name));
        }
        for method in &class.methods {
            if !method.keep_flags.intersects(KeepFlags::ART_HSP) {
                continue;
            }
            let mut rule = String::new();
            for (flag, letter) in [
                (KeepFlags::ART_HOT, 'H'),
                (KeepFlags::ART_STARTUP, 'S'),
                (KeepFlags::ART_POST_STARTUP, 'P'),
            ] {
                if method.keep_flags.contains(flag) {
                    rule.push(letter);
                }
            }
            use std::fmt::Write;
            let _ = write!(rule, "L{};->{}{}", class.name, method.name, method.descriptor);
            rules.push(rule);
        }
    }
    rules.sort_unstable();
    rules
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unions_flags_and_handles_array_classes_and_inline_caches() {
        let profile = ArtProfile::parse(
            "[[Lp/C;\nPLp/C;->run([Lp/C;)V+Lp/Cache;\nSHLp/C;->run([Lp/C;)V # hot\n",
        ).unwrap();
        let class = &profile.classes["p/C"];
        assert!(class.include);
        assert_eq!(class.methods[&("run", "([Lp/C;)V")], KeepFlags::ART_METHOD_FLAGS);
        assert!(ArtProfile::parse("Lp/C;\nHHLp/C;->run()V").err().unwrap().to_string().contains("line 2"));
    }

    #[test]
    fn rejects_invalid_signatures_instead_of_silently_emptying_the_profile() {
        for invalid in [
            "HLp/C;->(I)V",
            "HLp/C;->run(V)V",
            "HLp/C;->run()Vx",
            "Lp/C;->run()V",
            "SLp/C;",
            "Lpkg/**;",
        ] {
            assert!(ArtProfile::parse(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn residual_art_profile_skips_methods_without_hsp_flags() {
        use crate::ir::IrMethod;

        let prog = IrProgram {
            classes: vec![IrClass {
                access_flags: 1,
                name: "p/C".to_owned(),
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: Vec::new(),
                source_file: None,
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::ART_PROFILE,
                fields: Vec::new(),
                methods: vec![IrMethod {
                    access_flags: 1,
                    name: "toString".to_owned(),
                    descriptor: "()Ljava/lang/String;".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE | KeepFlags::ART_PROFILE,
                    mapped_lines: Vec::new(),
                    blocks: Vec::new(),
                    value_types: Vec::new(),
                    ins_size: 1,
                }],
            }],
        };
        assert_eq!(residual_art_profile(&prog), vec!["Lp/C;".to_owned()]);
    }

    #[test]
    fn propagates_art_profile_through_inline_outline_enum_unbox_and_obfuscation() {
        use crate::ir::{
            BasicBlock, BlockId, DexInvokeKind, ExternalClassInfo, ExternalHierarchy, IrInsn,
            IrMethod, Stmt, Terminator,
        };
        use crate::obfuscate::obfuscate_program;
        use crate::opt::outline::outline_repeated_sequences;
        use crate::opt::{inline::inline_program_with_options, const_dce::ConstDceOptions};
        use r8x_proguard::parse_rules_str;

        fn mk_void_method(name: &str, insns: Vec<Stmt>) -> IrMethod {
            IrMethod {
                access_flags: 0x0009, // public static
                name: name.to_owned(),
                descriptor: "()V".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::ALLOW_OPTIMIZATION | KeepFlags::ALLOW_OBFUSCATION,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns,
                    terminator: Terminator::Return(None, Some(10)),
                    catch_handlers: Vec::new(),
                }],
                value_types: Vec::new(),
                ins_size: 0,
            }
        }

        let mut ext = ExternalHierarchy::default();
        ext.classes.insert(
            "lib/Sink".to_owned(),
            ExternalClassInfo {
                access_flags: 1,
                methods: ["a", "b", "c", "d"]
                    .into_iter()
                    .map(|n| ((n.to_owned(), "()V".to_owned()), 9))
                    .collect(),
                ..Default::default()
            },
        );

        let callee = mk_void_method(
            "hotCallee",
            vec![Stmt {
                line: Some(5),
                insn: IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Static,
                    owner: "lib/Sink".to_owned(),
                    name: "a".to_owned(),
                    descriptor: "()V".to_owned(),
                    args: Vec::new(),
                },
            }],
        );
        let caller = mk_void_method(
            "entry",
            vec![Stmt {
                line: Some(12),
                insn: IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Static,
                    owner: "app/Main".to_owned(),
                    name: "hotCallee".to_owned(),
                    descriptor: "()V".to_owned(),
                    args: Vec::new(),
                },
            }],
        );
        let rep_insns: Vec<Stmt> = ["a", "b", "c", "d", "a", "b"]
            .into_iter()
            .enumerate()
            .map(|(i, n)| Stmt {
                line: Some(20 + i as u32),
                insn: IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Static,
                    owner: "lib/Sink".to_owned(),
                    name: n.to_owned(),
                    descriptor: "()V".to_owned(),
                    args: Vec::new(),
                },
            })
            .collect();
        let mut methods = vec![caller, callee];
        for i in 0..16 {
            methods.push(mk_void_method(&format!("dup{i}"), rep_insns.clone()));
        }

        let mut prog = IrProgram {
            classes: vec![IrClass {
                access_flags: 1,
                name: "app/Main".to_owned(),
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: Vec::new(),
                source_file: None,
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::ALLOW_OBFUSCATION,
                fields: Vec::new(),
                methods,
            }],
        };
        prog.classes[0].methods[0].keep_flags |= KeepFlags::PIN_NAME; // keep entry

        // Profile hotCallee (H) + dup0 (S)
        let profile = ArtProfile::parse(
            "Lapp/Main;\nHLapp/Main;->hotCallee()V\nSLapp/Main;->dup0()V\n",
        )
        .unwrap();
        profile.mark(&mut prog);

        let pure = rustc_hash::FxHashSet::default();
        inline_program_with_options(&mut prog, &ext, &pure, 2, ConstDceOptions::default());
        // hotCallee was inlined & deleted; entry inherited H flag!
        assert!(!prog.classes[0].methods.iter().any(|m| m.name == "hotCallee"));
        let entry_m = prog.classes[0].methods.iter().find(|m| m.name == "entry").unwrap();
        assert!(entry_m.keep_flags.contains(KeepFlags::ART_HOT | KeepFlags::ART_PROFILE));

        // Outline repeated sequences; dup0's S flag propagates to the $r8x$Outline$0 helper & class.
        outline_repeated_sequences(&mut prog, &ext);
        assert_eq!(prog.classes.len(), 2);
        assert!(prog.classes[1].keep_flags.contains(KeepFlags::ART_PROFILE));
        assert!(prog.classes[1].methods[0].keep_flags.contains(KeepFlags::ART_STARTUP));

        let rules = parse_rules_str("-keep class app.Main { public static void entry(); }").unwrap();
        let (_rep, _ren) = obfuscate_program(&mut prog, &rules, &ext);
        let residual = residual_art_profile(&prog);
        // entry stays app/Main.entry or repackaged app/Main with H flag, plus obfuscated outline class/method with S flag, ZERO occurrences of "hotCallee".
        assert!(!residual.iter().any(|l| l.contains("hotCallee")), "{residual:?}");
        assert!(residual.iter().any(|l| l.contains("HL")), "{residual:?}");
        assert!(residual.iter().any(|l| l.contains("SL")), "{residual:?}");
    }
}
