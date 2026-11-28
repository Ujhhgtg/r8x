//! Full ProGuard / R8 configuration parser with origin-tracked fail-fast diagnostics.

use crate::rules::{
    AccessConstraint, AssumeKind, AssumeReturnValue, AssumeRule, ClassSpec, IfRule, KeepKind, KeepModifiers, KeepRule, MemberPattern, MemberSpec, PatternItem,
    PatternList, RequiredClassKind, RuleOrigin, RuleSet,
};
use anyhow::{Context, Result, bail};
use r8x_protocol::KeepRuleFile;
use std::fs;

#[derive(Clone, Debug)]
struct Token {
    text: String,
    line: usize,
    quoted: bool,
}

impl Token {
    fn is_directive(&self) -> bool {
        !self.quoted
            && self.text.starts_with('-')
            && self.text.as_bytes().get(1).is_some_and(u8::is_ascii_alphabetic)
    }
}

/// Load and parse keep rules from files and inline ProGuard configuration blocks.
pub fn parse_rules_from_inputs(files: &[KeepRuleFile], inline: &[String]) -> Result<RuleSet> {
    parse_rules_from_inputs_with_mode(files, inline, true)
}

/// Load and parse keep rules from files and inline configuration blocks, checking attribute pairs
/// according to `full_mode`.
pub fn parse_rules_from_inputs_with_mode(
    files: &[KeepRuleFile],
    inline: &[String],
    full_mode: bool,
) -> Result<RuleSet> {
    let mut combined = RuleSet::default();
    for kr in files {
        let origin = if kr.origin_label.is_empty() {
            kr.path.display().to_string()
        } else {
            format!("{} ({})", kr.origin_label, kr.path.display())
        };
        let text = fs::read_to_string(&kr.path)
            .with_context(|| format!("failed to read keep rule file {}", kr.path.display()))?;
        let parsed = parse_rules_str_for_merge_with_dir(&text, &origin, kr.path.parent(), 0)?;
        merge_rule_sets(&mut combined, parsed);
    }
    for (idx, snippet) in inline.iter().enumerate() {
        let origin = format!("inline#{idx}");
        let parsed = parse_rules_str_for_merge(snippet, &origin)?;
        merge_rule_sets(&mut combined, parsed);
    }
    validate_keep_attributes(&mut combined, full_mode)?;
    Ok(combined)
}

/// Parse ProGuard configuration text using `<inline>` as origin label.
pub fn parse_rules_str(input: &str) -> Result<RuleSet> {
    parse_rules_str_with_origin(input, "<inline>")
}

/// Parse ProGuard configuration text, failing loudly on unknown directives, malformed syntax,
/// invalid backreferences, or invalid `-keepattributes` combinations.
pub fn parse_rules_str_with_origin(input: &str, origin: &str) -> Result<RuleSet> {
    let mut set = parse_rules_str_for_merge(input, origin)?;
    validate_keep_attributes(&mut set, true)?;
    Ok(set)
}

/// Parse ProGuard configuration text before multi-file merging (validates syntax and `-if`
/// backreferences, deferring global `-keepattributes` pairing until merged).
pub fn parse_rules_str_for_merge(input: &str, origin: &str) -> Result<RuleSet> {
    parse_rules_str_for_merge_with_dir(input, origin, None, 0)
}

fn parse_rules_str_for_merge_with_dir(
    input: &str,
    origin: &str,
    base_dir: Option<&std::path::Path>,
    include_depth: usize,
) -> Result<RuleSet> {
    if include_depth > 16 {
        bail!("{origin}: -include recursion limit exceeded");
    }
    let tokens = tokenize_with_lines(input, origin)?;
    let mut set = RuleSet::default();
    let mut cur_base_dir: Option<std::path::PathBuf> = base_dir.map(std::path::Path::to_path_buf);
    let mut i = 0usize;

    while i < tokens.len() {
        let tok = &tokens[i];
        if !tok.is_directive() {
            bail!(
                "{}:{}: expected ProGuard directive, found '{}'",
                origin,
                tok.line,
                tok.text
            );
        }

        let dir_line = tok.line;
        let dir_name = tok.text.as_str();

        if let Some((kind, names_only)) = match_keep_directive(dir_name) {
            let (rule, next_i) =
                parse_keep_rule(kind, names_only, &tokens, i + 1, origin, dir_line)?;
            validate_class_spec_backrefs(&rule.spec, 0, origin, dir_line)?;
            set.keep_rules.push(rule);
            i = next_i;
            continue;
        }

        match dir_name {
            "-if" => {
                let (condition, after_cond) = parse_class_spec(&tokens, i + 1, origin, dir_line)?;
                let cond_wildcards = validate_if_condition_and_count(&condition, origin, dir_line)?;
                let next_tok = tokens.get(after_cond).ok_or_else(|| {
                    anyhow::anyhow!(
                        "{origin}:{dir_line}: '-if' must be followed by a -keep* rule"
                    )
                })?;
                if !next_tok.is_directive() {
                    bail!(
                        "{}:{}: '-if' must be followed by a -keep* rule, found '{}'",
                        origin,
                        next_tok.line,
                        next_tok.text
                    );
                }
                let (c_kind, c_names_only) =
                    match_keep_directive(&next_tok.text).ok_or_else(|| {
                        anyhow::anyhow!(
                            "{}:{}: '-if' must be followed by a -keep* rule, found '{}'",
                            origin,
                            next_tok.line,
                            next_tok.text
                        )
                    })?;
                let (consequent, after_cons) = parse_keep_rule(
                    c_kind,
                    c_names_only,
                    &tokens,
                    after_cond + 1,
                    origin,
                    next_tok.line,
                )?;
                validate_class_spec_backrefs(
                    &consequent.spec,
                    cond_wildcards,
                    origin,
                    next_tok.line,
                )?;
                set.if_rules.push(IfRule {
                    condition,
                    consequent,
                    origin: RuleOrigin {
                        label: origin.to_owned(),
                        line: dir_line,
                    },
                });
                i = after_cons;
            }
            "-assumenosideeffects" => {
                let (spec, next_i) = parse_class_spec(&tokens, i + 1, origin, dir_line)?;
                set.assume_rules.push(AssumeRule {
                    kind: AssumeKind::NoSideEffects,
                    spec,
                    origin: RuleOrigin {
                        label: origin.to_owned(),
                        line: dir_line,
                    },
                });
                i = next_i;
            }
            "-assumevalues" => {
                let (spec, next_i) = parse_class_spec(&tokens, i + 1, origin, dir_line)?;
                set.assume_rules.push(AssumeRule {
                    kind: AssumeKind::Values,
                    spec,
                    origin: RuleOrigin {
                        label: origin.to_owned(),
                        line: dir_line,
                    },
                });
                i = next_i;
            }
            "-keepattributes" => {
                let (list, next_i) = parse_filter_list(&tokens, i + 1, Some("*"), false);
                set.keep_attributes.items.extend(list.items);
                i = next_i;
            }
            "-dontwarn" => {
                let (list, next_i) = parse_filter_list(&tokens, i + 1, Some("**"), true);
                set.dont_warn.items.extend(list.items);
                i = next_i;
            }
            "-dontnote" => {
                let (list, next_i) = parse_filter_list(&tokens, i + 1, Some("**"), true);
                set.dont_note.items.extend(list.items);
                i = next_i;
            }
            "-allowaccessmodification" => {
                set.allow_access_modification = true;
                i += 1;
            }
            "-ignorewarnings" => {
                set.ignore_warnings = true;
                i += 1;
            }
            "-dontshrink" => {
                set.dont_shrink = true;
                i += 1;
            }
            "-dontobfuscate" => {
                set.dont_obfuscate = true;
                i += 1;
            }
            "-dontoptimize" => {
                set.dont_optimize = true;
                i += 1;
            }
            "-keepparameternames" => {
                set.keep_parameter_names = true;
                i += 1;
            }
            "-repackageclasses" => {
                let (pkg, next_i) = parse_optional_single_arg(&tokens, i + 1, "");
                set.repackage_classes = Some(pkg);
                i = next_i;
            }
            "-flattenpackagehierarchy" => {
                let (pkg, next_i) = parse_optional_single_arg(&tokens, i + 1, "");
                set.flatten_package_hierarchy = Some(pkg);
                i = next_i;
            }
            "-renamesourcefileattribute" => {
                let (name, next_i) = parse_optional_single_arg(&tokens, i + 1, "SourceFile");
                set.rename_source_file = Some(name);
                i = next_i;
            }
            "-optimizations" => {
                let (_list, next_i) = parse_filter_list(&tokens, i + 1, None, false);
                i = next_i;
            }
            "-optimizationpasses" => {
                let arg = tokens.get(i + 1).ok_or_else(|| {
                    anyhow::anyhow!("{origin}:{dir_line}: -optimizationpasses requires an integer")
                })?;
                if arg.is_directive() || arg.text.parse::<usize>().is_err() {
                    bail!("{origin}:{dir_line}: invalid -optimizationpasses count '{}'", arg.text);
                }
                i += 2;
            }
            "-keeppackagenames" => {
                let (list, next_i) = parse_filter_list(&tokens, i + 1, Some("**"), true);
                set.keep_package_names.items.extend(list.items);
                i = next_i;
            }
            "-adaptclassstrings" => {
                let (list, next_i) = parse_filter_list(&tokens, i + 1, Some("**"), true);
                set.adapt_class_strings.items.extend(list.items);
                i = next_i;
            }
            "-adaptresourcefilenames" => {
                let (list, next_i) = parse_filter_list(&tokens, i + 1, Some("**"), true);
                set.adapt_resource_file_names.items.extend(list.items);
                i = next_i;
            }
            "-adaptresourcefilecontents" => {
                let (list, next_i) = parse_filter_list(&tokens, i + 1, Some("**"), true);
                set.adapt_resource_file_contents.items.extend(list.items);
                i = next_i;
            }
            "-identifiernamestring" => {
                let (spec, next_i) = parse_class_spec(&tokens, i + 1, origin, dir_line)?;
                set.identifier_name_strings.push(spec);
                i = next_i;
            }
            "-checkdiscard" => {
                let (spec, next_i) = parse_class_spec(&tokens, i + 1, origin, dir_line)?;
                set.check_discard.push(spec);
                i = next_i;
            }
            "-whyareyoukeeping" => {
                let (_spec, next_i) = parse_class_spec(&tokens, i + 1, origin, dir_line)?;
                i = next_i;
            }
            "-include" => {
                let path_tok = tokens.get(i + 1).ok_or_else(|| {
                    anyhow::anyhow!("{origin}:{dir_line}: -include requires a file path")
                })?;
                let raw_path = std::path::Path::new(&path_tok.text);
                let resolved = if raw_path.is_absolute() {
                    raw_path.to_path_buf()
                } else if let Some(dir) = cur_base_dir.as_deref() {
                    dir.join(raw_path)
                } else {
                    raw_path.to_path_buf()
                };
                let inc_text = fs::read_to_string(&resolved).with_context(|| {
                    format!(
                        "{origin}:{dir_line}: failed to read -include file {}",
                        resolved.display()
                    )
                })?;
                let inc_origin = resolved.display().to_string();
                let inc_set = parse_rules_str_for_merge_with_dir(
                    &inc_text,
                    &inc_origin,
                    resolved.parent(),
                    include_depth + 1,
                )?;
                merge_rule_sets(&mut set, inc_set);
                i += 2;
            }
            "-basedirectory" => {
                let path_tok = tokens.get(i + 1).ok_or_else(|| {
                    anyhow::anyhow!("{origin}:{dir_line}: -basedirectory requires a directory path")
                })?;
                let raw_path = std::path::Path::new(&path_tok.text);
                let resolved = if raw_path.is_absolute() {
                    raw_path.to_path_buf()
                } else if let Some(dir) = cur_base_dir.as_deref() {
                    dir.join(raw_path)
                } else {
                    raw_path.to_path_buf()
                };
                cur_base_dir = Some(resolved);
                i += 2;
            }
            "-applymapping" => {
                let path_tok = tokens.get(i + 1).ok_or_else(|| {
                    anyhow::anyhow!("{origin}:{dir_line}: -applymapping requires a file path")
                })?;
                let raw_path = std::path::Path::new(&path_tok.text);
                let resolved = if raw_path.is_absolute() {
                    raw_path.to_path_buf()
                } else if let Some(dir) = cur_base_dir.as_deref() {
                    dir.join(raw_path)
                } else {
                    raw_path.to_path_buf()
                };
                set.apply_mapping = Some(resolved);
                i += 2;
            }
            "-maximumremovedandroidloglevel" => {
                let next_i = if tokens
                    .get(i + 1)
                    .is_some_and(|t| !t.is_directive() && t.text.parse::<i32>().is_ok())
                {
                    if tokens.get(i + 2).is_some_and(|t| !t.is_directive()) {
                        let (_spec, end) = parse_class_spec(&tokens, i + 2, origin, dir_line)?;
                        end
                    } else {
                        i + 2
                    }
                } else {
                    bail!("{origin}:{dir_line}: -maximumremovedandroidloglevel requires a level");
                };
                i = next_i;
            }
            "-dontpreverify"
            | "-dontusemixedcaseclassnames"
            | "-dontskipnonpubliclibraryclasses"
            | "-dontskipnonpubliclibraryclassmembers"
            | "-verbose"
            | "-forceprocessing"
            | "-useuniqueclassmembernames"
            | "-mergeinterfacesaggressively"
            | "-overloadaggressively"
            | "-addconfigurationdebugging" => {
                i += 1;
            }
            other => {
                bail!("{origin}:{dir_line}: unknown or unsupported ProGuard directive '{other}'");
            }
        }
    }

    Ok(set)
}

pub fn merge_rule_sets(dst: &mut RuleSet, src: RuleSet) {
    dst.keep_rules.extend(src.keep_rules);
    dst.if_rules.extend(src.if_rules);
    dst.assume_rules.extend(src.assume_rules);
    dst.keep_attributes.items.extend(src.keep_attributes.items);
    dst.dont_warn.items.extend(src.dont_warn.items);
    dst.dont_note.items.extend(src.dont_note.items);
    dst.adapt_class_strings
        .items
        .extend(src.adapt_class_strings.items);
    dst.adapt_resource_file_names
        .items
        .extend(src.adapt_resource_file_names.items);
    dst.adapt_resource_file_contents
        .items
        .extend(src.adapt_resource_file_contents.items);
    dst.identifier_name_strings
        .extend(src.identifier_name_strings);
    dst.check_discard.extend(src.check_discard);
    if src.apply_mapping.is_some() {
        dst.apply_mapping = src.apply_mapping;
    }
    dst.keep_package_names
        .items
        .extend(src.keep_package_names.items);
    dst.allow_access_modification |= src.allow_access_modification;
    if src.repackage_classes.is_some() {
        dst.repackage_classes = src.repackage_classes;
    }
    if src.flatten_package_hierarchy.is_some() {
        dst.flatten_package_hierarchy = src.flatten_package_hierarchy;
    }
    if src.rename_source_file.is_some() {
        dst.rename_source_file = src.rename_source_file;
    }
    dst.ignore_warnings |= src.ignore_warnings;
    dst.dont_shrink |= src.dont_shrink;
    dst.dont_obfuscate |= src.dont_obfuscate;
    dst.dont_optimize |= src.dont_optimize;
    dst.keep_parameter_names |= src.keep_parameter_names;
}

/// Validate `-keepattributes` pairing constraints matching R8 `ProguardKeepAttributes.ensureValid`.
pub fn validate_keep_attributes(rules: &mut RuleSet, full_mode: bool) -> Result<()> {
    let has_ic = rules.keeps_attribute("InnerClasses");
    let has_em = rules.keeps_attribute("EnclosingMethod");
    if has_ic != has_em {
        if !full_mode {
            let missing = if has_ic {
                "EnclosingMethod"
            } else {
                "InnerClasses"
            };
            rules.keep_attributes.items.push(PatternItem {
                negated: false,
                pattern: missing.to_owned(),
            });
        } else if has_ic && !has_em {
            bail!(
                "Attribute InnerClasses requires EnclosingMethod attribute. Check -keepattributes directive."
            );
        } else {
            bail!(
                "Attribute EnclosingMethod requires InnerClasses attribute. Check -keepattributes directive."
            );
        }
    }
    Ok(())
}

fn count_wildcard_captures(pat: &str) -> usize {
    let chars: Vec<char> = pat.chars().collect();
    let mut i = 0usize;
    let mut caps = 0usize;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                caps += 1;
                while i < chars.len() && chars[i] == '*' {
                    i += 1;
                }
            }
            '?' => {
                caps += 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    caps
}

fn count_type_pattern_captures(pat: &str) -> usize {
    let mut p = pat;
    while let Some(stripped) = p.strip_suffix("[]") {
        p = stripped;
    }
    if p == "***" || p == "%" {
        return 1;
    }
    count_wildcard_captures(p)
}

fn validate_str_backrefs(pat: &str, seen_wilds: usize, origin: &str, line: usize) -> Result<()> {
    let bytes = pat.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<'
            && let Some(rel_end) = bytes[i + 1..].iter().position(|&b| b == b'>')
        {
            let inner = &pat[i + 1..i + 1 + rel_end];
            if !inner.is_empty()
                && (inner.bytes().all(|b| b.is_ascii_digit())
                    || (inner.starts_with('-')
                        && inner.len() > 1
                        && inner[1..].bytes().all(|b| b.is_ascii_digit())))
            {
                let idx = inner.parse::<isize>().unwrap_or(0);
                if idx <= 0 || (idx as usize) > seen_wilds {
                    bail!(
                        "{origin}:{line}: Wildcard <{inner}> is invalid (only seen {seen_wilds} at this point)"
                    );
                }
            }
            i += 1 + rel_end + 1;
            continue;
        }
        i += 1;
    }
    Ok(())
}

fn validate_if_condition_and_count(spec: &ClassSpec, origin: &str, line: usize) -> Result<usize> {
    let mut caps = 0usize;
    if let Some(ann) = &spec.annotation {
        validate_str_backrefs(ann, caps, origin, line)?;
        caps += count_wildcard_captures(ann);
    }
    let mut cls_max = 0usize;
    for item in &spec.class_names.items {
        validate_str_backrefs(&item.pattern, caps, origin, line)?;
        if !item.negated {
            cls_max = cls_max.max(count_wildcard_captures(&item.pattern));
        }
    }
    caps += cls_max;

    if let Some(ext_ann) = &spec.extends_annotation {
        validate_str_backrefs(ext_ann, caps, origin, line)?;
        caps += count_wildcard_captures(ext_ann);
    }
    if let Some(ext_names) = &spec.extends_names {
        let mut ext_max = 0usize;
        for item in &ext_names.items {
            validate_str_backrefs(&item.pattern, caps, origin, line)?;
            if !item.negated {
                ext_max = ext_max.max(count_wildcard_captures(&item.pattern));
            }
        }
        caps += ext_max;
    }

    for ms in &spec.members {
        if let Some(ann) = &ms.annotation {
            validate_str_backrefs(ann, caps, origin, line)?;
            caps += count_wildcard_captures(ann);
        }
        match &ms.kind {
            MemberPattern::AnyMember | MemberPattern::AnyMethod | MemberPattern::AnyField => {}
            MemberPattern::Field {
                type_pattern,
                name_pattern,
            } => {
                if let Some(tp) = type_pattern {
                    validate_str_backrefs(tp, caps, origin, line)?;
                    caps += count_type_pattern_captures(tp);
                }
                validate_str_backrefs(name_pattern, caps, origin, line)?;
                caps += count_wildcard_captures(name_pattern);
            }
            MemberPattern::Method {
                return_type,
                name_pattern,
                param_types,
            } => {
                if let Some(rt) = return_type {
                    validate_str_backrefs(rt, caps, origin, line)?;
                    caps += count_type_pattern_captures(rt);
                }
                validate_str_backrefs(name_pattern, caps, origin, line)?;
                caps += count_wildcard_captures(name_pattern);
                if let Some(params) = param_types {
                    for p in params {
                        validate_str_backrefs(p, caps, origin, line)?;
                        if p != "..." {
                            caps += count_type_pattern_captures(p);
                        }
                    }
                }
            }
        }
    }
    Ok(caps)
}

fn validate_class_spec_backrefs(
    spec: &ClassSpec,
    max_caps: usize,
    origin: &str,
    line: usize,
) -> Result<()> {
    if let Some(ann) = &spec.annotation {
        validate_str_backrefs(ann, max_caps, origin, line)?;
    }
    for item in &spec.class_names.items {
        validate_str_backrefs(&item.pattern, max_caps, origin, line)?;
    }
    if let Some(ext_ann) = &spec.extends_annotation {
        validate_str_backrefs(ext_ann, max_caps, origin, line)?;
    }
    if let Some(ext_names) = &spec.extends_names {
        for item in &ext_names.items {
            validate_str_backrefs(&item.pattern, max_caps, origin, line)?;
        }
    }
    for ms in &spec.members {
        if let Some(ann) = &ms.annotation {
            validate_str_backrefs(ann, max_caps, origin, line)?;
        }
        match &ms.kind {
            MemberPattern::AnyMember | MemberPattern::AnyMethod | MemberPattern::AnyField => {}
            MemberPattern::Field {
                type_pattern,
                name_pattern,
            } => {
                if let Some(tp) = type_pattern {
                    validate_str_backrefs(tp, max_caps, origin, line)?;
                }
                validate_str_backrefs(name_pattern, max_caps, origin, line)?;
            }
            MemberPattern::Method {
                return_type,
                name_pattern,
                param_types,
            } => {
                if let Some(rt) = return_type {
                    validate_str_backrefs(rt, max_caps, origin, line)?;
                }
                validate_str_backrefs(name_pattern, max_caps, origin, line)?;
                if let Some(params) = param_types {
                    for p in params {
                        validate_str_backrefs(p, max_caps, origin, line)?;
                    }
                }
            }
        }
        if let Some(AssumeReturnValue::FieldRef { owner, name }) = &ms.assume_return {
            validate_str_backrefs(owner, max_caps, origin, line)?;
            validate_str_backrefs(name, max_caps, origin, line)?;
        }
    }
    Ok(())
}

fn match_keep_directive(dir: &str) -> Option<(KeepKind, bool)> {
    Some(match dir {
        "-keep" => (KeepKind::Keep, false),
        "-keepnames" => (KeepKind::Keep, true),
        "-keepclassmembers" => (KeepKind::KeepClassMembers, false),
        "-keepclassmembernames" => (KeepKind::KeepClassMembers, true),
        "-keepclasseswithmembers" => (KeepKind::KeepClassesWithMembers, false),
        "-keepclasseswithmembernames" => (KeepKind::KeepClassesWithMembers, true),
        _ => return None,
    })
}

fn tokenize_with_lines(input: &str, origin: &str) -> Result<Vec<Token>> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut cur_line = 1usize;
    let mut line = 1usize;
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;

    let flush = |cur: &mut String, cur_line: usize, tokens: &mut Vec<Token>| {
        if !cur.is_empty() {
            tokens.push(Token {
                text: std::mem::take(cur),
                line: cur_line,
                quoted: false,
            });
        }
    };

    while i < chars.len() {
        let ch = chars[i];
        match ch {
            '#' => {
                flush(&mut cur, cur_line, &mut tokens);
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '\n' => {
                flush(&mut cur, cur_line, &mut tokens);
                line += 1;
                i += 1;
            }
            c if c.is_whitespace() => {
                flush(&mut cur, cur_line, &mut tokens);
                i += 1;
            }
            '\'' | '"' => {
                flush(&mut cur, cur_line, &mut tokens);
                let quote = ch;
                let start_line = line;
                i += 1;
                let mut lit = String::new();
                let mut closed = false;
                while i < chars.len() {
                    let qch = chars[i];
                    if qch == '\\' && i + 1 < chars.len() {
                        lit.push(chars[i + 1]);
                        i += 2;
                        continue;
                    }
                    if qch == '\n' {
                        line += 1;
                    }
                    if qch == quote {
                        closed = true;
                        i += 1;
                        break;
                    }
                    lit.push(qch);
                    i += 1;
                }
                if !closed {
                    bail!("{origin}:{start_line}: unterminated quoted string");
                }
                tokens.push(Token {
                    text: lit,
                    line: start_line,
                    quoted: true,
                });
            }
            '{' | '}' | ';' | '(' | ')' | ',' => {
                flush(&mut cur, cur_line, &mut tokens);
                tokens.push(Token {
                    text: ch.to_string(),
                    line,
                    quoted: false,
                });
                i += 1;
            }
            other => {
                if cur.is_empty() {
                    cur_line = line;
                }
                cur.push(other);
                i += 1;
            }
        }
    }
    flush(&mut cur, cur_line, &mut tokens);
    Ok(tokens)
}

fn parse_optional_single_arg(tokens: &[Token], start: usize, default_val: &str) -> (String, usize) {
    if let Some(tok) = tokens.get(start)
        && !tok.is_directive()
        && tok.text != "{"
        && tok.text != "}"
    {
        return (tok.text.clone(), start + 1);
    }
    (default_val.to_owned(), start)
}

fn parse_filter_list(
    tokens: &[Token],
    start: usize,
    empty_default: Option<&str>,
    replace_slashes: bool,
) -> (PatternList, usize) {
    let mut list = PatternList::default();
    let mut i = start;
    while i < tokens.len() {
        let tok = &tokens[i];
        if tok.is_directive() {
            break;
        }
        if tok.text == "," {
            i += 1;
            continue;
        }
        let raw = if replace_slashes {
            tok.text.replace('/', ".")
        } else {
            tok.text.clone()
        };
        let (negated, pat) = if let Some(rest) = raw.strip_prefix('!') {
            (true, rest.to_owned())
        } else {
            (false, raw)
        };
        list.items.push(PatternItem {
            negated,
            pattern: pat,
        });
        i += 1;
        // Stop if the next non-comma token does not follow a comma separator!
        if tokens.get(i).is_some_and(|t| t.text != ",") {
            break;
        }
    }
    if list.items.is_empty()
        && let Some(def) = empty_default
    {
        list.items.push(PatternItem {
            negated: false,
            pattern: def.to_owned(),
        });
    }
    (list, i)
}

fn parse_keep_rule(
    kind: KeepKind,
    names_only: bool,
    tokens: &[Token],
    start: usize,
    origin: &str,
    dir_line: usize,
) -> Result<(KeepRule, usize)> {
    let mut i = start;
    let mut modifiers = KeepModifiers {
        allow_shrinking: names_only,
        ..Default::default()
    };

    // Parse comma-separated modifiers right after `-keep*`.
    while i < tokens.len() {
        let tok = &tokens[i];
        if tok.text == "," {
            i += 1;
            let mod_tok = tokens.get(i).ok_or_else(|| {
                anyhow::anyhow!("{origin}:{}: trailing ',' after keep directive", tok.line)
            })?;
            apply_modifier(&mod_tok.text, &mut modifiers).ok_or_else(|| {
                anyhow::anyhow!(
                    "{}:{}: unknown keep modifier '{}'",
                    origin,
                    mod_tok.line,
                    mod_tok.text
                )
            })?;
            i += 1;
            continue;
        }
        if !tok.quoted && apply_modifier(&tok.text, &mut modifiers).is_some() {
            i += 1;
            continue;
        }
        break;
    }

    let (spec, next_i) = parse_class_spec(tokens, i, origin, dir_line)?;
    Ok((
        KeepRule {
            kind,
            modifiers,
            spec,
            origin: RuleOrigin {
                label: origin.to_owned(),
                line: dir_line,
            },
        },
        next_i,
    ))
}

fn apply_modifier(name: &str, m: &mut KeepModifiers) -> Option<()> {
    match name {
        "allowshrinking" => m.allow_shrinking = true,
        "allowoptimization" => m.allow_optimization = true,
        "allowobfuscation" => m.allow_obfuscation = true,
        "allowaccessmodification" => m.allow_access_modification = true,
        "includedescriptorclasses" => m.include_descriptor_classes = true,
        "includecode" => m.include_code = true,
        _ => return None,
    }
    Some(())
}

fn parse_class_spec(
    tokens: &[Token],
    start: usize,
    origin: &str,
    rule_line: usize,
) -> Result<(ClassSpec, usize)> {
    let mut i = start;
    let mut spec = ClassSpec::default();

    // Header access/kind/annotation tokens before class name list.
    while i < tokens.len() {
        let t = &tokens[i];
        if t.is_directive() || t.text == "{" || t.text == "}" {
            break;
        }
        if !t.quoted {
            match t.text.as_str() {
                "@interface" => {
                    spec.kind.required_kind = Some(RequiredClassKind::Annotation);
                    i += 1;
                    continue;
                }
                "!@interface" => {
                    spec.kind.not_annotation = true;
                    i += 1;
                    continue;
                }
                "interface" => {
                    spec.kind.required_kind = Some(RequiredClassKind::Interface);
                    i += 1;
                    continue;
                }
                "!interface" => {
                    spec.kind.not_interface = true;
                    i += 1;
                    continue;
                }
                "enum" => {
                    spec.kind.required_kind = Some(RequiredClassKind::Enum);
                    i += 1;
                    continue;
                }
                "!enum" => {
                    spec.kind.not_enum = true;
                    i += 1;
                    continue;
                }
                "class" => {
                    i += 1;
                    continue;
                }
                other if apply_access_keyword(other, &mut spec.access) => {
                    i += 1;
                    continue;
                }
                other if other.starts_with('@') => {
                    let ann = if other.len() == 1 {
                        let next = tokens.get(i + 1).ok_or_else(|| {
                            anyhow::anyhow!("{origin}:{}: stray '@'", t.line)
                        })?;
                        i += 2;
                        next.text.replace('/', ".")
                    } else {
                        i += 1;
                        other[1..].replace('/', ".")
                    };
                    if spec.annotation.is_none() {
                        spec.annotation = Some(ann);
                    } else {
                        spec.extra_annotations.push(ann);
                    }
                    continue;
                }
                _ => {}
            }
        }
        break;
    }

    // Read comma-separated class name patterns until `extends`, `implements`, `{`, or directive.
    while i < tokens.len() {
        let t = &tokens[i];
        if t.is_directive() || t.text == "{" {
            break;
        }
        if t.text == "}" {
            bail!("{origin}:{}: unexpected '}}' in class header", t.line);
        }
        if !t.quoted && matches!(t.text.as_str(), "extends" | "implements") {
            break;
        }
        if t.text == "," {
            i += 1;
            continue;
        }
        let raw = t.text.replace('/', ".");
        let (negated, pat) = if let Some(rest) = raw.strip_prefix('!') {
            (true, rest.to_owned())
        } else {
            (false, raw)
        };
        spec.class_names.items.push(PatternItem {
            negated,
            pattern: pat,
        });
        i += 1;
    }

    if spec.class_names.is_empty() {
        bail!("{origin}:{rule_line}: missing class pattern in class specification");
    }

    // Optional `extends` / `implements`.
    if i < tokens.len() && !tokens[i].quoted && matches!(tokens[i].text.as_str(), "extends" | "implements") {
        let kw_line = tokens[i].line;
        i += 1;
        if i < tokens.len() && !tokens[i].quoted && tokens[i].text.starts_with('@') {
            if tokens[i].text.len() == 1 {
                let next = tokens.get(i + 1).ok_or_else(|| {
                    anyhow::anyhow!("{origin}:{kw_line}: stray '@' after extends/implements")
                })?;
                spec.extends_annotation = Some(next.text.replace('/', "."));
                i += 2;
            } else {
                spec.extends_annotation = Some(tokens[i].text[1..].replace('/', "."));
                i += 1;
            }
        }
        let mut ext_names = PatternList::default();
        while i < tokens.len() {
            let t = &tokens[i];
            if t.is_directive() || t.text == "{" {
                break;
            }
            if t.text == "," {
                i += 1;
                continue;
            }
            let raw = t.text.replace('/', ".");
            let (negated, pat) = if let Some(rest) = raw.strip_prefix('!') {
                (true, rest.to_owned())
            } else {
                (false, raw)
            };
            ext_names.items.push(PatternItem {
                negated,
                pattern: pat,
            });
            i += 1;
        }
        if ext_names.is_empty() {
            bail!("{origin}:{kw_line}: missing class name after extends/implements");
        }
        spec.extends_names = Some(ext_names);
    }

    // Optional `{ member; ... }`.
    if i < tokens.len() && tokens[i].text == "{" {
        let open_line = tokens[i].line;
        i += 1;
        let mut stmt: Vec<&Token> = Vec::new();
        let mut closed = false;
        while i < tokens.len() {
            let t = &tokens[i];
            if t.text == "}" {
                if !stmt.is_empty() {
                    spec.members.push(parse_member_spec(&stmt, origin)?);
                    stmt.clear();
                }
                i += 1;
                closed = true;
                break;
            }
            if t.text == "{" {
                bail!("{origin}:{}: unexpected nested '{{' inside member block", t.line);
            }
            if t.text == ";" {
                if !stmt.is_empty() {
                    spec.members.push(parse_member_spec(&stmt, origin)?);
                    stmt.clear();
                }
                i += 1;
                continue;
            }
            stmt.push(t);
            i += 1;
        }
        if !closed {
            bail!("{origin}:{open_line}: unclosed '{{' in member specification");
        }
    }

    Ok((spec, i))
}

fn apply_access_keyword(kw: &str, access: &mut AccessConstraint) -> bool {
    let (neg, base) = match kw.strip_prefix('!') {
        Some(b) => (true, b),
        None => (false, kw),
    };
    let (vis_bit, flag_bit): (u16, u16) = match base {
        "public" => (0x0001, 0),
        "private" => (0x0002, 0),
        "protected" => (0x0004, 0),
        "static" => (0, 0x0008),
        "final" => (0, 0x0010),
        "synchronized" => (0, 0x0020),
        "volatile" | "bridge" => (0, 0x0040),
        "transient" | "varargs" => (0, 0x0080),
        "native" => (0, 0x0100),
        "abstract" => (0, 0x0400),
        "strictfp" => (0, 0x0800),
        "synthetic" => (0, 0x1000),
        _ => return false,
    };
    if neg {
        access.forbidden_visibility |= vis_bit;
        access.forbidden_flags |= flag_bit;
    } else {
        access.required_visibility |= vis_bit;
        access.required_flags |= flag_bit;
    }
    true
}

fn parse_member_spec(tokens: &[&Token], origin: &str) -> Result<MemberSpec> {
    let stmt_line = tokens[0].line;

    // 1. Extract optional trailing `return <assume_value>` first.
    let (member_tokens, assume_return) =
        if let Some(ret_pos) = tokens.iter().position(|t| !t.quoted && t.text == "return") {
            let val_tokens = &tokens[ret_pos + 1..];
            if val_tokens.is_empty() {
                bail!("{origin}:{}: missing value after 'return'", tokens[ret_pos].line);
            }
            let val = parse_assume_return(val_tokens, origin)?;
            (&tokens[..ret_pos], Some(val))
        } else {
            (tokens, None)
        };

    // 2. Leading annotation(s) and access modifiers.
    let mut idx = 0usize;
    let mut annotation = None;
    let mut extra_annotations: Vec<String> = Vec::new();
    let mut access = AccessConstraint::default();
    while idx < member_tokens.len() {
        let t = member_tokens[idx];
        if !t.quoted {
            if apply_access_keyword(&t.text, &mut access) {
                idx += 1;
                continue;
            }
            if t.text.starts_with('@') {
                let ann_name = if t.text.len() == 1 {
                    let next = member_tokens.get(idx + 1).ok_or_else(|| {
                        anyhow::anyhow!("{origin}:{}: stray '@' in member spec", t.line)
                    })?;
                    idx += 2;
                    next.text.replace('/', ".")
                } else {
                    idx += 1;
                    t.text[1..].replace('/', ".")
                };
                if annotation.is_none() {
                    annotation = Some(ann_name);
                } else {
                    extra_annotations.push(ann_name);
                }
                continue;
            }
        }
        break;
    }

    let rest = &member_tokens[idx..];
    if rest.is_empty() {
        bail!("{origin}:{stmt_line}: missing field/method signature after modifiers");
    }

    // 3. Method signature vs field/wildcard signature.
    let kind = if let Some(open_paren) = rest.iter().position(|t| t.text == "(") {
        let close_paren = rest
            .iter()
            .rposition(|t| t.text == ")")
            .ok_or_else(|| anyhow::anyhow!("{origin}:{stmt_line}: unclosed '(' in method spec"))?;
        if close_paren + 1 != rest.len() {
            bail!(
                "{}:{}: unexpected token '{}' after ')' in method spec",
                origin,
                rest[close_paren + 1].line,
                rest[close_paren + 1].text
            );
        }
        if open_paren == 0 {
            bail!("{origin}:{stmt_line}: missing method name before '('");
        }
        let name_pattern = rest[open_paren - 1].text.clone();
        let return_type = if open_paren == 1 {
            None
        } else {
            Some(
                rest[..open_paren - 1]
                    .iter()
                    .map(|t| t.text.replace('/', "."))
                    .collect::<Vec<_>>()
                    .join(""),
            )
        };
        let raw_params = &rest[open_paren + 1..close_paren];
        let param_types = if raw_params.len() == 1 && raw_params[0].text == "..." {
            None
        } else if raw_params.is_empty() {
            Some(Vec::new())
        } else {
            let mut params = Vec::new();
            for part in raw_params.split(|t| t.text == ",") {
                if part.is_empty() {
                    bail!("{origin}:{stmt_line}: empty parameter in method signature");
                }
                params.push(
                    part.iter()
                        .map(|t| t.text.replace('/', "."))
                        .collect::<Vec<_>>()
                        .join(""),
                );
            }
            Some(params)
        };
        MemberPattern::Method {
            return_type,
            name_pattern,
            param_types,
        }
    } else if rest.len() == 1 {
        match rest[0].text.as_str() {
            "*" => MemberPattern::AnyMember,
            "<methods>" => MemberPattern::AnyMethod,
            "<fields>" => MemberPattern::AnyField,
            "<init>" => MemberPattern::Method {
                return_type: None,
                name_pattern: "<init>".to_owned(),
                param_types: None,
            },
            other => MemberPattern::Field {
                type_pattern: None,
                name_pattern: other.to_owned(),
            },
        }
    } else {
        let name_pattern = rest.last().unwrap().text.clone();
        let type_pattern = rest[..rest.len() - 1]
            .iter()
            .map(|t| t.text.replace('/', "."))
            .collect::<Vec<_>>()
            .join("");
        MemberPattern::Field {
            type_pattern: Some(type_pattern),
            name_pattern,
        }
    };

    Ok(MemberSpec {
        annotation,
        extra_annotations,
        access,
        kind,
        assume_return,
    })
}

fn parse_assume_return(tokens: &[&Token], origin: &str) -> Result<AssumeReturnValue> {
    if tokens.len() != 1 {
        bail!(
            "{}:{}: expected single return value expression in -assume* rule",
            origin,
            tokens[0].line
        );
    }
    let tok = tokens[0];
    if tok.quoted {
        return Ok(AssumeReturnValue::String(tok.text.clone()));
    }
    match tok.text.as_str() {
        "true" => return Ok(AssumeReturnValue::Bool(true)),
        "false" => return Ok(AssumeReturnValue::Bool(false)),
        "null" => return Ok(AssumeReturnValue::Null),
        "_NONNULL_" => return Ok(AssumeReturnValue::NonNull),
        _ => {}
    }
    if let Some((lo_s, hi_s)) = tok.text.split_once("..")
        && let (Ok(lo), Ok(hi)) = (lo_s.parse::<i64>(), hi_s.parse::<i64>())
    {
        return Ok(AssumeReturnValue::IntRange(lo, hi));
    }
    if let Ok(n) = tok.text.parse::<i64>() {
        return Ok(AssumeReturnValue::Int(n));
    }
    if let Some((owner_dot, name)) = tok.text.rsplit_once('.') {
        return Ok(AssumeReturnValue::FieldRef {
            owner: owner_dot.replace('/', "."),
            name: name.to_owned(),
        });
    }
    bail!(
        "{}:{}: unsupported -assume* return value '{}'",
        origin,
        tok.line,
        tok.text
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_keep_if_assume_and_attributes() {
        let rules = parse_rules_str_with_origin(
            r#"
            -allowaccessmodification
            -keepattributes Signature,
                            RuntimeVisible*Annotation*,
                            LineNumberTable
            -dontwarn kotlin.**, !kotlin.Excluded
            -if @kotlinx.serialization.Serializable class ** {
                static **$* *;
            }
            -keepclassmembers, allowobfuscation class <2>$<3> {
                kotlinx.serialization.KSerializer serializer(...);
            }
            -assumevalues public class androidx.compose.runtime.ComposeRuntimeFlags {
                private static boolean isMinified return true;
            }
            -assumenosideeffects class kotlinx.coroutines.DebugKt {
                boolean getDEBUG() return false;
                static int compute() return -1;
            }
            -keep,allowshrinking @interface androidx.annotation.Keep
            -keep class com.example.Main {
                public static void main(java.lang.String[]);
                <init>();
            }
            "#,
            "test.pro",
        )
        .unwrap();

        assert!(rules.allow_access_modification);
        assert!(rules.keeps_attribute("RuntimeVisibleAnnotations"));
        assert!(rules.keeps_attribute("Signature"));
        assert!(!rules.keeps_attribute("LocalVariableTable"));

        assert_eq!(rules.if_rules.len(), 1);
        assert_eq!(rules.if_rules[0].condition.annotation.as_deref(), Some("kotlinx.serialization.Serializable"));
        assert_eq!(rules.if_rules[0].consequent.spec.class_names.items[0].pattern, "<2>$<3>");
        assert!(rules.if_rules[0].consequent.modifiers.allow_obfuscation);

        assert_eq!(rules.assume_rules.len(), 2);
        assert_eq!(rules.assume_rules[0].kind, AssumeKind::Values);
        assert_eq!(
            rules.assume_rules[0].spec.members[0].assume_return,
            Some(AssumeReturnValue::Bool(true))
        );
        assert_eq!(
            rules.assume_rules[1].spec.members[1].assume_return,
            Some(AssumeReturnValue::Int(-1))
        );

        assert_eq!(rules.keep_rules.len(), 2);
        assert_eq!(
            rules.keep_rules[0].spec.kind.required_kind,
            Some(RequiredClassKind::Annotation)
        );
        assert_eq!(rules.keep_rules[1].spec.members.len(), 2);
    }

    #[test]
    fn fails_fast_with_origin_and_line_on_unknown_directive() {
        let err = parse_rules_str_with_origin(
            "-keep class Foo\n\n-unknownMagicRule bar\n",
            "bad-rules.pro",
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("bad-rules.pro:3:"), "got: {msg}");
        assert!(msg.contains("-unknownMagicRule"), "got: {msg}");
    }

    #[test]
    fn parses_adaptclassstrings_and_keeppackagenames() {
        let bare = parse_rules_str("-adaptclassstrings\n-keeppackagenames\n").unwrap();
        assert!(bare.adapts_class_strings("any.ClassName"));
        assert!(bare.keeps_package_name("com.example"));

        let filtered =
            parse_rules_str("-adaptclassstrings !p.Skip, p.Main\n-keeppackagenames com.keep.*\n")
                .unwrap();
        assert!(filtered.adapts_class_strings("p.Main"));
        assert!(!filtered.adapts_class_strings("p.Skip"));
        assert!(!filtered.adapts_class_strings("q.Other"));
        assert!(filtered.keeps_package_name("com.keep.sub"));
        assert!(!filtered.keeps_package_name("com.other.sub"));

        // ProGuard/R8 trailing negation accepts any unmatched name (e.g. `KeepMe, !SkipMe`).
        let trailing_neg = parse_rules_str("-adaptclassstrings p.Main, !p.Skip\n").unwrap();
        assert!(trailing_neg.adapts_class_strings("p.Main"));
        assert!(!trailing_neg.adapts_class_strings("p.Skip"));
        assert!(trailing_neg.adapts_class_strings("q.Other"));
    }

    #[test]
    fn parses_basedirectory_and_member_multiple_annotations() {
        let rules = parse_rules_str(
            "-basedirectory subdir\n-keep class p.Host { @p.A1 @p.A2 void *(...); }\n",
        )
        .unwrap();
        assert_eq!(rules.keep_rules.len(), 1);
        let ms = &rules.keep_rules[0].spec.members[0];
        assert_eq!(ms.annotation.as_deref(), Some("p.A1"));
        assert_eq!(ms.extra_annotations, vec!["p.A2".to_owned()]);
        assert!(
            crate::matches_member_spec(
                ms,
                true,
                0x0001,
                "both",
                "()V",
                &["p.A1".to_owned(), "p.A2".to_owned()]
            )
            .is_some()
        );
        assert!(
            crate::matches_member_spec(ms, true, 0x0001, "onlyTwo", "()V", &["p.A2".to_owned()])
                .is_none()
        );
    }
}
