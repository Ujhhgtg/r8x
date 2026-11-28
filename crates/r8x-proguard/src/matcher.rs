//! ProGuard / R8 class, type, annotation, attribute, and member matching with `-if` captures.

use crate::rules::{
    AssumeReturnValue, ClassSpec, KeepRule, MemberPattern, MemberSpec, PatternList, RuleSet,
};

/// Convert JVM internal class name (`com/example/Foo`) to ProGuard dot notation (`com.example.Foo`).
pub fn internal_to_dot(internal: &str) -> String {
    internal.replace('/', ".")
}

/// Convert JVM annotation/class descriptor (`Lcom/example/Ann;`) or internal name to dot notation.
pub fn descriptor_to_dot(desc: &str) -> String {
    let trimmed = desc
        .strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(desc);
    trimmed.replace('/', ".")
}

/// Format a JVM field/type descriptor (`[Ljava/lang/String;`, `Z`, `V`) into Java source notation.
pub fn jvm_type_to_dot(desc: &str) -> String {
    let bytes = desc.as_bytes();
    let mut dims = 0usize;
    while dims < bytes.len() && bytes[dims] == b'[' {
        dims += 1;
    }
    let rest = &desc[dims..];
    let base = match rest {
        "V" => "void".to_owned(),
        "Z" => "boolean".to_owned(),
        "B" => "byte".to_owned(),
        "C" => "char".to_owned(),
        "S" => "short".to_owned(),
        "I" => "int".to_owned(),
        "J" => "long".to_owned(),
        "F" => "float".to_owned(),
        "D" => "double".to_owned(),
        s if s.starts_with('L') && s.ends_with(';') && s.len() > 2 => {
            s[1..s.len() - 1].replace('/', ".")
        }
        other => other.replace('/', "."),
    };
    if dims == 0 {
        base
    } else {
        let mut out = base;
        for _ in 0..dims {
            out.push_str("[]");
        }
        out
    }
}

/// Parse JVM method descriptor into `(param_dot_types, return_dot_type)`.
pub fn parse_jvm_method_signature(descriptor: &str) -> (Vec<String>, String) {
    let Some(open) = descriptor.find('(') else {
        return (Vec::new(), String::new());
    };
    let Some(close) = descriptor[open + 1..].find(')').map(|off| open + 1 + off) else {
        return (Vec::new(), String::new());
    };
    let params_raw = &descriptor[open + 1..close];
    let ret_raw = &descriptor[close + 1..];

    let mut params = Vec::new();
    let bytes = params_raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        while i < bytes.len() && bytes[i] == b'[' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'L' {
            if let Some(semi) = bytes[i..].iter().position(|&b| b == b';') {
                i += semi + 1;
            } else {
                i = bytes.len();
            }
        } else {
            i += 1;
        }
        params.push(jvm_type_to_dot(&params_raw[start..i]));
    }
    (params, jvm_type_to_dot(ret_raw))
}

/// Parse JVM method descriptor parameter types into Java source-style names (`java.lang.String[]`, `int`).
pub fn parse_jvm_method_params(descriptor: &str) -> Vec<String> {
    parse_jvm_method_signature(descriptor).0
}

fn is_primitive_dot(ty: &str) -> bool {
    matches!(
        ty,
        "boolean" | "byte" | "char" | "short" | "int" | "long" | "float" | "double"
    )
}

#[derive(Clone, Copy, Debug)]
enum WildUnit {
    Literal(char),
    AnyChar,
    Star { cross_sep: bool, group: bool },
}

fn compile_wildcard_units(pattern: &str, sep: Option<char>, single_star_cross_sep: bool) -> Vec<WildUnit> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut units = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                let mut count = 1usize;
                while i + count < chars.len() && chars[i + count] == '*' {
                    count += 1;
                }
                let cross_sep = sep.is_none() || count >= 2 || single_star_cross_sep;
                units.push(WildUnit::Star {
                    cross_sep,
                    group: true,
                });
                i += count;
            }
            '?' => {
                let _ = sep;
                units.push(WildUnit::AnyChar);
                i += 1;
            }
            c => {
                units.push(WildUnit::Literal(c));
                i += 1;
            }
        }
    }
    units
}

fn run_wildcard_capture(
    pattern: &str,
    text: &str,
    sep: Option<char>,
    single_star_cross_sep: bool,
) -> Option<Vec<String>> {
    if !pattern.contains(['*', '?']) {
        return (pattern == text).then(Vec::new);
    }
    if pattern == "**" || (pattern == "*" && (single_star_cross_sep || sep.is_none())) {
        return Some(vec![text.to_owned()]);
    }
    if pattern == "*"
        && let Some(s) = sep
    {
        return (!text.contains(s)).then(|| vec![text.to_owned()]);
    }
    if let (Some(first_wild), Some(last_wild)) =
        (pattern.find(['*', '?']), pattern.rfind(['*', '?']))
    {
        let prefix = &pattern[..first_wild];
        let suffix = &pattern[last_wild + 1..];
        if text.len() < prefix.len() + suffix.len()
            || !text.starts_with(prefix)
            || !text.ends_with(suffix)
        {
            return None;
        }
    }

    let units = compile_wildcard_units(pattern, sep, single_star_cross_sep);
    let text_chars: Vec<char> = text.chars().collect();
    let stride = text_chars.len() + 1;
    let mut dead = vec![false; (units.len() + 1) * stride];
    let mut captures = Vec::new();
    if bt_match(&units, &text_chars, 0, 0, sep, stride, &mut dead, &mut captures) {
        Some(captures)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn bt_match(
    units: &[WildUnit],
    text: &[char],
    ui: usize,
    ti: usize,
    sep: Option<char>,
    stride: usize,
    dead: &mut [bool],
    captures: &mut Vec<String>,
) -> bool {
    if ui == units.len() {
        return ti == text.len();
    }
    if dead[ui * stride + ti] {
        return false;
    }

    match units[ui] {
        WildUnit::Literal(c) => {
            if ti < text.len()
                && text[ti] == c
                && bt_match(units, text, ui + 1, ti + 1, sep, stride, dead, captures)
            {
                return true;
            }
        }
        WildUnit::AnyChar => {
            if ti < text.len() && sep.is_none_or(|s| text[ti] != s) {
                let cap_len = captures.len();
                captures.push(text[ti].to_string());
                if bt_match(units, text, ui + 1, ti + 1, sep, stride, dead, captures) {
                    return true;
                }
                captures.truncate(cap_len);
            }
        }
        WildUnit::Star { cross_sep, group } => {
            // Find max span valid from `ti`.
            let mut max_end = ti;
            while max_end < text.len() && (cross_sep || sep.is_none_or(|s| text[max_end] != s)) {
                max_end += 1;
            }
            // Prefer shortest or longest match consistently (R8 greedy/shortest: try 0..=max or max..=0).
            // Shortest-first prevents `**` from swallowing later delimiters unnecessarily while memoization keeps O(P*T).
            for end in ti..=max_end {
                let cap_len = captures.len();
                if group {
                    let matched: String = text[ti..end].iter().collect();
                    captures.push(matched);
                }
                if bt_match(units, text, ui + 1, end, sep, stride, dead, captures) {
                    return true;
                }
                captures.truncate(cap_len);
            }
        }
    }

    dead[ui * stride + ti] = true;
    false
}

/// Match `pattern` (`?`, `*` within segment, `**` across `.`) against dot-notation class name.
/// Bare pattern `"*"` matches all classes (including nested packages) and captures `<1>` as full name.
pub fn match_class_name_with_captures(pattern: &str, dot_name: &str) -> Option<Vec<String>> {
    if pattern.starts_with('!') {
        return None;
    }
    let single_cross = pattern == "*";
    run_wildcard_capture(pattern, dot_name, Some('.'), single_cross)
}

/// Match a JVM internal class name (`com/example/Main`) against a ProGuard pattern (`com.example.**`).
pub fn matches_class_pattern(pattern: &str, internal_name: &str) -> bool {
    if pattern.starts_with('!') {
        return false;
    }
    match_class_name_with_captures(&pattern.replace('/', "."), &internal_to_dot(internal_name))
        .is_some()
}

/// Match an attribute/member identifier where `/` or `.` boundaries don't apply (`*` matches all).
pub fn wildcard_match(pattern: &str, text: &str, stop_at_sep_for_single_star: bool) -> bool {
    let sep = if stop_at_sep_for_single_star {
        if text.contains('/') { Some('/') } else { Some('.') }
    } else {
        None
    };
    let single_cross = stop_at_sep_for_single_star && pattern == "*";
    run_wildcard_capture(pattern, text, sep, single_cross).is_some()
}

fn count_class_pattern_wildcards(pat: &str) -> usize {
    let bytes = pat.as_bytes();
    let mut i = 0usize;
    let mut count = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'*' => {
                while i < bytes.len() && bytes[i] == b'*' {
                    i += 1;
                }
                count += 1;
            }
            b'?' | b'%' => {
                count += 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    count
}

/// Match a `PatternList` against a dot-notation class name, yielding captures from the matching positive rule.
pub fn match_class_pattern_list(list: &PatternList, dot_name: &str) -> Option<Vec<String>> {
    if list.items.is_empty() {
        return None;
    }
    let max_caps = list
        .items
        .iter()
        .filter(|item| !item.negated)
        .map(|item| count_class_pattern_wildcards(&item.pattern))
        .max()
        .unwrap_or(0);
    for item in &list.items {
        let pat_cow: std::borrow::Cow<'_, str> = if item.pattern.contains('/') {
            std::borrow::Cow::Owned(item.pattern.replace('/', "."))
        } else {
            std::borrow::Cow::Borrowed(item.pattern.as_str())
        };
        if let Some(mut caps) = match_class_name_with_captures(pat_cow.as_ref(), dot_name) {
            if item.negated {
                return None;
            }
            while caps.len() < max_caps {
                caps.push(String::new());
            }
            return Some(caps);
        }
    }
    if list.items.last().is_some_and(|item| item.negated) {
        Some(vec![String::new(); max_caps])
    } else {
        None
    }
}

/// Match a `PatternList` against a non-hierarchical identifier (attribute name, etc.).
pub fn matches_plain_pattern_list(list: &PatternList, name: &str) -> bool {
    if list.items.is_empty() {
        return false;
    }
    for item in &list.items {
        if run_wildcard_capture(&item.pattern, name, None, true).is_some() {
            return !item.negated;
        }
    }
    list.items.last().is_some_and(|item| item.negated)
}

/// Match a Java type in dot notation (`java.lang.String[]`, `int`, `void`) against a ProGuard type pattern (`***`, `%`, `**[]`, `**$*`).
pub fn match_type_pattern(pattern: &str, dot_type: &str) -> Option<Vec<String>> {
    if pattern == "***" {
        return Some(vec![dot_type.to_owned()]);
    }
    if pattern == "%" {
        return is_primitive_dot(dot_type).then(|| vec![dot_type.to_owned()]);
    }
    let mut pat = pattern;
    let mut ty = dot_type;
    while let Some(stripped_p) = pat.strip_suffix("[]") {
        let stripped_t = ty.strip_suffix("[]")?;
        pat = stripped_p;
        ty = stripped_t;
        if pat == "***" {
            return Some(vec![ty.to_owned()]);
        }
        if pat == "%" {
            return is_primitive_dot(ty).then(|| vec![ty.to_owned()]);
        }
    }
    if ty.ends_with("[]") {
        return None;
    }
    if ty == "void" {
        return (pat == "void").then(Vec::new);
    }
    if is_primitive_dot(ty) {
        return (pat == ty).then(Vec::new);
    }
    // Reference type (without `[]`): `*` stops at `.`, `**` crosses `.`.
    run_wildcard_capture(pat, ty, Some('.'), false)
}

fn match_member_name(pattern: &str, name: &str) -> Option<Vec<String>> {
    // Member identifiers never contain `.` or `/`.
    run_wildcard_capture(pattern, name, None, true)
}

fn match_method_params(expected: Option<&[String]>, actual: &[String]) -> Option<Vec<String>> {
    let Some(exp) = expected else {
        return Some(Vec::new());
    };
    let mut captures = Vec::new();
    if match_params_rec(exp, actual, 0, 0, &mut captures) {
        Some(captures)
    } else {
        None
    }
}

fn match_params_rec(
    exp: &[String],
    actual: &[String],
    ei: usize,
    ai: usize,
    captures: &mut Vec<String>,
) -> bool {
    if ei == exp.len() {
        return ai == actual.len();
    }
    if exp[ei] == "..." {
        for next_ai in ai..=actual.len() {
            let cap_len = captures.len();
            if match_params_rec(exp, actual, ei + 1, next_ai, captures) {
                return true;
            }
            captures.truncate(cap_len);
        }
        return false;
    }
    if ai >= actual.len() {
        return false;
    }
    if let Some(mut caps) = match_type_pattern(&exp[ei], &actual[ai]) {
        let cap_len = captures.len();
        captures.append(&mut caps);
        if match_params_rec(exp, actual, ei + 1, ai + 1, captures) {
            return true;
        }
        captures.truncate(cap_len);
    }
    false
}

/// Match class header (`annotation`, `access`, `kind`, `class_names`) without evaluating `extends`/`implements`.
pub fn matches_class_header(
    spec: &ClassSpec,
    access_flags: u16,
    internal_name: &str,
    annotation_dots: &[String],
) -> Option<Vec<String>> {
    if !spec.access.matches(access_flags) || !spec.kind.matches(access_flags) {
        return None;
    }
    let mut captures = Vec::new();
    if let Some(ann_pat) = &spec.annotation {
        let mut matched = None;
        for ann in annotation_dots {
            if let Some(caps) = match_class_name_with_captures(ann_pat, ann) {
                matched = Some(caps);
                break;
            }
        }
        captures.extend(matched?);
    }
    for ann_pat in &spec.extra_annotations {
        let mut matched = None;
        for ann in annotation_dots {
            if let Some(caps) = match_class_name_with_captures(ann_pat, ann) {
                matched = Some(caps);
                break;
            }
        }
        captures.extend(matched?);
    }
    let dot_name = internal_to_dot(internal_name);
    let mut cls_caps = match_class_pattern_list(&spec.class_names, &dot_name)?;
    captures.append(&mut cls_caps);
    Some(captures)
}

/// Match an `extends`/`implements` constraint against one ancestor class (`this_internal`, `annotation_dots`).
pub fn matches_extends_candidate(
    spec: &ClassSpec,
    ancestor_internal: &str,
    ancestor_annotation_dots: &[String],
) -> Option<Vec<String>> {
    let mut captures = Vec::new();
    if let Some(ext_ann) = &spec.extends_annotation {
        let mut matched = None;
        for ann in ancestor_annotation_dots {
            if let Some(caps) = match_class_name_with_captures(ext_ann, ann) {
                matched = Some(caps);
                break;
            }
        }
        captures.extend(matched?);
    }
    if let Some(ext_names) = &spec.extends_names {
        let mut caps = match_class_pattern_list(ext_names, &internal_to_dot(ancestor_internal))?;
        captures.append(&mut caps);
    }
    Some(captures)
}

/// Match a class member against a full `MemberSpec` (`@Ann`, access flags, return/field type, name, params).
pub fn matches_member_spec(
    spec: &MemberSpec,
    is_method: bool,
    access_flags: u16,
    name: &str,
    descriptor: &str,
    annotation_dots: &[String],
) -> Option<Vec<String>> {
    if !spec.access.matches(access_flags) {
        return None;
    }
    let mut captures = Vec::new();
    if let Some(ann_pat) = &spec.annotation {
        let mut matched = None;
        for ann in annotation_dots {
            if let Some(caps) = match_class_name_with_captures(ann_pat, ann) {
                matched = Some(caps);
                break;
            }
        }
        captures.extend(matched?);
    }
    for ann_pat in &spec.extra_annotations {
        let mut matched = None;
        for ann in annotation_dots {
            if let Some(caps) = match_class_name_with_captures(ann_pat, ann) {
                matched = Some(caps);
                break;
            }
        }
        captures.extend(matched?);
    }

    let mut kind_caps = match_member_kind(&spec.kind, is_method, name, descriptor)?;
    captures.append(&mut kind_caps);
    Some(captures)
}

/// Match a member against `MemberPattern` without access or annotation filters.
pub fn matches_member(pattern: &MemberPattern, is_method: bool, name: &str, descriptor: &str) -> bool {
    match_member_kind(pattern, is_method, name, descriptor).is_some()
}

fn match_member_kind(
    pattern: &MemberPattern,
    is_method: bool,
    name: &str,
    descriptor: &str,
) -> Option<Vec<String>> {
    match pattern {
        MemberPattern::AnyMember => (name != "<clinit>").then(Vec::new),
        MemberPattern::AnyField => (!is_method).then(Vec::new),
        MemberPattern::AnyMethod => {
            (is_method && name != "<init>" && name != "<clinit>").then(Vec::new)
        }
        MemberPattern::Field {
            type_pattern,
            name_pattern,
        } => {
            if is_method {
                return None;
            }
            let mut caps = Vec::new();
            if let Some(tp) = type_pattern {
                let ty_dot = jvm_type_to_dot(descriptor);
                caps.extend(match_type_pattern(tp, &ty_dot)?);
            }
            caps.extend(match_member_name(name_pattern, name)?);
            Some(caps)
        }
        MemberPattern::Method {
            return_type,
            name_pattern,
            param_types,
        } => {
            if !is_method {
                return None;
            }
            // Only explicit `<init>` / `<clinit>` patterns match constructors or static initializers.
            if (name == "<init>" || name == "<clinit>") && name_pattern != name {
                return None;
            }
            if return_type.is_none() && name != "<init>" {
                return None;
            }
            let mut caps = Vec::new();
            if let Some(rt) = return_type {
                let actual_ret = descriptor
                    .rsplit_once(')')
                    .map(|(_, r)| jvm_type_to_dot(r))
                    .unwrap_or_default();
                caps.extend(match_type_pattern(rt, &actual_ret)?);
            }
            caps.extend(match_member_name(name_pattern, name)?);
            if let Some(expected_params) = param_types {
                let actual_params = parse_jvm_method_params(descriptor);
                caps.extend(match_method_params(Some(expected_params), &actual_params)?);
            }
            Some(caps)
        }
    }
}

/// Replace positional `<1>`, `<2>`, ... backreferences in `text` with captured substrings.
pub fn substitute_backrefs(text: &str, captures: &[String]) -> String {
    if !text.contains('<') || captures.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        if let Some(close) = after.find('>') {
            let inner = &after[..close];
            if !inner.is_empty()
                && inner.bytes().all(|b| b.is_ascii_digit())
                && let Ok(idx) = inner.parse::<usize>()
                && idx >= 1
                && let Some(val) = captures.get(idx - 1)
            {
                out.push_str(val);
                rest = &after[close + 1..];
                continue;
            }
        }
        out.push('<');
        rest = after;
    }
    out.push_str(rest);
    out
}

/// Instantiate a `-if` consequent `KeepRule` by substituting captured `<N>` backreferences across all patterns.
pub fn instantiate_keep_rule(template: &KeepRule, captures: &[String]) -> KeepRule {
    let mut out = template.clone();
    substitute_class_spec(&mut out.spec, captures);
    out
}

fn substitute_pattern_list(list: &mut PatternList, captures: &[String]) {
    for item in &mut list.items {
        item.pattern = substitute_backrefs(&item.pattern, captures);
    }
}

fn substitute_class_spec(spec: &mut ClassSpec, captures: &[String]) {
    if let Some(ann) = &mut spec.annotation {
        *ann = substitute_backrefs(ann, captures);
    }
    for ann in &mut spec.extra_annotations {
        *ann = substitute_backrefs(ann, captures);
    }
    substitute_pattern_list(&mut spec.class_names, captures);
    if let Some(ext_ann) = &mut spec.extends_annotation {
        *ext_ann = substitute_backrefs(ext_ann, captures);
    }
    if let Some(ext_names) = &mut spec.extends_names {
        substitute_pattern_list(ext_names, captures);
    }
    for m in &mut spec.members {
        substitute_member_spec(m, captures);
    }
}

/// Substitute captured `<N>` backreferences inside a single `MemberSpec` (e.g. `-if class * { <1> self; }`).
pub fn substitute_member_spec(m: &mut MemberSpec, captures: &[String]) {
    if let Some(ann) = &mut m.annotation {
        *ann = substitute_backrefs(ann, captures);
    }
    for ann in &mut m.extra_annotations {
        *ann = substitute_backrefs(ann, captures);
    }
    match &mut m.kind {
        MemberPattern::AnyMember | MemberPattern::AnyField | MemberPattern::AnyMethod => {}
        MemberPattern::Field {
            type_pattern,
            name_pattern,
        } => {
            if let Some(tp) = type_pattern {
                *tp = substitute_backrefs(tp, captures);
            }
            *name_pattern = substitute_backrefs(name_pattern, captures);
        }
        MemberPattern::Method {
            return_type,
            name_pattern,
            param_types,
        } => {
            if let Some(rt) = return_type {
                *rt = substitute_backrefs(rt, captures);
            }
            *name_pattern = substitute_backrefs(name_pattern, captures);
            if let Some(params) = param_types {
                for p in params {
                    *p = substitute_backrefs(p, captures);
                }
            }
        }
    }
    if let Some(AssumeReturnValue::FieldRef { owner, name }) = &mut m.assume_return {
        *owner = substitute_backrefs(owner, captures);
        *name = substitute_backrefs(name, captures);
    }
}

impl RuleSet {
    /// Returns `true` if `attr_name` is preserved by parsed `-keepattributes` filters.
    pub fn keeps_attribute(&self, attr_name: &str) -> bool {
        if self.keep_attributes.is_empty() {
            return false;
        }
        matches_plain_pattern_list(&self.keep_attributes, attr_name)
    }

    /// Returns `true` if `attr_name` is matched by an explicit non-wildcard pattern in
    /// `-keepattributes` (mirroring R8's `canMatchRuntimeInvisibleAnnotationsWithWildcards = false`).
    pub fn keeps_attribute_explicit(&self, attr_name: &str) -> bool {
        if self.keep_attributes.is_empty() {
            return false;
        }
        let filtered = PatternList {
            items: self
                .keep_attributes
                .items
                .iter()
                .filter(|item| !item.pattern.contains('*') && !item.pattern.contains('?'))
                .cloned()
                .collect(),
        };
        if filtered.is_empty() {
            return false;
        }
        matches_plain_pattern_list(&filtered, attr_name)
    }

    /// Returns `true` if dot-notation class `dot_name` is matched by `-dontwarn`.
    pub fn suppresses_warning(&self, dot_name: &str) -> bool {
        self.ignore_warnings
            || (!self.dont_warn.is_empty()
                && match_class_pattern_list(&self.dont_warn, dot_name).is_some())
    }

    /// Returns `true` if string literals inside `dot_name` should be adapted by `-adaptclassstrings`.
    pub fn adapts_class_strings(&self, dot_name: &str) -> bool {
        !self.adapt_class_strings.is_empty()
            && match_class_pattern_list(&self.adapt_class_strings, dot_name).is_some()
    }

    /// Returns `true` if dot-notation package `pkg_dot` should retain its package name per `-keeppackagenames`.
    pub fn keeps_package_name(&self, pkg_dot: &str) -> bool {
        !self.keep_package_names.is_empty()
            && match_class_pattern_list(&self.keep_package_names, pkg_dot).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_class_and_member_patterns() {
        assert!(matches_class_pattern("com.example.**", "com/example/a/Main"));
        assert!(!matches_class_pattern("com.example.*", "com/example/a/Main"));
        assert!(matches_class_pattern("com.example.*", "com/example/Main"));
        assert!(matches_class_pattern("*", "com/example/Main"));
        assert!(!matches_class_pattern("!com.example.Main", "com/example/Main"));

        let main_pat = MemberPattern::Method {
            return_type: Some("void".to_owned()),
            name_pattern: "main".to_owned(),
            param_types: Some(vec!["java.lang.String[]".to_owned()]),
        };
        assert!(matches_member(
            &main_pat,
            true,
            "main",
            "([Ljava/lang/String;)V"
        ));
        assert!(!matches_member(&main_pat, true, "main", "()V"));
    }

    #[test]
    fn matches_types_primitives_arrays_and_captures() {
        assert!(match_type_pattern("***", "void").is_some());
        assert!(match_type_pattern("***", "java.lang.String[]").is_some());
        assert!(match_type_pattern("***", "int").is_some());

        assert!(match_type_pattern("%", "boolean").is_some());
        assert!(match_type_pattern("%", "int").is_some());
        assert!(match_type_pattern("%", "void").is_none());
        assert!(match_type_pattern("%", "java.lang.Integer").is_none());
        assert!(match_type_pattern("%[]", "int[]").is_some());

        assert!(match_type_pattern("**", "int").is_none());
        assert!(match_type_pattern("**", "void").is_none());
        assert_eq!(
            match_type_pattern("**[]", "dev.Example$Enum[]"),
            Some(vec!["dev.Example$Enum".to_owned()])
        );
        assert_eq!(
            match_type_pattern("**$*", "dev.Foo$Companion"),
            Some(vec!["dev.Foo".to_owned(), "Companion".to_owned()])
        );
    }

    #[test]
    fn evaluates_pattern_lists_with_negations_and_backrefs() {
        let pl = PatternList {
            items: vec![
                crate::rules::PatternItem {
                    negated: true,
                    pattern: "com.example.excluded.*".to_owned(),
                },
                crate::rules::PatternItem {
                    negated: false,
                    pattern: "com.example.**".to_owned(),
                },
            ],
        };
        assert!(match_class_pattern_list(&pl, "com.example.excluded.Secret").is_none());
        assert!(match_class_pattern_list(&pl, "com.example.sub.Live").is_some());

        assert_eq!(substitute_backrefs("<2>$<3>", &["Outer".into(), "Outer".into(), "Companion".into()]), "Outer$Companion");
        assert_eq!(substitute_backrefs("<init>", &["Foo".into()]), "<init>");
        assert_eq!(
            match_class_name_with_captures("com.?.Foo*", "com.a.FooBar"),
            Some(vec!["a".to_owned(), "Bar".to_owned()])
        );
    }
}
