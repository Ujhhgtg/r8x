//! Full ProGuard / R8 rule AST definitions (V1 / M2 specification).

/// Origin file/label and 1-based line number of a parsed ProGuard directive.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct RuleOrigin {
    pub label: String,
    pub line: usize,
}

/// Keep directive variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeepKind {
    Keep,
    KeepClassMembers,
    KeepClassesWithMembers,
}

/// Comma-separated keep rule modifiers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeepModifiers {
    pub allow_shrinking: bool,
    pub allow_obfuscation: bool,
    pub allow_optimization: bool,
    pub allow_access_modification: bool,
    pub include_descriptor_classes: bool,
    pub include_code: bool,
}

/// JVM access-flag constraints (`public`, `!final`, `volatile`, `native`, etc.).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccessConstraint {
    /// OR mask over visibility bits (`0x0001` public, `0x0002` private, `0x0004` protected).
    pub required_visibility: u16,
    /// Forbidden visibility bits (`!public`, `!private`, `!protected`).
    pub forbidden_visibility: u16,
    /// AND mask over non-visibility access flags (`static`, `final`, `volatile`, `native`, etc.).
    pub required_flags: u16,
    /// Forbidden non-visibility access flags (`!static`, `!final`, etc.).
    pub forbidden_flags: u16,
}

impl AccessConstraint {
    pub fn matches(&self, access_flags: u16) -> bool {
        if self.required_visibility != 0 && (access_flags & self.required_visibility) == 0 {
            return false;
        }
        if (access_flags & self.forbidden_visibility) != 0 {
            return false;
        }
        if (access_flags & self.required_flags) != self.required_flags {
            return false;
        }
        if (access_flags & self.forbidden_flags) != 0 {
            return false;
        }
        true
    }
}

/// Class kind filter (`class`, `interface`, `enum`, `@interface`, and negated variants).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassKindFilter {
    /// If `Some(mask)`, class access flags must have at least one of these bits set (or `0` for plain class? No: `class` in ProGuard matches any kind).
    pub required_kind: Option<RequiredClassKind>,
    pub not_interface: bool,
    pub not_enum: bool,
    pub not_annotation: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequiredClassKind {
    Interface,
    Enum,
    Annotation,
}

impl ClassKindFilter {
    pub fn matches(&self, access_flags: u16) -> bool {
        let is_iface = (access_flags & 0x0200) != 0;
        let is_enum = (access_flags & 0x4000) != 0;
        let is_ann = (access_flags & 0x2000) != 0;
        if let Some(req) = self.required_kind {
            let ok = match req {
                RequiredClassKind::Interface => is_iface && !is_ann,
                RequiredClassKind::Enum => is_enum,
                RequiredClassKind::Annotation => is_ann,
            };
            if !ok {
                return false;
            }
        }
        if self.not_interface && is_iface {
            return false;
        }
        if self.not_enum && is_enum {
            return false;
        }
        if self.not_annotation && is_ann {
            return false;
        }
        true
    }
}

/// Ordered list of optional `!`-negated wildcard patterns (ProGuard filter syntax).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PatternList {
    pub items: Vec<PatternItem>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatternItem {
    pub negated: bool,
    pub pattern: String,
}

impl PatternList {
    pub fn from_single(pattern: String) -> Self {
        let (negated, pat) = if let Some(stripped) = pattern.strip_prefix('!') {
            (true, stripped.to_owned())
        } else {
            (false, pattern)
        };
        Self {
            items: vec![PatternItem {
                negated,
                pattern: pat,
            }],
        }
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Return value constraint declared in `-assumevalues` or `-assumenosideeffects`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssumeReturnValue {
    Bool(bool),
    Null,
    NonNull,
    Int(i64),
    IntRange(i64, i64),
    String(String),
    FieldRef { owner: String, name: String },
}

/// Member kind and signature pattern inside `{ ... }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemberPattern {
    AnyMember,
    AnyMethod,
    AnyField,
    Field {
        type_pattern: Option<String>,
        name_pattern: String,
    },
    Method {
        return_type: Option<String>,
        name_pattern: String,
        /// `None` denotes wildcard parameter list `(...)`; `Some(list)` matches comma-separated parameter patterns (elements may include `...`).
        param_types: Option<Vec<String>>,
    },
}

/// Single member specification (with optional annotation, access modifiers, and `-assume*` return).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemberSpec {
    pub annotation: Option<String>,
    pub extra_annotations: Vec<String>,
    pub access: AccessConstraint,
    pub kind: MemberPattern,
    pub assume_return: Option<AssumeReturnValue>,
}

/// Full class + member specification shared by `-keep*`, `-if`, and `-assume*`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassSpec {
    pub annotation: Option<String>,
    pub extra_annotations: Vec<String>,
    pub access: AccessConstraint,
    pub kind: ClassKindFilter,
    pub class_names: PatternList,
    pub extends_annotation: Option<String>,
    pub extends_names: Option<PatternList>,
    pub members: Vec<MemberSpec>,
}

/// Unconditional or member-triggered keep rule (`-keep*` / `-keepnames` / ...).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeepRule {
    pub kind: KeepKind,
    pub modifiers: KeepModifiers,
    pub spec: ClassSpec,
    pub origin: RuleOrigin,
}

/// Conditional `-if <condition> -keep* <consequent>` rule supporting `<N>` backreferences.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IfRule {
    pub condition: ClassSpec,
    pub consequent: KeepRule,
    pub origin: RuleOrigin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssumeKind {
    NoSideEffects,
    Values,
}

/// `-assumenosideeffects` or `-assumevalues` rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssumeRule {
    pub kind: AssumeKind,
    pub spec: ClassSpec,
    pub origin: RuleOrigin,
}

/// Complete collection of parsed ProGuard/R8 configuration rules and global flags.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RuleSet {
    pub keep_rules: Vec<KeepRule>,
    pub if_rules: Vec<IfRule>,
    pub assume_rules: Vec<AssumeRule>,
    pub keep_attributes: PatternList,
    pub dont_warn: PatternList,
    pub dont_note: PatternList,
    pub adapt_class_strings: PatternList,
    pub adapt_resource_file_names: PatternList,
    pub adapt_resource_file_contents: PatternList,
    pub identifier_name_strings: Vec<ClassSpec>,
    pub check_discard: Vec<ClassSpec>,
    pub apply_mapping: Option<std::path::PathBuf>,
    pub keep_package_names: PatternList,
    pub allow_access_modification: bool,
    pub repackage_classes: Option<String>,
    pub flatten_package_hierarchy: Option<String>,
    pub rename_source_file: Option<String>,
    pub ignore_warnings: bool,
    pub dont_shrink: bool,
    pub dont_obfuscate: bool,
    pub dont_optimize: bool,
    pub keep_parameter_names: bool,
}
