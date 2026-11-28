//! Full ProGuard / R8 rule parser, wildcard/annotation matcher, `-if` backreferences, and `-assume*` AST.

pub mod matcher;
pub mod parser;
pub mod rules;

pub use matcher::{
    descriptor_to_dot, instantiate_keep_rule, internal_to_dot, jvm_type_to_dot,
    match_class_name_with_captures, match_class_pattern_list, match_type_pattern,
    matches_class_header, matches_class_pattern, matches_extends_candidate, matches_member,
    matches_member_spec, matches_plain_pattern_list, parse_jvm_method_params,
    parse_jvm_method_signature, substitute_backrefs, substitute_member_spec, wildcard_match,
};
pub use parser::{
    parse_rules_from_inputs, parse_rules_from_inputs_with_mode, parse_rules_str,
    parse_rules_str_for_merge, parse_rules_str_with_origin, validate_keep_attributes,
};
pub use rules::{
    AccessConstraint, AssumeKind, AssumeReturnValue, AssumeRule, ClassKindFilter, ClassSpec,
    IfRule, KeepKind, KeepModifiers, KeepRule, MemberPattern, MemberSpec, PatternItem,
    PatternList, RequiredClassKind, RuleOrigin, RuleSet,
};
