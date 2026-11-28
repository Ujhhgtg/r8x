//! Per-class and per-member reachability, shrinking, optimization, and obfuscation bitflags.

use bitflags::bitflags;

bitflags! {
    /// Bitflags tracking tree-shaking state and ProGuard rule constraints.
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub struct KeepFlags: u32 {
        /// Type/member was marked reachable during tree-shaking.
        const REACHABLE         = 1 << 0;
        /// Class may be instantiated (directly via `new`, reflection, or `-keep` on `<init>`).
        const INSTANTIATED      = 1 << 1;
        /// Item may be shrunk if unreferenced (`allowshrinking` or not pinned against shrinking).
        const ALLOW_SHRINKING   = 1 << 2;
        /// Item name is pinned against renaming/obfuscation.
        const PIN_NAME          = 1 << 3;
        /// Member descriptor types are pinned (`includedescriptorclasses`).
        const PIN_DESCRIPTOR    = 1 << 4;
        /// Item may undergo optimization transforms (`allowoptimization`).
        const ALLOW_OPTIMIZATION = 1 << 5;
        /// Item may be renamed/repackaged (`allowobfuscation`).
        const ALLOW_OBFUSCATION = 1 << 6;
        /// Visibility may be widened (`-allowaccessmodification` / `allowaccessmodification`).
        const ALLOW_ACCESS_MOD  = 1 << 7;
        /// Method must not be inlined (`@DoNotInline`, native, keep rule restriction).
        const NO_INLINE         = 1 << 8;
        /// Explicit root retained by a non-`allowshrinking` rule or entry mechanism (`ServiceLoader`, `Class.forName`).
        const KEPT_ROOT         = 1 << 9;
        const SYNTHESIZED       = 1 << 24;
        const OUTLINE           = 1 << 25;
        const ART_PROFILE       = 1 << 10;
        const ART_HOT           = 1 << 11;
        const ART_STARTUP       = 1 << 12;
        const ART_POST_STARTUP  = 1 << 13;
        /// Explicit `-keep` or `-dontshrink` rule permits preserving/rewriting `@kotlin.Metadata`.
        const KEEP_METADATA     = 1 << 14;
        /// At least one of `H`/`S`/`P` required for a valid ART profile method rule.
        const ART_HSP           = Self::ART_HOT.bits()
                                | Self::ART_STARTUP.bits() | Self::ART_POST_STARTUP.bits();
        const ART_METHOD_FLAGS  = Self::ART_PROFILE.bits() | Self::ART_HSP.bits();
    }
}
