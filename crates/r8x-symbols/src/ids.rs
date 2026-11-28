//! Dense numeric entity identifiers used across SOA tables.

macro_rules! define_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(transparent)]
        pub struct $name(pub u32);

        impl $name {
            #[inline]
            pub const fn from_raw(raw: u32) -> Self {
                Self(raw)
            }

            #[inline]
            pub const fn raw(self) -> u32 {
                self.0
            }

            #[inline]
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

define_id!(
    /// Dense ID referencing an interned string in `StringPool`.
    StringId
);
define_id!(
    /// Dense ID referencing a JVM/DEX type descriptor.
    TypeId
);
define_id!(
    /// Dense ID referencing a loaded class definition or reference stub.
    ClassId
);
define_id!(
    /// Dense ID referencing a method definition or reference.
    MethodId
);
define_id!(
    /// Dense ID referencing a field definition or reference.
    FieldId
);
define_id!(
    /// Dense ID referencing a method prototype `(params)return`.
    ProtoId
);
