//! Packed append-only UTF-8 string arena with `FxHashMap` deduplication.

use crate::ids::StringId;
use crate::mutf8;
use rustc_hash::FxHashMap;
use std::hash::{BuildHasher, Hasher};
use std::ops::Index;

/// Interned arena of immutable UTF-8 strings backed by a contiguous byte buffer and end offsets.
#[derive(Clone, Debug, Default)]
pub struct StringPool {
    bytes: Vec<u8>,
    ends: Vec<u32>,
    /// Maps string hash -> bucket of StringIds (using raw FxHasher over `&str` to store no extra
    /// copies of strings; avoids needing lifetime-parameterized keys).
    index: FxHashMap<u64, Vec<StringId>>,
}

impl StringPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(strings: usize, bytes_cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes_cap),
            ends: Vec::with_capacity(strings),
            index: FxHashMap::with_capacity_and_hasher(strings, Default::default()),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    #[inline]
    pub fn bytes_len(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    pub fn get(&self, id: StringId) -> Option<&str> {
        let idx = id.index();
        let end = *self.ends.get(idx)? as usize;
        let start = idx
            .checked_sub(1)
            .map_or(0, |prev| self.ends[prev] as usize);
        // SAFETY: only UTF-8 validated slices are pushed into `self.bytes` with exact endpoints.
        Some(unsafe { std::str::from_utf8_unchecked(&self.bytes[start..end]) })
    }

    /// Intern a UTF-8 string, returning an existing `StringId` if already present.
    pub fn intern(&mut self, value: &str) -> StringId {
        let hash = hash_str(value);
        if let Some(candidates) = self.index.get(&hash) {
            for &id in candidates {
                if self.get_unchecked(id) == value {
                    return id;
                }
            }
        }
        let id = self.push_new(value);
        self.index.entry(hash).or_default().push(id);
        id
    }

    /// Decode and intern Modified UTF-8 bytes (classfile/DEX format).
    pub fn intern_mutf8(&mut self, value: &[u8]) -> Result<StringId, mutf8::DecodeError> {
        if value.iter().all(|&b| b.is_ascii() && b != 0) {
            // SAFETY: checked every byte is non-zero ASCII.
            let s = unsafe { std::str::from_utf8_unchecked(value) };
            Ok(self.intern(s))
        } else {
            let decoded = mutf8::decode(value)?;
            Ok(self.intern(&decoded))
        }
    }

    pub fn iter(&self) -> Iter<'_> {
        Iter {
            pool: self,
            front: 0,
            back: self.len(),
            front_start: 0,
        }
    }

    #[inline]
    fn get_unchecked(&self, id: StringId) -> &str {
        let idx = id.index();
        let end = self.ends[idx] as usize;
        let start = idx
            .checked_sub(1)
            .map_or(0, |prev| self.ends[prev] as usize);
        // SAFETY: callers only pass StringIds created by `push_new`.
        unsafe { std::str::from_utf8_unchecked(&self.bytes[start..end]) }
    }

    fn push_new(&mut self, value: &str) -> StringId {
        let id = StringId::from_raw(
            u32::try_from(self.ends.len()).expect("StringPool exceeded u32 StringId capacity"),
        );
        let end = self
            .bytes
            .len()
            .checked_add(value.len())
            .and_then(|end| u32::try_from(end).ok())
            .expect("StringPool arena exceeded u32 byte offsets");
        self.bytes.extend_from_slice(value.as_bytes());
        self.ends.push(end);
        id
    }
}

impl Index<StringId> for StringPool {
    type Output = str;

    #[inline]
    fn index(&self, id: StringId) -> &Self::Output {
        self.get(id).expect("StringId out of bounds")
    }
}

#[derive(Clone, Debug)]
pub struct Iter<'a> {
    pool: &'a StringPool,
    front: usize,
    back: usize,
    front_start: usize,
}

impl<'a> Iterator for Iter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        let end = self.pool.ends[self.front] as usize;
        let item = &self.pool.bytes[self.front_start..end];
        self.front_start = end;
        self.front += 1;
        // SAFETY: `self.pool.bytes` only holds valid UTF-8 chunks bounded by `self.pool.ends`.
        Some(unsafe { std::str::from_utf8_unchecked(item) })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.back - self.front;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for Iter<'_> {}

#[inline]
fn hash_str(s: &str) -> u64 {
    let mut hasher = rustc_hash::FxBuildHasher.build_hasher();
    hasher.write(s.as_bytes());
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interns_and_deduplicates_strings() {
        let mut pool = StringPool::new();
        let a = pool.intern("Ljava/lang/Object;");
        let b = pool.intern("Ljava/lang/String;");
        let a2 = pool.intern("Ljava/lang/Object;");
        let empty = pool.intern("");
        let nul = pool.intern_mutf8(b"a\xc0\x80b").unwrap();

        assert_eq!(a, a2);
        assert_ne!(a, b);
        assert_eq!(pool.len(), 4);
        assert_eq!(&pool[a], "Ljava/lang/Object;");
        assert_eq!(&pool[b], "Ljava/lang/String;");
        assert_eq!(&pool[empty], "");
        assert_eq!(&pool[nul], "a\0b");
    }
}
