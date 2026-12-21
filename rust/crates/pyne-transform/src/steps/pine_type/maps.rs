//! The maps the walk looks up at every node, over a short hash: their keys are node ids
//! and names of the one module being typed.

use std::hash::{BuildHasherDefault, Hasher};

pub type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<WordHasher>>;
pub type HashSet<K> = std::collections::HashSet<K, BuildHasherDefault<WordHasher>>;
/// An [`indexmap::IndexMap`] that stays inside the pass: the table's own maps keep the
/// default hasher.
pub type OrderedMap<K, V> = indexmap::IndexMap<K, V, BuildHasherDefault<WordHasher>>;

/// Folds a key word by word, a rotation and a multiplication each.
#[derive(Default)]
pub struct WordHasher(u64);

impl WordHasher {
    fn word(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for WordHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.word(u64::from_le_bytes(word));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.word(value.into());
    }

    fn write_u32(&mut self, value: u32) {
        self.word(value.into());
    }

    fn write_u64(&mut self, value: u64) {
        self.word(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.word(value as u64);
    }

    fn finish(&self) -> u64 {
        // The multiplication leaves its best bits at the top, the tables index by the low ones
        self.0.rotate_left(26)
    }
}
