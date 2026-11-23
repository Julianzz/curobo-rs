// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Packed block-key layout and open-addressing hash table for block-sparse storage.
//!
//! This is the Rust side of `curobo/_src/perception/mapper/constants.py`
//! (`HashLayout`) and `kernel/builder/builder_hash.py` (`spatial_hash`,
//! `hash_lookup`, `find_or_insert_block`). A hash entry packs a centred block
//! key and a pool index into one signed 64-bit word:
//!
//! ```text
//! | X (13 bits) | Y (13 bits) | Z (13 bits) | pool_idx (25 bits) |
//! ```
//!
//! Coordinates are biased by [`COORD_BIAS`] so the signed range
//! `[-4096, 4095]` is addressable per axis. Collisions are resolved by linear
//! probing; deletions leave [`HASH_TOMBSTONE`] so probe chains stay searchable,
//! and a tombstone is the first slot reused by a later insert.

use crate::error::{MapperError, MapperResult};

/// Coordinate bits per axis in the default layout (`x13y13z13v25`).
pub const HASH_BITS_PER_AXIS: u32 = 13;
/// Pool-index bits in the packed entry.
pub const VALUE_BITS: u32 = 64 - 3 * HASH_BITS_PER_AXIS;
/// Mask of the pool-index field.
pub const VALUE_MASK: i64 = (1_i64 << VALUE_BITS) - 1;
/// Bit position of the X field.
pub const X_SHIFT: u32 = VALUE_BITS + 2 * HASH_BITS_PER_AXIS;
/// Bit position of the Y field.
pub const Y_SHIFT: u32 = VALUE_BITS + HASH_BITS_PER_AXIS;
/// Bit position of the Z field.
pub const Z_SHIFT: u32 = VALUE_BITS;
/// Mask of the key fields (everything above the pool index).
pub const KEY_MASK: i64 = !VALUE_MASK;
/// Coordinate mask per axis.
pub const COORD_MASK: i64 = (1_i64 << HASH_BITS_PER_AXIS) - 1;
/// Coordinate bias per axis; also the magnitude of the minimum coordinate.
pub const COORD_BIAS: i64 = 1 << (HASH_BITS_PER_AXIS - 1);
/// Most negative addressable block coordinate per axis.
pub const COORD_MIN: i32 = -COORD_BIAS as i32;
/// Most positive addressable block coordinate per axis.
pub const COORD_MAX: i32 = (COORD_BIAS - 1) as i32;
/// Pool-index sentinel held by an in-flight insert; never names a real block.
pub const PENDING_POOL_IDX: u32 = VALUE_MASK as u32;
/// Largest pool index that can name a real block.
pub const MAX_POOL_IDX: u32 = PENDING_POOL_IDX - 1;

/// Empty hash slot sentinel.
pub const HASH_EMPTY: i64 = -1;
/// Deleted hash slot sentinel.
pub const HASH_TOMBSTONE: i64 = -2;

/// Spatial-hash prime for the X axis (Teschner et al.).
pub const HASH_PRIME_X: i64 = 73_856_093;
/// Spatial-hash prime for the Y axis.
pub const HASH_PRIME_Y: i64 = 19_349_663;
/// Spatial-hash prime for the Z axis.
pub const HASH_PRIME_Z: i64 = 83_492_791;

const POSITIVE_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;

/// Returns true when `coords` fits the packed coordinate range of this layout.
#[must_use]
pub fn is_valid_block_coord(coords: [i32; 3]) -> bool {
    coords.iter().all(|&c| (COORD_MIN..=COORD_MAX).contains(&c))
}

fn biased(bits: i32, shift: u32) -> u64 {
    let field = (i64::from(bits) + COORD_BIAS) & COORD_MASK;
    (field as u64) << shift
}

/// Packs a centred block key and pool index into one entry.
///
/// The result is the signed-bit view of the same 64-bit word the Python host
/// helper `checkpoint_blocks.pack_hash_entry_host` produces.
#[must_use]
pub fn pack_hash_entry(coords: [i32; 3], pool_idx: u32) -> i64 {
    let key = biased(coords[0], X_SHIFT) | biased(coords[1], Y_SHIFT) | biased(coords[2], Z_SHIFT);
    (key | (u64::from(pool_idx) & VALUE_MASK as u64)) as i64
}

/// Packs only the key fields; the pool-index bits are zero.
#[must_use]
pub fn pack_block_key(coords: [i32; 3]) -> i64 {
    pack_hash_entry(coords, 0) & KEY_MASK
}

/// Returns the key fields of a packed entry.
#[must_use]
pub fn entry_key(entry: i64) -> i64 {
    entry & KEY_MASK
}

/// Returns the pool-index field of a packed entry.
#[must_use]
pub fn entry_pool_idx(entry: i64) -> u32 {
    (entry & VALUE_MASK) as u32
}

/// Returns true when the entry names a live (non-sentinel) hash slot.
#[must_use]
pub fn entry_is_occupied(entry: i64) -> bool {
    entry != HASH_EMPTY && entry != HASH_TOMBSTONE
}

/// Spatial hash of a centred block coordinate (`builder_hash.spatial_hash`).
///
/// # Panics
///
/// Panics when `capacity` is zero; storage constructs it from a validated
/// configuration and never passes zero.
#[must_use]
pub fn spatial_hash(coords: [i32; 3], capacity: u32) -> u32 {
    let mixed = i64::from(coords[0]).wrapping_mul(HASH_PRIME_X)
        ^ i64::from(coords[1]).wrapping_mul(HASH_PRIME_Y)
        ^ i64::from(coords[2]).wrapping_mul(HASH_PRIME_Z);
    let positive = (mixed as u64) & POSITIVE_MASK;
    (positive % u64::from(capacity)) as u32
}

/// Outcome of probing for an insertion slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InsertSlot {
    /// The key is already present and names this pool index.
    Existing(u32),
    /// A tombstone or empty slot that can hold the key.
    Vacant(u32),
    /// Every slot in the probe chain is occupied by another key.
    Full,
}

/// Open-addressing hash table over packed block keys.
#[derive(Debug, Clone)]
pub(crate) struct BlockHashTable {
    entries: Vec<i64>,
}

impl BlockHashTable {
    /// Creates a table of `capacity` empty slots.
    pub(crate) fn new(capacity: u32) -> Self {
        #[allow(clippy::cast_possible_truncation)]
        let slots = capacity as usize;
        Self {
            entries: vec![HASH_EMPTY; slots],
        }
    }

    pub(crate) fn capacity(&self) -> u32 {
        // Capacity comes from a validated StorageConfig and always fits u32.
        u32::try_from(self.entries.len()).unwrap_or(u32::MAX)
    }

    pub(crate) fn clear(&mut self) {
        self.entries.fill(HASH_EMPTY);
    }

    pub(crate) fn is_clear(&self) -> bool {
        self.entries.iter().all(|&entry| entry == HASH_EMPTY)
    }

    /// Looks up a block key and returns its pool index.
    ///
    /// Tombsones are skipped without matching: unlike the GPU `hash_lookup`,
    /// whose `get_key_part` on [`HASH_TOMBSTONE`] aliases the all-ones key, a
    /// deleted entry can never be reported as a live block.
    pub(crate) fn find(&self, coords: [i32; 3]) -> Option<u32> {
        if !is_valid_block_coord(coords) {
            return None;
        }
        let key = pack_block_key(coords);
        let capacity = self.capacity();
        let mut slot = spatial_hash(coords, capacity);
        for _ in 0..capacity {
            let entry = self.entries[slot as usize];
            if entry == HASH_EMPTY {
                return None;
            }
            if entry_is_occupied(entry) && entry_key(entry) == key {
                return Some(entry_pool_idx(entry));
            }
            slot = (slot + 1) % capacity;
        }
        None
    }

    /// Finds where a key would be inserted, optionally reporting an existing
    /// entry. The returned slot is not written.
    pub(crate) fn probe(&self, coords: [i32; 3]) -> InsertSlot {
        if !is_valid_block_coord(coords) {
            return InsertSlot::Full;
        }
        let key = pack_block_key(coords);
        let capacity = self.capacity();
        let mut slot = spatial_hash(coords, capacity);
        let mut first_tombstone: Option<u32> = None;
        for _ in 0..capacity {
            let entry = self.entries[slot as usize];
            if entry == HASH_EMPTY {
                return InsertSlot::Vacant(first_tombstone.unwrap_or(slot));
            }
            if entry == HASH_TOMBSTONE {
                first_tombstone.get_or_insert(slot);
            } else if entry_key(entry) == key {
                return InsertSlot::Existing(entry_pool_idx(entry));
            }
            slot = (slot + 1) % capacity;
        }
        first_tombstone.map_or(InsertSlot::Full, InsertSlot::Vacant)
    }

    /// Writes `coords -> pool_idx` into a slot returned by [`Self::probe`].
    pub(crate) fn write(&mut self, slot: u32, coords: [i32; 3], pool_idx: u32) {
        self.entries[slot as usize] = pack_hash_entry(coords, pool_idx);
    }

    /// Deletes a live entry, leaving a tombstone and returning its slot.
    pub(crate) fn remove(&mut self, coords: [i32; 3]) -> Option<u32> {
        let key = pack_block_key(coords);
        let capacity = self.capacity();
        let mut slot = spatial_hash(coords, capacity);
        for _ in 0..capacity {
            let entry = self.entries[slot as usize];
            if entry == HASH_EMPTY {
                return None;
            }
            if entry_is_occupied(entry) && entry_key(entry) == key {
                self.entries[slot as usize] = HASH_TOMBSTONE;
                return Some(slot);
            }
            slot = (slot + 1) % capacity;
        }
        None
    }

    /// Counts occupied, tombstone, and empty slots in one pass.
    pub(crate) fn counts(&self) -> (u32, u32, u32) {
        let mut occupied = 0_u32;
        let mut tombstones = 0_u32;
        for &entry in &self.entries {
            if entry == HASH_TOMBSTONE {
                tombstones += 1;
            } else if entry != HASH_EMPTY {
                occupied += 1;
            }
        }
        let empty = self.capacity() - occupied - tombstones;
        (occupied, tombstones, empty)
    }

    /// Inserts a key that must not already be present and returns its slot.
    pub(crate) fn insert_checked(&mut self, coords: [i32; 3], pool_idx: u32) -> MapperResult<u32> {
        match self.probe(coords) {
            InsertSlot::Vacant(slot) => {
                self.write(slot, coords, pool_idx);
                Ok(slot)
            }
            InsertSlot::Existing(_) => Err(MapperError::CorruptCheckpoint),
            InsertSlot::Full => Err(MapperError::HashTableFull),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PACKED_ZERO_POOL0: i64 = -9_222_245_999_508_979_712;
    const PACKED_ZERO_POOL7: i64 = -9_222_245_999_508_979_705;

    #[test]
    fn storage_golden_hash_layout_pins_python_formula() {
        assert_eq!(VALUE_BITS, 25);
        assert_eq!(VALUE_MASK, 33_554_431);
        assert_eq!(PENDING_POOL_IDX, 33_554_431);
        assert_eq!(MAX_POOL_IDX, 33_554_430);
        assert_eq!(KEY_MASK, -33_554_432);
        assert_eq!(COORD_MASK, 8_191);
        assert_eq!(COORD_BIAS, 4_096);
        assert_eq!(COORD_MIN, -4_096);
        assert_eq!(COORD_MAX, 4_095);
        assert_eq!((X_SHIFT, Y_SHIFT, Z_SHIFT), (51, 38, 25));

        assert_eq!(pack_hash_entry([0, 0, 0], 0), PACKED_ZERO_POOL0);
        assert_eq!(pack_hash_entry([0, 0, 0], 7), PACKED_ZERO_POOL7);
        assert_eq!(pack_hash_entry([-1, 2, -3], 0), 9_222_246_824_042_037_248);
        assert_eq!(pack_hash_entry([4095, -4096, 7], 0), -2_251_662_139_850_752);
        assert_eq!(
            pack_hash_entry([-4096, 4095, -4096], 7),
            2_251_524_935_778_311
        );
        assert_eq!(
            pack_hash_entry([123, -45, 6], 0),
            -8_945_286_991_730_180_096
        );
    }

    #[test]
    fn storage_golden_hash_layout_round_trips_key_and_pool() {
        for coords in [[0, 0, 0], [-1, 2, -3], [4095, -4096, 7], [37, -91, 123]] {
            assert_eq!(
                pack_block_key(coords),
                pack_hash_entry(coords, 0) & KEY_MASK
            );
            let entry = pack_hash_entry(coords, 42);
            assert_eq!(entry_key(entry), pack_block_key(coords));
            assert_eq!(entry_pool_idx(entry), 42);
            assert!(entry_is_occupied(entry));
        }
        for coords in [[-4097, 0, 0], [0, 4096, 0], [0, 0, -5000]] {
            assert!(!is_valid_block_coord(coords));
            assert_eq!(pack_hash_entry(coords, 1) & VALUE_MASK, 1);
        }
    }

    #[test]
    fn storage_golden_spatial_hash_matches_python_slots() {
        let cases = [
            ([0, 0, 0], 64_u32, 0_u32),
            ([0, 0, 0], 1024, 0),
            ([0, 0, 0], 200_000, 0),
            ([1, 0, 0], 64, 29),
            ([1, 0, 0], 1024, 93),
            ([1, 0, 0], 200_000, 56_093),
            ([-1, 0, 0], 64, 35),
            ([-1, 0, 0], 1024, 931),
            ([-1, 0, 0], 200_000, 119_715),
            ([37, -91, 123], 64, 39),
            ([37, -91, 123], 1024, 743),
            ([37, -91, 123], 200_000, 192_615),
            ([-4096, 4095, 0], 64, 33),
            ([-4096, 4095, 0], 1024, 865),
            ([-4096, 4095, 0], 200_000, 14_433),
        ];
        for (coords, capacity, expected) in cases {
            assert_eq!(
                spatial_hash(coords, capacity),
                expected,
                "{coords:?}/{capacity}"
            );
        }
    }

    #[test]
    fn storage_golden_hash_table_resolves_collisions_and_tombstones() {
        let mut table = BlockHashTable::new(8);
        let first = [0, 0, 0];
        let mut second = None;
        for x in 1..200 {
            if spatial_hash([x, 0, 0], 8) == spatial_hash(first, 8) {
                second = Some([x, 0, 0]);
                break;
            }
        }
        let second = second.expect("a small table must collide for some nearby x");

        table.insert_checked(first, 3).unwrap();
        table.insert_checked(second, 5).unwrap();
        assert_eq!(table.find(first), Some(3));
        assert_eq!(table.find(second), Some(5));

        let slot = table.remove(first).expect("live entry");
        assert_eq!(table.entries[slot as usize], HASH_TOMBSTONE);
        assert_eq!(table.find(first), None);
        assert_eq!(
            table.find(second),
            Some(5),
            "a tombstone must not stop probing"
        );
        assert_eq!(table.counts(), (1, 1, 6));

        let third = {
            let first_slot = spatial_hash(first, 8);
            let mut found = None;
            for x in 2..400 {
                let candidate = [x, 0, 0];
                if spatial_hash(candidate, 8) == first_slot && candidate != second {
                    found = Some(candidate);
                    break;
                }
            }
            found.expect("a third key in the same probe chain as the tombstone")
        };
        table.insert_checked(third, 9).unwrap();
        assert_eq!(table.find(third), Some(9));
        assert_eq!(
            table.entries[slot as usize],
            pack_hash_entry(third, 9),
            "the insert reuses the tombstone slot"
        );
        assert_eq!(table.counts(), (2, 0, 6));

        table.insert_checked(third, 11).unwrap_err();
        assert_eq!(table.find(third), Some(9));
    }

    #[test]
    fn storage_golden_hash_table_reports_full_table() {
        let mut table = BlockHashTable::new(4);
        let mut pool = 0_u32;
        let mut inserted = 0;
        for x in 0..64 {
            for y in 0..4 {
                if inserted == 4 {
                    break;
                }
                if table.insert_checked([x, y, 0], pool).is_ok() {
                    inserted += 1;
                    pool += 1;
                }
            }
        }
        assert_eq!(inserted, 4);
        assert_eq!(
            table.insert_checked([100, 100, 100], 7),
            Err(MapperError::HashTableFull)
        );
    }
}
