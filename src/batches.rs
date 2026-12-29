//! Incremental tree query results.
use std::ops::Range;

use crate::indices::Indices;

const DEFAULT_MIN_BATCH_SIZE: usize = 36;

/// The borrowed batch representation for a tree query result.
pub trait QueryItem: Sized {
    /// A packed ID slice or a slice of ranked (ID, distance) pairs.
    type Batch<'a>
    where
        Self: 'a;

    /// View results held in cursor-owned storage as a batch.
    fn as_batch(items: &[Self]) -> Self::Batch<'_>;
}

impl QueryItem for u32 {
    type Batch<'a> = Indices<'a>;

    fn as_batch(items: &[Self]) -> Indices<'_> {
        Indices::U32(items)
    }
}

impl<D: crate::IndexableNum> QueryItem for (u32, D) {
    type Batch<'a> = &'a [Self];

    fn as_batch(items: &[Self]) -> &[Self] {
        items
    }
}

/// A resumable query that returns borrowed batches of results.
///
/// ID queries return [`Indices`]. Box, range and radius queries lend contiguous
/// runs in the tree's native ID width and combine short runs into reusable storage
/// of the same width. Nearest-neighbor IDs are computed in rank order as `u32`.
/// Queries that include distances yield slices of (ID, distance) pairs.
/// Each slice is valid until the next mutable use of the cursor.
///
/// ```
/// use geo_index::{rtree::{sort::HilbertSort, RTreeBuilder, RTreeIndex}, QueryBatches};
///
/// let mut builder = RTreeBuilder::new(3);
/// for x in 0..3 { builder.add(x, 0, x, 0); }
/// let tree = builder.finish::<HilbertSort>();
/// let mut query = tree.search_batches(0, 0, 2, 0).as_chunks(2);
/// use geo_index::indices::Indices;
/// assert_eq!(query.next_batch(), Some(Indices::U16(&[0, 1, 2])));
/// assert_eq!(query.next_batch(), None);
/// ```
pub trait QueryBatches {
    /// An insertion ID, or an (ID, distance) pair for ranked queries.
    type Item: QueryItem;

    /// Set the minimum number of results per batch (default 36).
    /// A directly borrowed run may be larger. Only the final batch may be smaller.
    /// Changing the minimum between batches preserves the current position.
    ///
    /// # Panics
    /// Panics if `minimum` is zero.
    #[allow(clippy::wrong_self_convention)]
    fn as_chunks(self, minimum: usize) -> Self
    where
        Self: Sized;

    /// Borrow the next nonempty slice, or return `None` at exhaustion.
    fn next_batch(&mut self) -> Option<<Self::Item as QueryItem>::Batch<'_>>;
}

pub(crate) fn collect_ids(mut cursor: impl QueryBatches<Item = u32>) -> Vec<u32> {
    let mut ids = Vec::new();
    while let Some(batch) = cursor.next_batch() {
        batch.extend_vec(&mut ids);
    }
    ids
}

pub(crate) fn collect_ranked<D: crate::IndexableNum>(
    mut cursor: impl QueryBatches<Item = (u32, D)>,
) -> Vec<(u32, D)> {
    let mut results = Vec::new();
    while let Some(batch) = cursor.next_batch() {
        results.extend_from_slice(batch);
    }
    results
}

struct Batches<S: BatchSource> {
    source: S,
    minimum: usize,
}

impl<S: BatchSource> Batches<S> {
    fn new(source: S) -> Self {
        Self {
            source,
            minimum: DEFAULT_MIN_BATCH_SIZE,
        }
    }
}

impl<S: BatchSource> QueryBatches for Batches<S> {
    type Item = S::Item;

    fn as_chunks(mut self, minimum: usize) -> Self {
        assert!(minimum > 0, "minimum batch size must be positive");
        self.minimum = minimum;
        self
    }

    fn next_batch(&mut self) -> Option<<Self::Item as QueryItem>::Batch<'_>> {
        self.source.batch(self.minimum)
    }
}

trait BatchSource {
    type Item: QueryItem;
    fn batch(&mut self, minimum: usize) -> Option<<Self::Item as QueryItem>::Batch<'_>>;
}

pub(crate) fn index_batches<'a>(
    ids: Indices<'a>,
    runs: impl Iterator<Item = Range<usize>> + 'a,
) -> impl QueryBatches<Item = u32> + 'a {
    let storage = match ids {
        Indices::U16(ids) => IndexStorage::U16(PackedIds::new(ids)),
        Indices::U32(ids) => IndexStorage::U32(PackedIds::new(ids)),
    };
    Batches::new(IndexRuns {
        storage,
        runs: runs.fuse(),
        pending: 0..0,
    })
}

struct IndexRuns<'a, I> {
    storage: IndexStorage<'a>,
    runs: I,
    pending: Range<usize>,
}

enum IndexStorage<'a> {
    U16(PackedIds<'a, u16>),
    U32(PackedIds<'a, u32>),
}

impl<I: Iterator<Item = Range<usize>>> BatchSource for IndexRuns<'_, I> {
    type Item = u32;

    fn batch(&mut self, minimum: usize) -> Option<Indices<'_>> {
        match &mut self.storage {
            IndexStorage::U16(ids) => ids
                .batch(&mut self.runs, &mut self.pending, minimum)
                .map(Indices::U16),
            IndexStorage::U32(ids) => ids
                .batch(&mut self.runs, &mut self.pending, minimum)
                .map(Indices::U32),
        }
    }
}

struct PackedIds<'a, T> {
    ids: &'a [T],
    scratch: Vec<T>,
}

impl<'a, T: Copy> PackedIds<'a, T> {
    fn new(ids: &'a [T]) -> Self {
        Self {
            ids,
            scratch: Vec::new(),
        }
    }

    fn batch(
        &mut self,
        runs: &mut impl Iterator<Item = Range<usize>>,
        pending: &mut Range<usize>,
        minimum: usize,
    ) -> Option<&[T]> {
        let first = if pending.start == pending.end {
            runs.next()?
        } else {
            std::mem::take(pending)
        };
        if first.len() >= minimum {
            return Some(&self.ids[first]);
        }
        // A short final run can also be borrowed when there are no more IDs to combine.
        let Some(mut next) = runs.next() else {
            return Some(&self.ids[first]);
        };
        self.scratch.clear();
        self.scratch.reserve(minimum.min(DEFAULT_MIN_BATCH_SIZE));
        self.scratch.extend_from_slice(&self.ids[first]);
        loop {
            let needed = minimum - self.scratch.len();
            if next.len() >= needed {
                let split = next.start + needed;
                self.scratch.extend_from_slice(&self.ids[next.start..split]);
                *pending = split..next.end;
                break;
            }
            self.scratch.extend_from_slice(&self.ids[next]);
            let Some(run) = runs.next() else { break };
            next = run;
        }
        Some(&self.scratch)
    }
}

pub(crate) fn item_batches<I: Iterator>(items: I) -> impl QueryBatches<Item = I::Item>
where
    I::Item: QueryItem,
{
    Batches::new(RankedItems {
        items: items.fuse(),
        scratch: Vec::new(),
    })
}

struct RankedItems<I: Iterator> {
    items: I,
    scratch: Vec<I::Item>,
}

impl<I: Iterator> BatchSource for RankedItems<I>
where
    I::Item: QueryItem,
{
    type Item = I::Item;

    fn batch(&mut self, minimum: usize) -> Option<<Self::Item as QueryItem>::Batch<'_>> {
        self.scratch.clear();
        self.scratch.extend(self.items.by_ref().take(minimum));
        (!self.scratch.is_empty()).then(|| I::Item::as_batch(&self.scratch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_runs_fill_scratch_before_lending_the_remaining_long_run() {
        let ids = [1, 2, 0, 3, 4, 5, 6, 7, 8, 9, 10, 0, 100_000];
        let mut query =
            index_batches(Indices::U32(&ids), [0..2, 3..11, 12..13].into_iter()).as_chunks(4);
        assert_eq!(query.next_batch(), Some(Indices::U32(&[1, 2, 3, 4])));
        let Some(Indices::U32(batch)) = query.next_batch() else {
            panic!("expected packed u32 IDs")
        };
        assert_eq!(batch, &ids[5..11]);
        assert_eq!(batch.as_ptr(), ids[5..].as_ptr());
        assert_eq!(query.next_batch(), Some(Indices::U32(&[100_000])));
        assert!(query.next_batch().is_none());
    }

    #[test]
    fn fragmented_u16_ids_fill_native_scratch_then_lend_the_remaining_run() {
        let ids = [0, 1, 2, 3, 4, 5, 6, u16::MAX];
        let mut query = index_batches(Indices::U16(&ids), [0..1, 2..8].into_iter()).as_chunks(2);
        assert_eq!(query.next_batch(), Some(Indices::U16(&[0, 2])));
        let Some(Indices::U16(batch)) = query.next_batch() else {
            panic!("expected packed u16 IDs")
        };
        assert_eq!(batch, &ids[3..]);
        assert_eq!(batch.as_ptr(), ids[3..].as_ptr());
        assert!(query.next_batch().is_none());
    }
}
