//! Incremental tree query results.
use crate::indices::Indices;

const DEFAULT_MIN_BATCH_SIZE: usize = 36;

/// A resumable query that returns borrowed slices of results.
///
/// Box, range and radius queries can lend an entire contiguous run of 32-bit IDs
/// directly from the tree. Short runs and packed 16-bit IDs are collected into
/// a reusable cursor-owned buffer. Ranked queries use the buffer for computed results.
/// Each slice is valid until the next mutable use of the cursor.
///
/// ```
/// use geo_index::{rtree::{sort::HilbertSort, RTreeBuilder, RTreeIndex}, QueryBatches};
///
/// let mut builder = RTreeBuilder::new(3);
/// for x in 0..3 { builder.add(x, 0, x, 0); }
/// let tree = builder.finish::<HilbertSort>();
/// let mut query = tree.search_batches(0, 0, 2, 0).as_chunks(2);
/// assert_eq!(query.next_batch(), Some(&[0, 1][..]));
/// assert_eq!(query.next_batch(), Some(&[2][..]));
/// assert_eq!(query.next_batch(), None);
/// ```
pub trait QueryBatches {
    /// An insertion ID, or an (ID, distance) pair for ranked queries.
    type Item;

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
    fn next_batch(&mut self) -> Option<&[Self::Item]>;
}

struct Batches<S: BatchSource> {
    source: S,
    minimum: usize,
    scratch: Vec<S::Item>,
}

impl<S: BatchSource> Batches<S> {
    fn new(source: S) -> Self {
        Self {
            source,
            minimum: DEFAULT_MIN_BATCH_SIZE,
            scratch: Vec::new(),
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

    fn next_batch(&mut self) -> Option<&[Self::Item]> {
        self.scratch.clear();
        self.source.batch(self.minimum, &mut self.scratch)
    }
}

trait BatchSource {
    type Item;
    fn batch<'b>(
        &'b mut self,
        minimum: usize,
        scratch: &'b mut Vec<Self::Item>,
    ) -> Option<&'b [Self::Item]>;
}

pub(crate) fn index_batches<'a>(
    runs: impl Iterator<Item = Indices<'a>> + 'a,
) -> impl QueryBatches<Item = u32> + 'a {
    Batches::new(IndexRuns {
        runs: runs.fuse(),
        pending: Indices::U32(&[]),
    })
}

struct IndexRuns<'a, I> {
    runs: I,
    pending: Indices<'a>,
}

impl<'a, I: Iterator<Item = Indices<'a>>> BatchSource for IndexRuns<'a, I> {
    type Item = u32;

    fn batch<'b>(&'b mut self, minimum: usize, scratch: &'b mut Vec<u32>) -> Option<&'b [u32]> {
        let mut run = if self.pending.is_empty() {
            self.runs.next()?
        } else {
            std::mem::replace(&mut self.pending, Indices::U32(&[]))
        };

        // Both tree traversals yield nonempty runs. A short last run can also
        // be lent directly when there are no more IDs to combine with it.
        if let Indices::U32(ids) = run {
            if ids.len() >= minimum {
                return Some(ids);
            }
            let Some(next) = self.runs.next() else {
                return Some(ids);
            };
            scratch.reserve(minimum.min(DEFAULT_MIN_BATCH_SIZE));
            scratch.extend_from_slice(ids);
            run = next;
        }

        loop {
            // Finish the buffered batch in order, retaining the tail of a long
            // run so that the next call can lend it directly.
            let count = (minimum - scratch.len()).min(run.len());
            self.pending = match run {
                Indices::U32(ids) => {
                    let (head, tail) = ids.split_at(count);
                    scratch.extend_from_slice(head);
                    Indices::U32(tail)
                }
                Indices::U16(ids) => {
                    let (head, tail) = ids.split_at(count);
                    scratch.extend(head.iter().copied().map(u32::from));
                    Indices::U16(tail)
                }
            };
            if scratch.len() == minimum {
                break;
            }
            let Some(next) = self.runs.next() else { break };
            run = next;
        }
        Some(scratch)
    }
}

pub(crate) fn item_batches<I: Iterator>(items: I) -> impl QueryBatches<Item = I::Item> {
    Batches::new(RankedItems(items.fuse()))
}

struct RankedItems<I>(I);

impl<I: Iterator> BatchSource for RankedItems<I> {
    type Item = I::Item;

    fn batch<'b>(
        &'b mut self,
        minimum: usize,
        scratch: &'b mut Vec<I::Item>,
    ) -> Option<&'b [I::Item]> {
        scratch.extend(self.0.by_ref().take(minimum));
        (!scratch.is_empty()).then_some(scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_runs_fill_scratch_before_lending_the_remaining_long_run() {
        let long = [3, 4, 5, 6, 7, 8, 9, 10];
        let runs = [
            Indices::U32(&[1, 2]),
            Indices::U32(&long),
            Indices::U32(&[11]),
        ];
        let mut query = index_batches(runs.into_iter()).as_chunks(4);
        assert_eq!(query.next_batch().unwrap(), &[1, 2, 3, 4]);
        let batch = query.next_batch().unwrap();
        assert_eq!(batch, &long[2..]);
        assert_eq!(batch.as_ptr(), long[2..].as_ptr());
        assert_eq!(query.next_batch().unwrap(), &[11]);
        assert!(query.next_batch().is_none());
    }

    #[test]
    fn packed_u16_ids_are_widened_into_reusable_scratch() {
        let runs = [Indices::U16(&[0, 1, 2, 3, u16::MAX])];
        let mut query = index_batches(runs.into_iter()).as_chunks(2);
        let first = query.next_batch().unwrap();
        assert_eq!(first, &[0, 1]);
        let scratch = first.as_ptr();
        let second = query.next_batch().unwrap();
        assert_eq!(second, &[2, 3]);
        assert_eq!(second.as_ptr(), scratch);
        assert_eq!(query.next_batch().unwrap(), &[65_535]);
        assert!(query.next_batch().is_none());
    }
}
