//! Incremental tree query results.
use crate::indices::Indices;

/// A resumable tree query that writes results into caller-provided storage.
///
/// The buffer length controls the batch size. Reuse the buffer to process
/// subsequent batches, or drop the cursor to stop traversing the tree.
/// For example, a `[u32; 36]` buffer holds 144 bytes of insertion IDs.
///
/// ```
/// use geo_index::{rtree::{sort::HilbertSort, RTreeBuilder, RTreeIndex}, QueryBatches};
///
/// let mut builder = RTreeBuilder::new(3);
/// for x in 0..3 { builder.add(x, 0, x, 0); }
/// let tree = builder.finish::<HilbertSort>();
/// let mut query = tree.search_batches(0, 0, 2, 0);
/// let mut ids = [0; 2];
/// assert_eq!(query.next_batch(&mut ids), Some(&[0, 1][..]));
/// assert_eq!(query.next_batch(&mut ids), Some(&[2][..]));
/// assert_eq!(query.next_batch(&mut ids), None);
/// ```
pub trait QueryBatches {
    /// An insertion ID, or an (ID, distance) pair for ranked queries.
    type Item;

    /// Fill the buffer and return its populated prefix, or `None` at exhaustion.
    /// Only the last batch may be shorter than the buffer.
    ///
    /// # Panics
    /// Panics if the buffer is empty.
    fn next_batch<'b>(&mut self, buffer: &'b mut [Self::Item]) -> Option<&'b [Self::Item]>;
}

pub(crate) fn index_batches<'a>(
    runs: impl Iterator<Item = Indices<'a>> + 'a,
) -> impl QueryBatches<Item = u32> + 'a {
    IndexBatches {
        runs: runs.fuse(),
        pending: Indices::U32(&[]),
    }
}

struct IndexBatches<'a, I> {
    runs: I,
    pending: Indices<'a>,
}

impl<'a, I: Iterator<Item = Indices<'a>>> QueryBatches for IndexBatches<'a, I> {
    type Item = u32;

    fn next_batch<'b>(&mut self, buffer: &'b mut [u32]) -> Option<&'b [u32]> {
        assert!(!buffer.is_empty(), "query buffer must be nonempty");
        let mut written = 0;
        while written < buffer.len() {
            if self.pending.is_empty() {
                let Some(run) = self.runs.next() else { break };
                self.pending = run;
            }
            let n = self.pending.len().min(buffer.len() - written);
            let dst = &mut buffer[written..written + n];
            self.pending = match self.pending {
                Indices::U16(ids) => {
                    let (head, tail) = ids.split_at(n);
                    for (out, &id) in dst.iter_mut().zip(head) {
                        *out = u32::from(id);
                    }
                    Indices::U16(tail)
                }
                Indices::U32(ids) => {
                    let (head, tail) = ids.split_at(n);
                    dst.copy_from_slice(head);
                    Indices::U32(tail)
                }
            };
            written += n;
        }
        (written != 0).then_some(&buffer[..written])
    }
}

pub(crate) fn item_batches<I: Iterator>(items: I) -> impl QueryBatches<Item = I::Item> {
    ItemBatches(items.fuse())
}

struct ItemBatches<I>(I);

impl<I: Iterator> QueryBatches for ItemBatches<I> {
    type Item = I::Item;

    fn next_batch<'b>(&mut self, buffer: &'b mut [I::Item]) -> Option<&'b [I::Item]> {
        assert!(!buffer.is_empty(), "query buffer must be nonempty");
        let mut written = 0;
        for (dst, item) in buffer.iter_mut().zip(&mut self.0) {
            *dst = item;
            written += 1;
        }
        (written != 0).then_some(&buffer[..written])
    }
}
