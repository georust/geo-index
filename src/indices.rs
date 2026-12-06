//! Data structures to hold insertion and internal tree indices that may be either `u16` or `u32`
//! to save space.

use bytemuck::{cast_slice, cast_slice_mut};

/// A mutable slice of indices that may be either `u16` or `u32`.
#[derive(Debug)]
pub enum MutableIndices<'a> {
    /// Indices stored as a u16 byte slice
    U16(&'a mut [u16]),
    /// Indices stored as a u32 byte slice
    U32(&'a mut [u32]),
}

impl<'a> MutableIndices<'a> {
    pub(crate) fn new(slice: &'a mut [u8], num_nodes: usize) -> Self {
        if num_nodes < 16384 {
            Self::U16(cast_slice_mut(slice))
        } else {
            Self::U32(cast_slice_mut(slice))
        }
    }
}

impl MutableIndices<'_> {
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn bytes_per_element(&self) -> usize {
        match self {
            Self::U16(_) => 2,
            Self::U32(_) => 4,
        }
    }

    #[inline]
    pub(crate) fn swap(&mut self, a: usize, b: usize) {
        match self {
            Self::U16(arr) => arr.swap(a, b),
            Self::U32(arr) => arr.swap(a, b),
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn get(&self, index: usize) -> usize {
        match self {
            Self::U16(arr) => arr[index] as usize,
            Self::U32(arr) => arr[index] as usize,
        }
    }

    #[inline]
    pub(crate) fn set(&mut self, index: usize, value: usize) {
        match self {
            Self::U16(arr) => arr[index] = value.try_into().unwrap(),
            Self::U32(arr) => arr[index] = value.try_into().unwrap(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn split_at_mut(&mut self, mid: usize) -> (MutableIndices<'_>, MutableIndices<'_>) {
        match self {
            Self::U16(arr) => {
                let (left, right) = arr.split_at_mut(mid);
                (MutableIndices::U16(left), MutableIndices::U16(right))
            }
            Self::U32(arr) => {
                let (left, right) = arr.split_at_mut(mid);
                (MutableIndices::U32(left), MutableIndices::U32(right))
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn chunks_mut(&mut self, chunk_size: usize) -> Vec<MutableIndices<'_>> {
        match self {
            Self::U16(arr) => arr
                .chunks_mut(chunk_size)
                .map(MutableIndices::U16)
                .collect(),
            Self::U32(arr) => arr
                .chunks_mut(chunk_size)
                .map(MutableIndices::U32)
                .collect(),
        }
    }
}

/// A slice of indices that may be either `u16` or `u32`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Indices<'a> {
    /// Indices stored as a u16 byte slice
    U16(&'a [u16]),
    /// Indices stored as a u32 byte slice
    U32(&'a [u32]),
}

impl<'a> Indices<'a> {
    pub(crate) fn slice(self, range: std::ops::Range<usize>) -> Self {
        match self {
            Self::U16(ids) => Self::U16(&ids[range]),
            Self::U32(ids) => Self::U32(&ids[range]),
        }
    }

    /// Append this slice of insertion indices to a result vector in order.
    pub fn extend_vec(self, out: &mut Vec<u32>) {
        match self {
            Self::U16(ids) => out.extend(ids.iter().copied().map(u32::from)),
            Self::U32(ids) => out.extend_from_slice(ids),
        }
    }

    pub(crate) fn new(slice: &'a [u8], num_nodes: usize) -> Self {
        if num_nodes < 16384 {
            Self::U16(cast_slice(slice))
        } else {
            Self::U32(cast_slice(slice))
        }
    }
}

impl Indices<'_> {
    /// The number of indices in this byte slice
    pub fn len(&self) -> usize {
        match self {
            Self::U16(arr) => arr.len(),
            Self::U32(arr) => arr.len(),
        }
    }

    /// Whether this slice is empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A helper to access a single index from this slice.
    ///
    /// Values are casted from u16 or u32 to usize.
    #[inline]
    pub fn get(&self, index: usize) -> usize {
        match self {
            Self::U16(arr) => arr[index] as usize,
            Self::U32(arr) => arr[index] as usize,
        }
    }
}

/// Extension for batching insertion-index slices into caller-provided storage.
pub trait IndexSliceIterator<'a>: Iterator<Item = Indices<'a>> + Sized {
    /// Copy successive runs into `buffer`, widening 16-bit indices as needed.
    /// Each batch except the last fills the buffer. A smaller buffer gives the
    /// consumer more opportunities to cancel. Dropping the cursor stops traversal.
    ///
    /// # Panics
    /// Panics if the buffer is empty.
    ///
    /// ```
    /// use geo_index::indices::IndexSliceIterator;
    /// use geo_index::rtree::{sort::HilbertSort, RTreeBuilder, RTreeIndex};
    ///
    /// let mut builder = RTreeBuilder::new(3);
    /// for x in 0..3 { builder.add(x, 0, x, 0); }
    /// let tree = builder.finish::<HilbertSort>();
    /// let mut storage = [0; 2];
    /// let mut hits = tree.search_slices(0, 0, 2, 0).buffered(&mut storage);
    /// assert_eq!(hits.next_batch(), Some(&[0, 1][..]));
    /// assert_eq!(hits.next_batch(), Some(&[2][..]));
    /// assert_eq!(hits.next_batch(), None);
    /// ```
    fn buffered(self, buffer: &mut [u32]) -> BufferedIndices<'a, '_, Self> {
        assert!(!buffer.is_empty(), "index batch buffer must be nonempty");
        BufferedIndices {
            source: self.fuse(),
            pending: Indices::U32(&[]),
            buffer,
        }
    }
}

impl<'a, I: Iterator<Item = Indices<'a>>> IndexSliceIterator<'a> for I {}

/// A cursor that combines consecutive index runs in a reusable buffer.
pub struct BufferedIndices<'a, 'buf, I: Iterator<Item = Indices<'a>>> {
    source: std::iter::Fuse<I>,
    pending: Indices<'a>,
    buffer: &'buf mut [u32],
}

impl<'a, I: Iterator<Item = Indices<'a>>> BufferedIndices<'a, '_, I> {
    /// Return the populated part of the buffer, or `None` at exhaustion.
    /// The returned slice borrows this cursor until the consumer releases it.
    pub fn next_batch(&mut self) -> Option<&[u32]> {
        let mut written = 0;
        while written < self.buffer.len() {
            if self.pending.is_empty() {
                let Some(run) = self.source.next() else { break };
                self.pending = run;
            }
            let n = self.pending.len().min(self.buffer.len() - written);
            let dst = &mut self.buffer[written..written + n];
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
        (written != 0).then_some(&self.buffer[..written])
    }
}
