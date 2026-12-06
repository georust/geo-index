//! Bounding-box queries on the packed R-tree.
use std::ops::Range;

use tinyvec::TinyVec;

use super::RTreeIndex;
use crate::{indices::Indices, IndexableNum};

/// A packed group of leaves. When the query contains the parent bounds,
/// every member matches and its insertion IDs can be copied directly.
struct Leaves {
    range: Range<usize>,
    contained: bool,
}

#[derive(Clone, Copy)]
pub(super) struct BoxSearch<'a, N> {
    query: [N; 4],
    boxes: &'a [[N; 4]],
    indices: Indices<'a>,
    bounds: &'a [usize],
    leaf_end: usize,
    size: usize,
}

impl<'a, N: IndexableNum> BoxSearch<'a, N> {
    pub(super) fn new(tree: &'a impl RTreeIndex<N>, query: [N; 4]) -> Self {
        Self {
            query,
            boxes: bytemuck::cast_slice(tree.boxes()),
            indices: tree.indices(),
            bounds: tree.level_bounds(),
            leaf_end: tree.num_items() as usize,
            size: tree.node_size() as usize,
        }
    }

    #[inline]
    fn intersects(self, b: &[N; 4]) -> bool {
        let [min_x, min_y, max_x, max_y] = self.query;
        // Evaluate all four comparisons together in the sibling scan.
        !((max_x < b[0]) | (max_y < b[1]) | (min_x > b[2]) | (min_y > b[3]))
    }

    fn leaf_groups(self) -> impl Iterator<Item = Leaves> + 'a {
        let mut siblings = TinyVec::<[Range<usize>; 8]>::new();
        let count = self.boxes.len();
        let mut nodes = count.saturating_sub(1)..count;
        std::iter::from_fn(move || loop {
            if nodes.start < self.leaf_end && !nodes.is_empty() {
                return Some(Leaves {
                    range: std::mem::take(&mut nodes),
                    contained: false,
                });
            }
            let Some(offset) = self.boxes[nodes.clone()]
                .iter()
                .position(|b| self.intersects(b))
            else {
                nodes = siblings.pop()?;
                continue;
            };
            let i = nodes.start + offset;
            nodes.start = i + 1;
            let start = self.indices.get(i) / 4;
            // Each suspended range represents one ancestor.
            let mut level = self.bounds.len() - 2 - siblings.len();
            let end = (start + self.size).min(self.bounds[level] / 4);
            let b = &self.boxes[i];
            let [min_x, min_y, max_x, max_y] = self.query;
            if min_x <= b[0] && min_y <= b[1] && max_x >= b[2] && max_y >= b[3] {
                if i == count - 1 {
                    return Some(Leaves {
                        range: 0..self.leaf_end,
                        contained: true,
                    });
                }
                // Children are packed in parent order. Only the boundary nodes
                // are needed to locate the entire covered run.
                let (mut left, mut right) = (start, end);
                while left >= self.leaf_end {
                    left = self.indices.get(left) / 4;
                    let last = self.indices.get(right - 1) / 4;
                    level -= 1;
                    right = (last + self.size).min(self.bounds[level] / 4);
                }
                return Some(Leaves {
                    range: left..right,
                    contained: true,
                });
            }
            siblings.push(std::mem::replace(&mut nodes, start..end));
        })
    }

    pub(super) fn collect(self) -> Vec<u32> {
        let mut out = Vec::new();
        for leaves in self.leaf_groups() {
            if leaves.contained {
                self.indices.slice(leaves.range).extend_vec(&mut out);
            } else {
                let start = leaves.range.start;
                for (offset, b) in self.boxes[leaves.range].iter().enumerate() {
                    if self.intersects(b) {
                        out.push(self.indices.get(start + offset) as u32);
                    }
                }
            }
        }
        out
    }

    pub(super) fn items(self) -> impl Iterator<Item = u32> + 'a {
        self.leaf_groups().flat_map(move |leaves| {
            let start = leaves.range.start;
            self.boxes[leaves.range]
                .iter()
                .enumerate()
                .filter(move |(_, b)| leaves.contained || self.intersects(b))
                .map(move |(offset, _)| self.indices.get(start + offset) as u32)
        })
    }

    pub(super) fn slices(self) -> impl Iterator<Item = Indices<'a>> + 'a {
        self.leaf_groups().flat_map(move |leaves| {
            let mut range = leaves.range;
            std::iter::from_fn(move || {
                if range.is_empty() {
                    return None;
                }
                if leaves.contained {
                    return Some(self.indices.slice(std::mem::take(&mut range)));
                }
                let offset = self.boxes[range.clone()]
                    .iter()
                    .position(|b| self.intersects(b))?;
                let start = range.start + offset;
                let len = self.boxes[start + 1..range.end]
                    .iter()
                    .take_while(|b| self.intersects(b))
                    .count();
                let end = start + 1 + len;
                range.start = (end + 1).min(range.end);
                Some(self.indices.slice(start..end))
            })
        })
    }
}
