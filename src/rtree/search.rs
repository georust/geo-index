//! Bounding-box queries on the packed R-tree.
use std::ops::Range;

use super::RTreeIndex;
use crate::{indices::Indices, IndexableNum};

// Look ahead by at most one default-sized sibling group, including the first hit.
const SIBLING_LOOKAHEAD: usize = super::DEFAULT_RTREE_NODE_SIZE as usize - 1;

pub(super) fn search<N: IndexableNum>(tree: &impl RTreeIndex<N>, query: [N; 4]) -> Vec<u32> {
    let search = BoxSearch::new(tree, query);
    let mut results = Vec::new();
    if let Some(root) = search.boxes.len().checked_sub(1) {
        search.scan(root..root + 1, tree.num_levels() - 1, &mut results);
    }
    results
}

pub(super) struct BoxSearch<'a, N> {
    query: [N; 4],
    boxes: &'a [[N; 4]],
    indices: Indices<'a>,
    level_bounds: &'a [usize],
    node_size: usize,
}

impl<'a, N: IndexableNum> BoxSearch<'a, N> {
    pub(super) fn new(tree: &'a impl RTreeIndex<N>, query: [N; 4]) -> Self {
        Self {
            query,
            boxes: bytemuck::cast_slice(tree.boxes()),
            indices: tree.indices(),
            level_bounds: tree.level_bounds(),
            node_size: usize::from(tree.node_size()),
        }
    }

    fn intersects(&self, b: &[N; 4]) -> bool {
        let [min_x, min_y, max_x, max_y] = self.query;
        // Evaluate all four comparisons together in the sibling scan.
        !((max_x < b[0]) | (max_y < b[1]) | (min_x > b[2]) | (min_y > b[3]))
    }

    fn contains(&self, b: &[N; 4]) -> bool {
        let [min_x, min_y, max_x, max_y] = self.query;
        min_x <= b[0] && min_y <= b[1] && max_x >= b[2] && max_y >= b[3]
    }

    fn runs(self) -> impl Iterator<Item = Range<usize>> + 'a {
        // Even a binary tree with u32::MAX items has at most 32 ancestors.
        let mut siblings: [Range<usize>; u32::BITS as usize] = std::array::from_fn(|_| 0..0);
        let mut depth: usize = 0;
        let count = self.boxes.len();
        let leaf_end = self.level_bounds[0] / 4;
        let mut leaf_hits = LeafHits::default();
        let mut nodes = count.saturating_sub(1)..count;
        std::iter::from_fn(move || loop {
            if let Some(run) = leaf_hits.next_run() {
                return Some(run);
            }
            if nodes.start < leaf_end && !nodes.is_empty() {
                // Test a block once and keep its remaining runs across batches.
                let start = nodes.start;
                nodes.start += nodes.len().min(u64::BITS as usize);
                leaf_hits = LeafHits {
                    start,
                    mask: self.leaf_mask(&self.boxes[start..nodes.start]),
                };
                continue;
            }
            let Some(offset) = self.boxes[nodes.clone()]
                .iter()
                .position(|b| self.intersects(b))
            else {
                depth = depth.checked_sub(1)?;
                nodes = siblings[depth].clone();
                continue;
            };
            let i = nodes.start + offset;
            nodes.start = i + 1;
            // One suspended sibling range per ancestor, including empty ranges.
            let level = self.level_bounds.len() - 1 - depth;
            let contained = self.contains(&self.boxes[i]);
            // Consecutive parents have consecutive children. Borrow a covered
            // group in one piece, or descend into a partially covered group once.
            nodes.start += self.boxes[nodes.clone()]
                .iter()
                .take(SIBLING_LOOKAHEAD)
                .take_while(|b| self.intersects(b) && self.contains(b) == contained)
                .count();
            if contained {
                return Some(self.leaf_range(i..nodes.start, level));
            }
            let children = self.children(i..nodes.start, level - 1);
            siblings[depth] = std::mem::replace(&mut nodes, children);
            depth += 1;
        })
    }

    fn leaf_mask(&self, boxes: &[[N; 4]]) -> u64 {
        boxes.iter().enumerate().fold(0, |mask, (bit, b)| {
            mask | u64::from(self.intersects(b)) << bit
        })
    }

    pub(super) fn batches(self) -> impl crate::QueryBatches<Item = u32> + 'a {
        crate::batches::index_batches(self.indices, self.runs())
    }

    fn scan(&self, siblings: Range<usize>, level: usize, results: &mut Vec<u32>) {
        let start = siblings.start;
        let boxes = &self.boxes[siblings];
        if level == 0 {
            for (offset, b) in boxes.iter().enumerate() {
                if self.intersects(b) {
                    results.push(self.indices.get(start + offset) as u32);
                }
            }
            return;
        }

        for (offset, b) in boxes.iter().enumerate() {
            if self.intersects(b) {
                let node = start + offset;
                if self.contains(b) {
                    let leaves = self.leaf_range(node..node + 1, level);
                    match self.indices {
                        Indices::U16(ids) => {
                            results.extend(ids[leaves].iter().copied().map(u32::from))
                        }
                        Indices::U32(ids) => results.extend_from_slice(&ids[leaves]),
                    }
                } else {
                    self.scan(self.children(node..node + 1, level - 1), level - 1, results);
                }
            }
        }
    }

    // Children of consecutive parents are contiguous. The last parent at a
    // level may have fewer than node_size children.
    #[inline]
    fn children(&self, parents: Range<usize>, child_level: usize) -> Range<usize> {
        let first = self.indices.get(parents.start) / 4;
        let last = self.indices.get(parents.end - 1) / 4;
        first..(last + self.node_size).min(self.level_bounds[child_level] / 4)
    }

    fn leaf_range(&self, mut range: Range<usize>, level: usize) -> Range<usize> {
        if range.start == self.boxes.len() - 1 {
            return 0..self.level_bounds[0] / 4;
        }
        for child_level in (0..level).rev() {
            range = self.children(range, child_level);
        }
        range
    }
}

#[derive(Default)]
struct LeafHits {
    start: usize,
    mask: u64,
}

impl LeafHits {
    fn next_run(&mut self) -> Option<Range<usize>> {
        if self.mask == 0 {
            return None;
        }
        let start = self.mask.trailing_zeros();
        // Fill the gap below the first hit so trailing_ones finds the end
        // of the run. Clearing those low bits leaves the later hits intact.
        let filled = self.mask | (self.mask - 1);
        let end = filled.trailing_ones();
        self.mask = filled & filled.wrapping_add(1);
        Some(self.start + start as usize..self.start + end as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rtree::{sort::HilbertSort, RTreeBuilder, RTreeRef};

    #[test]
    fn search_matches_packed_leaves_in_order() {
        // Fanout three leaves an incomplete right edge at multiple levels.
        // The two larger cases exercise 16-bit and 32-bit index storage.
        for n in [0, 1, 193, 20_003] {
            let mut builder = RTreeBuilder::new_with_node_size(n, 3);
            for i in (0..n).rev() {
                builder.add(i, i % 7, i + 1, i % 7 + 1);
            }
            let buffer = builder.finish::<HilbertSort>().into_inner();
            let tree = RTreeRef::<u32>::try_new(&buffer).unwrap();
            let leaves = tree.boxes_at_level(0).unwrap();
            for [min_x, min_y, max_x, max_y] in [
                [0, 0, n, 7],
                [n / 3, 0, n, 7],
                [n / 3, 2, n, 4],
                [n, 0, n, 7],
                [n + 1, 0, n + 1, 7],
            ] {
                let expected: Vec<_> = leaves
                    .chunks_exact(4)
                    .enumerate()
                    .filter(|(_, b)| {
                        b[0] <= max_x && b[1] <= max_y && b[2] >= min_x && b[3] >= min_y
                    })
                    .map(|(i, _)| tree.indices().get(i) as u32)
                    .collect();
                assert_eq!(tree.search(min_x, min_y, max_x, max_y), expected);
            }
        }
    }
}
