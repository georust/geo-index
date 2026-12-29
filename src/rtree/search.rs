//! Bounding-box queries on the packed R-tree.
use std::ops::Range;
use tinyvec::TinyVec;

use super::RTreeIndex;
use crate::{indices::Indices, IndexableNum};

pub(super) fn search<N: IndexableNum>(tree: &impl RTreeIndex<N>, query: [N; 4]) -> Vec<u32> {
    let search = BoxSearch::new(tree, query);
    let mut results = Vec::new();
    if let Some(root) = search.boxes.len().checked_sub(1) {
        search.scan(root..root + 1, tree.num_levels() - 1, &mut results);
    }
    results
}

struct Leaves {
    range: Range<usize>,
    contained: bool,
}

#[derive(Clone, Copy)]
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

    fn leaf_groups(self) -> impl Iterator<Item = Leaves> + 'a {
        let mut siblings = TinyVec::<[Range<usize>; 8]>::new();
        let count = self.boxes.len();
        let leaf_end = self.level_bounds[0] / 4;
        let mut nodes = count.saturating_sub(1)..count;
        std::iter::from_fn(move || loop {
            if nodes.start < leaf_end && !nodes.is_empty() {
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
            // One suspended sibling range per ancestor, including empty ranges.
            let level = self.level_bounds.len() - 1 - siblings.len();
            if self.contains(&self.boxes[i]) {
                return Some(Leaves {
                    range: self.leaf_range(i, level),
                    contained: true,
                });
            }
            siblings.push(std::mem::replace(
                &mut nodes,
                self.children(i..i + 1, level - 1),
            ));
        })
    }

    fn slices(self) -> impl Iterator<Item = Indices<'a>> + 'a {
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

    pub(super) fn batches(self) -> impl crate::QueryBatches<Item = u32> + 'a {
        crate::batches::index_batches(self.slices())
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
                    let leaves = self.leaf_range(node, level);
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
    fn children(&self, parents: Range<usize>, child_level: usize) -> Range<usize> {
        let first = self.indices.get(parents.start) / 4;
        let last = self.indices.get(parents.end - 1) / 4;
        first..(last + self.node_size).min(self.level_bounds[child_level] / 4)
    }

    fn leaf_range(&self, node: usize, level: usize) -> Range<usize> {
        if node == self.boxes.len() - 1 {
            return 0..self.level_bounds[0] / 4;
        }
        let mut range = node..node + 1;
        for child_level in (0..level).rev() {
            range = self.children(range, child_level);
        }
        range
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
