use std::ops::Range;

use geo_traits::{CoordTrait, RectTrait};
use tinyvec::TinyVec;

use crate::indices::Indices;
use crate::kdtree::{KDTree, KDTreeMetadata, KDTreeRef, Node};
use crate::r#type::IndexableNum;
use crate::QueryBatches;

/// A trait for searching and accessing data out of a KDTree.
pub trait KDTreeIndex<N: IndexableNum>: Sized {
    /// The underlying raw coordinate buffer of this tree
    fn coords(&self) -> &[N];

    /// The underlying raw indices buffer of this tree
    fn indices(&self) -> Indices<'_>;

    /// Access the metadata describing this KDTree
    fn metadata(&self) -> &KDTreeMetadata<N>;

    /// The number of items in this KDTree
    fn num_items(&self) -> u32 {
        self.metadata().num_items()
    }

    /// The node size of this KDTree
    fn node_size(&self) -> u16 {
        self.metadata().node_size()
    }

    /// Search the index for items within a given bounding box.
    ///
    /// - min_x: bbox
    /// - min_y: bbox
    /// - max_x: bbox
    /// - max_y: bbox
    ///
    /// Returns indices of found items
    fn range(&self, min_x: N, min_y: N, max_x: N, max_y: N) -> Vec<u32> {
        let indices = self.indices();
        if indices.is_empty() {
            return Vec::new();
        }
        let coords = self.coords();
        let node_size = self.node_size();

        // Use TinyVec to avoid heap allocations
        let mut stack: TinyVec<[usize; 33]> = TinyVec::new();
        stack.push(0);
        stack.push(indices.len() - 1);
        stack.push(0);

        let mut result: Vec<u32> = vec![];

        // recursively search for items in range in the kd-sorted arrays
        while !stack.is_empty() {
            let axis = stack.pop().unwrap_or(0);
            let right = stack.pop().unwrap_or(0);
            let left = stack.pop().unwrap_or(0);

            // if we reached "tree node", search linearly
            if right - left <= node_size as usize {
                for i in left..=right {
                    let x = coords[2 * i];
                    let y = coords[2 * i + 1];
                    if x >= min_x && x <= max_x && y >= min_y && y <= max_y {
                        result.push(indices.get(i).try_into().unwrap());
                    }
                }
                continue;
            }

            // otherwise find the middle index
            let m = (left + right) >> 1;

            // include the middle item if it's in range
            let x = coords[2 * m];
            let y = coords[2 * m + 1];
            if x >= min_x && x <= max_x && y >= min_y && y <= max_y {
                result.push(indices.get(m).try_into().unwrap());
            }

            // queue search in halves that intersect the query
            let lte = if axis == 0 { min_x <= x } else { min_y <= y };
            if lte {
                // Note: these are pushed in backwards order to what gets popped
                stack.push(left);
                stack.push(m - 1);
                stack.push(1 - axis);
            }

            let gte = if axis == 0 { max_x >= x } else { max_y >= y };
            if gte {
                // Note: these are pushed in backwards order to what gets popped
                stack.push(m + 1);
                stack.push(right);
                stack.push(1 - axis);
            }
        }

        result
    }

    /// Returns matching insertion IDs in batches, in the same order as [`Self::range`].
    fn range_batches(
        &self,
        min_x: N,
        min_y: N,
        max_x: N,
        max_y: N,
    ) -> impl QueryBatches<Item = u32> {
        let indices = self.indices();
        crate::batches::index_batches(
            range_runs(self, min_x, min_y, max_x, max_y).map(move |run| indices.slice(run)),
        )
    }

    /// Search the index for items within a given bounding box.
    ///
    /// Returns indices of found items
    fn range_rect(&self, rect: &impl RectTrait<T = N>) -> Vec<u32> {
        self.range(
            rect.min().x(),
            rect.min().y(),
            rect.max().x(),
            rect.max().y(),
        )
    }

    /// Returns batches in the same order as [`Self::range_rect`]. Drop the cursor to stop traversal.
    fn range_rect_batches(&self, rect: &impl RectTrait<T = N>) -> impl QueryBatches<Item = u32> {
        self.range_batches(
            rect.min().x(),
            rect.min().y(),
            rect.max().x(),
            rect.max().y(),
        )
    }

    /// Search the index for items within a given radius.
    ///
    /// - qx: x value of query point
    /// - qy: y value of query point
    /// - r: radius
    ///
    /// Returns indices of found items
    fn within(&self, qx: N, qy: N, r: N) -> Vec<u32> {
        let indices = self.indices();
        if indices.is_empty() {
            return Vec::new();
        }
        let coords = self.coords();
        let node_size = self.node_size();

        // Use TinyVec to avoid heap allocations
        let mut stack: TinyVec<[usize; 33]> = TinyVec::new();
        stack.push(0);
        stack.push(indices.len() - 1);
        stack.push(0);

        let mut result: Vec<u32> = vec![];
        let (in_radius, branches) = radius_predicates(qx, qy, r);
        // recursively search for items within radius in the kd-sorted arrays
        while !stack.is_empty() {
            let axis = stack.pop().unwrap_or(0);
            let right = stack.pop().unwrap_or(0);
            let left = stack.pop().unwrap_or(0);

            // if we reached "tree node", search linearly
            if right - left <= node_size as usize {
                for i in left..=right {
                    if in_radius(coords[2 * i], coords[2 * i + 1]) {
                        result.push(indices.get(i).try_into().unwrap());
                    }
                }
                continue;
            }

            // otherwise find the middle index
            let m = (left + right) >> 1;

            // include the middle item if it's in range
            let x = coords[2 * m];
            let y = coords[2 * m + 1];
            if in_radius(x, y) {
                result.push(indices.get(m).try_into().unwrap());
            }

            // queue search in halves that intersect the query
            let (left_child, right_child) = branches(axis, if axis == 0 { x } else { y });
            if left_child {
                stack.push(left);
                stack.push(m - 1);
                stack.push(1 - axis);
            }

            if right_child {
                stack.push(m + 1);
                stack.push(right);
                stack.push(1 - axis);
            }
        }
        result
    }

    /// Returns matching insertion IDs in batches, in the same order as [`Self::within`].
    fn within_batches(&self, qx: N, qy: N, r: N) -> impl QueryBatches<Item = u32> {
        let indices = self.indices();
        crate::batches::index_batches(
            within_runs(self, qx, qy, r).map(move |run| indices.slice(run)),
        )
    }

    /// Search the index for items within a given radius.
    ///
    /// - coord: coordinate of query point
    /// - r: radius
    ///
    /// Returns indices of found items
    fn within_coord(&self, coord: &impl CoordTrait<T = N>, r: N) -> Vec<u32> {
        self.within(coord.x(), coord.y(), r)
    }

    /// Returns batches in the same order as [`Self::within_coord`]. Drop the cursor to stop traversal.
    fn within_coord_batches(
        &self,
        coord: &impl CoordTrait<T = N>,
        r: N,
    ) -> impl QueryBatches<Item = u32> {
        self.within_batches(coord.x(), coord.y(), r)
    }

    /// Access the root node of the KDTree for manual traversal.
    fn root(&self) -> Node<'_, N, Self> {
        Node::from_root(self)
    }
}

fn range_runs<N: IndexableNum>(
    tree: &impl KDTreeIndex<N>,
    min_x: N,
    min_y: N,
    max_x: N,
    max_y: N,
) -> impl Iterator<Item = Range<usize>> + '_ {
    query_runs(
        tree,
        move |x, y| x >= min_x && x <= max_x && y >= min_y && y <= max_y,
        move |axis, value| {
            if axis == 0 {
                (min_x <= value, max_x >= value)
            } else {
                (min_y <= value, max_y >= value)
            }
        },
    )
}

#[allow(clippy::type_complexity)]
fn radius_predicates<N: IndexableNum>(
    qx: N,
    qy: N,
    r: N,
) -> (impl Fn(N, N) -> bool, impl Fn(usize, N) -> (bool, bool)) {
    // All supported coordinates (including 32-bit integers) fit exactly in f64.
    // Widen before computing the split bounds so q +/- r cannot wrap.
    let [cx, cy, radius] = [qx, qy, r].map(|v| v.to_f64().unwrap());
    let r2 = radius * radius;
    let in_radius = move |x: N, y: N| {
        if matches!(N::TYPE_INDEX, f32::TYPE_INDEX | f64::TYPE_INDEX) {
            let [x, y] = [x, y].map(|v| v.to_f64().unwrap());
            if r2.is_normal() {
                sq_dist(x, y, cx, cy) <= r2
            } else if radius.is_subnormal() {
                // Compare in units of 2^-1074 so hypot cannot round an outside point
                // back onto the boundary. After the bounds checks both magnitudes
                // fit in 52 bits, so the sum of their squares fits in u128.
                let [dx, dy, r] = [x - cx, y - cy, radius].map(|v| u128::from(v.abs().to_bits()));
                dx <= r && dy <= r && dx * dx + dy * dy <= r * r
            } else {
                // Squaring a tiny or huge radius can lose the entire comparison.
                (x - cx).hypot(y - cy) <= radius.abs()
            }
        } else {
            // Two squared 32-bit differences can require 65 bits.
            let [x, y, qx, qy, r] = [x, y, qx, qy, r].map(|v| v.to_i128().unwrap());
            sq_dist(x, y, qx, qy) <= r * r
        }
    };

    let branches = move |axis, split: N| {
        let center = if axis == 0 { cx } else { cy };
        let split = split.to_f64().unwrap();
        (center - radius <= split, center + radius >= split)
    };
    (in_radius, branches)
}

fn within_runs<N: IndexableNum>(
    tree: &impl KDTreeIndex<N>,
    qx: N,
    qy: N,
    r: N,
) -> impl Iterator<Item = Range<usize>> + '_ {
    let (contains, branches) = radius_predicates(qx, qy, r);
    query_runs(tree, contains, branches)
}

// Each pending subtree uses inclusive bounds. A partially scanned leaf resumes
// at its next point, including when it contains many thousands of points.
fn query_runs<'a, N: IndexableNum>(
    tree: &'a impl KDTreeIndex<N>,
    contains: impl Fn(N, N) -> bool + 'a,
    branches: impl Fn(usize, N) -> (bool, bool) + 'a,
) -> impl Iterator<Item = Range<usize>> + 'a {
    let coords = tree.coords();
    let node_size = tree.node_size() as usize;
    let mut stack = TinyVec::<[(usize, usize, usize); 16]>::new();
    if let Some(right) = (tree.num_items() as usize).checked_sub(1) {
        stack.push((0, right, 0));
    }
    let mut leaf = 0..0;
    std::iter::from_fn(move || loop {
        while let Some(i) = leaf.next() {
            if contains(coords[2 * i], coords[2 * i + 1]) {
                let end = leaf
                    .find(|&j| !contains(coords[2 * j], coords[2 * j + 1]))
                    .unwrap_or(leaf.end);
                return Some(i..end);
            }
        }
        let (left, right, axis) = stack.pop()?;
        if right - left <= node_size {
            leaf = left..right + 1;
            continue;
        }
        let mid = left + (right - left) / 2;
        let x = coords[2 * mid];
        let y = coords[2 * mid + 1];
        let (visit_left, visit_right) = branches(axis, if axis == 0 { x } else { y });
        if visit_left {
            stack.push((left, mid - 1, 1 - axis));
        }
        if visit_right {
            stack.push((mid + 1, right, 1 - axis));
        }
        if contains(x, y) {
            return Some(mid..mid + 1);
        }
    })
}

impl<N: IndexableNum> KDTreeIndex<N> for KDTree<N> {
    fn coords(&self) -> &[N] {
        self.metadata.coords_slice(&self.buffer)
    }

    fn indices(&self) -> Indices<'_> {
        self.metadata.indices_slice(&self.buffer)
    }

    fn metadata(&self) -> &KDTreeMetadata<N> {
        &self.metadata
    }
}

impl<N: IndexableNum> KDTreeIndex<N> for KDTreeRef<'_, N> {
    fn coords(&self) -> &[N] {
        self.coords
    }

    fn indices(&self) -> Indices<'_> {
        self.indices
    }

    fn metadata(&self) -> &KDTreeMetadata<N> {
        &self.metadata
    }
}

#[inline]
pub(crate) fn sq_dist<N: num_traits::Num + Copy>(ax: N, ay: N, bx: N, by: N) -> N {
    let dx = ax - bx;
    let dy = ay - by;
    dx * dx + dy * dy
}
