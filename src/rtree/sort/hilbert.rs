use bytemuck::cast_slice;

use crate::indices::MutableIndices;
use crate::r#type::IndexableNum;
use crate::rtree::sort::util::apply_permutation;
use crate::rtree::sort::{Sort, SortParams};

const HILBERT_MAX: f64 = ((1 << 16) - 1) as f64;
const RADIX_SORT_THRESHOLD: usize = 512;

/// An implementation of hilbert sorting.
///
/// The implementation is ported from the original [flatbush](https://github.com/mourner/flatbush)
/// JavaScript library. The hilbert calculations are originally derived from [a C++
/// implementation](https://github.com/rawrunprotected/hilbert_curves).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HilbertSort;

impl<N: IndexableNum> Sort<N> for HilbertSort {
    fn sort(params: &mut SortParams<N>, boxes: &mut [N], indices: &mut MutableIndices) {
        let n = params.num_items;
        if n <= 1 {
            return;
        }

        let width = (params.max_x - params.min_x).to_f64().unwrap();
        let height = (params.max_y - params.min_y).to_f64().unwrap();
        let min_x = params.min_x.to_f64().unwrap();
        let min_y = params.min_y.to_f64().unwrap();

        if n < RADIX_SORT_THRESHOLD {
            let mut hilbert_values_with_indices =
                compute_hilbert_values(boxes, n, min_x, min_y, width, height, None);
            // Sorting `(hilbert_value, original_index)` breaks ties deterministically by original
            // index, matching the stable radix sort order used for larger inputs.
            hilbert_values_with_indices.sort_unstable();
            apply_permutation(hilbert_values_with_indices.as_mut_slice(), boxes, indices);
        } else {
            let mut counts = RadixCounts::new();
            let mut hilbert_values_with_indices =
                compute_hilbert_values(boxes, n, min_x, min_y, width, height, Some(&mut counts));
            radix_sort_hilbert(&mut hilbert_values_with_indices, &mut counts);
            apply_permutation(hilbert_values_with_indices.as_mut_slice(), boxes, indices);
        }
    }
}

struct RadixCounts {
    c0: [u32; 2048],
    c1: [u32; 2048],
    c2: [u32; 1024],
}

impl RadixCounts {
    #[inline]
    fn new() -> Self {
        Self {
            c0: [0; 2048],
            c1: [0; 2048],
            c2: [0; 1024],
        }
    }

    #[inline(always)]
    fn record(&mut self, key: u32) {
        self.c0[(key & 0x7FF) as usize] += 1;
        self.c1[((key >> 11) & 0x7FF) as usize] += 1;
        self.c2[(key >> 22) as usize] += 1;
    }
}

/// 3-pass LSD radix sort (11 + 11 + 10 bits) on `(hilbert_value, original_index)`.
///
/// Uses histograms fused into Hilbert key generation, skipping any digit pass where all keys fall
/// into a single bucket. Runs in O(n) time with O(1) stack depth and preserves original insertion
/// order on ties.
fn radix_sort_hilbert(arr: &mut Vec<(u32, u32)>, counts: &mut RadixCounts) {
    let n = arr.len();
    let skip0 = counts.c0.iter().any(|&c| c as usize == n);
    let skip1 = counts.c1.iter().any(|&c| c as usize == n);
    let skip2 = counts.c2.iter().any(|&c| c as usize == n);
    if skip0 && skip1 && skip2 {
        return;
    }

    let mut tmp = vec![(0u32, 0u32); n];
    let mut in_arr = true;

    if !skip0 {
        radix_scatter_pass(&mut counts.c0, 0, 0x7FF, arr, &mut tmp);
        in_arr = false;
    }
    if !skip1 {
        if in_arr {
            radix_scatter_pass(&mut counts.c1, 11, 0x7FF, arr, &mut tmp);
        } else {
            radix_scatter_pass(&mut counts.c1, 11, 0x7FF, &tmp, arr);
        }
        in_arr = !in_arr;
    }
    if !skip2 {
        if in_arr {
            radix_scatter_pass(&mut counts.c2, 22, 0x3FF, arr, &mut tmp);
        } else {
            radix_scatter_pass(&mut counts.c2, 22, 0x3FF, &tmp, arr);
        }
        in_arr = !in_arr;
    }

    if !in_arr {
        *arr = tmp;
    }
}

#[inline]
fn radix_scatter_pass(
    counts: &mut [u32],
    shift: u32,
    mask: u32,
    src: &[(u32, u32)],
    dst: &mut [(u32, u32)],
) {
    let mut sum = 0u32;
    for c in counts.iter_mut() {
        let v = *c;
        *c = sum;
        sum += v;
    }
    for &item in src {
        let bucket = ((item.0 >> shift) & mask) as usize;
        let pos = counts[bucket] as usize;
        counts[bucket] = (pos + 1) as u32;
        dst[pos] = item;
    }
}

fn compute_hilbert_values<N: IndexableNum>(
    boxes: &[N],
    n: usize,
    min_x: f64,
    min_y: f64,
    width: f64,
    height: f64,
    counts: Option<&mut RadixCounts>,
) -> Vec<(u32, u32)> {
    #[cfg(target_arch = "x86_64")]
    {
        if N::TYPE_INDEX == f64::TYPE_INDEX && std::arch::is_x86_feature_detected!("avx2") {
            let box_chunks: &[[f64; 4]] = cast_slice(&boxes[..n * 4]);
            // SAFETY: AVX2 support verified at runtime above.
            return unsafe {
                compute_hilbert_values_f64_avx2(box_chunks, min_x, min_y, width, height, counts)
            };
        }
        if N::TYPE_INDEX == f32::TYPE_INDEX && std::arch::is_x86_feature_detected!("avx2") {
            let box_chunks: &[[f32; 4]] = cast_slice(&boxes[..n * 4]);
            // SAFETY: AVX2 support verified at runtime above.
            return unsafe {
                compute_hilbert_values_f32_avx2(box_chunks, min_x, min_y, width, height, counts)
            };
        }
    }

    compute_hilbert_values_portable(boxes, n, min_x, min_y, width, height, counts)
}

#[inline]
fn hilbert_coord_scalar(min: f64, max: f64, global_min: f64, extent: f64) -> u32 {
    // For all IEEE-754 f64 values, `v.floor() as u32` equals `v as u32` in Rust:
    // non-negative values truncate identically, negative values and NaN saturate to 0,
    // and values >= 2^32 saturate to u32::MAX.
    (HILBERT_MAX * ((min + max) * 0.5 - global_min) / extent) as u32
}

fn compute_hilbert_values_portable<N: IndexableNum>(
    boxes: &[N],
    n: usize,
    min_x_global: f64,
    min_y_global: f64,
    width: f64,
    height: f64,
    mut counts: Option<&mut RadixCounts>,
) -> Vec<(u32, u32)> {
    let box_chunks: &[[N; 4]] = cast_slice(&boxes[..n * 4]);
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(n);

    let mut i = 0usize;
    let chunks = box_chunks.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        let mut xs = [0u32; 8];
        let mut ys = [0u32; 8];
        for j in 0..8 {
            let [min_x, min_y, max_x, max_y] = chunk[j];
            xs[j] = (HILBERT_MAX * ((min_x + max_x).to_f64().unwrap() * 0.5 - min_x_global) / width)
                as u32;
            ys[j] = (HILBERT_MAX * ((min_y + max_y).to_f64().unwrap() * 0.5 - min_y_global)
                / height) as u32;
        }
        let mut hs = [0u32; 8];
        for j in 0..8 {
            hs[j] = hilbert(xs[j], ys[j]);
        }
        if let Some(counts) = counts.as_deref_mut() {
            for (j, &h) in hs.iter().enumerate() {
                counts.record(h);
                out.push((h, (i + j) as u32));
            }
        } else {
            for (j, &h) in hs.iter().enumerate() {
                out.push((h, (i + j) as u32));
            }
        }
        i += 8;
    }

    for &[min_x, min_y, max_x, max_y] in rem {
        let x =
            (HILBERT_MAX * ((min_x + max_x).to_f64().unwrap() * 0.5 - min_x_global) / width) as u32;
        let y = (HILBERT_MAX * ((min_y + max_y).to_f64().unwrap() * 0.5 - min_y_global) / height)
            as u32;
        let h = hilbert(x, y);
        if let Some(counts) = counts.as_deref_mut() {
            counts.record(h);
        }
        out.push((h, i as u32));
        i += 1;
    }

    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compute_hilbert_values_f64_avx2(
    boxes: &[[f64; 4]],
    min_x: f64,
    min_y: f64,
    width: f64,
    height: f64,
    mut counts: Option<&mut RadixCounts>,
) -> Vec<(u32, u32)> {
    use std::arch::x86_64::*;

    let n = boxes.len();
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(n);
    let out_ptr = out.as_mut_ptr();

    let v_half = _mm256_set1_pd(0.5);
    let v_hmax = _mm256_set1_pd(HILBERT_MAX);
    let v_min_x = _mm256_set1_pd(min_x);
    let v_min_y = _mm256_set1_pd(min_y);
    let v_width = _mm256_set1_pd(width);
    let v_height = _mm256_set1_pd(height);
    let v_zero = _mm256_setzero_pd();
    let v_i32_max = _mm256_set1_pd(i32::MAX as f64);

    let mut idx_vec = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let v_eight = _mm256_set1_epi32(8);

    let chunks = n / 8;
    let mut i = 0usize;
    for _ in 0..chunks {
        let p = boxes.as_ptr().add(i) as *const f64;
        // Each box is [min_x, min_y, max_x, max_y]; adding lo and hi 128-bit halves gives
        // [min_x + max_x, min_y + max_y].
        let s0 = _mm_add_pd(_mm_loadu_pd(p), _mm_loadu_pd(p.add(2)));
        let s1 = _mm_add_pd(_mm_loadu_pd(p.add(4)), _mm_loadu_pd(p.add(6)));
        let s2 = _mm_add_pd(_mm_loadu_pd(p.add(8)), _mm_loadu_pd(p.add(10)));
        let s3 = _mm_add_pd(_mm_loadu_pd(p.add(12)), _mm_loadu_pd(p.add(14)));
        let s4 = _mm_add_pd(_mm_loadu_pd(p.add(16)), _mm_loadu_pd(p.add(18)));
        let s5 = _mm_add_pd(_mm_loadu_pd(p.add(20)), _mm_loadu_pd(p.add(22)));
        let s6 = _mm_add_pd(_mm_loadu_pd(p.add(24)), _mm_loadu_pd(p.add(26)));
        let s7 = _mm_add_pd(_mm_loadu_pd(p.add(28)), _mm_loadu_pd(p.add(30)));

        let sx03 = _mm256_set_m128d(_mm_unpacklo_pd(s2, s3), _mm_unpacklo_pd(s0, s1));
        let sy03 = _mm256_set_m128d(_mm_unpackhi_pd(s2, s3), _mm_unpackhi_pd(s0, s1));
        let sx47 = _mm256_set_m128d(_mm_unpacklo_pd(s6, s7), _mm_unpacklo_pd(s4, s5));
        let sy47 = _mm256_set_m128d(_mm_unpackhi_pd(s6, s7), _mm_unpackhi_pd(s4, s5));

        let fx03 = _mm256_div_pd(
            _mm256_mul_pd(v_hmax, _mm256_sub_pd(_mm256_mul_pd(sx03, v_half), v_min_x)),
            v_width,
        );
        let fy03 = _mm256_div_pd(
            _mm256_mul_pd(v_hmax, _mm256_sub_pd(_mm256_mul_pd(sy03, v_half), v_min_y)),
            v_height,
        );
        let fx47 = _mm256_div_pd(
            _mm256_mul_pd(v_hmax, _mm256_sub_pd(_mm256_mul_pd(sx47, v_half), v_min_x)),
            v_width,
        );
        let fy47 = _mm256_div_pd(
            _mm256_mul_pd(v_hmax, _mm256_sub_pd(_mm256_mul_pd(sy47, v_half), v_min_y)),
            v_height,
        );

        let oob = _mm256_or_pd(
            _mm256_or_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(fx03, v_i32_max),
                _mm256_cmp_pd::<_CMP_GT_OQ>(fy03, v_i32_max),
            ),
            _mm256_or_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(fx47, v_i32_max),
                _mm256_cmp_pd::<_CMP_GT_OQ>(fy47, v_i32_max),
            ),
        );

        if _mm256_movemask_pd(oob) == 0 {
            // In x86 `vmaxpd(a, 0.0)`, both negative values and NaN become 0.0.
            let ix = _mm256_set_m128i(
                _mm256_cvttpd_epi32(_mm256_max_pd(fx47, v_zero)),
                _mm256_cvttpd_epi32(_mm256_max_pd(fx03, v_zero)),
            );
            let iy = _mm256_set_m128i(
                _mm256_cvttpd_epi32(_mm256_max_pd(fy47, v_zero)),
                _mm256_cvttpd_epi32(_mm256_max_pd(fy03, v_zero)),
            );
            let hv = hilbert_8_avx2(ix, iy);

            if let Some(counts) = counts.as_deref_mut() {
                let mut h_arr = [0u32; 8];
                _mm256_storeu_si256(h_arr.as_mut_ptr() as *mut __m256i, hv);
                for h in h_arr {
                    counts.record(h);
                }
            }

            let lo_pairs = _mm256_unpacklo_epi32(hv, idx_vec);
            let hi_pairs = _mm256_unpackhi_epi32(hv, idx_vec);
            let p03 = _mm256_permute2x128_si256::<0x20>(lo_pairs, hi_pairs);
            let p47 = _mm256_permute2x128_si256::<0x31>(lo_pairs, hi_pairs);
            _mm256_storeu_si256(out_ptr.add(i) as *mut __m256i, p03);
            _mm256_storeu_si256(out_ptr.add(i + 4) as *mut __m256i, p47);
        } else {
            for k in 0..8 {
                let [bx0, by0, bx1, by1] = boxes[i + k];
                let x = hilbert_coord_scalar(bx0, bx1, min_x, width);
                let y = hilbert_coord_scalar(by0, by1, min_y, height);
                let h = hilbert(x, y);
                if let Some(counts) = counts.as_deref_mut() {
                    counts.record(h);
                }
                out_ptr.add(i + k).write((h, (i + k) as u32));
            }
        }

        idx_vec = _mm256_add_epi32(idx_vec, v_eight);
        i += 8;
    }

    while i < n {
        let [bx0, by0, bx1, by1] = boxes[i];
        let x = hilbert_coord_scalar(bx0, bx1, min_x, width);
        let y = hilbert_coord_scalar(by0, by1, min_y, height);
        let h = hilbert(x, y);
        if let Some(counts) = counts.as_deref_mut() {
            counts.record(h);
        }
        out_ptr.add(i).write((h, i as u32));
        i += 1;
    }

    out.set_len(n);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compute_hilbert_values_f32_avx2(
    boxes: &[[f32; 4]],
    min_x: f64,
    min_y: f64,
    width: f64,
    height: f64,
    mut counts: Option<&mut RadixCounts>,
) -> Vec<(u32, u32)> {
    use std::arch::x86_64::*;

    let n = boxes.len();
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(n);
    let out_ptr = out.as_mut_ptr();

    let v_half = _mm256_set1_pd(0.5);
    let v_hmax = _mm256_set1_pd(HILBERT_MAX);
    let v_min_x = _mm256_set1_pd(min_x);
    let v_min_y = _mm256_set1_pd(min_y);
    let v_width = _mm256_set1_pd(width);
    let v_height = _mm256_set1_pd(height);
    let v_zero = _mm256_setzero_pd();
    let v_i32_max = _mm256_set1_pd(i32::MAX as f64);

    let mut idx_vec = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let v_eight = _mm256_set1_epi32(8);

    let chunks = n / 8;
    let mut i = 0usize;
    for _ in 0..chunks {
        let p = boxes.as_ptr().add(i) as *const f32;
        // Load 2 f32 boxes per __m256 and sum [min_x + max_x, min_y + max_y] in f32 before
        // widening to f64, preserving exact `(min + max) as f64` semantics.
        let b01 = _mm256_loadu_ps(p);
        let b23 = _mm256_loadu_ps(p.add(8));
        let b45 = _mm256_loadu_ps(p.add(16));
        let b67 = _mm256_loadu_ps(p.add(24));

        let s01 = _mm256_add_ps(b01, _mm256_shuffle_ps::<0x4E>(b01, b01));
        let s23 = _mm256_add_ps(b23, _mm256_shuffle_ps::<0x4E>(b23, b23));
        let s45 = _mm256_add_ps(b45, _mm256_shuffle_ps::<0x4E>(b45, b45));
        let s67 = _mm256_add_ps(b67, _mm256_shuffle_ps::<0x4E>(b67, b67));

        let m03 = _mm256_shuffle_ps::<0x44>(s01, s23);
        let m47 = _mm256_shuffle_ps::<0x44>(s45, s67);

        let t03_lo = _mm256_castps256_ps128(m03);
        let t03_hi = _mm256_extractf128_ps::<1>(m03);
        let u03_lo = _mm_unpacklo_ps(t03_lo, t03_hi);
        let u03_hi = _mm_unpackhi_ps(t03_lo, t03_hi);
        let sx03 = _mm256_cvtps_pd(_mm_movelh_ps(u03_lo, u03_hi));
        let sy03 = _mm256_cvtps_pd(_mm_movehl_ps(u03_hi, u03_lo));

        let t47_lo = _mm256_castps256_ps128(m47);
        let t47_hi = _mm256_extractf128_ps::<1>(m47);
        let u47_lo = _mm_unpacklo_ps(t47_lo, t47_hi);
        let u47_hi = _mm_unpackhi_ps(t47_lo, t47_hi);
        let sx47 = _mm256_cvtps_pd(_mm_movelh_ps(u47_lo, u47_hi));
        let sy47 = _mm256_cvtps_pd(_mm_movehl_ps(u47_hi, u47_lo));

        let fx03 = _mm256_div_pd(
            _mm256_mul_pd(v_hmax, _mm256_sub_pd(_mm256_mul_pd(sx03, v_half), v_min_x)),
            v_width,
        );
        let fy03 = _mm256_div_pd(
            _mm256_mul_pd(v_hmax, _mm256_sub_pd(_mm256_mul_pd(sy03, v_half), v_min_y)),
            v_height,
        );
        let fx47 = _mm256_div_pd(
            _mm256_mul_pd(v_hmax, _mm256_sub_pd(_mm256_mul_pd(sx47, v_half), v_min_x)),
            v_width,
        );
        let fy47 = _mm256_div_pd(
            _mm256_mul_pd(v_hmax, _mm256_sub_pd(_mm256_mul_pd(sy47, v_half), v_min_y)),
            v_height,
        );

        let oob = _mm256_or_pd(
            _mm256_or_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(fx03, v_i32_max),
                _mm256_cmp_pd::<_CMP_GT_OQ>(fy03, v_i32_max),
            ),
            _mm256_or_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(fx47, v_i32_max),
                _mm256_cmp_pd::<_CMP_GT_OQ>(fy47, v_i32_max),
            ),
        );

        if _mm256_movemask_pd(oob) == 0 {
            let ix = _mm256_set_m128i(
                _mm256_cvttpd_epi32(_mm256_max_pd(fx47, v_zero)),
                _mm256_cvttpd_epi32(_mm256_max_pd(fx03, v_zero)),
            );
            let iy = _mm256_set_m128i(
                _mm256_cvttpd_epi32(_mm256_max_pd(fy47, v_zero)),
                _mm256_cvttpd_epi32(_mm256_max_pd(fy03, v_zero)),
            );
            let hv = hilbert_8_avx2(ix, iy);

            if let Some(counts) = counts.as_deref_mut() {
                let mut h_arr = [0u32; 8];
                _mm256_storeu_si256(h_arr.as_mut_ptr() as *mut __m256i, hv);
                for h in h_arr {
                    counts.record(h);
                }
            }

            let lo_pairs = _mm256_unpacklo_epi32(hv, idx_vec);
            let hi_pairs = _mm256_unpackhi_epi32(hv, idx_vec);
            let p03 = _mm256_permute2x128_si256::<0x20>(lo_pairs, hi_pairs);
            let p47 = _mm256_permute2x128_si256::<0x31>(lo_pairs, hi_pairs);
            _mm256_storeu_si256(out_ptr.add(i) as *mut __m256i, p03);
            _mm256_storeu_si256(out_ptr.add(i + 4) as *mut __m256i, p47);
        } else {
            for k in 0..8 {
                let [bx0, by0, bx1, by1] = boxes[i + k];
                let x = (HILBERT_MAX * ((bx0 + bx1) as f64 * 0.5 - min_x) / width) as u32;
                let y = (HILBERT_MAX * ((by0 + by1) as f64 * 0.5 - min_y) / height) as u32;
                let h = hilbert(x, y);
                if let Some(counts) = counts.as_deref_mut() {
                    counts.record(h);
                }
                out_ptr.add(i + k).write((h, (i + k) as u32));
            }
        }

        idx_vec = _mm256_add_epi32(idx_vec, v_eight);
        i += 8;
    }

    while i < n {
        let [bx0, by0, bx1, by1] = boxes[i];
        let x = (HILBERT_MAX * ((bx0 + bx1) as f64 * 0.5 - min_x) / width) as u32;
        let y = (HILBERT_MAX * ((by0 + by1) as f64 * 0.5 - min_y) / height) as u32;
        let h = hilbert(x, y);
        if let Some(counts) = counts.as_deref_mut() {
            counts.record(h);
        }
        out_ptr.add(i).write((h, i as u32));
        i += 1;
    }

    out.set_len(n);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hilbert_8_avx2(
    x: std::arch::x86_64::__m256i,
    y: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;

    let mask_ffff = _mm256_set1_epi32(0xFFFF);

    let mut a_1 = _mm256_xor_si256(x, y);
    let mut b_1 = _mm256_xor_si256(mask_ffff, a_1);
    let mut c_1 = _mm256_xor_si256(mask_ffff, _mm256_or_si256(x, y));
    let mut d_1 = _mm256_and_si256(x, _mm256_xor_si256(y, mask_ffff));

    let mut a_2 = _mm256_or_si256(a_1, _mm256_srli_epi32::<1>(b_1));
    let mut b_2 = _mm256_xor_si256(_mm256_srli_epi32::<1>(a_1), a_1);
    let mut c_2 = _mm256_xor_si256(
        _mm256_xor_si256(
            _mm256_srli_epi32::<1>(c_1),
            _mm256_and_si256(b_1, _mm256_srli_epi32::<1>(d_1)),
        ),
        c_1,
    );
    let mut d_2 = _mm256_xor_si256(
        _mm256_xor_si256(
            _mm256_and_si256(a_1, _mm256_srli_epi32::<1>(c_1)),
            _mm256_srli_epi32::<1>(d_1),
        ),
        d_1,
    );

    a_1 = a_2;
    b_1 = b_2;
    c_1 = c_2;
    d_1 = d_2;
    let ab_1 = _mm256_xor_si256(a_1, b_1);
    a_2 = _mm256_xor_si256(
        _mm256_and_si256(a_1, _mm256_srli_epi32::<2>(a_1)),
        _mm256_and_si256(b_1, _mm256_srli_epi32::<2>(b_1)),
    );
    b_2 = _mm256_xor_si256(
        _mm256_and_si256(a_1, _mm256_srli_epi32::<2>(b_1)),
        _mm256_and_si256(b_1, _mm256_srli_epi32::<2>(ab_1)),
    );
    c_2 = _mm256_xor_si256(
        c_2,
        _mm256_xor_si256(
            _mm256_and_si256(a_1, _mm256_srli_epi32::<2>(c_1)),
            _mm256_and_si256(b_1, _mm256_srli_epi32::<2>(d_1)),
        ),
    );
    d_2 = _mm256_xor_si256(
        d_2,
        _mm256_xor_si256(
            _mm256_and_si256(b_1, _mm256_srli_epi32::<2>(c_1)),
            _mm256_and_si256(ab_1, _mm256_srli_epi32::<2>(d_1)),
        ),
    );

    a_1 = a_2;
    b_1 = b_2;
    c_1 = c_2;
    d_1 = d_2;
    let ab_1 = _mm256_xor_si256(a_1, b_1);
    a_2 = _mm256_xor_si256(
        _mm256_and_si256(a_1, _mm256_srli_epi32::<4>(a_1)),
        _mm256_and_si256(b_1, _mm256_srli_epi32::<4>(b_1)),
    );
    b_2 = _mm256_xor_si256(
        _mm256_and_si256(a_1, _mm256_srli_epi32::<4>(b_1)),
        _mm256_and_si256(b_1, _mm256_srli_epi32::<4>(ab_1)),
    );
    c_2 = _mm256_xor_si256(
        c_2,
        _mm256_xor_si256(
            _mm256_and_si256(a_1, _mm256_srli_epi32::<4>(c_1)),
            _mm256_and_si256(b_1, _mm256_srli_epi32::<4>(d_1)),
        ),
    );
    d_2 = _mm256_xor_si256(
        d_2,
        _mm256_xor_si256(
            _mm256_and_si256(b_1, _mm256_srli_epi32::<4>(c_1)),
            _mm256_and_si256(ab_1, _mm256_srli_epi32::<4>(d_1)),
        ),
    );

    a_1 = a_2;
    b_1 = b_2;
    c_1 = c_2;
    d_1 = d_2;
    let ab_1 = _mm256_xor_si256(a_1, b_1);
    c_2 = _mm256_xor_si256(
        c_2,
        _mm256_xor_si256(
            _mm256_and_si256(a_1, _mm256_srli_epi32::<8>(c_1)),
            _mm256_and_si256(b_1, _mm256_srli_epi32::<8>(d_1)),
        ),
    );
    d_2 = _mm256_xor_si256(
        d_2,
        _mm256_xor_si256(
            _mm256_and_si256(b_1, _mm256_srli_epi32::<8>(c_1)),
            _mm256_and_si256(ab_1, _mm256_srli_epi32::<8>(d_1)),
        ),
    );

    a_1 = _mm256_xor_si256(c_2, _mm256_srli_epi32::<1>(c_2));
    b_1 = _mm256_xor_si256(d_2, _mm256_srli_epi32::<1>(d_2));

    let mut i0 = _mm256_xor_si256(x, y);
    let mut i1 = _mm256_or_si256(b_1, _mm256_xor_si256(mask_ffff, _mm256_or_si256(i0, a_1)));

    let m0 = _mm256_set1_epi32(0x00FF_00FFu32 as i32);
    let m1 = _mm256_set1_epi32(0x0F0F_0F0Fu32 as i32);
    let m2 = _mm256_set1_epi32(0x3333_3333u32 as i32);
    let m3 = _mm256_set1_epi32(0x5555_5555u32 as i32);

    i0 = _mm256_and_si256(_mm256_or_si256(i0, _mm256_slli_epi32::<8>(i0)), m0);
    i0 = _mm256_and_si256(_mm256_or_si256(i0, _mm256_slli_epi32::<4>(i0)), m1);
    i0 = _mm256_and_si256(_mm256_or_si256(i0, _mm256_slli_epi32::<2>(i0)), m2);
    i0 = _mm256_and_si256(_mm256_or_si256(i0, _mm256_slli_epi32::<1>(i0)), m3);

    i1 = _mm256_and_si256(_mm256_or_si256(i1, _mm256_slli_epi32::<8>(i1)), m0);
    i1 = _mm256_and_si256(_mm256_or_si256(i1, _mm256_slli_epi32::<4>(i1)), m1);
    i1 = _mm256_and_si256(_mm256_or_si256(i1, _mm256_slli_epi32::<2>(i1)), m2);
    i1 = _mm256_and_si256(_mm256_or_si256(i1, _mm256_slli_epi32::<1>(i1)), m3);

    _mm256_or_si256(_mm256_slli_epi32::<1>(i1), i0)
}

// Taken from static_aabb2d_index under the mit/apache license
// https://github.com/jbuckmccready/static_aabb2d_index/blob/9e6add59d77b74d4de0ac32159db47fbcb3acc28/src/static_aabb2d_index.rs#L486C1-L544C2
#[inline]
fn hilbert(x: u32, y: u32) -> u32 {
    // Fast Hilbert curve algorithm by http://threadlocalmutex.com/
    // Ported from C++ https://github.com/rawrunprotected/hilbert_curves (public domain)
    let mut a_1 = x ^ y;
    let mut b_1 = 0xFFFF ^ a_1;
    let mut c_1 = 0xFFFF ^ (x | y);
    let mut d_1 = x & (y ^ 0xFFFF);

    let mut a_2 = a_1 | (b_1 >> 1);
    let mut b_2 = (a_1 >> 1) ^ a_1;
    let mut c_2 = ((c_1 >> 1) ^ (b_1 & (d_1 >> 1))) ^ c_1;
    let mut d_2 = ((a_1 & (c_1 >> 1)) ^ (d_1 >> 1)) ^ d_1;

    a_1 = a_2;
    b_1 = b_2;
    c_1 = c_2;
    d_1 = d_2;
    a_2 = (a_1 & (a_1 >> 2)) ^ (b_1 & (b_1 >> 2));
    b_2 = (a_1 & (b_1 >> 2)) ^ (b_1 & ((a_1 ^ b_1) >> 2));
    c_2 ^= (a_1 & (c_1 >> 2)) ^ (b_1 & (d_1 >> 2));
    d_2 ^= (b_1 & (c_1 >> 2)) ^ ((a_1 ^ b_1) & (d_1 >> 2));

    a_1 = a_2;
    b_1 = b_2;
    c_1 = c_2;
    d_1 = d_2;
    a_2 = (a_1 & (a_1 >> 4)) ^ (b_1 & (b_1 >> 4));
    b_2 = (a_1 & (b_1 >> 4)) ^ (b_1 & ((a_1 ^ b_1) >> 4));
    c_2 ^= (a_1 & (c_1 >> 4)) ^ (b_1 & (d_1 >> 4));
    d_2 ^= (b_1 & (c_1 >> 4)) ^ ((a_1 ^ b_1) & (d_1 >> 4));

    a_1 = a_2;
    b_1 = b_2;
    c_1 = c_2;
    d_1 = d_2;
    c_2 ^= (a_1 & (c_1 >> 8)) ^ (b_1 & (d_1 >> 8));
    d_2 ^= (b_1 & (c_1 >> 8)) ^ ((a_1 ^ b_1) & (d_1 >> 8));

    a_1 = c_2 ^ (c_2 >> 1);
    b_1 = d_2 ^ (d_2 >> 1);

    let mut i0 = x ^ y;
    let mut i1 = b_1 | (0xFFFF ^ (i0 | a_1));

    i0 = (i0 | (i0 << 8)) & 0x00FF_00FF;
    i0 = (i0 | (i0 << 4)) & 0x0F0F_0F0F;
    i0 = (i0 | (i0 << 2)) & 0x3333_3333;
    i0 = (i0 | (i0 << 1)) & 0x5555_5555;

    i1 = (i1 | (i1 << 8)) & 0x00FF_00FF;
    i1 = (i1 | (i1 << 4)) & 0x0F0F_0F0F;
    i1 = (i1 | (i1 << 2)) & 0x3333_3333;
    i1 = (i1 | (i1 << 1)) & 0x5555_5555;

    (i1 << 1) | i0
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;
    use crate::rtree::{RTreeBuilder, RTreeIndex};

    /// Reference implementation of the original upstream Hilbert key formula.
    fn reference_hilbert_values<N: IndexableNum>(
        params: &SortParams<N>,
        boxes: &[N],
    ) -> Vec<(u32, u32)> {
        let width = params.max_x - params.min_x;
        let height = params.max_y - params.min_y;
        let hilbert_max = ((1 << 16) - 1) as f64;
        let mut out = Vec::with_capacity(params.num_items);
        let mut pos = 0;
        for i in 0..params.num_items {
            let min_x = boxes[pos];
            pos += 1;
            let min_y = boxes[pos];
            pos += 1;
            let max_x = boxes[pos];
            pos += 1;
            let max_y = boxes[pos];
            pos += 1;

            let x = (hilbert_max
                * ((min_x + max_x).to_f64().unwrap() / 2. - params.min_x.to_f64().unwrap())
                / width.to_f64().unwrap())
            .floor() as u32;
            let y = (hilbert_max
                * ((min_y + max_y).to_f64().unwrap() / 2. - params.min_y.to_f64().unwrap())
                / height.to_f64().unwrap())
            .floor() as u32;

            out.push((hilbert(x, y), i as u32));
        }
        out
    }

    fn make_params<N: IndexableNum>(boxes: &[N], node_size: usize) -> SortParams<N> {
        let mut min_x = N::max_value();
        let mut min_y = N::max_value();
        let mut max_x = N::min_value();
        let mut max_y = N::min_value();
        for b in boxes.chunks_exact(4) {
            if b[0] < min_x {
                min_x = b[0];
            }
            if b[1] < min_y {
                min_y = b[1];
            }
            if b[2] > max_x {
                max_x = b[2];
            }
            if b[3] > max_y {
                max_y = b[3];
            }
        }
        SortParams {
            num_items: boxes.len() / 4,
            node_size,
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    fn assert_hilbert_values_match_reference<N: IndexableNum>(params: &SortParams<N>, boxes: &[N]) {
        let expected = reference_hilbert_values(params, boxes);
        let width = (params.max_x - params.min_x).to_f64().unwrap();
        let height = (params.max_y - params.min_y).to_f64().unwrap();
        let min_x = params.min_x.to_f64().unwrap();
        let min_y = params.min_y.to_f64().unwrap();

        let actual =
            compute_hilbert_values(boxes, params.num_items, min_x, min_y, width, height, None);
        assert_eq!(actual, expected, "dispatched hilbert values diverged");

        let mut counts = RadixCounts::new();
        let actual_counted = compute_hilbert_values(
            boxes,
            params.num_items,
            min_x,
            min_y,
            width,
            height,
            Some(&mut counts),
        );
        assert_eq!(actual_counted, expected, "counted hilbert values diverged");
        assert_eq!(
            counts.c0.iter().map(|&c| c as usize).sum::<usize>(),
            params.num_items
        );
        assert_eq!(
            counts.c1.iter().map(|&c| c as usize).sum::<usize>(),
            params.num_items
        );
        assert_eq!(
            counts.c2.iter().map(|&c| c as usize).sum::<usize>(),
            params.num_items
        );

        let portable = compute_hilbert_values_portable(
            boxes,
            params.num_items,
            min_x,
            min_y,
            width,
            height,
            None,
        );
        assert_eq!(portable, expected, "portable hilbert values diverged");
    }

    fn brute_force_search<N: IndexableNum>(
        boxes: &[[N; 4]],
        min_x: N,
        min_y: N,
        max_x: N,
        max_y: N,
    ) -> Vec<u32> {
        let mut results = Vec::new();
        for (i, &[bx0, by0, bx1, by1]) in boxes.iter().enumerate() {
            if max_x >= bx0 && max_y >= by0 && min_x <= bx1 && min_y <= by1 {
                results.push(i as u32);
            }
        }
        results
    }

    fn verify_rtree_query_parity<N: IndexableNum>(
        boxes: &[[N; 4]],
        node_size: u16,
        queries: &[[N; 4]],
    ) {
        let mut builder = RTreeBuilder::<N>::new_with_node_size(boxes.len() as u32, node_size);
        for &[min_x, min_y, max_x, max_y] in boxes {
            builder.add(min_x, min_y, max_x, max_y);
        }
        let tree = builder.finish::<HilbertSort>();
        assert_eq!(tree.num_items() as usize, boxes.len());

        for &[qx0, qy0, qx1, qy1] in queries {
            let mut actual = tree.search(qx0, qy0, qx1, qy1);
            let mut expected = brute_force_search(boxes, qx0, qy0, qx1, qy1);
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(
                actual, expected,
                "R-tree query parity mismatch for query [{qx0:?}, {qy0:?}, {qx1:?}, {qy1:?}]"
            );
        }
    }

    #[test]
    fn hilbert_values_match_reference_f64_and_f32_random() {
        let mut rng = StdRng::seed_from_u64(0x5EED_CAFE);
        for &n in &[0usize, 1, 7, 8, 9, 17, 511, 512, 513, 2051] {
            let mut boxes_f64 = Vec::with_capacity(n * 4);
            let mut boxes_f32 = Vec::with_capacity(n * 4);
            for _ in 0..n {
                let x: f64 = rng.random_range(-180.0..180.0);
                let y: f64 = rng.random_range(-90.0..90.0);
                let w: f64 = rng.random_range(0.0..1.5);
                let h: f64 = rng.random_range(0.0..1.5);
                boxes_f64.extend_from_slice(&[x, y, x + w, y + h]);
                boxes_f32.extend_from_slice(&[x as f32, y as f32, (x + w) as f32, (y + h) as f32]);
            }
            if n > 0 {
                let p64 = make_params(&boxes_f64, 16);
                assert_hilbert_values_match_reference(&p64, &boxes_f64);
                let p32 = make_params(&boxes_f32, 16);
                assert_hilbert_values_match_reference(&p32, &boxes_f32);
            }
        }
    }

    #[test]
    fn hilbert_values_match_reference_exact_grid_boundaries() {
        // Integer-spaced points where `hilbert_max * (mid - min) / width` hits exact integer
        // multiples (sensitive to reciprocal-multiplication ULP drift).
        let mut boxes_f64 = Vec::new();
        let mut boxes_f32 = Vec::new();
        for i in 0..100 {
            let v = i as f64;
            boxes_f64.extend_from_slice(&[v, v, v, v]);
            boxes_f32.extend_from_slice(&[v as f32, v as f32, v as f32, v as f32]);
        }
        let p64 = make_params(&boxes_f64, 16);
        assert_hilbert_values_match_reference(&p64, &boxes_f64);
        let p32 = make_params(&boxes_f32, 16);
        assert_hilbert_values_match_reference(&p32, &boxes_f32);
    }

    #[test]
    fn hilbert_values_match_reference_edge_cases() {
        // 1. Degenerate zero-width (vertical line)
        let zero_w: Vec<f64> = (0..600)
            .flat_map(|i| {
                let y = -50.0 + i as f64 * 0.25;
                [42.5, y, 42.5, y + 0.1]
            })
            .collect();
        assert_hilbert_values_match_reference(&make_params(&zero_w, 16), &zero_w);

        // 2. Degenerate zero-height (horizontal line)
        let zero_h: Vec<f64> = (0..600)
            .flat_map(|i| {
                let x = -100.0 + i as f64 * 0.5;
                [x, -7.25, x + 0.2, -7.25]
            })
            .collect();
        assert_hilbert_values_match_reference(&make_params(&zero_h, 16), &zero_h);

        // 3. Zero-width AND zero-height (all identical degenerate points)
        let all_same: Vec<f64> = (0..600).flat_map(|_| [-3.5, 9.25, -3.5, 9.25]).collect();
        assert_hilbert_values_match_reference(&make_params(&all_same, 16), &all_same);

        // 4. All negative coordinates + integer coordinate type
        let neg_i32: Vec<i32> = (0..600)
            .flat_map(|i| {
                let x = -10_000 + (i * 17) % 5000;
                let y = -20_000 + (i * 31) % 5000;
                [x, y, x + 5, y + 7]
            })
            .collect();
        assert_hilbert_values_match_reference(&make_params(&neg_i32, 16), &neg_i32);

        // 5. Out-of-bounds SortParams (triggers AVX2 > i32::MAX fallback) and NaN/Inf
        let oob_boxes: Vec<f64> = vec![
            0.0,
            0.0,
            1.0,
            1.0,
            1e12,
            1e12,
            1e12,
            1e12,
            -1e12,
            -1e12,
            -1e12,
            -1e12,
            f64::NAN,
            0.5,
            f64::NAN,
            0.5,
            f64::INFINITY,
            0.5,
            f64::INFINITY,
            0.5,
            f64::NEG_INFINITY,
            0.5,
            f64::NEG_INFINITY,
            0.5,
            0.25,
            0.75,
            0.25,
            0.75,
            0.5,
            0.5,
            0.5,
            0.5,
            0.9,
            0.1,
            0.9,
            0.1,
        ];
        let oob_params = SortParams {
            num_items: oob_boxes.len() / 4,
            node_size: 16,
            min_x: 0.0,
            min_y: 0.0,
            max_x: 1.0,
            max_y: 1.0,
        };
        assert_hilbert_values_match_reference(&oob_params, &oob_boxes);

        let oob_f32: Vec<f32> = oob_boxes.iter().map(|&v| v as f32).collect();
        let oob_params_f32 = SortParams {
            num_items: oob_f32.len() / 4,
            node_size: 16,
            min_x: 0.0f32,
            min_y: 0.0f32,
            max_x: 1.0f32,
            max_y: 1.0f32,
        };
        assert_hilbert_values_match_reference(&oob_params_f32, &oob_f32);
    }

    #[test]
    fn hilbert_sort_order_and_radix_parity() {
        let mut rng = StdRng::seed_from_u64(0x1234_5678);
        for &n in &[0usize, 1, 2, 16, 17, 511, 512, 513, 2000] {
            let mut boxes: Vec<f64> = Vec::with_capacity(n * 4);
            for _ in 0..n {
                // Deliberately create duplicates by rounding to 20 grid points.
                let x = (rng.random_range(0..20) as f64) * 5.0 - 50.0;
                let y = (rng.random_range(0..20) as f64) * 5.0 - 50.0;
                boxes.extend_from_slice(&[x, y, x + 1.0, y + 1.0]);
            }
            let mut params = if n == 0 {
                SortParams {
                    num_items: 0,
                    node_size: 16,
                    min_x: 0.0,
                    min_y: 0.0,
                    max_x: 0.0,
                    max_y: 0.0,
                }
            } else {
                make_params(&boxes, 16)
            };

            let mut expected_pairs = reference_hilbert_values(&params, &boxes);
            expected_pairs.sort_unstable();

            let orig_boxes = boxes.clone();
            let mut indices: Vec<u32> = (0..n as u32).collect();
            HilbertSort::sort(
                &mut params,
                &mut boxes,
                &mut MutableIndices::U32(&mut indices),
            );

            for (pos, &(_, orig_idx)) in expected_pairs.iter().enumerate() {
                assert_eq!(
                    indices[pos], orig_idx,
                    "order mismatch at pos {pos} for n={n}"
                );
                assert_eq!(
                    &boxes[pos * 4..pos * 4 + 4],
                    &orig_boxes[orig_idx as usize * 4..orig_idx as usize * 4 + 4],
                    "box mismatch at pos {pos} for n={n}"
                );
            }
        }
    }

    #[test]
    fn rtree_query_parity_edge_cases_and_large_n() {
        // Zero-width boxes
        let zero_w: Vec<[f64; 4]> = (0..700)
            .map(|i| [10.0, i as f64 - 350.0, 10.0, i as f64 - 349.5])
            .collect();
        verify_rtree_query_parity(
            &zero_w,
            16,
            &[
                [10.0, -50.0, 10.0, 50.0],
                [9.0, -500.0, 9.9, 500.0],
                [10.0, -400.0, 10.0, 400.0],
            ],
        );

        // Zero-height boxes
        let zero_h: Vec<[f64; 4]> = (0..700)
            .map(|i| [i as f64 - 350.0, -25.0, i as f64 - 349.5, -25.0])
            .collect();
        verify_rtree_query_parity(
            &zero_h,
            16,
            &[
                [-100.0, -25.0, 100.0, -25.0],
                [-100.0, -24.0, 100.0, 0.0],
                [-400.0, -26.0, 400.0, -24.0],
            ],
        );

        // All identical duplicate boxes
        let dups: Vec<[f64; 4]> = vec![[-5.0, -5.0, 5.0, 5.0]; 700];
        verify_rtree_query_parity(
            &dups,
            16,
            &[
                [-1.0, -1.0, 1.0, 1.0],
                [10.0, 10.0, 20.0, 20.0],
                [-5.0, -5.0, -5.0, -5.0],
            ],
        );

        // Negative coordinates with duplicate clusters
        let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF);
        let neg_boxes: Vec<[f64; 4]> = (0..2500)
            .map(|i| {
                if i % 5 == 0 {
                    [-500.0, -300.0, -499.0, -299.0]
                } else {
                    let x: f64 = rng.random_range(-1000.0..-10.0);
                    let y: f64 = rng.random_range(-1000.0..-10.0);
                    [x, y, x + 2.0, y + 2.0]
                }
            })
            .collect();
        verify_rtree_query_parity(
            &neg_boxes,
            16,
            &[
                [-510.0, -310.0, -490.0, -290.0],
                [-800.0, -800.0, -200.0, -200.0],
                [0.0, 0.0, 10.0, 10.0],
            ],
        );

        // Large N (> 65536 to exercise MutableIndices::U32) for f64 and f32
        let large_f64: Vec<[f64; 4]> = (0..70_000)
            .map(|_| {
                let x: f64 = rng.random_range(-180.0..180.0);
                let y: f64 = rng.random_range(-90.0..90.0);
                [x, y, x + 0.1, y + 0.1]
            })
            .collect();
        verify_rtree_query_parity(
            &large_f64,
            16,
            &[
                [-10.0, -10.0, 10.0, 10.0],
                [170.0, 80.0, 185.0, 95.0],
                [-180.0, -90.0, -175.0, -85.0],
            ],
        );

        let large_f32: Vec<[f32; 4]> = large_f64
            .iter()
            .map(|b| [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32])
            .collect();
        verify_rtree_query_parity(
            &large_f32,
            16,
            &[
                [-10.0f32, -10.0, 10.0, 10.0],
                [170.0, 80.0, 185.0, 95.0],
                [-180.0, -90.0, -175.0, -85.0],
            ],
        );
    }
}
