//! VeriTree Deterministic Histogram GBDT Trainer & Ring Buffer Population
//! Implements strict IEEE-754 deterministic split finding, Margin-Regularized Tie-Breaker,
//! and 128-byte cache-line ring buffer construction.

use std::mem;

pub const RING_BUFFER_K: usize = 4;

/// 128-byte cache-aligned node layout: packs exactly into two 64-byte L1 cache lines
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct SplitSensitivityRingBuffer {
    // Cache Line 0 (64 bytes): Top-4 candidate splits + slice statistics
    pub feature_idx: [u16; 4],     // 8B: Candidate feature indices f_1..f_4
    pub bin_idx: [u16; 4],         // 8B: Candidate threshold bins \tau_1..\tau_4
    pub g_left: [f32; 4],          // 16B: Left child gradient sums G_{L,1..4}
    pub h_left: [f32; 4],          // 16B: Left child Hessian sums H_{L,1..4}
    pub dg_slice: [f32; 2],        // 8B: Adjacent bin slice \Delta G_{slice} (left/right)
    pub dh_slice: [f32; 2],        // 8B: Adjacent bin slice \Delta H_{slice} (left/right)

    // Cache Line 1 (64 bytes): Parent totals, tail bounds & safe radius
    pub g_node: f32,               // 4B: Total node gradient G_v
    pub h_node: f32,               // 4B: Total node Hessian H_v
    pub phi_tail: f32,             // 4B: Interior uncached tail ceiling \Phi_{tail}
    pub h_min_tail: f32,           // 4B: Interior minimum Hessian across uncached bins
    pub w_max_tail: f32,           // 4B: Interior max |G_C|/(H_C+\lambda)
    pub g_max: f32,                // 4B: Max single-sample |g_i| in I_v
    pub h_max: f32,                // 4B: Max single-sample h_i in I_v
    pub safe_radius_m_star: u32,   // 4B: Pre-certified safe deletion radius m_v^*
    pub left_child_id: i32,        // 4B: Pointer/index to left subtree
    pub right_child_id: i32,       // 4B: Pointer/index to right subtree
    pub node_sample_count: u32,    // 4B: |I_v|
    pub phi_tail_edge: f32,        // 4B: Edge bucket (H_C < 0.1*H_v) tail ceiling
    pub h_min_tail_edge: f32,      // 4B: Edge bucket minimum Hessian
    pub w_max_tail_edge: f32,      // 4B: Edge bucket max |G_C|/(H_C+\lambda)
    pub reserved: [u8; 8],         // 8B: Padding to exact 128-byte boundary
}

// Compile-time assertion for 128-byte boundary and 64-byte alignment
const _: () = {
    assert!(mem::size_of::<SplitSensitivityRingBuffer>() == 128);
    assert!(mem::align_of::<SplitSensitivityRingBuffer>() == 64);
};

impl Default for SplitSensitivityRingBuffer {
    fn default() -> Self {
        Self {
            feature_idx: [0; 4],
            bin_idx: [0; 4],
            g_left: [0.0; 4],
            h_left: [0.0; 4],
            dg_slice: [0.0; 2],
            dh_slice: [0.0; 2],
            g_node: 0.0,
            h_node: 0.0,
            phi_tail: 0.0,
            h_min_tail: 1e6,
            w_max_tail: 0.0,
            g_max: 0.0,
            h_max: 0.0,
            safe_radius_m_star: 0,
            left_child_id: -1,
            right_child_id: -1,
            node_sample_count: 0,
            phi_tail_edge: 0.0,
            h_min_tail_edge: 1e6,
            w_max_tail_edge: 0.0,
            reserved: [0u8; 8],
        }
    }
}

/// GBDT Tree Hyperparameters & Execution Config
#[derive(Clone, Debug)]
pub struct TreeConfig {
    pub max_depth: usize,
    pub num_trees: usize,
    pub lambda_reg: f32,
    pub gamma: f32,
    pub eta: f32,
    pub tie_breaker_eps: f32,
    pub min_child_hessian: f32,
}

impl Default for TreeConfig {
    fn default() -> Self {
        Self {
            max_depth: 6,
            num_trees: 100,
            lambda_reg: 1.0,
            gamma: 0.0,
            eta: 0.1,
            tie_breaker_eps: 1e-5,
            min_child_hessian: 1e-3,
        }
    }
}

/// A binned dataset for histogram-based training
#[derive(Clone, Debug)]
pub struct BinnedDataset {
    pub num_samples: usize,
    pub num_features: usize,
    pub num_bins: usize,
    /// Row-major uint8_t matrix: shape [num_samples, num_features]
    pub data: Vec<u8>,
    pub gradients: Vec<f32>,
    pub hessians: Vec<f32>,
}

impl BinnedDataset {
    pub fn new(num_samples: usize, num_features: usize, num_bins: usize) -> Self {
        Self {
            num_samples,
            num_features,
            num_bins,
            data: vec![0u8; num_samples * num_features],
            gradients: vec![0.0f32; num_samples],
            hessians: vec![1.0f32; num_samples],
        }
    }

    #[inline(always)]
    pub fn get_bin(&self, sample_idx: usize, feature_idx: usize) -> u8 {
        self.data[sample_idx * self.num_features + feature_idx]
    }
}

/// Candidate split evaluated during histogram scan
#[derive(Clone, Copy, Debug)]
pub struct CandidateSplit {
    pub feature_idx: u16,
    pub bin_idx: u16,
    pub g_left: f32,
    pub h_left: f32,
    pub phi: f32,
    pub gain: f32,
}

/// Exact D x B histogram retained only at shallow depths d in {0, 1, 2} (7 nodes/tree)
#[derive(Clone, Debug)]
pub struct ShallowNodeHist {
    pub num_features: usize,
    pub num_bins: usize,
    pub hist_g: Vec<f32>,
    pub hist_h: Vec<f32>,
    pub hist_c: Vec<u32>,
}

impl ShallowNodeHist {
    /// Subtracts m_v deleted samples in O(m_v * D) and scans D x B in O(D * B)
    /// to return the exact post-deletion argmax (best_feat, best_bin) without scanning N surviving rows.
    pub fn exact_post_deletion_argmax(
        &self,
        del_rows: &[&[u8]],
        del_g: &[f32],
        del_h: &[f32],
        g_node_post: f32,
        h_node_post: f32,
        n_post: usize,
        downstream_dg: f32,
        config: &TreeConfig,
    ) -> Option<(u16, u16)> {
        let nf = self.num_features;
        let nb = self.num_bins;
        let mut hg = self.hist_g.clone();
        let mut hh = self.hist_h.clone();
        let mut hc = self.hist_c.clone();

        for (idx, row) in del_rows.iter().enumerate() {
            let g = del_g[idx];
            let h = del_h[idx];
            for f in 0..nf {
                let bin = row[f] as usize;
                let off = f * nb + bin;
                hg[off] -= g;
                hh[off] -= h;
                hc[off] = hc[off].saturating_sub(1);
            }
        }

        let min_leaf_cnt: u32 = if n_post >= 40 { 20 } else { 1 };
        let eff_min_h = if n_post >= 200 {
            config.min_child_hessian.max(0.01 * h_node_post)
        } else {
            config.min_child_hessian
        };

        let g_tot = g_node_post + downstream_dg;
        let mut best_gain = 0.0f32;
        let mut best: Option<(u16, u16)> = None;
        let parent_psi = (g_tot * g_tot) / (h_node_post + config.lambda_reg);

        for f in 0..nf {
            let mut g_left = 0.0f32;
            let mut h_left = 0.0f32;
            let mut c_left = 0u32;
            let base = f * nb;
            for b in 0..(nb - 1) {
                g_left += hg[base + b];
                h_left += hh[base + b];
                c_left += hc[base + b];
                let c_right = (n_post as u32).saturating_sub(c_left);
                if c_left < min_leaf_cnt || c_right < min_leaf_cnt {
                    continue;
                }
                let h_right = h_node_post - h_left;
                if h_left < eff_min_h || h_right < eff_min_h {
                    continue;
                }
                let g_right = g_tot - g_left;
                let phi = (g_left * g_left) / (h_left + config.lambda_reg)
                    + (g_right * g_right) / (h_right + config.lambda_reg);
                let gain = 0.5 * phi - 0.5 * parent_psi - config.gamma;
                if gain > best_gain {
                    best_gain = gain;
                    best = Some((f as u16, b as u16));
                }
            }
        }
        best
    }
}

/// A trained decision tree storing nodes in cache-aligned array format
#[derive(Clone, Debug)]
pub struct DecisionTree {
    pub nodes: Vec<SplitSensitivityRingBuffer>,
    pub shallow_hists: [Option<ShallowNodeHist>; 7],
    pub leaf_weights: Vec<f32>,
    pub leaf_gradients: Vec<f32>,
    pub leaf_hessians: Vec<f32>,
    pub max_depth: usize,
}

impl DecisionTree {
    pub fn new(max_depth: usize) -> Self {
        let max_internal_nodes = (1 << max_depth) - 1;
        let num_leaves = 1 << max_depth;
        Self {
            nodes: vec![SplitSensitivityRingBuffer::default(); max_internal_nodes],
            shallow_hists: [None, None, None, None, None, None, None],
            leaf_weights: vec![0.0; num_leaves],
            leaf_gradients: vec![0.0; num_leaves],
            leaf_hessians: vec![0.0; num_leaves],
            max_depth,
        }
    }

    /// Evaluates tree prediction for a single sample
    pub fn predict(&self, sample: &[u8]) -> f32 {
        let mut node_idx = 0;
        for _ in 0..self.max_depth {
            let node = &self.nodes[node_idx];
            let f = node.feature_idx[0] as usize;
            let tau = node.bin_idx[0] as u8;
            if sample[f] <= tau {
                let next = node.left_child_id;
                if next < 0 {
                    let leaf_id = (-next - 1) as usize;
                    return self.leaf_weights[leaf_id];
                }
                node_idx = next as usize;
            } else {
                let next = node.right_child_id;
                if next < 0 {
                    let leaf_id = (-next - 1) as usize;
                    return self.leaf_weights[leaf_id];
                }
                node_idx = next as usize;
            }
        }
        0.0
    }

    /// Returns the leaf id a sample routes to, for Copy-on-Write shadow evaluation.
    /// Traverses the tree using feature/bin splits; returns the leaf index.
    pub fn leaf_id_for_sample(&self, sample: &[u8]) -> usize {
        let mut node_idx = 0;
        for _ in 0..self.max_depth {
            let node = &self.nodes[node_idx];
            let f = node.feature_idx[0] as usize;
            let tau = node.bin_idx[0] as u8;
            if sample[f] <= tau {
                let next = node.left_child_id;
                if next < 0 {
                    return (-next - 1) as usize;
                }
                node_idx = next as usize;
            } else {
                let next = node.right_child_id;
                if next < 0 {
                    return (-next - 1) as usize;
                }
                node_idx = next as usize;
            }
        }
        0
    }
}

/// Helper: regularized split score psi(G, H) = G^2 / (H + lambda)
#[inline(always)]
pub fn psi(g: f32, h: f32, lambda_reg: f32) -> f32 {
    (g * g) / (h + lambda_reg)
}

/// Margin-Regularized Split Tie-Breaker (Layer 3 Defense):
/// If two candidate splits have gain within eps_tie, select the one
/// with the larger second-order Hessian stability: (H_L * H_R) / H_v.
#[inline]
pub fn margin_regularized_tie_breaker(
    gain_a: f32,
    gain_b: f32,
    hl_a: f32,
    hr_a: f32,
    hl_b: f32,
    hr_b: f32,
    h_v: f32,
    eps_tie: f32,
) -> bool {
    let diff = (gain_a - gain_b).abs();
    if diff <= eps_tie && h_v > 0.0 {
        let stability_a = (hl_a * hr_a) / h_v;
        let stability_b = (hl_b * hr_b) / h_v;
        stability_a >= stability_b
    } else {
        gain_a >= gain_b
    }
}

/// Deterministic Histogram GBDT Trainer
pub struct HistogramTrainer {
    pub config: TreeConfig,
}

impl HistogramTrainer {
    pub fn new(config: TreeConfig) -> Self {
        Self { config }
    }

    /// Train a single deterministic tree on sample subset
    pub fn train_tree(
        &self,
        dataset: &BinnedDataset,
        sample_indices: &[usize],
        routing_index: &mut crate::inverted_index::InvertedLeafRoutingIndex,
        tree_idx: usize,
    ) -> DecisionTree {
        let mut tree = DecisionTree::new(self.config.max_depth);
        let mut next_leaf_id = 0usize;

        self.build_subtree(
            dataset,
            sample_indices,
            0,
            0,
            &mut tree,
            &mut next_leaf_id,
            routing_index,
            tree_idx,
            false,
        );

        tree
    }

    /// Train a raw fallback subtree without building certificates or shallow histograms
    pub fn train_subtree_fast(
        &self,
        dataset: &BinnedDataset,
        sample_indices: &[usize],
        routing_index: &mut crate::inverted_index::InvertedLeafRoutingIndex,
        tree_idx: usize,
    ) -> DecisionTree {
        let mut tree = DecisionTree::new(self.config.max_depth);
        let mut next_leaf_id = 0usize;

        self.build_subtree(
            dataset,
            sample_indices,
            0,
            0,
            &mut tree,
            &mut next_leaf_id,
            routing_index,
            tree_idx,
            true,
        );

        tree
    }

    fn build_subtree(
        &self,
        dataset: &BinnedDataset,
        sample_indices: &[usize],
        node_idx: usize,
        depth: usize,
        tree: &mut DecisionTree,
        next_leaf_id: &mut usize,
        routing_index: &mut crate::inverted_index::InvertedLeafRoutingIndex,
        tree_idx: usize,
        skip_certs: bool,
    ) {
        let num_samples = sample_indices.len();
        if num_samples == 0 {
            return;
        }

        // Node totals and envelopes
        let mut g_node = 0.0f32;
        let mut h_node = 0.0f32;
        let mut g_max = 0.0f32;
        let mut h_max = 0.0f32;

        for &i in sample_indices {
            let g = dataset.gradients[i];
            let h = dataset.hessians[i];
            g_node += g;
            h_node += h;
            let abs_g = g.abs();
            if abs_g > g_max {
                g_max = abs_g;
            }
            if h > h_max {
                h_max = h;
            }
        }

        // Terminal condition: max depth reached
        if depth >= self.config.max_depth {
            let leaf_id = *next_leaf_id;
            *next_leaf_id += 1;

            let weight = -g_node / (h_node + self.config.lambda_reg);
            tree.leaf_weights[leaf_id] = weight;
            tree.leaf_gradients[leaf_id] = g_node;
            tree.leaf_hessians[leaf_id] = h_node;

            // Route all samples to this terminal leaf
            for &i in sample_indices {
                routing_index.set_leaf(i, tree_idx, leaf_id as u8);
            }
            return;
        }

        // Build flat 2D histogram across features and bins (3 allocations instead of 3 * D)
        let num_feats = dataset.num_features;
        let num_bins = dataset.num_bins;
        let total_bins = num_feats * num_bins;
        let mut hist_g = vec![0.0f32; total_bins];
        let mut hist_h = vec![0.0f32; total_bins];
        let mut hist_c = vec![0u32; total_bins];

        for &i in sample_indices {
            let g = dataset.gradients[i];
            let h = dataset.hessians[i];
            let base = i * num_feats;
            for f in 0..num_feats {
                let bin = dataset.data[base + f] as usize;
                let off = f * num_bins + bin;
                hist_g[off] += g;
                hist_h[off] += h;
                hist_c[off] += 1;
            }
        }

        // LightGBM-standard min_data_in_leaf = 20 (for nodes >= 40 samples) + proportional min_child_hessian
        let min_leaf_cnt: u32 = if num_samples >= 40 { 20 } else { 1 };
        let eff_min_h = if num_samples >= 200 {
            self.config.min_child_hessian.max(0.01 * h_node)
        } else {
            self.config.min_child_hessian
        };

        let eps_tie = self.config.tie_breaker_eps.max(1e-7);
        let cmp_cand = |a: &CandidateSplit, b: &CandidateSplit| {
            let bucket_a = (a.gain / eps_tie).floor() as i64;
            let bucket_b = (b.gain / eps_tie).floor() as i64;

            bucket_b.cmp(&bucket_a)
                .then_with(|| {
                    if h_node > 0.0 {
                        let hr_a = h_node - a.h_left;
                        let hr_b = h_node - b.h_left;
                        let stab_a = (a.h_left * hr_a) / h_node;
                        let stab_b = (b.h_left * hr_b) / h_node;
                        stab_b.total_cmp(&stab_a)
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| b.gain.total_cmp(&a.gain))
                .then_with(|| a.feature_idx.cmp(&b.feature_idx))
                .then_with(|| a.bin_idx.cmp(&b.bin_idx))
        };

        // Scan candidate splits across all (features x bins)
        let mut all_candidates: Vec<CandidateSplit> = if skip_certs {
            Vec::new()
        } else {
            Vec::with_capacity(total_bins)
        };
        let mut best_fast: Option<CandidateSplit> = None;
        let base_phi = 0.5 * psi(g_node, h_node, self.config.lambda_reg);

        for f in 0..num_feats {
            let f_off = f * num_bins;
            let mut g_left = 0.0f32;
            let mut h_left = 0.0f32;
            let mut c_left = 0u32;

            for b in 0..(num_bins - 1) {
                let off = f_off + b;
                let cb = hist_c[off];
                if cb == 0 {
                    continue;
                }
                g_left += hist_g[off];
                h_left += hist_h[off];
                c_left += cb;

                let c_right = (num_samples as u32) - c_left;
                if c_left < min_leaf_cnt || c_right < min_leaf_cnt {
                    continue;
                }

                let g_right = g_node - g_left;
                let h_right = h_node - h_left;

                if h_left < eff_min_h || h_right < eff_min_h {
                    continue;
                }

                let phi = psi(g_left, h_left, self.config.lambda_reg)
                    + psi(g_right, h_right, self.config.lambda_reg);
                let gain = 0.5 * phi - base_phi - self.config.gamma;

                if gain > 0.0 {
                    let cand = CandidateSplit {
                        feature_idx: f as u16,
                        bin_idx: b as u16,
                        g_left,
                        h_left,
                        phi,
                        gain,
                    };
                    if skip_certs {
                        match best_fast {
                            None => best_fast = Some(cand),
                            Some(ref cur_best) => {
                                if cmp_cand(&cand, cur_best) == std::cmp::Ordering::Less {
                                    best_fast = Some(cand);
                                }
                            }
                        }
                    } else {
                        all_candidates.push(cand);
                    }
                }
            }
        }
        if skip_certs {
            if let Some(best) = best_fast {
                all_candidates.push(best);
            }
        }

        // If no valid split found, turn node into leaf
        if all_candidates.is_empty() {
            let leaf_id = *next_leaf_id;
            *next_leaf_id += 1;

            let weight = -g_node / (h_node + self.config.lambda_reg);
            tree.leaf_weights[leaf_id] = weight;
            tree.leaf_gradients[leaf_id] = g_node;
            tree.leaf_hessians[leaf_id] = h_node;

            for &i in sample_indices {
                routing_index.set_leaf(i, tree_idx, leaf_id as u8);
            }
            return;
        }

        if !skip_certs {
            if all_candidates.len() > 5 {
                all_candidates.select_nth_unstable_by(4, cmp_cand);
                all_candidates[..4].sort_by(cmp_cand);
            } else {
                all_candidates.sort_by(cmp_cand);
            }
        }

        // Pack top-4 candidates into Ring Buffer
        let mut node = SplitSensitivityRingBuffer::default();
        node.g_node = g_node;
        node.h_node = h_node;
        node.g_max = g_max;
        node.h_max = h_max;
        node.node_sample_count = num_samples as u32;

        let k = if skip_certs { 1 } else { std::cmp::min(RING_BUFFER_K, all_candidates.len()) };
        for r in 0..k {
            let cand = &all_candidates[r];
            node.feature_idx[r] = cand.feature_idx;
            node.bin_idx[r] = cand.bin_idx;
            node.g_left[r] = cand.g_left;
            node.h_left[r] = cand.h_left;
        }

        // 2-bucket normalized tail envelope across all splits outside top-k:
        //   Interior bucket: min(H_L, H_R) >= 0.1 * H_node
        //   Edge bucket:     min(H_L, H_R) <  0.1 * H_node
        let h_mid = 0.1f32 * h_node;
        let lam = self.config.lambda_reg;
        let mut phi_tail_int = 0.0f32;
        let mut h_min_tail_int = 1e6f32;
        let mut w_max_tail_int = 0.0f32;
        let mut phi_tail_edge = 0.0f32;
        let mut h_min_tail_edge = 1e6f32;
        let mut w_max_tail_edge = 0.0f32;

        if !skip_certs && all_candidates.len() > k {
            for cand in &all_candidates[k..] {
                let h_r = h_node - cand.h_left;
                let min_h = cand.h_left.min(h_r);
                let g_r = g_node - cand.g_left;
                let w_l = cand.g_left.abs() / (cand.h_left + lam);
                let w_r = g_r.abs() / (h_r + lam);
                let w_cand = w_l.max(w_r);

                if min_h >= h_mid {
                    if cand.phi > phi_tail_int {
                        phi_tail_int = cand.phi;
                    }
                    if min_h < h_min_tail_int {
                        h_min_tail_int = min_h;
                    }
                    if w_cand > w_max_tail_int {
                        w_max_tail_int = w_cand;
                    }
                } else {
                    if cand.phi > phi_tail_edge {
                        phi_tail_edge = cand.phi;
                    }
                    if min_h < h_min_tail_edge {
                        h_min_tail_edge = min_h;
                    }
                    if w_cand > w_max_tail_edge {
                        w_max_tail_edge = w_cand;
                    }
                }
            }
        }
        node.phi_tail = phi_tail_int;
        node.h_min_tail = h_min_tail_int;
        node.w_max_tail = w_max_tail_int;
        node.phi_tail_edge = phi_tail_edge;
        node.h_min_tail_edge = h_min_tail_edge;
        node.w_max_tail_edge = w_max_tail_edge;
        let phi_tail = phi_tail_int.max(phi_tail_edge);

        // Compute certified safe deletion radius m_v^*
        let best_phi = all_candidates[0].phi;
        let runner_up_phi = if all_candidates.len() > 1 {
            all_candidates[1].phi
        } else {
            phi_tail
        };
        let delta_12 = (best_phi - runner_up_phi).max(0.0);

        // Gradient norms:
        let s1 = &all_candidates[0];
        let h1_r = h_node - s1.h_left;
        let lambda = self.config.lambda_reg;
        let grad_g1 = (2.0 * s1.g_left.abs() / (s1.h_left + lambda))
            .max(2.0 * (g_node - s1.g_left).abs() / (h1_r + lambda));
        let grad_h1 = (s1.g_left * s1.g_left / ((s1.h_left + lambda) * (s1.h_left + lambda)))
            .max((g_node - s1.g_left) * (g_node - s1.g_left) / ((h1_r + lambda) * (h1_r + lambda)));

        let mut grad_g_sum = grad_g1;
        let mut grad_h_max = grad_h1;

        if all_candidates.len() > 1 {
            let s2 = &all_candidates[1];
            let h2_r = h_node - s2.h_left;
            let grad_g2 = (2.0 * s2.g_left.abs() / (s2.h_left + lambda))
                .max(2.0 * (g_node - s2.g_left).abs() / (h2_r + lambda));
            let grad_h2 = (s2.g_left * s2.g_left / ((s2.h_left + lambda) * (s2.h_left + lambda)))
                .max((g_node - s2.g_left) * (g_node - s2.g_left) / ((h2_r + lambda) * (h2_r + lambda)));
            grad_g_sum += grad_g2;
            if grad_h2 > grad_h_max {
                grad_h_max = grad_h2;
            }
        }

        let denom = 2.0 * g_max * grad_g_sum + h_max * grad_h_max;
        if denom > 0.0 {
            node.safe_radius_m_star = (delta_12 / denom).floor() as u32;
        } else {
            node.safe_radius_m_star = 0;
        }

        // Cache adjacent bin slice statistics for homotopy splicing
        let f_winner = all_candidates[0].feature_idx as usize;
        let tau_winner = all_candidates[0].bin_idx as usize;
        node.dg_slice[0] = hist_g[f_winner * num_bins + tau_winner];
        node.dh_slice[0] = hist_h[f_winner * num_bins + tau_winner];
        if tau_winner + 1 < num_bins {
            node.dg_slice[1] = hist_g[f_winner * num_bins + tau_winner + 1];
            node.dh_slice[1] = hist_h[f_winner * num_bins + tau_winner + 1];
        }

        // Retain exact D x B histograms at shallow depths d in {0, 1, 2} (node_idx < 7) when D <= 256
        if !skip_certs && node_idx < 7 && num_feats <= 256 {
            tree.shallow_hists[node_idx] = Some(ShallowNodeHist {
                num_features: num_feats,
                num_bins,
                hist_g,
                hist_h,
                hist_c,
            });
        }

        // Partition samples into left and right children
        let best_feat = all_candidates[0].feature_idx as usize;
        let best_bin = all_candidates[0].bin_idx as u8;

        let mut left_samples = Vec::with_capacity(num_samples / 2);
        let mut right_samples = Vec::with_capacity(num_samples / 2);

        for &i in sample_indices {
            let bin = dataset.data[i * num_feats + best_feat];
            if bin <= best_bin {
                left_samples.push(i);
            } else {
                right_samples.push(i);
            }
        }

        // Child indices in complete binary tree
        let left_child_idx = 2 * node_idx + 1;
        let right_child_idx = 2 * node_idx + 2;

        let is_next_level_leaf = depth + 1 >= self.config.max_depth;
        if is_next_level_leaf {
            let left_leaf = *next_leaf_id;
            let right_leaf = *next_leaf_id + 1;
            node.left_child_id = -(left_leaf as i32) - 1;
            node.right_child_id = -(right_leaf as i32) - 1;
        } else {
            node.left_child_id = left_child_idx as i32;
            node.right_child_id = right_child_idx as i32;
        }

        tree.nodes[node_idx] = node;

        // Recurse left
        self.build_subtree(
            dataset,
            &left_samples,
            left_child_idx,
            depth + 1,
            tree,
            next_leaf_id,
            routing_index,
            tree_idx,
            skip_certs,
        );

        // Recurse right
        self.build_subtree(
            dataset,
            &right_samples,
            right_child_idx,
            depth + 1,
            tree,
            next_leaf_id,
            routing_index,
            tree_idx,
            skip_certs,
        );
    }
}
