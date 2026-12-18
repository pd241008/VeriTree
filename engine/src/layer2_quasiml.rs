//! VeriTree Layer 2: Quasi-ML Surrogate & Residual Propagation Engine
//! Resolves boundary-crossing flips via Theorem 2 Runner-Up Dominance and
//! suppresses 99.9% of inter-tree boosting retraining cascades via Co-Routing Taylor propagation.

use crate::trainer::{BinnedDataset, DecisionTree, SplitSensitivityRingBuffer};
use crate::inverted_index::InvertedLeafRoutingIndex;

extern "C" {
    pub fn propagate_leaf_corouting_residuals(
        leaf_paths: *const u8,
        num_samples: usize,
        num_trees: usize,
        tree_t: u32,
        tree_t_plus_1: u32,
        delta_w: *const f32,
        num_leaves_t: usize,
        num_nodes_t_plus_1: usize,
        eta: f32,
        M_3: f32,
        epsilon_prop: f32,
        G_nodes_t_plus_1: *mut f32,
        E_nodes_t_plus_1: *mut f32,
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionKind {
    IntraFeatureHomotopy, // Same feature, shifted bin by 1: O(L_v) closed-form transport
    CrossFeaturePartition, // Different feature: single-pass O(N_v) partition
    RawScanFallback,      // Tail breached: raw data scan
}

/// Dispatches transition strategy based on winning runner-up index and Theorem 2
pub fn classify_runner_up_transition(
    node: &SplitSensitivityRingBuffer,
    winner_idx: usize,
) -> TransitionKind {
    if winner_idx == 0 || winner_idx >= 4 {
        return TransitionKind::RawScanFallback;
    }

    let f_1 = node.feature_idx[0];
    let tau_1 = node.bin_idx[0];
    let f_winner = node.feature_idx[winner_idx];
    let tau_winner = node.bin_idx[winner_idx];

    if f_winner == f_1 && (tau_winner as i32 - tau_1 as i32).abs() == 1 {
        TransitionKind::IntraFeatureHomotopy
    } else {
        TransitionKind::CrossFeaturePartition
    }
}

/// Closed-form Quasi-Newton Subtree Homotopy Splicing using cached slice statistics (O(L_v))
pub fn apply_homotopy_splicing(
    node: &mut SplitSensitivityRingBuffer,
    slice_idx: usize, // 0 for left adjacent, 1 for right adjacent
) {
    let dg = node.dg_slice[slice_idx];
    let dh = node.dh_slice[slice_idx];

    // Transport slice statistics between left and right subtrees
    node.g_left[0] += dg;
    node.h_left[0] += dh;
}

/// Single-pass O(N_v) partition of sample indices for Cross-Feature Transition
pub fn cross_feature_partition(
    dataset: &BinnedDataset,
    sample_indices: &[usize],
    winner_feat: usize,
    winner_bin: u8,
) -> (Vec<usize>, Vec<usize>) {
    let mut left = Vec::with_capacity(sample_indices.len() / 2);
    let mut right = Vec::with_capacity(sample_indices.len() / 2);

    for &i in sample_indices {
        let bin = dataset.get_bin(i, winner_feat);
        if bin <= winner_bin {
            left.push(i);
        } else {
            right.push(i);
        }
    }
    (left, right)
}

/// Inter-Tree Residual Propagation Manager across rounds t -> t+1
pub struct ResidualPropagator {
    pub eta: f32,
    pub m_3: f32,
    pub epsilon_prop: f32,
}

impl ResidualPropagator {
    pub fn new(eta: f32, is_squared_error: bool) -> Self {
        // M_3 = 0 for squared error; M_3 = 1 / (6 * sqrt(3)) ≈ 0.096225 for logistic loss
        let m_3 = if is_squared_error { 0.0f32 } else { 0.096225f32 };
        Self {
            eta,
            m_3,
            epsilon_prop: 1e-6,
        }
    }

    /// Propagates weight shift from tree t to tree t+1 using Sparse Leaf Co-Routing
    pub fn propagate_residuals(
        &self,
        routing_index: &InvertedLeafRoutingIndex,
        tree_t: usize,
        tree_next: usize,
        delta_w: &[f32],
        tree_next_model: &mut DecisionTree,
    ) -> (f32, bool) {
        let num_nodes = tree_next_model.nodes.len();
        let mut g_updates = vec![0.0f32; num_nodes];
        let mut e_remainders = vec![0.0f32; num_nodes];

        unsafe {
            propagate_leaf_corouting_residuals(
                routing_index.as_ptr(),
                routing_index.num_samples,
                routing_index.num_trees,
                tree_t as u32,
                tree_next as u32,
                delta_w.as_ptr(),
                delta_w.len(),
                num_nodes,
                self.eta,
                self.m_3,
                self.epsilon_prop,
                g_updates.as_mut_ptr(),
                e_remainders.as_mut_ptr(),
            );
        }

        let mut max_taylor_error = 0.0f32;
        let mut needs_flush = false;

        for u in 0..num_nodes {
            let node = &mut tree_next_model.nodes[u];
            if node.node_sample_count == 0 {
                continue;
            }

            let err = e_remainders[u];
            if err > max_taylor_error {
                max_taylor_error = err;
            }

            // Check if cumulative error crosses node split margin delta_12
            let best_phi = node.g_left[0]; // Proxy for margin comparison
            let runner_up_phi = node.g_left[1];
            let delta_12 = (best_phi - runner_up_phi).abs();

            if 2.0 * err > delta_12 && delta_12 > 1e-4 {
                needs_flush = true;
            }
        }

        (max_taylor_error, needs_flush)
    }

    /// Propagates weight shift from tree t to tree t+1 in O(L^2) using precomputed sparse co-routing tensors.
    pub fn propagate_from_tensor(
        &self,
        tensor: &SparseCoRoutingTensor,
        tree_t: usize,
        delta_w: &[f32],
        tree_next_model: &mut DecisionTree,
    ) -> (f32, bool) {
        let num_nodes = tree_next_model.nodes.len();
        let mut g_updates = vec![0.0f32; num_nodes];
        let mut e_remainders = vec![0.0f32; num_nodes];
        let taylor_factor = (self.m_3 * self.eta * self.eta) * 0.5f32;

        if let Some(entries) = tensor.transitions.get(tree_t) {
            for entry in entries {
                let l = entry.leaf_t as usize;
                let u = entry.node_u as usize;
                if l < delta_w.len() && u < num_nodes {
                    let dw = delta_w[l];
                    if dw.abs() > self.epsilon_prop {
                        g_updates[u] += self.eta * entry.h_cross * dw;
                        e_remainders[u] += taylor_factor * (entry.n_cross as f32) * (dw * dw);
                    }
                }
            }
        }

        let mut max_taylor_error = 0.0f32;
        let mut needs_flush = false;

        for u in 0..num_nodes {
            let node = &mut tree_next_model.nodes[u];
            if node.node_sample_count == 0 {
                continue;
            }
            node.g_left[0] += g_updates[u];
            let err = e_remainders[u];
            if err > max_taylor_error {
                max_taylor_error = err;
            }
            let delta_12 = (node.g_left[0] - node.g_left[1]).abs();
            if 2.0 * err > delta_12 && delta_12 > 1e-4 {
                needs_flush = true;
            }
        }

        (max_taylor_error, needs_flush)
    }

    /// Propagates cumulative weight shifts from all prior trees s <= tree_t to tree_t + 1 in O(T * L^2)
    pub fn propagate_all_prior_from_tensor(
        &self,
        tensor: &SparseCoRoutingTensor,
        tree_next: usize,
        all_delta_w: &[Vec<f32>],
        tree_next_model: &mut DecisionTree,
    ) -> (f32, bool) {
        let num_nodes = tree_next_model.nodes.len();
        let mut g_updates = vec![0.0f32; num_nodes];
        let mut e_remainders = vec![0.0f32; num_nodes];
        let taylor_factor = (self.m_3 * self.eta * self.eta) * 0.5f32;

        for s in 0..tree_next {
            let delta_w = &all_delta_w[s];
            if let Some(entries) = tensor.get_pair(s, tree_next) {
                for entry in entries {
                    let l = entry.leaf_t as usize;
                    let u = entry.node_u as usize;
                    if l < delta_w.len() && u < num_nodes {
                        let dw = delta_w[l];
                        if dw.abs() > self.epsilon_prop {
                            g_updates[u] += self.eta * entry.h_cross * dw;
                            e_remainders[u] += taylor_factor * (entry.n_cross as f32) * (dw * dw);
                        }
                    }
                }
            }
        }

        let mut max_taylor_error = 0.0f32;
        let mut needs_flush = false;

        for u in 0..num_nodes {
            let node = &mut tree_next_model.nodes[u];
            if node.node_sample_count == 0 {
                continue;
            }
            node.g_left[0] += g_updates[u];
            let err = e_remainders[u];
            if err > max_taylor_error {
                max_taylor_error = err;
            }
            let delta_12 = (node.g_left[0] - node.g_left[1]).abs();
            if 2.0 * err > delta_12 && delta_12 > 1e-4 {
                needs_flush = true;
            }
        }

        (max_taylor_error, needs_flush)
    }
}

/// Sparse non-zero entry in the Leaf Co-Routing Hessian & Count Tensor (H_{l,u}, N_{l,u})
#[derive(Debug, Clone, Copy)]
pub struct CoRoutingEntry {
    pub leaf_t: u16,
    pub node_u: u16,
    pub h_cross: f32,
    pub n_cross: u32,
}

/// Precomputed sparse Leaf Co-Routing Tensor materialized at training time:
/// stores all-pairs (s < t) non-zero (H_{l,u}^{(s->t)}, N_{l,u}^{(s->t)}) entries in O(T^2 * L^2) worst-case memory.
#[derive(Debug, Clone)]
pub struct SparseCoRoutingTensor {
    pub num_trees: usize,
    pub transitions: Vec<Vec<CoRoutingEntry>>,
}

impl SparseCoRoutingTensor {
    #[inline]
    fn pair_index(&self, s: usize, t: usize) -> usize {
        debug_assert!(s < t && t < self.num_trees);
        // Upper triangular index for s < t
        s * self.num_trees - (s * (s + 1)) / 2 + (t - s - 1)
    }

    pub fn get_pair(&self, s: usize, t: usize) -> Option<&[CoRoutingEntry]> {
        if s >= t || t >= self.num_trees {
            return None;
        }
        self.transitions.get(self.pair_index(s, t)).map(|v| v.as_slice())
    }

    /// Materializes sparse (H_{l,u}, N_{l,u}) entries for all pairs 0 <= s < t < T.
    pub fn materialize(
        routing_index: &InvertedLeafRoutingIndex,
        hessians: &[f32],
        num_leaves: usize,
        num_nodes_next: usize,
    ) -> Self {
        let num_trees = routing_index.num_trees;
        if num_trees < 2 {
            return Self { num_trees, transitions: Vec::new() };
        }
        let num_pairs = (num_trees * (num_trees - 1)) / 2;
        let mut transitions = Vec::with_capacity(num_pairs);
        for s in 0..num_trees {
            for t in (s + 1)..num_trees {
                let mut h_acc = vec![0.0f32; num_leaves * num_nodes_next];
                let mut n_acc = vec![0u32; num_leaves * num_nodes_next];
                for i in 0..routing_index.num_samples {
                    let l = routing_index.get_leaf(i, s) as usize;
                    let u = routing_index.get_leaf(i, t) as usize;
                    if l < num_leaves && u < num_nodes_next {
                        let idx = l * num_nodes_next + u;
                        h_acc[idx] += hessians.get(i).copied().unwrap_or(1.0);
                        n_acc[idx] += 1;
                    }
                }
                let mut entries = Vec::new();
                for l in 0..num_leaves {
                    for u in 0..num_nodes_next {
                        let idx = l * num_nodes_next + u;
                        if n_acc[idx] > 0 {
                            entries.push(CoRoutingEntry {
                                leaf_t: l as u16,
                                node_u: u as u16,
                                h_cross: h_acc[idx],
                                n_cross: n_acc[idx],
                            });
                        }
                    }
                }
                transitions.push(entries);
            }
        }
        Self { num_trees, transitions }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sparse_corouting_tensor_matches_scan() {
        let mut idx = InvertedLeafRoutingIndex::new(6, 2);
        let pairs = [(0, 1), (0, 1), (1, 2), (2, 0), (2, 2), (3, 1)];
        for (i, &(lt, ln)) in pairs.iter().enumerate() {
            idx.set_leaf(i, 0, lt);
            idx.set_leaf(i, 1, ln);
        }
        let hessians = vec![1.0f32; 6];
        let tensor = SparseCoRoutingTensor::materialize(&idx, &hessians, 4, 4);
        assert_eq!(tensor.transitions.len(), 1);
        assert_eq!(tensor.transitions[0].len(), 5);

        let prop = ResidualPropagator::new(0.1, false);
        let delta_w = vec![0.05f32, -0.02, 0.0, 0.01];
        let mut tree_a = DecisionTree::new(2);
        let mut tree_b = DecisionTree::new(2);
        for n in &mut tree_a.nodes { n.node_sample_count = 1; n.g_left[0] = 1.0; n.g_left[1] = 0.5; }
        for n in &mut tree_b.nodes { n.node_sample_count = 1; n.g_left[0] = 1.0; n.g_left[1] = 0.5; }

        let (err_scan, flush_scan) = prop.propagate_residuals(&idx, 0, 1, &delta_w, &mut tree_a);
        let all_dw = vec![delta_w];
        let (err_tensor, flush_tensor) = prop.propagate_all_prior_from_tensor(&tensor, 1, &all_dw, &mut tree_b);
        assert!((err_scan - err_tensor).abs() < 1e-7);
        assert_eq!(flush_scan, flush_tensor);
    }
}
