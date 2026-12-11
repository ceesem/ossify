import warnings

import numpy as np
import pandas as pd
import pytest

from ossify import Cell, Link, algorithms


class TestStrahlerNumber:
    """Tests for strahler_number algorithm."""

    def test_strahler_linear_skeleton(self, simple_skeleton_data, spatial_columns):
        """Test Strahler number calculation on linear skeleton."""
        vertices, edges, vertex_indices = simple_skeleton_data
        vertex_df = pd.DataFrame(
            vertices, columns=spatial_columns, index=vertex_indices
        )

        # Fix edges to use vertex indices instead of positional indices
        edges_with_indices = np.array(
            [
                [vertex_indices[1], vertex_indices[0]],  # 101 -> 100
                [vertex_indices[2], vertex_indices[1]],  # 102 -> 101
                [vertex_indices[3], vertex_indices[2]],  # 103 -> 102
                [vertex_indices[4], vertex_indices[3]],  # 104 -> 103
            ]
        )

        cell = Cell()
        cell.add_skeleton(
            vertices=vertex_df,
            edges=edges_with_indices,
            spatial_columns=spatial_columns,
            root=vertex_indices[0],
        )

        # Calculate Strahler numbers
        strahler_nums = algorithms.strahler_number(cell.skeleton)

        # For a linear skeleton, all should have Strahler number 1
        assert len(strahler_nums) == 5
        assert all(num == 1 for num in strahler_nums)

    def test_strahler_branched_skeleton(self, branched_skeleton_data, spatial_columns):
        """Test Strahler number calculation on branched skeleton."""
        vertices, edges, vertex_indices = branched_skeleton_data
        vertex_df = pd.DataFrame(
            vertices, columns=spatial_columns, index=vertex_indices
        )

        # Fix edges to use vertex indices instead of positional indices
        edges_with_indices = np.array(
            [
                [vertex_indices[1], vertex_indices[0]],  # 101 -> 100
                [vertex_indices[2], vertex_indices[1]],  # 102 -> 101
                [vertex_indices[3], vertex_indices[1]],  # 103 -> 101 (branch)
                [vertex_indices[4], vertex_indices[1]],  # 104 -> 101 (branch)
            ]
        )

        cell = Cell()
        cell.add_skeleton(
            vertices=vertex_df,
            edges=edges_with_indices,
            spatial_columns=spatial_columns,
            root=vertex_indices[0],
        )

        # Calculate Strahler numbers
        strahler_nums = algorithms.strahler_number(cell.skeleton)

        # Should have proper Strahler numbers reflecting branch structure
        assert len(strahler_nums) == 5
        assert all(num >= 1 for num in strahler_nums)  # All should be at least 1

    def test_strahler_with_cell_input(self, simple_skeleton_data, spatial_columns):
        """Test that strahler_number works with Cell input."""
        vertices, edges, vertex_indices = simple_skeleton_data
        vertex_df = pd.DataFrame(
            vertices, columns=spatial_columns, index=vertex_indices
        )

        # Fix edges to use vertex indices instead of positional indices
        edges_with_indices = np.array(
            [
                [vertex_indices[1], vertex_indices[0]],  # 101 -> 100
                [vertex_indices[2], vertex_indices[1]],  # 102 -> 101
                [vertex_indices[3], vertex_indices[2]],  # 103 -> 102
                [vertex_indices[4], vertex_indices[3]],  # 104 -> 103
            ]
        )

        cell = Cell()
        cell.add_skeleton(
            vertices=vertex_df,
            edges=edges_with_indices,
            spatial_columns=spatial_columns,
            root=vertex_indices[0],
        )

        # Test with Cell input
        strahler_nums_cell = algorithms.strahler_number(cell)

        # Test with SkeletonLayer input
        strahler_nums_skel = algorithms.strahler_number(cell.skeleton)

        # Should give same result
        np.testing.assert_array_equal(strahler_nums_cell, strahler_nums_skel)


class TestSmoothfeatures:
    """Tests for smooth_features algorithm."""

    def test_smooth_features_basic(self, simple_skeleton_data, spatial_columns):
        """Test basic feature smoothing functionality."""
        vertices, edges, vertex_indices = simple_skeleton_data
        vertex_df = pd.DataFrame(
            vertices, columns=spatial_columns, index=vertex_indices
        )

        # Fix edges to use vertex indices instead of positional indices
        edges_with_indices = np.array(
            [
                [vertex_indices[1], vertex_indices[0]],  # 101 -> 100
                [vertex_indices[2], vertex_indices[1]],  # 102 -> 101
                [vertex_indices[3], vertex_indices[2]],  # 103 -> 102
                [vertex_indices[4], vertex_indices[3]],  # 104 -> 103
            ]
        )

        cell = Cell()
        cell.add_skeleton(
            vertices=vertex_df,
            edges=edges_with_indices,
            spatial_columns=spatial_columns,
            root=vertex_indices[0],
        )

        # Create initial feature with sharp boundaries
        initial_feature = np.array([1.0, 1.0, 0.0, 0.0, 0.0])

        # Smooth the features
        smoothed_features = algorithms.smooth_features(cell.skeleton, initial_feature)

        # Should return same length as input
        assert len(smoothed_features) == len(initial_feature)

        # Smoothed features should be between 0 and 1
        assert all(0 <= feature <= 1 for feature in smoothed_features)

    def test_smooth_features_with_cell_input(
        self, simple_skeleton_data, spatial_columns
    ):
        """Test that smooth_features works with Cell input."""
        vertices, edges, vertex_indices = simple_skeleton_data
        vertex_df = pd.DataFrame(
            vertices, columns=spatial_columns, index=vertex_indices
        )

        # Fix edges to use vertex indices instead of positional indices
        edges_with_indices = np.array(
            [
                [vertex_indices[1], vertex_indices[0]],  # 101 -> 100
                [vertex_indices[2], vertex_indices[1]],  # 102 -> 101
                [vertex_indices[3], vertex_indices[2]],  # 103 -> 102
                [vertex_indices[4], vertex_indices[3]],  # 104 -> 103
            ]
        )

        cell = Cell()
        cell.add_skeleton(
            vertices=vertex_df,
            edges=edges_with_indices,
            spatial_columns=spatial_columns,
            root=vertex_indices[0],
        )

        # Create initial feature
        initial_feature = np.array([1.0, 0.0, 0.0, 0.0, 1.0])

        # Test with Cell input
        smoothed_cell = algorithms.smooth_features(cell, initial_feature)

        # Test with SkeletonLayer input
        smoothed_skel = algorithms.smooth_features(cell.skeleton, initial_feature)

        # Should give same result
        np.testing.assert_array_almost_equal(smoothed_cell, smoothed_skel)

    def test_smooth_features_alpha_parameter(
        self, simple_skeleton_data, spatial_columns
    ):
        """Test that alpha parameter affects smoothing."""
        vertices, edges, vertex_indices = simple_skeleton_data
        vertex_df = pd.DataFrame(
            vertices, columns=spatial_columns, index=vertex_indices
        )

        # Fix edges to use vertex indices instead of positional indices
        edges_with_indices = np.array(
            [
                [vertex_indices[1], vertex_indices[0]],  # 101 -> 100
                [vertex_indices[2], vertex_indices[1]],  # 102 -> 101
                [vertex_indices[3], vertex_indices[2]],  # 103 -> 102
                [vertex_indices[4], vertex_indices[3]],  # 104 -> 103
            ]
        )

        cell = Cell()
        cell.add_skeleton(
            vertices=vertex_df,
            edges=edges_with_indices,
            spatial_columns=spatial_columns,
            root=vertex_indices[0],
        )

        # Create initial feature
        initial_feature = np.array([1.0, 0.0, 0.0, 0.0, 0.0])

        # Test with different alpha values
        smoothed_low = algorithms.smooth_features(
            cell.skeleton, initial_feature, alpha=0.1
        )
        smoothed_high = algorithms.smooth_features(
            cell.skeleton, initial_feature, alpha=0.9
        )

        # Should give different results
        assert not np.array_equal(smoothed_low, smoothed_high)

        # Both should have same length as input
        assert len(smoothed_low) == len(initial_feature)
        assert len(smoothed_high) == len(initial_feature)


class TestSegregationIndex:
    """Tests for segregation_index algorithm."""

    def test_segregation_index_perfect_segregation(self):
        """Test segregation index with perfect segregation."""
        # Perfect segregation: all pre on axon, all post on dendrite
        seg_index = algorithms.segregation_index(
            axon_pre=10, axon_post=0, dendrite_pre=0, dendrite_post=10
        )

        # Should be close to 1 (perfect segregation)
        assert 0.8 <= seg_index <= 1.0

    def test_segregation_index_no_segregation(self):
        """Test segregation index with no segregation."""
        # No segregation: equal pre and post on both compartments
        seg_index = algorithms.segregation_index(
            axon_pre=5, axon_post=5, dendrite_pre=5, dendrite_post=5
        )

        # Should be close to 0 (no segregation)
        assert 0.0 <= seg_index <= 0.2

    def test_segregation_index_partial_segregation(self):
        """Test segregation index with partial segregation."""
        # Partial segregation: more pre on axon, more post on dendrite
        seg_index = algorithms.segregation_index(
            axon_pre=8, axon_post=2, dendrite_pre=2, dendrite_post=8
        )

        # Should be somewhere in middle (adjust range based on actual behavior)
        assert 0.2 <= seg_index <= 0.8

    def test_segregation_index_zero_synapses(self):
        """Test segregation index with zero synapses."""
        # Edge case: no synapses at all
        seg_index = algorithms.segregation_index(
            axon_pre=0, axon_post=0, dendrite_pre=0, dendrite_post=0
        )

        # Should handle gracefully (likely return 0 or some default)
        assert isinstance(seg_index, (int, float))
        assert not np.isnan(seg_index)


class TestAlgorithmIntegration:
    """Integration tests for algorithms working together."""

    def test_strahler_and_smooth_integration(
        self, branched_skeleton_data, spatial_columns
    ):
        """Test using Strahler numbers as input to smoothing."""
        vertices, edges, vertex_indices = branched_skeleton_data
        vertex_df = pd.DataFrame(
            vertices, columns=spatial_columns, index=vertex_indices
        )

        # Fix edges to use vertex indices instead of positional indices
        edges_with_indices = np.array(
            [
                [vertex_indices[1], vertex_indices[0]],  # 101 -> 100
                [vertex_indices[2], vertex_indices[1]],  # 102 -> 101
                [vertex_indices[3], vertex_indices[1]],  # 103 -> 101 (branch)
                [vertex_indices[4], vertex_indices[1]],  # 104 -> 101 (branch)
            ]
        )

        cell = Cell()
        cell.add_skeleton(
            vertices=vertex_df,
            edges=edges_with_indices,
            spatial_columns=spatial_columns,
            root=vertex_indices[0],
        )

        # Get Strahler numbers
        strahler_nums = algorithms.strahler_number(cell.skeleton)

        # Use as input to smoothing
        smoothed_strahler = algorithms.smooth_features(
            cell.skeleton, strahler_nums.astype(float)
        )

        # Should work without errors
        assert len(smoothed_strahler) == len(strahler_nums)
        assert all(isinstance(val, (int, float)) for val in smoothed_strahler)

    def test_algorithms_with_real_data(self, nrn):
        """Test algorithms with real neuronal data if available."""
        if nrn is None:
            pytest.skip("Real neuronal data not available")

        if nrn.skeleton is None:
            pytest.skip("Real neuronal data has no skeleton")

        # Test Strahler calculation on real data
        strahler_nums = algorithms.strahler_number(nrn)

        assert len(strahler_nums) == nrn.skeleton.n_vertices
        assert all(num >= 1 for num in strahler_nums)  # All should be at least 1

        # Test smoothing on real data
        # Create a simple binary feature for testing
        n_vertices = nrn.skeleton.n_vertices
        binary_feature = np.zeros(n_vertices)
        binary_feature[: min(10, n_vertices)] = 1.0  # feature first 10 vertices

        smoothed = algorithms.smooth_features(nrn.skeleton, binary_feature)

        assert len(smoothed) == n_vertices
        assert all(0 <= val <= 1 for val in smoothed)


class TestSegmentAggregate:
    """Tests for segment_aggregate and root_connected_mask."""

    def _branched(self):
        # 0(root)-1(branch)-{2-4 branch, 3 tip}
        verts = np.array(
            [[0, 0, 0], [1, 0, 0], [2, 1, 0], [2, -1, 0], [3, 1, 0]], dtype=float
        )
        edges = np.array([[1, 0], [2, 1], [3, 1], [4, 2]])
        cell = Cell()
        cell.add_skeleton(verts, edges, root=0)
        return cell

    def test_segment_aggregate_mean(self):
        cell = self._branched()
        vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        out = algorithms.segment_aggregate(cell, vals, "mean")
        # segments: {0,1}->15, {2,4}->40, {3}->40
        np.testing.assert_allclose(out, [15, 15, 40, 40, 40])

    def test_segment_aggregate_max_and_callable(self):
        cell = self._branched()
        vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        np.testing.assert_allclose(
            algorithms.segment_aggregate(cell, vals, "max"), [20, 20, 50, 40, 50]
        )
        np.testing.assert_allclose(
            algorithms.segment_aggregate(cell, vals, lambda x: x.max()),
            [20, 20, 50, 40, 50],
        )

    def test_root_connected_mask(self):
        cell = self._branched()
        # Cutting vertex 2 isolates the {2,4} branch from the root.
        mask = algorithms.root_connected_mask(cell, [2], as_positional=True)
        np.testing.assert_array_equal(mask, [True, True, False, True, False])


class TestSubtreeAndPathAggregates:
    """Tests for subtree_aggregate, path_to_root_aggregate, branch_order."""

    def _branched_cell(self):
        """root(0)->branch(1)->{run 2->4, tip 3}."""
        verts = np.array(
            [[0, 0, 0], [1, 0, 0], [2, 1, 0], [2, -1, 0], [3, 1, 0]], dtype=float
        )
        edges = np.array([[1, 0], [2, 1], [3, 1], [4, 2]])
        cell = Cell()
        cell.add_skeleton(verts, edges, root=0)
        return cell

    def test_subtree_sum_counts_subtree_size(self):
        sk = self._branched_cell().skeleton
        sizes = algorithms.subtree_aggregate(sk, np.ones(5), agg="sum")
        # subtree sizes (inclusive): v0=5, v1=4, v2={2,4}=2, v3=1, v4=1
        np.testing.assert_array_equal(sizes, [5, 4, 2, 1, 1])

    def test_subtree_sum_values(self):
        sk = self._branched_cell().skeleton
        v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        got = algorithms.subtree_aggregate(sk, v, agg="sum")
        np.testing.assert_allclose(got, [15, 14, 8, 4, 5])

    def test_subtree_max(self):
        sk = self._branched_cell().skeleton
        v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        got = algorithms.subtree_aggregate(sk, v, agg="max")
        np.testing.assert_allclose(got, [5, 5, 5, 4, 5])

    def test_path_to_root_sum_inclusive(self):
        sk = self._branched_cell().skeleton
        v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        got = algorithms.path_to_root_aggregate(sk, v, agg="sum", inclusive=True)
        np.testing.assert_allclose(got, [1, 3, 6, 7, 11])

    def test_path_to_root_sum_exclusive(self):
        sk = self._branched_cell().skeleton
        v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        got = algorithms.path_to_root_aggregate(sk, v, agg="sum", inclusive=False)
        # ancestors only: v0=0, v1=val0=1, v2=incl1=3, v3=incl1=3, v4=incl2=6
        np.testing.assert_allclose(got, [0, 1, 3, 3, 6])

    def test_branch_order(self):
        sk = self._branched_cell().skeleton
        got = algorithms.branch_order(sk)
        # only node 1 is a branch point; 2,3,4 have it as an ancestor
        np.testing.assert_array_equal(got, [0, 0, 1, 1, 1])

    def test_subtree_aggregate_validates_length(self):
        sk = self._branched_cell().skeleton
        with pytest.raises(ValueError):
            algorithms.subtree_aggregate(sk, np.ones(3))

    def test_bad_agg_raises(self):
        sk = self._branched_cell().skeleton
        with pytest.raises(ValueError):
            algorithms.subtree_aggregate(sk, np.ones(5), agg="median")


class TestDistributionEntropyEmptyCompartments:
    """Empty compartments must give finite entropy (0 log 0 = 0), never
    uninitialized memory from ufuncs called with `where` but no `out`."""

    @staticmethod
    def _poison_freed_memory(shape):
        # Leave inf and NaN in freed memory that a later allocation may reuse.
        for fill in (np.inf, np.nan):
            junk = np.full(shape, fill)
            del junk

    def test_all_zero_row_matches_hand_computed_entropy(self):
        counts = np.array([[5, 0], [0, 0], [3, 3]])
        # Row 0 is pure (entropy 0), row 1 is empty (weight 0), row 2 is
        # 50/50 (entropy 1 bit) and carries 6 of 11 synapses.
        expected = 6 / 11
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for _ in range(200):
                self._poison_freed_memory(counts.shape)
                result = algorithms._distribution_entropy(counts)
                assert np.isfinite(result)
                assert result == pytest.approx(expected)

    def test_integer_and_list_input(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            from_ints = algorithms._distribution_entropy(np.array([[2, 2], [0, 0]]))
            from_list = algorithms._distribution_entropy([[2, 2], [0, 0]])
        assert from_ints == pytest.approx(1.0)
        assert from_list == pytest.approx(1.0)

    def test_all_zero_counts(self):
        assert algorithms._distribution_entropy(np.zeros((2, 2), dtype=int)) == 0

    @pytest.mark.parametrize(
        "counts",
        [
            (10, 0, 0, 0),
            (10, 5, 0, 0),
            (0, 0, 10, 5),
            (0, 7, 3, 0),
            (4, 0, 0, 9),
            (1, 1, 0, 0),
        ],
    )
    def test_segregation_index_with_an_empty_compartment_is_finite(self, counts):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for _ in range(200):
                self._poison_freed_memory((2, 2))
                result = algorithms.segregation_index(*counts)
                assert np.isfinite(result)
                assert 0 <= result <= 1
