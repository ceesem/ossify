"""Tests for how the skeleton service loaders handle uncached L2 vertices."""

import datetime
import pickle
import warnings
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import ossify
from ossify import translate
from ossify.translate import (
    L2CacheIncompleteError,
    load_cell_batch_from_client,
    load_cell_from_client,
)

TIMESTAMP = datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc)
XYZ = ["rep_coord_nm_x", "rep_coord_nm_y", "rep_coord_nm_z"]


@pytest.fixture
def l2_table(l2_df, skel_dict):
    return l2_df.set_index("l2_id").loc[skel_dict["lvl2_ids"]]


@pytest.fixture
def client(l2_graph, skel_dict):
    client = MagicMock()
    client.local_server = "test-server"
    client.datastack_name = "test_stack"
    client.chunkedgraph.get_root_timestamps.return_value = [TIMESTAMP]
    client.chunkedgraph.is_latest_roots.return_value = [True]
    client.chunkedgraph.level2_chunk_graph.return_value = l2_graph
    client.skeleton.get_skeleton.return_value = skel_dict
    return client


@pytest.fixture(params=["single", "batch"])
def load(request, client, root_id, skel_dict, monkeypatch):
    """Load the test cell through either loader from a given L2 table."""
    monkeypatch.setattr(
        translate, "_get_bulk_skeletons", lambda *a, **k: {int(root_id): skel_dict}
    )

    def _load(table, **kwargs):
        client.l2cache.get_l2data_table.side_effect = lambda ids, attributes=None: (
            table.copy()
        )
        if request.param == "single":
            return load_cell_from_client(root_id, client, **kwargs)
        return load_cell_batch_from_client(
            [root_id], client, timestamp=TIMESTAMP, **kwargs
        )[int(root_id)]

    return _load


@pytest.fixture
def uncached(l2_table):
    rng = np.random.default_rng(0)
    return rng.choice(l2_table.index.to_numpy(), size=10, replace=False)


def test_error_is_exported():
    assert ossify.L2CacheIncompleteError is L2CacheIncompleteError


def test_missing_positions_raise_by_default(load, root_id, l2_table, uncached):
    partial = l2_table.copy()
    partial.loc[uncached] = np.nan
    with pytest.raises(L2CacheIncompleteError, match="try again") as err:
        load(partial)
    assert err.value.n_missing == {int(root_id): len(uncached)}
    assert pickle.loads(pickle.dumps(err.value)).n_missing == err.value.n_missing


@pytest.mark.parametrize("restore_graph", [True, False])
def test_allow_missing_keeps_nan_with_warning(load, l2_table, uncached, restore_graph):
    partial = l2_table.copy()
    partial.loc[uncached] = np.nan
    with pytest.warns(UserWarning, match="no position for 10 of"):
        cell = load(partial, restore_graph=restore_graph, allow_missing=True)

    is_uncached = np.isin(l2_table.index.to_numpy(), uncached)
    expected = l2_table[XYZ].to_numpy(dtype=float)
    assert np.isnan(cell.graph.vertices[is_uncached]).all()
    assert np.array_equal(cell.graph.vertices[~is_uncached], expected[~is_uncached])


def test_other_missing_properties_are_allowed(load, l2_table, uncached):
    # pca is not computed for very small vertices, even in a complete cell.
    partial = l2_table.copy()
    pca = [col for col in partial.columns if col.startswith("pca")]
    assert pca
    partial.loc[uncached, pca] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cell = load(partial, restore_properties=True)
    assert np.isfinite(cell.graph.vertices).all()


def test_complete_cell_does_not_warn(load, l2_table):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cell = load(l2_table)
    assert np.array_equal(cell.graph.vertices, l2_table[XYZ].to_numpy(dtype=float))


def test_wholly_uncached_cell(load, l2_table):
    # With nothing cached the table has no columns at all.
    with pytest.raises(L2CacheIncompleteError):
        load(l2_table[[]])
    with pytest.warns(UserWarning, match="no position for"):
        cell = load(l2_table[[]], allow_missing=True)
    assert np.isnan(cell.graph.vertices).all()
    assert cell.skeleton.n_vertices > 0


class TestBatchWithIncompleteCells:
    """Two copies of the test cell under different ids, where 2 is incomplete."""

    @pytest.fixture
    def load_two(self, client, skel_dict, l2_table, uncached, monkeypatch):
        offset = 1_000_000_000_000
        other = l2_table.set_axis(l2_table.index + offset)
        other.loc[uncached + offset] = np.nan
        both = pd.concat([l2_table, other])
        second = skel_dict | {"lvl2_ids": [i + offset for i in skel_dict["lvl2_ids"]]}
        skeletons = {1: skel_dict, 2: second}
        monkeypatch.setattr(translate, "_get_bulk_skeletons", lambda *a, **k: skeletons)
        client.chunkedgraph.is_latest_roots.return_value = [True, True]
        client.l2cache.get_l2data_table.side_effect = lambda ids, attributes=None: (
            both.loc[ids]
        )
        return lambda **kwargs: load_cell_batch_from_client(
            [1, 2], client, timestamp=TIMESTAMP, **kwargs
        )

    def test_default_raises_with_only_the_incomplete_roots(self, load_two, uncached):
        with pytest.raises(L2CacheIncompleteError) as err:
            load_two()
        assert err.value.n_missing == {2: len(uncached)}

    def test_skip_invalid_returns_the_rest(self, load_two):
        with pytest.warns(UserWarning, match=r"Left out 1 root id.*\[2\]"):
            cells = load_two(skip_invalid=True)
        assert list(cells) == [1]
        assert np.isfinite(cells[1].graph.vertices).all()

    def test_allow_missing_takes_priority_over_skip_invalid(self, load_two, uncached):
        with pytest.warns(UserWarning, match="Root id 2: .* no position"):
            cells = load_two(skip_invalid=True, allow_missing=True)
        assert list(cells) == [1, 2]
        assert np.isnan(cells[2].graph.vertices).any(axis=1).sum() == len(uncached)
