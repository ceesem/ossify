"""Tests for how the skeleton service loaders handle uncached L2 vertices."""

import datetime
import pickle
import warnings
from unittest.mock import MagicMock

import numpy as np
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


def test_batch_error_lists_every_incomplete_root(client, skel_dict, l2_table, uncached):
    partial = l2_table.copy()
    partial.loc[uncached] = np.nan
    client.chunkedgraph.is_latest_roots.return_value = [True, True]
    client.l2cache.get_l2data_table.side_effect = lambda ids, attributes=None: partial
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            translate,
            "_get_bulk_skeletons",
            lambda *a, **k: {1: skel_dict, 2: skel_dict},
        )
        with pytest.raises(L2CacheIncompleteError) as err:
            load_cell_batch_from_client([1, 2], client, timestamp=TIMESTAMP)
    assert err.value.n_missing == {1: len(uncached), 2: len(uncached)}
