"""Tests for how the skeleton service loaders handle uncached L2 vertices."""

import datetime
import warnings
from unittest.mock import MagicMock

import numpy as np
import pytest

from ossify import translate
from ossify.translate import load_cell_batch_from_client, load_cell_from_client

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


@pytest.mark.parametrize("restore_graph", [True, False])
def test_missing_positions_are_filled(load, l2_table, uncached, restore_graph):
    partial = l2_table.copy()
    partial.loc[uncached] = np.nan
    with pytest.warns(UserWarning, match="no position for 10 of"):
        cell = load(partial, restore_graph=restore_graph)

    vertices = cell.graph.vertices
    is_uncached = np.isin(l2_table.index.to_numpy(), uncached)
    expected = l2_table[XYZ].to_numpy(dtype=float)
    assert np.isfinite(vertices).all()
    assert np.array_equal(vertices[~is_uncached], expected[~is_uncached])
    offset = np.linalg.norm(vertices - expected, axis=1)[is_uncached]
    assert (offset < 20_000).all()
    cell.graph.kdtree  # Raises if any position is not finite.


def test_other_properties_stay_missing(load, l2_table, uncached):
    partial = l2_table.copy()
    partial.loc[uncached] = np.nan
    with pytest.warns(UserWarning):
        cell = load(partial, restore_properties=True)
    assert np.isnan(cell.graph.get_feature("size_nm3")).sum() == len(uncached)


def test_filling_can_be_turned_off(load, client, l2_table, uncached):
    partial = l2_table.copy()
    partial.loc[uncached] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cell = load(partial, fill_missing_positions=False)
    assert np.isnan(cell.graph.vertices).any(axis=1).sum() == len(uncached)
    client.chunkedgraph.level2_chunk_graph.assert_not_called()


def test_complete_cell_needs_no_graph(load, client, l2_table):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cell = load(l2_table)
    assert np.array_equal(cell.graph.vertices, l2_table[XYZ].to_numpy(dtype=float))
    client.chunkedgraph.level2_chunk_graph.assert_not_called()


def test_wholly_uncached_cell_still_loads(load, l2_table):
    # With nothing cached the table has no columns at all.
    with pytest.warns(UserWarning, match="could not be placed"):
        cell = load(l2_table[[]])
    assert np.isnan(cell.graph.vertices).all()
    assert cell.skeleton.n_vertices > 0
