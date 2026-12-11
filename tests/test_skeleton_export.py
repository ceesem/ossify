"""Tests for bulk cell loading and format-neutral skeleton array export."""

import numpy as np
import pandas as pd
import pytest

import ossify
from ossify import Cell, export_skeleton_arrays, load_cells

COMPARTMENTS = {"soma": 1, "axon": 2, "dendrite": 3}
TEST_OSY = "tests/data/test_cell_no_mesh.osy"


def _make_cell(name, labels=None):
    """Y-shaped skeleton with numeric, bool and string features, plus a cyclic graph."""
    spatial = ["x", "y", "z"]
    cell = Cell(name=name)
    cell.add_skeleton(
        vertices=pd.DataFrame(
            [[0.0, 0, 0], [1, 0, 0], [2, 1, 0], [2, -1, 0]],
            columns=spatial,
            index=[10, 11, 12, 13],
        ),
        edges=np.array([[11, 10], [12, 11], [13, 11]]),
        spatial_columns=spatial,
        root=10,
        features={
            "radius": [3.0, 2.0, 1.0, 1.5],
            "compartment": labels or ["soma", "axon", "dendrite", "dendrite"],
            "n_syn": [0, 4, 2, 1],
            "is_axon": [False, True, False, False],
        },
    )
    cell.add_graph(
        vertices=pd.DataFrame([[0.0, 0, 0], [1, 0, 0], [1, 1, 0]], columns=spatial),
        edges=np.array([[0, 1], [1, 2], [2, 0]]),
        spatial_columns=spatial,
        features={"weight": [0.5, 1.5, 2.5]},
    )
    return cell


# ---------------------------------------------------------------------------
# export_skeleton_arrays
# ---------------------------------------------------------------------------


def test_arrays_from_cell_with_numeric_bool_and_categorical():
    cell = _make_cell(1)
    out = export_skeleton_arrays(
        cell,
        ["radius", "n_syn", "is_axon", "compartment"],
        categories={"compartment": COMPARTMENTS},
    )
    assert set(out) == {"vertices", "edges", "vertex_attribute_data"}
    np.testing.assert_array_equal(out["vertices"], cell.skeleton.vertices)
    np.testing.assert_array_equal(out["edges"], cell.skeleton.edges_positional)
    attrs = out["vertex_attribute_data"]
    assert list(attrs) == ["radius", "n_syn", "is_axon", "compartment"]
    np.testing.assert_allclose(attrs["radius"], [3.0, 2.0, 1.0, 1.5])
    np.testing.assert_array_equal(attrs["n_syn"], [0, 4, 2, 1])
    assert attrs["is_axon"].dtype == np.uint8
    np.testing.assert_array_equal(attrs["is_axon"], [0, 1, 0, 0])
    np.testing.assert_array_equal(attrs["compartment"], [1, 2, 3, 3])


def test_edges_are_positional_not_vertex_ids():
    out = export_skeleton_arrays(_make_cell(1))
    assert out["edges"].max() < len(out["vertices"])
    assert out["vertex_attribute_data"] == {}


def test_graph_layer_and_bare_layer_sources():
    cell = _make_cell(1)
    via_cell = export_skeleton_arrays(cell, "weight", layer="graph")
    via_layer = export_skeleton_arrays(cell.graph, "weight")
    assert via_cell["edges"].shape == (3, 2)
    np.testing.assert_array_equal(via_cell["edges"], via_layer["edges"])
    np.testing.assert_allclose(
        via_layer["vertex_attribute_data"]["weight"], [0.5, 1.5, 2.5]
    )


def test_real_cell_round_trip():
    cell = ossify.load_cell(TEST_OSY)
    out = export_skeleton_arrays(cell, ["radius", "compartment"])
    assert out["vertices"].shape == (cell.skeleton.n_vertices, 3)
    assert out["edges"].shape == (cell.skeleton.n_vertices - 1, 2)


def test_matches_nglui_upload_signature():
    """Keys must line up with SkeletonManager.upload_skeleton's keyword arguments."""
    skeletons = pytest.importorskip("nglui.skeletons")
    import inspect

    params = inspect.signature(skeletons.SkeletonManager.upload_skeleton).parameters
    out = export_skeleton_arrays(_make_cell(1), ["radius"])
    assert set(out) <= set(params)


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"features": ["nope"]}, KeyError, "radius"),
        ({"features": ["compartment"]}, TypeError, "codebook"),
        (
            {"features": ["radius"], "categories": {"compartment": COMPARTMENTS}},
            ValueError,
            "not in features",
        ),
        ({"layer": "nonexistent"}, KeyError, "Available layers"),
    ],
)
def test_validation(kwargs, error, match):
    with pytest.raises(error, match=match):
        export_skeleton_arrays(_make_cell(1), **kwargs)


def test_unmapped_category_raises():
    cell = _make_cell(1, labels=["soma", "axon", "unknown", "dendrite"])
    with pytest.raises(ValueError, match="unknown"):
        export_skeleton_arrays(
            cell, ["compartment"], categories={"compartment": COMPARTMENTS}
        )


def test_non_edge_layer_rejected(cell_with_mesh):
    with pytest.raises(TypeError, match="MeshLayer"):
        export_skeleton_arrays(cell_with_mesh, layer="mesh")


def test_bad_source_type():
    with pytest.raises(TypeError, match="Cell or GraphLayer"):
        export_skeleton_arrays(object())


# ---------------------------------------------------------------------------
# load_cells
# ---------------------------------------------------------------------------


def test_load_cells_from_mapping_of_paths_and_cells():
    cell = _make_cell(7)
    out = list(load_cells({"a": TEST_OSY, "b": cell}))
    assert [k for k, _ in out] == ["a", "b"]
    assert out[0][1].skeleton is not None
    assert out[1][1] is cell


def test_load_cells_iterable_uses_cell_names():
    out = list(load_cells([TEST_OSY, _make_cell(7)]))
    assert [k for k, _ in out] == [864691135336055529, 7]


@pytest.mark.parametrize("n_threads", [1, 3])
def test_load_cells_preserves_order(n_threads):
    cells = {i: _make_cell(i) for i in range(20)}
    keys = [k for k, _ in load_cells(cells, n_threads=n_threads)]
    assert keys == list(range(20))


def test_load_cells_is_lazy():
    consumed = []

    def sources():
        for i in range(100):
            consumed.append(i)
            yield _make_cell(i)

    gen = load_cells(sources(), n_threads=2)
    next(gen)
    assert len(consumed) <= 6  # a bounded window ahead of the consumer
    gen.close()


def test_load_cells_errors():
    sources = {1: TEST_OSY, 2: "tests/data/does_not_exist.osy", 3: _make_cell(3)}
    with pytest.raises(Exception):
        list(load_cells(sources))
    with pytest.warns(UserWarning, match="Skipping 2"):
        keys = [k for k, _ in load_cells(sources, errors="skip")]
    assert keys == [1, 3]


def test_load_cells_rejects_non_cells():
    with pytest.raises(TypeError, match="Cell or path"):
        list(load_cells([object()]))


@pytest.mark.parametrize(
    "kwargs, match", [({"errors": "ignore"}, "errors"), ({"n_threads": 0}, "n_threads")]
)
def test_load_cells_parameter_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        list(load_cells([], **kwargs))


# ---------------------------------------------------------------------------
# export_annotation_table
# ---------------------------------------------------------------------------


def test_annotation_table_own_and_mapped_features(full_cell):
    table = ossify.export_annotation_table(full_cell, "syn", ["radius", "size"])
    assert list(table.columns) == ["x", "y", "z", "radius", "size"]
    assert table.index.tolist() == [400, 401, 402, 403]
    points = full_cell.annotations["syn"]
    np.testing.assert_allclose(table[["x", "y", "z"]].to_numpy(), points.vertices)
    np.testing.assert_array_equal(table["size"], [1.0, 2.0, 3.0, 4.0])
    # Points sit on skeleton vertices 101, 102, 104 and 105.
    np.testing.assert_allclose(table["radius"], [2.5, 2.0, 1.0, 1.0])


def test_annotation_table_without_features(full_cell):
    table = ossify.export_annotation_table(full_cell, "syn")
    assert list(table.columns) == ["x", "y", "z"]
    assert len(table) == 4


def test_annotation_table_real_cell():
    cell = ossify.load_cell(TEST_OSY)
    table = ossify.export_annotation_table(cell, "post_syn", "compartment")
    assert len(table) == cell.annotations["post_syn"].n_vertices
    assert table.index.is_unique
    assert set(np.unique(table["compartment"])) <= {1.0, 2.0, 3.0}


@pytest.mark.parametrize(
    "annotation, features, error, match",
    [
        ("nope", None, KeyError, "no annotation 'nope'"),
        ("syn", ["missing"], ValueError, "not found"),
        ("syn", ["x"], ValueError, "clash with the position columns"),
    ],
)
def test_annotation_table_validation(full_cell, annotation, features, error, match):
    with pytest.raises(error, match=match):
        ossify.export_annotation_table(full_cell, annotation, features)


def test_annotation_table_unlinked_mapping_explains(full_cell):
    full_cell.add_point_annotations(
        name="loose",
        vertices=pd.DataFrame([[0.0, 0, 0]], columns=["x", "y", "z"]),
        spatial_columns=["x", "y", "z"],
    )
    with pytest.raises(ValueError, match="needs the annotation to be linked"):
        ossify.export_annotation_table(full_cell, "loose", ["radius"])


@pytest.mark.parametrize("cells", [TEST_OSY, Cell(name="solo")])
def test_load_cells_rejects_a_single_source(cells):
    with pytest.raises(TypeError, match="wrap a single cell or path in a list"):
        next(load_cells(cells))


# ---------------------------------------------------------------------------
# load_cells from a CellFiles folder
# ---------------------------------------------------------------------------


@pytest.fixture
def cell_folder(tmp_path):
    from ossify import CellFiles

    files = CellFiles(tmp_path / "cells")
    for i in (3, 1, 2):
        files.save(_make_cell(i))
    (tmp_path / "cells" / "notes.txt").write_text("not a cell")
    (tmp_path / "cells" / "old").mkdir()
    CellFiles(tmp_path / "cells" / "old").save(_make_cell(9))
    return files


def test_cell_files_list_only_osy_files_in_folder(cell_folder):
    assert cell_folder.list() == ["1.osy", "2.osy", "3.osy"]


@pytest.mark.parametrize("n_threads", [1, 3])
def test_load_cells_from_cell_files_loads_every_cell(cell_folder, n_threads):
    out = list(load_cells(cell_folder, n_threads=n_threads))
    assert [k for k, _ in out] == [1, 2, 3]
    assert all(cell.name == k for k, cell in out)


def test_load_cells_by_id_from_cell_files(cell_folder):
    out = list(load_cells([3, 1], cell_files=cell_folder))
    assert [(k, cell.name) for k, cell in out] == [(3, 3), (1, 1)]


def test_load_cells_cell_files_without_cells(cell_folder):
    assert [k for k, _ in load_cells(cell_files=cell_folder)] == [1, 2, 3]


def test_load_cells_mapping_of_filenames_from_cell_files(cell_folder):
    out = list(load_cells({"a": "2.osy"}, cell_files=cell_folder))
    assert [(k, cell.name) for k, cell in out] == [("a", 2)]


def test_load_cells_cell_files_missing_id(cell_folder):
    with pytest.raises(FileNotFoundError, match="5.osy"):
        list(load_cells([1, 5], cell_files=cell_folder))
    with pytest.warns(UserWarning, match="Skipping 5"):
        keys = [k for k, _ in load_cells([1, 5], cell_files=cell_folder, errors="skip")]
    assert keys == [1]


def test_load_cells_cell_files_validation(cell_folder):
    with pytest.raises(ValueError, match="not both"):
        list(load_cells(cell_folder, cell_files=cell_folder))
    with pytest.raises(TypeError, match="needs cells"):
        list(load_cells())
    with pytest.raises(TypeError, match="filenames"):
        list(load_cells({1: _make_cell(1)}, cell_files=cell_folder))
