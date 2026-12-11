"""Tests for exporting cells to Neuroglancer through nglui."""

import numpy as np
import pytest

pytest.importorskip("nglui.precomputed")
cloudvolume = pytest.importorskip("cloudvolume")

import ossify  # noqa: E402
from ossify.neuroglancer import (  # noqa: E402
    CELL_RELATIONSHIP,
    NeuroglancerExport,
    export_neuroglancer,
)

TEST_OSY = "tests/data/test_cell_no_mesh.osy"
SMALL_ID = 7


@pytest.fixture
def seg_path(tmp_path):
    path = f"file://{tmp_path}/seg"
    info = cloudvolume.CloudVolume.create_new_info(
        1, "segmentation", "uint64", "raw", [4, 4, 40], [0, 0, 0], [100, 100, 10]
    )
    cloudvolume.CloudVolume(path, info=info).commit_info()
    return path


@pytest.fixture
def out(tmp_path):
    return f"file://{tmp_path}/export"


@pytest.fixture
def real_cell():
    return ossify.load_cell(TEST_OSY)


_PROPERTY_DTYPES = {
    "float32": "<f4",
    "int32": "<i4",
    "uint32": "<u4",
    "int16": "<i2",
    "uint16": "<u2",
    "int8": "i1",
    "uint8": "u1",
}


class _Annotations:
    """Read an annotation collection's sharded indexes as Neuroglancer does."""

    def __init__(self, path):
        import json

        import tensorstore as ts

        self.path = path.removeprefix("file://")
        with open(f"{self.path}/info") as f:
            self.info = json.load(f)
        fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + [
            (p["id"], _PROPERTY_DTYPES[p["type"]]) for p in self.info["properties"]
        ]
        self.dtype = np.dtype(fields)
        self.itemsize = (self.dtype.itemsize + 3) // 4 * 4
        self._ts = ts

    def _read(self, entry, key):
        if "sharding" not in entry:
            try:
                with open(f"{self.path}/{entry['key']}/{int(key)}", "rb") as f:
                    return f.read()
            except FileNotFoundError:
                return b""
        store = self._ts.KvStore.open(
            {
                "driver": "neuroglancer_uint64_sharded",
                "metadata": entry["sharding"],
                "base": f"file://{self.path}/{entry['key']}",
            }
        ).result()
        return store.read(np.asarray(key, dtype=">u8").tobytes()).result().value

    def related_ids(self, relationship, segment_id):
        (entry,) = [r for r in self.info["relationships"] if r["id"] == relationship]
        data = self._read(entry, segment_id)
        if not data:
            return []
        count = int(np.frombuffer(data[:8], "<u8")[0])
        return np.frombuffer(data[8 + count * self.itemsize :], "<u8").tolist()

    def record(self, annotation_id):
        data = self._read(self.info["by_id"], annotation_id)
        return np.frombuffer(data[: self.dtype.itemsize], self.dtype)[0]


def test_full_export_round_trip(seg_path, out, real_cell, full_cell):
    real_id = int(real_cell.name)
    with pytest.warns(
        UserWarning, match="No exported cell has points in annotation 'absent'"
    ):
        export = export_neuroglancer(
            {real_id: real_cell, SMALL_ID: full_cell},
            out,
            seg_path,
            skeleton_features=["radius"],
            annotations={
                "post_syn": ["size", "compartment"],
                "syn": ["size", "radius"],
                "absent": [],
            },
        )
    assert isinstance(export, NeuroglancerExport)
    assert export.root_ids == [real_id, SMALL_ID]
    assert set(export.annotation_paths) == {"post_syn", "syn"}

    skeleton = export.skeleton_manager.cv.skeleton.get(real_id)
    np.testing.assert_allclose(skeleton.vertices, real_cell.skeleton.vertices)
    np.testing.assert_allclose(
        skeleton.radius, real_cell.skeleton.get_feature("radius").astype(np.float32)
    )

    # post_syn exists only on the real cell; every point relates to it.
    expected = ossify.export_annotation_table(
        real_cell, "post_syn", ["size", "compartment"]
    )
    source = _Annotations(export.annotation_paths["post_syn"])
    related = source.related_ids(CELL_RELATIONSHIP, real_id)
    assert sorted(related) == sorted(expected.index.tolist())
    assert source.related_ids(CELL_RELATIONSHIP, SMALL_ID) == []

    for sample in expected.index[[0, 5, -1]]:
        record = source.record(int(sample))
        row = expected.loc[sample]
        np.testing.assert_allclose(
            [
                record["x"],
                record["y"],
                record["z"],
                record["size"],
                record["compartment"],
            ],
            [row.x, row.y, row.z, row["size"], row.compartment],
            rtol=1e-6,
        )

    small = _Annotations(export.annotation_paths["syn"])
    assert sorted(small.related_ids(CELL_RELATIONSHIP, SMALL_ID)) == [
        400,
        401,
        402,
        403,
    ]
    np.testing.assert_allclose(small.record(401)["radius"], 2.0)


def test_colliding_annotation_ids_are_renumbered(seg_path, out, full_cell):
    with pytest.warns(UserWarning, match="numbered sequentially"):
        export = export_neuroglancer(
            {SMALL_ID: full_cell, SMALL_ID + 1: full_cell.copy()},
            out,
            seg_path,
            annotations="syn",
        )
    source = _Annotations(export.annotation_paths["syn"])
    ids = [source.related_ids(CELL_RELATIONSHIP, r) for r in [SMALL_ID, SMALL_ID + 1]]
    assert sorted(ids[0] + ids[1]) == list(range(8))


def test_existing_annotation_output_fails_before_upload(seg_path, out, full_cell):
    export_neuroglancer({SMALL_ID: full_cell}, out, seg_path, annotations="syn")
    with pytest.raises(FileExistsError, match="'syn' already exists"):
        export_neuroglancer({SMALL_ID + 1: full_cell}, out, seg_path, annotations="syn")
    import cloudfiles

    files = cloudfiles.CloudFiles(out)
    assert files.exists(f"skeletons/{SMALL_ID}")
    assert not files.exists(f"skeletons/{SMALL_ID + 1}")


def test_layers_link_annotations_to_skeletons(seg_path, out, full_cell):
    export = export_neuroglancer(
        {SMALL_ID: full_cell}, out, seg_path, annotations=["syn"]
    )
    seg = export.skeleton_layer(name="cells")
    assert seg.name == "cells"
    layer = export.annotation_layer("syn", segmentation_layer="cells", color="#ff0000")
    assert layer.name == "syn"
    assert layer.linked_segmentation == {CELL_RELATIONSHIP: "cells"}
    assert layer.filter_by_segmentation is True
    assert layer.source == f"precomputed://{export.annotation_paths['syn']}"
    with pytest.raises(KeyError, match="No exported annotation 'nope'"):
        export.annotation_layer("nope")


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def _syn_cell(name=SMALL_ID, sizes=(1.0, 2.0, 3.0), linked=True):
    import pandas as pd

    from ossify import Cell, Link

    spatial = ["x", "y", "z"]
    cell = Cell(name=name)
    cell.add_skeleton(
        vertices=pd.DataFrame(
            [[0.0, 0, 0], [1, 0, 0], [2, 0, 0]], columns=spatial, index=[10, 11, 12]
        ),
        edges=np.array([[11, 10], [12, 11]]),
        spatial_columns=spatial,
        root=10,
        features={"radius": [1.0, 2.0, 3.0]},
    )
    n = len(sizes)
    cell.add_point_annotations(
        name="syn",
        vertices=pd.DataFrame(
            np.full((n, 3), 0.5), columns=spatial, index=np.arange(100, 100 + n)
        ),
        spatial_columns=spatial,
        features={"size": list(sizes)},
        linkage=Link(mapping=np.full(n, 11), target="skeleton") if linked else None,
    )
    return cell


@pytest.mark.parametrize(
    "cells, error, match",
    [
        pytest.param([_syn_cell(name="abc")], TypeError, "not a segment ID", id="name"),
        pytest.param({0: _syn_cell()}, ValueError, "between 1 and", id="zero"),
        pytest.param(
            [_syn_cell(), _syn_cell()], ValueError, "more than once", id="dup"
        ),
        pytest.param({True: _syn_cell()}, TypeError, "must be integers", id="bool"),
    ],
)
def test_invalid_cell_ids(seg_path, out, cells, error, match):
    with pytest.raises(error, match=match):
        export_neuroglancer(cells, out, seg_path, annotations="syn")


def test_reserved_feature_name(seg_path, out):
    with pytest.raises(ValueError, match="uses to link each point"):
        export_neuroglancer(
            {1: _syn_cell()}, out, seg_path, annotations={"syn": ["cell_id"]}
        )


def test_root_id_sized_feature_fails_before_upload(seg_path, out):
    import cloudfiles

    big = _syn_cell(sizes=[864691135000000001] * 3)
    with pytest.raises(ValueError, match="too large for a Neuroglancer property"):
        export_neuroglancer({1: big}, out, seg_path, annotations={"syn": ["size"]})
    assert not cloudfiles.CloudFiles(out).exists("skeletons/1")


def test_feature_type_must_match_across_cells(seg_path, out):
    text = _syn_cell(name=2, sizes=["a", "b", "c"])
    with pytest.raises(TypeError, match="non-numeric here but not in earlier"):
        export_neuroglancer(
            {1: _syn_cell(), 2: text}, out, seg_path, annotations={"syn": ["size"]}
        )


def test_skip_cells_with_missing_data(seg_path, out):
    from ossify import Cell

    with pytest.warns(UserWarning) as record:
        export = export_neuroglancer(
            {1: _syn_cell(), 2: Cell(name=2), 3: _syn_cell(linked=False)},
            out,
            seg_path,
            annotations={"syn": ["size", "radius"]},
            errors="skip",
        )
    messages = [str(w.message) for w in record]
    assert any("Skipping 2:" in m and "no layer 'skeleton'" in m for m in messages)
    assert any(
        "Skipping 3:" in m and "needs the annotation to be linked" in m
        for m in messages
    )
    assert export.root_ids == [1]


def test_empty_annotations_are_not_written(seg_path, out):
    with pytest.warns(UserWarning, match="No exported cell has points"):
        export = export_neuroglancer(
            {1: _syn_cell(sizes=[])}, out, seg_path, annotations="syn"
        )
    assert export.annotation_paths == {}
    assert export.root_ids == [1]


def test_precomputed_prefix_is_stripped(seg_path, out):
    export = export_neuroglancer(
        {1: _syn_cell()}, f"precomputed://{out}/", seg_path, annotations="syn"
    )
    assert export.path == out
    assert export.annotation_paths["syn"] == f"{out}/annotations/syn"


def test_linked_segment_properties(seg_path, out):
    import cloudfiles

    url = "precomputed://gs://bucket/existing-props"
    export = export_neuroglancer(
        {1: _syn_cell()}, out, seg_path, segment_properties=url
    )
    assert export.segment_properties_source == url
    assert not cloudfiles.CloudFiles(out).exists("segment_properties/info")
    state = export.skeleton_layer().to_neuroglancer_layer().to_json()
    urls = [s["url"] if isinstance(s, dict) else s for s in state["source"]]
    assert url in urls


def test_segment_properties_true_lists_exported_ids(seg_path, out):
    import json

    import cloudfiles

    from ossify import Cell

    with pytest.warns(UserWarning, match="Skipping 2"):
        export_neuroglancer(
            {3: _syn_cell(name=3), 2: Cell(name=2), 1: _syn_cell(name=1)},
            out,
            seg_path,
            segment_properties=True,
            errors="skip",
        )
    info = json.loads(cloudfiles.CloudFiles(out).get("segment_properties/info"))
    assert info["inline"] == {"ids": ["3", "1"], "properties": []}


def test_segment_properties_false_uploads_nothing(seg_path, out):
    import cloudfiles

    export_neuroglancer({1: _syn_cell()}, out, seg_path, segment_properties=False)
    assert not cloudfiles.CloudFiles(out).exists("segment_properties/info")


@pytest.mark.filterwarnings("ignore:Annotation 'syn' has an index")
def test_export_from_cell_files(seg_path, tmp_path):
    files = ossify.CellFiles(tmp_path / "cells")
    for i in (1, 2):
        files.save(_syn_cell(name=i))

    export = export_neuroglancer(
        files, f"file://{tmp_path}/all", seg_path, annotations="syn"
    )
    assert export.root_ids == [1, 2]
    some = export_neuroglancer(
        [2], f"file://{tmp_path}/some", seg_path, cell_files=files, annotations="syn"
    )
    assert some.root_ids == [2]


def test_uploaded_segment_properties(seg_path, out):
    import json

    import cloudfiles
    import pandas as pd
    from nglui.segmentprops import SegmentProperties

    props = SegmentProperties.from_dataframe(
        pd.DataFrame({"id": [1], "kind": ["pyramidal"]}), id_col="id", label_col="kind"
    )
    export = export_neuroglancer(
        {1: _syn_cell()}, out, seg_path, segment_properties=props
    )
    assert export.segment_properties_source is None
    files = cloudfiles.CloudFiles(out)
    info = json.loads(files.get("segment_properties/info"))
    assert info["inline"]["ids"] == ["1"]
