"""Export cells to Neuroglancer precomputed formats through nglui.

ossify extracts arrays and tables from cells; nglui does all format writing.
This module only connects the two, so it needs nglui with its ``precomputed``
extra installed.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Optional, Union

import numpy as np
import pandas as pd

from .base import Cell
from .file_io import (
    ANNOTATION_POSITION_COLUMNS,
    CellFiles,
    CellSource,
    export_annotation_table,
    export_skeleton_arrays,
    load_cells,
)

if TYPE_CHECKING:
    from nglui.segmentprops import SegmentProperties
    from nglui.skeletons import SkeletonManager
    from nglui.statebuilder import AnnotationLayer, SegmentationLayer

__all__ = ["NeuroglancerExport", "export_neuroglancer", "CELL_RELATIONSHIP"]

CELL_RELATIONSHIP = "cell_id"
"""Relationship linking each exported annotation to the cell it came from."""

ANNOTATION_DIR = "annotations"


def _import_nglui() -> tuple[Any, Any]:
    try:
        from nglui.precomputed import PointAnnotationWriter
        from nglui.skeletons import SkeletonManager
    except ImportError as e:
        raise ImportError(
            "Exporting to Neuroglancer needs nglui with skeleton and precomputed "
            "support: pip install 'ossify[neuroglancer]'"
        ) from e
    return SkeletonManager, PointAnnotationWriter


def _as_list(names: Optional[Union[str, Sequence[str]]]) -> list[str]:
    if names is None:
        return []
    if isinstance(names, str):
        return [names]
    return list(names)


def _as_annotation_spec(
    annotations: Optional[Union[str, Sequence[str], Mapping[str, Any]]],
) -> dict[str, list[str]]:
    if annotations is None:
        return {}
    if isinstance(annotations, Mapping):
        return {name: _as_list(feats) for name, feats in annotations.items()}
    return {name: [] for name in _as_list(annotations)}


def _segment_id(root_id: Any) -> int:
    """Validate a cell's ID as a Neuroglancer segment ID."""
    if isinstance(root_id, (bool, np.bool_)):
        raise TypeError(f"Segment IDs must be integers, got {root_id!r}.")
    try:
        segment_id = int(root_id)
    except (TypeError, ValueError):
        raise TypeError(
            f"Cell ID {root_id!r} is not a segment ID. Pass a mapping "
            "{root_id: cell_or_path} to give cells their segment IDs."
        ) from None
    if not 0 < segment_id < 2**64:
        raise ValueError(f"Segment IDs must be between 1 and 2**64 - 1, got {root_id}.")
    return segment_id


# The widest Neuroglancer property types, which nglui uses for 64-bit columns.
_PROPERTY_LIMITS = {"i": np.iinfo(np.int32), "u": np.iinfo(np.uint32)}


def _check_annotation_features(table: pd.DataFrame, name: str, features: list) -> None:
    """Fail on a cell's table before uploading, for values nglui cannot store."""
    for feature in features:
        values = table[feature]
        kind = values.dtype.kind
        if kind in _PROPERTY_LIMITS and len(values):
            limits = _PROPERTY_LIMITS[kind]
            if values.min() < limits.min or values.max() > limits.max:
                raise ValueError(
                    f"Feature {feature!r} of annotation {name!r} has values too "
                    "large for a Neuroglancer property (at most 32 bits). IDs such "
                    "as root IDs cannot be properties."
                )


def _check_same_kind(
    table: pd.DataFrame, name: str, features: list, numeric: dict
) -> None:
    """Fail at the first cell whose feature is numeric where earlier ones were not."""
    for feature in features:
        is_numeric = table[feature].dtype.kind in "biuf"
        expected = numeric.setdefault((name, feature), is_numeric)
        if is_numeric != expected:
            raise TypeError(
                f"Feature {feature!r} of annotation {name!r} is "
                f"{'numeric' if is_numeric else 'non-numeric'} here but not in "
                "earlier cells; make it one type in every cell."
            )


def _check_consistent_types(table: pd.DataFrame, name: str, features: list) -> None:
    """Fail clearly when a feature's type differs between cells."""
    for feature in features:
        if table[feature].dtype != object:
            continue
        kinds = {type(v).__name__ for v in table[feature].dropna()}
        if len(kinds) > 1:
            raise TypeError(
                f"Feature {feature!r} of annotation {name!r} has different types "
                f"across cells ({sorted(kinds)}); make it one type in every cell."
            )


def _annotation_ids(table: pd.DataFrame, name: str) -> np.ndarray:
    """Use the annotation index as IDs when it is unique and integer."""
    index = table.index
    if index.is_unique and pd.api.types.is_integer_dtype(index.dtype):
        if len(index) == 0 or index.min() >= 0:
            return index.to_numpy(np.uint64)
    warnings.warn(
        f"Annotation {name!r} has an index that is not unique non-negative "
        "integers across cells, so its points are numbered sequentially instead.",
        stacklevel=3,
    )
    return np.arange(len(table), dtype=np.uint64)


@dataclass
class NeuroglancerExport:
    """Where `export_neuroglancer` wrote everything, and layers to view it.

    Attributes
    ----------
    path : str
        Root of the export.
    skeleton_manager : nglui.skeletons.SkeletonManager
        Manager for the skeletons, which can upload more cells later.
    annotation_paths : dict of str to str
        Path of each annotation collection, by annotation name.
    root_ids : list of int
        Segment IDs of the exported cells.
    segment_properties_source : str, optional
        Existing segment properties linked from the skeleton layer rather than
        uploaded with the export.
    """

    path: str
    skeleton_manager: SkeletonManager
    annotation_paths: dict[str, str] = field(default_factory=dict)
    root_ids: list[int] = field(default_factory=list)
    segment_properties_source: Optional[str] = None

    def skeleton_layer(
        self, name: str = "skeletons", shader: Optional[str] = None
    ) -> SegmentationLayer:
        """Segmentation layer showing the exported skeletons.

        Parameters
        ----------
        name : str, default "skeletons"
            Layer name. Annotation layers link to it by this name.
        shader : str, optional
            Skeleton shader; vertex attributes are available by feature name.
        """
        layer = self.skeleton_manager.to_segmentation_layer(name=name, shader=shader)
        if self.segment_properties_source is not None:
            layer.add_source(self.segment_properties_source)
        return layer

    def annotation_layer(
        self,
        annotation: str,
        *,
        name: Optional[str] = None,
        segmentation_layer: str = "skeletons",
        **kwargs: Any,
    ) -> AnnotationLayer:
        """Annotation layer showing one exported annotation for selected cells.

        The layer is linked to ``segmentation_layer`` and filtered by it, so
        it shows the points of the cells selected there.

        Parameters
        ----------
        annotation : str
            Annotation name, as passed to `export_neuroglancer`.
        name : str, optional
            Layer name. Defaults to the annotation name.
        segmentation_layer : str, default "skeletons"
            Name of the segmentation layer to link to.
        **kwargs
            Passed to ``nglui.statebuilder.AnnotationLayer``, such as
            ``color`` or ``shader``.
        """
        from nglui.statebuilder import AnnotationLayer

        if annotation not in self.annotation_paths:
            raise KeyError(
                f"No exported annotation {annotation!r}. "
                f"Exported: {list(self.annotation_paths)}"
            )
        return AnnotationLayer(
            name=name or annotation,
            source=f"precomputed://{self.annotation_paths[annotation]}",
            linked_segmentation={CELL_RELATIONSHIP: segmentation_layer},
            filter_by_segmentation=True,
            **kwargs,
        )


def export_neuroglancer(
    cells: Union[Mapping[Any, CellSource], Iterable[CellSource], CellFiles, None],
    path: str,
    segmentation_source: Any,
    *,
    cell_files: Optional[CellFiles] = None,
    skeleton_features: Optional[Union[str, Sequence[str]]] = None,
    categories: Optional[Mapping[str, Mapping[Any, int]]] = None,
    layer: str = Cell.SKEL_LN,
    annotations: Optional[Union[str, Sequence[str], Mapping[str, Any]]] = None,
    source_layers: Optional[Union[str, Sequence[str]]] = None,
    segment_properties: Optional[Union[SegmentProperties, dict, str, bool]] = None,
    n_threads: int = 1,
    errors: Literal["raise", "skip"] = "raise",
    batch_size: int = 100,
) -> NeuroglancerExport:
    """Export cells as Neuroglancer skeletons, segment properties and annotations.

    Each cell is loaded once. Its skeleton is uploaded with
    ``nglui.skeletons.SkeletonManager``, and its point annotations are
    collected and then written with ``nglui.precomputed.PointAnnotationWriter``,
    one collection per annotation. Every point is related to the cell it came
    from, so a linked annotation layer shows the points of the selected cells.

    The layout under ``path`` is the skeleton source (a copy of the
    segmentation info with ``skeletons/`` and optional ``segment_properties/``)
    and ``annotations/<name>/`` for each annotation.

    Parameters
    ----------
    cells : mapping, iterable, CellFiles or None
        Cells or ``.osy`` paths, as for `load_cells`. Their IDs must be the
        segment IDs in ``segmentation_source``. A `CellFiles` exports every
        cell in its folder. With ``cell_files``, root IDs to load from it, or
        None for every cell in it.
    cell_files : CellFiles, optional
        Folder to load cells from, as for `load_cells`.
    path : str
        Output root, such as ``"gs://bucket/export"`` or ``"file:///tmp/export"``.
    segmentation_source : CAVEclient or str
        Segmentation the skeletons belong to.
    skeleton_features : str or sequence of str, optional
        Skeleton features to export as vertex attributes. Neuroglancer stores
        them as float32; categorical features need a codebook in ``categories``.
    categories : mapping, optional
        Codebooks for non-numeric skeleton features, as for
        `export_skeleton_arrays`.
    layer : str, default "skeleton"
        Layer to export as the skeleton; any layer with edges works.
    annotations : str, sequence of str, or mapping of str to features, optional
        Point annotations to export. A mapping gives the features of each,
        such as ``{"post_syn": ["size", "compartment"]}``; features come from
        the annotation or are mapped from the morphology, as for
        `export_annotation_table`. Cells without an annotation are skipped for
        it.
    source_layers : str or sequence of str, optional
        Morphology layers to map annotation features from, when a feature name
        exists on more than one.
    segment_properties : nglui.segmentprops.SegmentProperties, dict, str or bool, optional
        Segment properties to upload alongside the skeletons, or the URL of
        existing ones, such as ``"precomputed://gs://bucket/props"``, which
        are linked from the skeleton layer instead of copied. ``True``
        uploads a list of the exported root IDs with no other properties, so
        the layer's segment list shows every exported cell.
    n_threads : int, default 1
        Threads for loading cells.
    errors : {"raise", "skip"}, default "raise"
        What to do when a cell fails to load or lacks the requested layer or
        features. With ``"skip"``, it is left out with a warning.
    batch_size : int, default 100
        Skeletons per upload batch.

    Returns
    -------
    NeuroglancerExport
        Paths of the outputs, with methods that build viewer layers for them.

    Notes
    -----
    Positions are written in nanometers, the units ossify uses. Annotation
    tables are held in memory until all cells are loaded, since the annotation
    writer builds its indexes in one pass. The writer refuses to overwrite an
    existing annotation collection, which is checked before anything is
    uploaded.

    Examples
    --------
    >>> export = ossify.neuroglancer.export_neuroglancer(
    ...     paths,
    ...     "gs://bucket/export",
    ...     client,
    ...     skeleton_features=["radius", "compartment"],
    ...     annotations={"pre_syn": ["size"], "post_syn": ["size", "compartment"]},
    ...     n_threads=8,
    ... )
    >>> state = nglui.statebuilder.ViewerState(client=client)
    >>> state.add_layer(export.skeleton_layer(shader=shader))
    >>> state.add_layer(export.annotation_layer("post_syn", color="#40c0ff"))

    Every cell in a folder, or some of them:

    >>> files = ossify.CellFiles("gs://bucket/cells")
    >>> export = ossify.neuroglancer.export_neuroglancer(files, "gs://bucket/export", client)
    >>> export = ossify.neuroglancer.export_neuroglancer(
    ...     root_ids, "gs://bucket/export", client, cell_files=files
    ... )
    """
    SkeletonManager, PointAnnotationWriter = _import_nglui()
    path = path.removeprefix("precomputed://").rstrip("/")
    features = _as_list(skeleton_features)
    spec = _as_annotation_spec(annotations)
    for name, feats in spec.items():
        if CELL_RELATIONSHIP in feats:
            raise ValueError(
                f"Annotation {name!r} asks for feature {CELL_RELATIONSHIP!r}, "
                "which the export uses to link each point to its cell."
            )
    linked_properties = None
    if segment_properties is False:
        segment_properties = None
    if isinstance(segment_properties, str):
        linked_properties, segment_properties = segment_properties, None
    annotation_paths = {name: f"{path}/{ANNOTATION_DIR}/{name}" for name in spec}
    _check_annotation_paths_free(annotation_paths)

    manager = SkeletonManager(
        segmentation_source,
        path,
        vertex_attributes=features or None,
        initialize_info=True,
    )
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in spec}

    seen: set[int] = set()
    # Whether each annotation feature is numeric, from the first cell with points.
    numeric: dict[tuple[str, str], bool] = {}

    def skeletons():
        for root_id, cell in load_cells(
            cells, cell_files=cell_files, n_threads=n_threads, errors=errors
        ):
            segment_id = _segment_id(root_id)
            if segment_id in seen:
                raise ValueError(f"Cell ID {segment_id} appears more than once.")
            seen.add(segment_id)
            try:
                arrays = export_skeleton_arrays(
                    cell, features, layer=layer, categories=categories
                )
                cell_tables = {}
                for name, feats in spec.items():
                    if name in cell.annotations.names:
                        table = export_annotation_table(
                            cell, name, feats, source_layers=source_layers
                        )
                        _check_annotation_features(table, name, feats)
                        if len(table):
                            _check_same_kind(table, name, feats, numeric)
                        table[CELL_RELATIONSHIP] = np.uint64(segment_id)
                        cell_tables[name] = table
            except (KeyError, ValueError, TypeError) as e:
                if errors == "raise":
                    raise
                warnings.warn(f"Skipping {segment_id}: {e}", stacklevel=3)
                continue
            for name, table in cell_tables.items():
                if len(table):
                    tables[name].append(table)
            yield segment_id, arrays

    root_ids = manager.upload_skeletons(skeletons(), batch_size=batch_size)
    if segment_properties is True:
        from nglui.segmentprops import SegmentProperties

        segment_properties = SegmentProperties(ids=[int(r) for r in root_ids])
    if segment_properties is not None:
        manager.upload_segment_properties(segment_properties)

    written = {}
    for name, parts in tables.items():
        if not parts:
            warnings.warn(
                f"No exported cell has points in annotation {name!r}; it was not "
                "written.",
                stacklevel=2,
            )
            continue
        table = pd.concat(parts)
        _check_consistent_types(table, name, spec[name])
        table.index = _annotation_ids(table, name)
        PointAnnotationWriter(
            resolution=[1, 1, 1],  # ossify positions are in nm
            point_column=list(ANNOTATION_POSITION_COLUMNS),
            property_columns=spec[name],
            relationship_columns=CELL_RELATIONSHIP,
        ).write(table, annotation_paths[name])
        written[name] = annotation_paths[name]

    return NeuroglancerExport(
        path=path,
        skeleton_manager=manager,
        annotation_paths=written,
        root_ids=list(root_ids),
        segment_properties_source=linked_properties,
    )


def _check_annotation_paths_free(paths: Mapping[str, str]) -> None:
    """Fail before uploading anything if an annotation output already exists."""
    import cloudfiles

    for name, annotation_path in paths.items():
        if cloudfiles.CloudFiles(annotation_path).exists("info"):
            raise FileExistsError(
                f"Annotation {name!r} already exists at {annotation_path}. "
                "Remove it or choose another path."
            )
