import io
import os
import tarfile
import warnings
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, Optional, Union
from urllib import parse

import cloudfiles
import numpy as np
import orjson
import pandas as pd
import pyarrow as pa
from numpy import savez_compressed
from scipy.sparse import load_npz, save_npz

from ossify import utils

from ._sync.base import canonicalize_ids
from .base import Cell
from .data_layers import GraphLayer, Link, MeshLayer, PointCloudLayer, SkeletonLayer

if TYPE_CHECKING:
    import scipy

__all__ = [
    "load_cell",
    "load_cells",
    "save_cell",
    "CellFiles",
    "import_legacy_meshwork",
    "export_swc",
    "export_swc_dataframe",
    "export_skeleton_arrays",
    "export_annotation_table",
    "load_swc",
    "SWCCompartment",
    "SWC_UNDEFINED",
    "SWC_SOMA",
    "SWC_AXON",
    "SWC_DENDRITE",
    "SWC_APICAL_DENDRITE",
    "SWC_CUSTOM",
]

PUTABLE_SCHEMES = ["s3", "gs", "file", "mem"]
METADATA_FILENAME = "metadata.json"
OSSIFY_EXTENSION = "osy"
FILE_VERSION = (
    2.0  # Version 2.0: added dtype optimization (float64→float32, int64→int32)
)


class SWCCompartment(IntEnum):
    """SWC ``type`` column values, per the SWC format specification.

    See https://swc-specification.readthedocs.io/en/latest/swc.html.

    Members are :class:`int` subclasses, so they can be used as dict keys
    alongside integer feature values — useful when building palettes for
    plotting functions:

    >>> palette = {SWCCompartment.SOMA: "black",
    ...            SWCCompartment.DENDRITE: "tomato",
    ...            SWCCompartment.AXON: "steelblue"}
    >>> ossify.plot_cell_2d(cell, color="compartment", palette=palette)

    The module also exports flat ``SWC_<NAME>`` aliases for the same
    members so the dict literal stays compact:

    >>> palette = {SWC_SOMA: "black", SWC_DENDRITE: "tomato"}

    Values 5 and above are conventionally "custom" / user-defined in the
    SWC spec; ossify only defines ``CUSTOM = 5`` as a named member but
    will round-trip any integer value through ``load_swc``/``export_swc``.
    """

    UNDEFINED = 0
    SOMA = 1
    AXON = 2
    DENDRITE = 3
    APICAL_DENDRITE = 4
    CUSTOM = 5


# Flat aliases for ergonomic palette dict literals.
SWC_UNDEFINED = SWCCompartment.UNDEFINED
SWC_SOMA = SWCCompartment.SOMA
SWC_AXON = SWCCompartment.AXON
SWC_DENDRITE = SWCCompartment.DENDRITE
SWC_APICAL_DENDRITE = SWCCompartment.APICAL_DENDRITE
SWC_CUSTOM = SWCCompartment.CUSTOM


def load_cell(source: Union[str, BinaryIO]) -> Cell:
    """Load a neuronal object from a file path or file object.

    Parameters
    ----------
    source : Union[str, BinaryIO]
        The path to the file/cloudpath or an open binary file object.

    Returns
    -------
    Cell
        The loaded Cell object.

    """
    if isinstance(source, str):
        return _load_from_path(source)
    else:
        return _load_from_file_object(source)


def _load_from_path(path: str) -> Cell:
    """Load from a file path using cloudfiles."""
    filename = path.split("/")[-1]
    basepath = "/".join(path.split("/")[:-1])
    return CellFiles(basepath).load(filename)


def _load_from_file_object(file_obj: BinaryIO) -> Cell:
    """Load from an open binary file object."""
    file_bytes = file_obj.read()
    return _import_neuron_from_bytes(file_bytes)


def save_cell(
    cell: Cell,
    file: Union[str, os.PathLike, BinaryIO, None] = None,
    allow_overwrite: bool = False,
    compression: str = "zstd",
    compression_level: Optional[int] = None,
) -> None:
    """Save Cell to a file path or file object.

    Parameters
    ----------
    cell : Cell
        The Cell object to save.
    file: Union[str, os.PathLike, BinaryIO, None]
        File path, path-like object, open binary file object, or None (uses "<cell.name>.osy" as a string).
    allow_overwrite : bool
        Whether to allow overwriting existing files.
    compression : str, default "zstd"
        Compression codec for the internal Feather tables. Feather supports
        ``"zstd"``, ``"lz4"``, and ``"uncompressed"``. ``"zstd"`` gives the
        best size and is recommended.
    compression_level : int, optional
        Compression level passed to the codec. ``None`` (default) uses the
        codec's own default (zstd level 1), which matches the historical
        behavior. Higher zstd levels (e.g. 19) produce meaningfully smaller
        files at the cost of much slower writes; read speed is unaffected.
        The level is not stored in the file, so files written at any level
        load identically.
    """
    if file is None:
        _save_to_path(
            cell,
            None,
            allow_overwrite,
            compression=compression,
            compression_level=compression_level,
        )
    else:
        try:
            # Try to convert to string path - works for str, Path, AnyPath, etc.
            path_str = os.fspath(file)
            _save_to_path(
                cell,
                path_str,
                allow_overwrite,
                compression=compression,
                compression_level=compression_level,
            )
        except TypeError:
            # Not a path-like object, treat as file object
            _save_to_file_object(
                cell,
                file,
                compression=compression,
                compression_level=compression_level,
            )


def _save_to_path(
    cell: Cell,
    path: Optional[str],
    allow_overwrite: bool,
    compression: str = "zstd",
    compression_level: Optional[int] = None,
) -> None:
    """Save to a file path using cloudfiles."""
    if path:
        basepath = "/".join(path.split("/")[:-1])
        name = path.split("/")[-1]
    else:
        basepath = "."
        name = f"{cell.name}.{OSSIFY_EXTENSION}"
    CellFiles(basepath).save(
        cell,
        name,
        allow_overwrite=allow_overwrite,
        compression=compression,
        compression_level=compression_level,
    )


def _save_to_file_object(
    cell: Cell,
    file_obj: BinaryIO,
    compression: str = "zstd",
    compression_level: Optional[int] = None,
) -> None:
    """Save to an open binary file object."""
    tar_bytes = _export_neuron_to_bytes(
        cell, compression=compression, compression_level=compression_level
    )
    file_obj.write(tar_bytes)


def _export_neuron_to_bytes(
    cell: Cell,
    compression: str = "zstd",
    compression_level: Optional[int] = None,
) -> bytes:
    """Export Cell to bytes data."""
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w") as tf:
        _export_neuron_to_tar(
            cell, tf, compression=compression, compression_level=compression_level
        )
    return b.getvalue()


def _export_neuron_to_tar(
    cell: Cell,
    tf: tarfile.TarFile,
    compression: str = "zstd",
    compression_level: Optional[int] = None,
) -> None:
    """Export Cell to tar file."""
    feather_kwargs = {
        "compression": compression,
        "compression_level": compression_level,
    }
    # export metadata
    add_file_to_tar(
        name=METADATA_FILENAME,
        data=extract_metadata(cell),
        tf=tf,
    )

    # Export all layers
    for l in cell.layers:
        match l.layer_type:
            case "skeleton":
                export_skeleton_layer(l, tf, **feather_kwargs)
            case "graph":
                export_graph_layer(l, tf, **feather_kwargs)
            case "mesh":
                export_mesh_layer(l, tf, **feather_kwargs)
            case "points":
                export_point_cloud_layer(l, tf, as_annotation=False, **feather_kwargs)

    # Export all annotations
    for anno in cell.annotations:
        export_point_cloud_layer(anno, tf, as_annotation=True, **feather_kwargs)

    # Export linkage
    export_linkage(cell, tf, **feather_kwargs)


def _import_neuron_from_bytes(file: bytes) -> Cell:
    """Import Cell from bytes data."""
    with tarfile.open(fileobj=io.BytesIO(file), mode="r") as tf:
        files = {f.name: f for f in tf.getmembers()}
        metadata = load_dict(files[METADATA_FILENAME], tf)
        _validate_archive_structure(metadata, files)

        cell = Cell(name=metadata["name"], meta=metadata["meta"])
        cell = _process_layers(metadata, files, tf, cell)
        cell = _process_annotations(metadata, files, tf, cell)
        cell = _process_linkage(metadata, tf, cell)
    return cell


def _validate_archive_structure(metadata: dict, files: dict):
    """Validate that all expected files exist in the archive."""
    missing_files = []

    # Check required files exist
    for layer_name, layer_info in metadata["structure"]["layers"].items():
        required_files = [f"layers/{layer_name}/meta.json"]

        # Add type-specific required files
        if layer_info["type"] in ["skeleton", "graph"]:
            required_files.extend(
                [
                    f"layers/{layer_name}/nodes.feather",
                    f"layers/{layer_name}/edges.npz",
                ]
            )
        elif layer_info["type"] == "points":
            required_files.append(f"layers/{layer_name}/nodes.feather")

        missing_files.extend([f for f in required_files if f not in files])

    # Check annotations
    for anno_name in metadata["structure"]["annotations"]:
        required_files = [
            f"annotations/{anno_name}/meta.json",
            f"annotations/{anno_name}/nodes.feather",
        ]
        missing_files.extend([f for f in required_files if f not in files])

    # Check linkage references valid layers
    if "linkage" in metadata:
        all_layer_names = set(metadata["structure"]["layers"].keys()) | set(
            metadata["structure"]["annotations"].keys()
        )
        for linkage_pair in metadata["linkage"]:
            for layer_name in linkage_pair:
                if layer_name not in all_layer_names:
                    raise ValueError(f"Linkage references unknown layer: {layer_name}")

    if missing_files:
        raise ValueError(f"Missing required files: {missing_files}")


def _process_layers(metadata, files, tf, cell) -> Cell:
    """Process layer data from tar file."""
    for layer_name, layer_info in metadata["structure"]["layers"].items():
        match layer_info["type"]:
            case "skeleton":
                cell = build_skeleton(
                    parse_skeleton_files(layer_name, files, tf), cell=cell
                )
            case "graph":
                cell = build_graph(parse_graph_files(layer_name, files, tf), cell=cell)
            case "mesh":
                cell = build_mesh(parse_mesh_files(layer_name, files, tf), cell=cell)
            case "points":
                cell = build_point_cloud(
                    parse_point_cloud_files(layer_name, files, tf, as_annotation=False),
                    cell=cell,
                    as_annotation=False,
                )
    return cell


def _process_annotations(metadata, files, tf, cell) -> Cell:
    """Process annotation data from tar file."""
    for anno_name, anno_info in metadata["structure"]["annotations"].items():
        cell = build_point_cloud(
            parse_point_cloud_files(anno_name, files, tf, as_annotation=True),
            cell=cell,
            as_annotation=True,
        )
    return cell


def _process_linkage(metadata, tf, cell) -> Cell:
    """Process linkage data from tar file."""
    linkages = metadata["linkage"]
    for linkage_pair in linkages:
        cell = build_linkage(linkage_pair, tf, cell=cell)
    return cell


class CellFiles:
    def __init__(self, path, use_https: bool = False):
        self.path = str(path)
        scheme = parse.urlparse(str(path)).scheme
        if scheme in ["s3", "gs", "https", "http"]:
            self.cf = cloudfiles.CloudFiles(path, use_https=use_https)
            # For native cloud schemes, keep an https fallback for public bucket reads
            # when native auth credentials are unavailable.
            self._fallback_cf = (
                cloudfiles.CloudFiles(path, use_https=True)
                if scheme in ["s3", "gs"]
                else None
            )
            self._remote = True
            self._saveable = scheme in PUTABLE_SCHEMES
        elif scheme == "mem":
            self.cf = cloudfiles.CloudFiles(path)
            self._fallback_cf = None
            self._remote = False
            self._saveable = True
        else:
            self.cf = cloudfiles.CloudFiles(
                "file://" + str((Path(path).expanduser().absolute()))
            )
            self._fallback_cf = None
            self._remote = False
            self._saveable = True

    @property
    def saveable(self):
        return self._saveable

    @property
    def remote(self):
        return self._remote

    def save(
        self,
        cell: Cell,
        filename: Optional[str] = None,
        allow_overwrite: bool = False,
        compression: str = "zstd",
        compression_level: Optional[int] = None,
    ):
        if not self._saveable:
            raise ValueError(
                f"Path {self.path} is not writable. Please provide a path with one of the following schemes: {PUTABLE_SCHEMES}"
            )
        if filename is None:
            filename = f"{cell.name}.{OSSIFY_EXTENSION}"
        if not allow_overwrite:
            # Split up to avoid network
            if self.cf.exists(filename):
                raise FileExistsError(
                    f"{filename} already exists in path {self.cf.cloudpath}."
                )
        tar_bytes = _export_neuron_to_bytes(
            cell, compression=compression, compression_level=compression_level
        )
        self.cf.put(filename, tar_bytes)

    def load(self, filename: str) -> Cell:
        try:
            f = self.cf.get(filename, raw=True)
        except Exception:
            if self._fallback_cf is not None:
                f = self._fallback_cf.get(filename, raw=True)
            else:
                raise
        if not f:
            raise FileNotFoundError(
                f"{filename} not found in path {self.cf.cloudpath}."
            )
        return self._import_neuron(f)

    def list(self) -> list[str]:
        """List the ``.osy`` files directly in this folder.

        Returns
        -------
        list of str
            Filenames, sorted, without the folder path.

        Examples
        --------
        >>> CellFiles("gs://bucket/cells").list()
        ['864691135336055529.osy', '864691135518510218.osy']
        """
        suffix = f".{OSSIFY_EXTENSION}"
        try:
            names = list(self.cf.list(flat=True))
        except Exception:
            if self._fallback_cf is None:
                raise
            names = list(self._fallback_cf.list(flat=True))
        return sorted(n for n in names if n.endswith(suffix) and "/" not in n)

    def _import_neuron(self, file: bytes) -> Cell:
        return _import_neuron_from_bytes(file)


def load_dict(tinfo, tf) -> dict:
    return orjson.loads(tf.extractfile(tinfo).read())


def load_dataframe(tinfo, tf) -> pd.DataFrame:
    """Load DataFrame from tar archive in feather format.

    Parameters
    ----------
    tinfo : tarfile.TarInfo
        Tar file member info
    tf : tarfile.TarFile
        Open tar file

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame
    """
    df_buf = pa.BufferReader(tf.extractfile(tinfo).read())
    with warnings.catch_warnings():
        # pandas' read_feather wraps pyarrow.feather.read_feather, which pyarrow
        # >=24 deprecated in favor of pyarrow.ipc.open_file; this is purely an
        # upstream implementation detail pandas hasn't addressed yet.
        warnings.filterwarnings(
            "ignore",
            message=r"pyarrow\.feather\.read_feather is deprecated",
            category=FutureWarning,
        )
        return pd.read_feather(df_buf)


def load_array(tinfo, tf) -> np.ndarray:
    buf = io.BytesIO(tf.extractfile(tinfo).read())
    return np.load(buf)["data"]


def load_sparse_matrix(tinfo, tf) -> "scipy.sparse.csgraph.csr_matrix":
    buf = io.BytesIO(tf.extractfile(tinfo).read())
    return load_npz(buf)


def export_linkage(
    cell, tf, compression: str = "zstd", compression_level: Optional[int] = None
) -> None:
    datapath = f"linkage"
    unique_linkage = np.unique(
        [sorted(b) for b in list(cell._morphsync.links.keys())], axis=0
    ).tolist()
    for linkage_pair in unique_linkage:
        add_file_to_tar(
            name=f"{datapath}/{linkage_pair[0]}/{linkage_pair[1]}/linkage.feather",
            data=bytesio_feather(
                cell._morphsync.links[tuple(linkage_pair)],
                compression=compression,
                compression_level=compression_level,
            ),
            tf=tf,
        )


def export_skeleton_layer(
    layer,
    tf,
    compression: str = "zstd",
    compression_level: Optional[int] = None,
) -> None:
    datapath = f"layers/{layer.name}"
    add_file_to_tar(
        name=f"{datapath}/meta.json",
        data=dict_to_bytesio_json(
            {
                "spatial_columns": layer.spatial_columns,
                "name": layer.name,
                "root": layer.root,
            }
        ),
        tf=tf,
    )
    add_file_to_tar(
        name=f"{datapath}/nodes.feather",
        data=bytesio_feather(
            layer.nodes, compression=compression, compression_level=compression_level
        ),
        tf=tf,
    )
    add_file_to_tar(
        name=f"{datapath}/edges.npz",
        data=bytesio_array(layer.edges),
        tf=tf,
    )
    save_skeleton_base_properties(
        datapath,
        layer._base_properties,
        tf,
    )


def export_graph_layer(
    layer,
    tf,
    compression: str = "zstd",
    compression_level: Optional[int] = None,
) -> None:
    datapath = f"layers/{layer.name}"
    add_file_to_tar(
        name=f"{datapath}/meta.json",
        data=dict_to_bytesio_json(
            {"spatial_columns": layer.spatial_columns, "name": layer.name}
        ),
        tf=tf,
    )
    add_file_to_tar(
        name=f"{datapath}/nodes.feather",
        data=bytesio_feather(
            layer.nodes, compression=compression, compression_level=compression_level
        ),
        tf=tf,
    )
    add_file_to_tar(
        name=f"{datapath}/edges.npz",
        data=bytesio_array(layer.edges),
        tf=tf,
    )


def export_point_cloud_layer(
    layer,
    tf,
    as_annotation: bool = True,
    compression: str = "zstd",
    compression_level: Optional[int] = None,
) -> None:
    if as_annotation:
        datapath = f"annotations/{layer.name}"
    else:
        datapath = f"layers/{layer.name}"
    add_file_to_tar(
        name=f"{datapath}/meta.json",
        data=dict_to_bytesio_json(
            {"spatial_columns": layer.spatial_columns, "name": layer.name}
        ),
        tf=tf,
    )
    add_file_to_tar(
        name=f"{datapath}/nodes.feather",
        data=bytesio_feather(
            layer.nodes, compression=compression, compression_level=compression_level
        ),
        tf=tf,
    )


def export_mesh_layer(
    layer,
    tf,
    compression: str = "zstd",
    compression_level: Optional[int] = None,
) -> None:
    datapath = f"layers/{layer.name}"
    add_file_to_tar(
        name=f"{datapath}/meta.json",
        data=dict_to_bytesio_json(
            {"spatial_columns": layer.spatial_columns, "name": layer.name}
        ),
        tf=tf,
    )
    add_file_to_tar(
        name=f"{datapath}/nodes.feather",
        data=bytesio_feather(
            layer.nodes, compression=compression, compression_level=compression_level
        ),
        tf=tf,
    )
    add_file_to_tar(
        name=f"{datapath}/faces.npz",
        data=bytesio_array(layer.faces),
        tf=tf,
    )


def extract_metadata(cell) -> bytes:
    layer_structure = {l.name: {"type": l.layer_type} for l in cell.layers}
    annotation_structure = {a.name: {"type": a.layer_type} for a in cell.annotations}
    all_links = [sorted(b) for b in list(cell._morphsync.links.keys())]
    linkages = np.unique([sorted(b) for b in all_links], axis=0).tolist()
    metadata = {
        "name": cell.name,
        "meta": cell.meta,
        "file_version": FILE_VERSION,
        "structure": {"layers": layer_structure, "annotations": annotation_structure},
        "linkage": linkages,
    }
    metadata_bytes = orjson.dumps(
        metadata,
        option=orjson.OPT_NAIVE_UTC | orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_INDENT_2,
    )
    return metadata_bytes


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Optimize DataFrame dtypes to reduce memory usage and improve compression.

    Downcasts float64 to float32 and int64 to int32 where safe.
    This provides ~20-25% memory savings with negligible precision loss.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to optimize

    Returns
    -------
    pd.DataFrame
        DataFrame with optimized dtypes
    """
    df = df.copy()

    for col in df.columns:
        col_type = df[col].dtype

        # Downcast floats: float64 → float32
        if col_type == "float64":
            df[col] = df[col].astype("float32")

        # Downcast ints: int64 → int32 (if values fit)
        elif col_type == "int64":
            c_min, c_max = df[col].min(), df[col].max()
            if c_min >= np.iinfo("int32").min and c_max <= np.iinfo("int32").max:
                df[col] = df[col].astype("int32")

    # Optimize index if it's int64
    if df.index.dtype == "int64":
        idx_min, idx_max = df.index.min(), df.index.max()
        if idx_min >= 0 and idx_max <= np.iinfo("uint32").max:
            df.index = df.index.astype("uint32")
        elif idx_min >= np.iinfo("int32").min and idx_max <= np.iinfo("int32").max:
            df.index = df.index.astype("int32")

    return df


def bytesio_feather(
    df, compression="zstd", compression_level: Optional[int] = None
) -> bytes:
    """Serialize DataFrame to feather format with dtype optimization.

    Applies dtype optimization before serialization to reduce memory usage
    and improve compression. Downcasts float64→float32 and int64→int32.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to serialize
    compression : str
        Compression codec (default: "zstd")
    compression_level : int, optional
        Compression level for the codec. ``None`` (default) uses the codec's
        own default (zstd level 1). The level is not recorded in the file, so
        output is readable regardless of the level it was written at.

    Returns
    -------
    bytes
        Serialized feather data
    """
    buf = io.BytesIO()
    df = optimize_dtypes(df)
    df.to_feather(buf, compression=compression, compression_level=compression_level)
    return buf.getvalue()


def bytesio_sparse_matrix(sparse_matrix) -> bytes:
    buf = io.BytesIO()
    save_npz(buf, sparse_matrix)
    return buf.getvalue()


def bytesio_array(data) -> bytes:
    buf = io.BytesIO()
    savez_compressed(buf, data=data)
    return buf.getvalue()


def dict_to_bytesio_json(d) -> bytes:
    return orjson.dumps(
        d,
        option=orjson.OPT_NAIVE_UTC | orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_INDENT_2,
    )


def add_file_to_tar(name, data, tf) -> bytes:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def save_skeleton_base_properties(
    path, base_properties, tf, matrix_properties=["base_csgraph", "base_csgraph_binary"]
) -> None:
    datapath = f"{path}/base_properties"

    add_file_to_tar(
        name=f"{datapath}/properties.json",
        data=dict_to_bytesio_json(
            {k: v for k, v in base_properties.items() if k not in matrix_properties}
        ),
        tf=tf,
    )
    for v in matrix_properties:
        add_file_to_tar(
            name=f"{datapath}/properties_{v}.npz",
            data=bytesio_sparse_matrix(base_properties[v]),
            tf=tf,
        )


def parse_skeleton_files(layer_name, files, tf) -> dict:
    prefix = f"layers/{layer_name}"
    skeleton_parts = {}
    for fn in files.keys():
        if fn.startswith(prefix):
            path_parts = Path(fn).parts
            match (path_parts[-1], path_parts[-2]):
                case ("meta.json", layer_name):
                    skeleton_parts["meta"] = load_dict(files[fn], tf)
                case ("nodes.feather", layer_name):
                    skeleton_parts["nodes"] = load_dataframe(files[fn], tf)
                case ("edges.npz", layer_name):
                    skeleton_parts["edges"] = load_array(files[fn], tf)
                case ("properties.json", "base_properties"):
                    skeleton_parts["base_properties"] = load_dict(files[fn], tf)
                case ("properties_base_csgraph.npz", "base_properties"):
                    skeleton_parts["base_csgraph"] = load_sparse_matrix(files[fn], tf)
                case ("properties_base_csgraph_binary.npz", "base_properties"):
                    skeleton_parts["base_csgraph_binary"] = load_sparse_matrix(
                        files[fn], tf
                    )
    return skeleton_parts


def build_skeleton(
    skeleton_parts: dict, cell: "Cell" = None
) -> Union[SkeletonLayer, Cell]:
    inherited_properties = {}
    inherited_properties.update(skeleton_parts["base_properties"])
    inherited_properties["base_csgraph"] = skeleton_parts.get("base_csgraph")
    inherited_properties["base_csgraph_binary"] = skeleton_parts.get(
        "base_csgraph_binary"
    )
    if cell is None:
        skel_sync = SkeletonLayer(
            name=skeleton_parts["meta"]["name"],
            vertices=skeleton_parts["nodes"],
            edges=skeleton_parts["edges"],
            root=skeleton_parts["meta"]["root"],
            spatial_columns=skeleton_parts["meta"]["spatial_columns"],
        )
        skel_sync._set_base_properties(inherited_properties)
        return skel_sync
    else:
        cell.add_skeleton(
            vertices=skeleton_parts["nodes"],
            edges=skeleton_parts["edges"],
            root=skeleton_parts["meta"]["root"],
            spatial_columns=skeleton_parts["meta"]["spatial_columns"],
        )
        cell.layers[skeleton_parts["meta"]["name"]]._set_base_properties(
            inherited_properties
        )
        return cell


def parse_mesh_files(layer_name, files, tf):
    prefix = f"layers/{layer_name}"
    mesh_parts = {}
    for fn in files.keys():
        if fn.startswith(prefix):
            path_parts = Path(fn).parts
            match (path_parts[-1], path_parts[-2]):
                case ("meta.json", layer_name):
                    mesh_parts["meta"] = load_dict(files[fn], tf)
                case ("nodes.feather", layer_name):
                    mesh_parts["nodes"] = load_dataframe(files[fn], tf)
                case ("faces.npz", layer_name):
                    mesh_parts["faces"] = load_array(files[fn], tf)
    return mesh_parts


def build_mesh(mesh_parts: dict, cell: Cell = None) -> Union[MeshLayer, Cell]:
    if cell is None:
        mesh_sync = MeshLayer(
            name=mesh_parts["meta"]["name"],
            vertices=mesh_parts["nodes"],
            faces=mesh_parts["faces"],
            spatial_columns=mesh_parts["meta"]["spatial_columns"],
        )
        return mesh_sync
    else:
        cell.add_mesh(
            vertices=mesh_parts["nodes"],
            faces=mesh_parts["faces"],
            spatial_columns=mesh_parts["meta"]["spatial_columns"],
        )
        return cell


def parse_graph_files(layer_name, files, tf) -> dict:
    prefix = f"layers/{layer_name}"
    graph_parts = {}
    for fn in files.keys():
        if fn.startswith(prefix):
            path_parts = Path(fn).parts
            match (path_parts[-1], path_parts[-2]):
                case ("meta.json", layer_name):
                    graph_parts["meta"] = load_dict(files[fn], tf)
                case ("nodes.feather", layer_name):
                    graph_parts["nodes"] = load_dataframe(files[fn], tf)
                case ("edges.npz", layer_name):
                    graph_parts["edges"] = load_array(files[fn], tf)
    return graph_parts


def build_graph(graph_parts: dict, cell: Cell = None) -> Union[GraphLayer, Cell]:
    if cell is None:
        graph_sync = GraphLayer(
            name=graph_parts["meta"]["name"],
            vertices=graph_parts["nodes"],
            edges=graph_parts["edges"],
            spatial_columns=graph_parts["meta"]["spatial_columns"],
        )
        return graph_sync
    else:
        cell.add_graph(
            vertices=graph_parts["nodes"],
            edges=graph_parts["edges"],
            spatial_columns=graph_parts["meta"]["spatial_columns"],
        )
        return cell


def parse_point_cloud_files(layer_name, files, tf, as_annotation: bool = True) -> dict:
    if as_annotation:
        prefix = f"annotations/{layer_name}"
    else:
        prefix = f"layers/{layer_name}"
    pcd_parts = {}
    for fn in files.keys():
        if fn.startswith(prefix):
            path_parts = Path(fn).parts
            match (path_parts[-1], path_parts[-2]):
                case ("meta.json", layer_name):
                    pcd_parts["meta"] = load_dict(files[fn], tf)
                case ("nodes.feather", layer_name):
                    pcd_parts["nodes"] = load_dataframe(files[fn], tf)
    return pcd_parts


def build_point_cloud(
    pcd_parts, cell: "Cell" = None, as_annotation: bool = True
) -> Union[PointCloudLayer, Cell]:
    if cell is None:
        point_cloud_sync = PointCloudLayer(
            name=pcd_parts["meta"]["name"],
            vertices=pcd_parts["nodes"],
            spatial_columns=pcd_parts["meta"]["spatial_columns"],
        )
        return point_cloud_sync
    else:
        if as_annotation:
            cell.add_point_annotations(
                name=pcd_parts["meta"]["name"],
                vertices=pcd_parts["nodes"],
                spatial_columns=pcd_parts["meta"]["spatial_columns"],
            )
        return cell


def _exact_integer_id_coverage(link_ids: pd.Index, source_ids: pd.Index) -> bool:
    """Test whether two integer-ID domains are exactly the same set.

    Both arguments must already be canonicalized ``int64`` pandas ``Index``
    objects. The comparison is order-independent and stays entirely in the
    integer domain -- it never coerces identifiers through ``float64`` -- so it
    is safe for IDs above ``2**53``.

    Parameters
    ----------
    link_ids :
        The linkage column for a candidate source layer.
    source_ids :
        That layer's vertex index.

    Returns
    -------
    :
        ``True`` iff the two contain exactly the same set of IDs.
    """
    if len(link_ids) != len(source_ids):
        return False
    # ``symmetric_difference`` is empty iff neither side has an ID the other
    # lacks. Using pandas ``Index`` set ops keeps the comparison in int64 and
    # avoids materializing Python ``set`` objects over large ID arrays.
    return len(link_ids.symmetric_difference(source_ids)) == 0


def _linkage_source_error(linkage_pair, link_df, cell, sample_size: int = 10) -> str:
    """Build a concise diagnostic message for an unresolvable linkage source.

    Reports, for each endpoint, the layer vertex count, the linkage row count,
    the number of unique linkage IDs, and the missing/extra ID counts, plus a
    small bounded sample of the offending IDs. This replaces the enormous
    pandas ``KeyError`` that a bad ``.loc`` reindex would otherwise raise.
    """
    lines = [
        f"Could not infer a valid source layer for linkage "
        f"({linkage_pair[0]!r}, {linkage_pair[1]!r}) with {len(link_df)} rows.",
        "A source endpoint must map exactly one linkage row to each of its "
        "vertices (unique, complete coverage). Neither endpoint qualifies:",
    ]
    for source in linkage_pair:
        source_ids = canonicalize_ids(
            pd.Index(cell._all_objects[source].vertex_index), name=source
        )
        link_ids = canonicalize_ids(pd.Index(link_df[source]), name=source)
        unique_link_ids = link_ids.unique()
        missing = source_ids.difference(link_ids)
        extra = link_ids.difference(source_ids)
        lines.append(
            f"  - {source!r}: vertices={len(source_ids)}, "
            f"link_rows={len(link_ids)}, unique_link_ids={len(unique_link_ids)}, "
            f"missing_source_ids={len(missing)}, extra_link_ids={len(extra)}"
        )
        if len(missing):
            lines.append(f"      missing sample: {missing[:sample_size].tolist()}")
        if len(extra):
            lines.append(f"      extra sample: {extra[:sample_size].tolist()}")
    return "\n".join(lines)


def build_linkage(
    linkage_pair,
    tf,
    cell,
) -> Cell:
    prefix = f"linkage/{linkage_pair[0]}/{linkage_pair[1]}"
    link_df = load_dataframe(f"{prefix}/linkage.feather", tf)
    # Legacy .osy files may store link columns with mixed int64/uint64 dtypes
    # (dtype optimization only downcast signed ints, leaving uint64 untouched).
    # Canonicalize both columns to int64 before any label-based reindex below so
    # that lookup cannot collide two IDs above 2**53 through a float coercion of
    # mismatched signed/unsigned keys.
    for col in linkage_pair:
        if col in link_df.columns:
            link_df[col] = canonicalize_ids(link_df[col], name=col)

    # The archive sorts the pair names, so serialized column order does not
    # preserve the original source direction. Infer the source by exact
    # source-domain validation rather than row count alone: a layer qualifies
    # as source only when its linkage column has no missing IDs, is unique, has
    # one row per vertex, and covers exactly that layer's vertex index. Row
    # count alone is ambiguous whenever the two layers have equal cardinality
    # (e.g. a many-to-one graph <-> annotation link where the counts coincide).
    candidates = []
    for source, target in (
        (linkage_pair[0], linkage_pair[1]),
        (linkage_pair[1], linkage_pair[0]),
    ):
        source_ids = canonicalize_ids(
            pd.Index(cell._all_objects[source].vertex_index), name=source
        )
        link_ids = canonicalize_ids(pd.Index(link_df[source]), name=source)
        if (
            len(link_ids) == len(source_ids)
            and link_ids.is_unique
            and _exact_integer_id_coverage(link_ids, source_ids)
        ):
            candidates.append((source, target))

    if not candidates:
        raise ValueError(_linkage_source_error(linkage_pair, link_df, cell))

    # Zero candidates raises above. One candidate is the unambiguous source.
    # Two candidates means a true bijection: both columns are unique and cover
    # their layers exactly, so the mapping is one-to-one. MorphSync stores every
    # link in both directions (see ``add_link``), so either choice yields the
    # same bidirectional link; pick the first deterministically.
    source_layer, target_layer = candidates[0]

    layer = cell._all_objects[source_layer]
    # Validation above guarantees the source column is unique and covers exactly
    # the source vertex index, so this reindex is a total, collision-free
    # reordering -- it can no longer raise a large KeyError.
    cell._all_objects[source_layer]._process_linkage(
        Link(
            link_df.set_index(source_layer).loc[layer.vertex_index][target_layer],
            source=source_layer,
            target=target_layer,
        )
    )
    return cell


def import_legacy_meshwork(
    filename: Union[str, BinaryIO], l2_skeleton: bool = True, as_pcg_skel: bool = False
) -> tuple[Cell, np.ndarray]:
    """Import a legacy MeshWork file as a Cell object. Requires `h5py`, which can be installed with `pip install ossify[legacy]`.

    Parameters
    ----------
    filename : Union[str, BinaryIO]
        The path to the MeshWork file or an open binary file object.
    l2_skeleton : bool
        Whether to import the skeleton as a level 2 skeleton (True, puts "mesh" data into cell.graph) or as a mesh (False, puts "mesh" data into cell.mesh).
    as_pcg_skel : bool
        Whether to process the skeleton to remap typical pcg-skel built skeleton annotations like segment properties and volume properties into features.
        Volume properties are mapped to graph features (since they are associated with L2 graph vertices) while segment properties are mapped to skeleton features.

    Returns
    -------
    tuple[Cell, np.ndarray]
        The imported Cell object and a boolean mask indicating which mesh vertices correspond to skeleton nodes.
        Note the mask is not pre-applied, since masking removes data in ossify.
        You can apply the mask with `cell.graph.apply_mask(mask)` (if l2_skeleton is True) or `cell.mesh.apply_mask(mask)` (if l2_skeleton is False).
    """
    mwi = MeshworkImporter(filename, l2_skeleton=l2_skeleton)
    cell, node_mask = mwi.import_cell(process_pcg_skel=as_pcg_skel)
    return cell, node_mask


def _process_pcg_skel_import(cell: Cell) -> Cell:
    if "compartment" in cell.annotations:
        # ``map_annotations_to_feature`` already returns a frame whose column is
        # named "compartment", so passing ``name`` here is redundant -- and
        # ``add_feature`` warns that it ignores ``name`` for a DataFrame.
        cell.skeleton.add_feature(
            cell.skeleton.map_annotations_to_feature(
                "compartment",
                distance_threshold=0,
                agg={"compartment": ("compartment", "mean")},
            )
        )
    if "segment_properties" in cell.annotations:
        features = cell.skeleton.map_annotations_to_feature(
            "segment_properties",
            distance_threshold=0,
            agg={
                "area": ("area", "mean"),
                "area_factor": ("area", "mean"),
                "len": ("len", "mean"),
                "r_eff": ("r_eff", "mean"),
                "strahler": ("strahler", "mean"),
                "vol": ("vol", "mean"),
            },
        )
        cell.skeleton.add_feature(features)
    if "lvl2_ids" in cell.annotations:
        cell.graph.add_feature(cell.annotations.lvl2_ids.features[["lvl2_id"]])
    if "is_axon" in cell.annotations:
        is_axon = cell.skeleton.nodes.index.isin(cell.annotations.is_axon.vertex_index)
        cell.skeleton.add_feature(is_axon, "is_axon")
    if "vol_prop" in cell.annotations:
        cell.graph.add_feature(cell.annotations.vol_prop.features)
    for anno in [
        "compartment",
        "segment_properties",
        "lvl2_ids",
        "is_axon",
        "vol_prop",
    ]:
        if anno in cell.annotations:
            cell.remove_annotation(anno)
    return cell


CellSource = Union[Cell, str, os.PathLike]


def load_cells(
    cells: Union[
        Mapping[Any, CellSource], Iterable[CellSource], CellFiles, None
    ] = None,
    *,
    cell_files: Optional[CellFiles] = None,
    n_threads: int = 1,
    errors: Literal["raise", "skip"] = "raise",
) -> Iterator[tuple[Any, Cell]]:
    """Load a collection of cells lazily, yielding ``(id, cell)`` pairs.

    Cells are loaded in a bounded thread pool and yielded in input order, so a
    large collection can be processed one cell at a time without holding it
    all in memory.

    Parameters
    ----------
    cells : mapping, iterable or CellFiles
        Either ``{id: source}`` or an iterable of sources, where each source is
        a ``Cell`` or a path to an ``.osy`` file (local or cloud, as accepted by
        :func:`load_cell`). Without explicit ids, each cell's ``name`` is used.
        A `CellFiles` loads every ``.osy`` file in its folder. With
        ``cell_files``, sources are IDs (or ``{id: filename}``) instead.
    cell_files : CellFiles, optional
        Folder to load from. Each ID in ``cells`` loads ``{id}.osy`` through it,
        keeping its settings, such as ``use_https``. Without ``cells``, every
        ``.osy`` file in the folder is loaded.
    n_threads : int, default 1
        Number of cells to load concurrently. At most ``2 * n_threads`` cells
        are loaded ahead of the consumer.
    errors : {"raise", "skip"}, default "raise"
        With ``"skip"``, a cell that fails to load is reported with a warning
        and left out.

    Yields
    ------
    tuple
        ``(id, cell)`` for each cell that loaded.

    Examples
    --------
    >>> paths = {rid: f"gs://bucket/cells/{rid}.osy" for rid in root_ids}
    >>> for root_id, cell in ossify.load_cells(paths, n_threads=8):
    ...     process(root_id, cell)

    From a folder of cells, some or all:

    >>> files = ossify.CellFiles("gs://bucket/cells")
    >>> for root_id, cell in ossify.load_cells(root_ids, cell_files=files):
    ...     process(root_id, cell)
    >>> for root_id, cell in ossify.load_cells(files, n_threads=8):
    ...     process(root_id, cell)
    """
    if errors not in ("raise", "skip"):
        raise ValueError(f"errors must be 'raise' or 'skip', got {errors!r}")
    if n_threads < 1:
        raise ValueError(f"n_threads must be at least 1, got {n_threads}")
    if isinstance(cells, CellFiles):
        if cell_files is not None:
            raise ValueError("Pass a CellFiles as cells or as cell_files, not both.")
        cells, cell_files = None, cells
    if cells is None:
        if cell_files is None:
            raise TypeError("load_cells needs cells, cell_files, or both.")
        cells = cell_files.list()
        by_id = False
    else:
        by_id = cell_files is not None
    if isinstance(cells, (str, bytes, os.PathLike, Cell)):
        raise TypeError(
            "cells must be a collection of cells or paths; wrap a single cell "
            "or path in a list."
        )
    if isinstance(cells, Mapping):
        items: Iterable[tuple[Any, CellSource]] = cells.items()
    elif by_id:
        items = ((cid, f"{cid}.{OSSIFY_EXTENSION}") for cid in cells)
    else:
        items = ((None, source) for source in cells)

    def _read(source: CellSource) -> Any:
        if cell_files is not None:
            if not isinstance(source, str):
                raise TypeError(
                    f"With cell_files, sources must be filenames, got "
                    f"{type(source).__name__}."
                )
            return cell_files.load(source)
        if isinstance(source, (str, os.PathLike)):
            return load_cell(str(source))
        return source

    def _load(item: tuple[Any, CellSource]) -> tuple[Any, Optional[Cell]]:
        key, source = item
        try:
            cell = _read(source)
            if not isinstance(cell, Cell):
                raise TypeError(f"Expected a Cell or path, got {type(cell).__name__}.")
        except Exception as e:
            if errors == "raise":
                raise
            label = key if key is not None else source
            warnings.warn(f"Skipping {label}: {e}", stacklevel=4)
            return key, None
        return (cell.name if key is None else key), cell

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        pending: deque = deque()
        item_iter = iter(items)
        for item in item_iter:
            pending.append(pool.submit(_load, item))
            if len(pending) >= 2 * n_threads:
                break
        while pending:
            key, cell = pending.popleft().result()
            next_item = next(item_iter, None)
            if next_item is not None:
                pending.append(pool.submit(_load, next_item))
            if cell is not None:
                yield key, cell


def export_skeleton_arrays(
    source: Union[Cell, GraphLayer],
    features: Optional[Union[str, Sequence[str]]] = None,
    *,
    layer: str = Cell.SKEL_LN,
    categories: Optional[Mapping[str, Mapping[Any, int]]] = None,
) -> dict:
    """Extract vertices, edges and per-vertex features as plain arrays.

    The output is format-neutral: it is what skeleton writers need, such as
    ``nglui.skeletons.SkeletonManager.upload_skeleton`` for Neuroglancer
    precomputed skeletons, whose keyword arguments it matches. Any layer with
    edges works, including graph layers, since a viewer only needs vertices and
    edges.

    Parameters
    ----------
    source : Cell or GraphLayer
        A cell, or a skeleton or graph layer.
    features : str or sequence of str, optional
        Layer features to include as per-vertex arrays.
    layer : str, default "skeleton"
        Layer to use when ``source`` is a cell.
    categories : mapping of str to mapping, optional
        Codebooks for non-numeric features, ``{feature: {value: code}}``.
        Values are replaced by their integer codes; a value missing from the
        codebook raises an error, so codes stay stable across cells. Every key
        must be in ``features``.

    Returns
    -------
    dict
        ``vertices`` (N x 3), ``edges`` (M x 2 positional indices) and
        ``vertex_attribute_data`` (feature name to length-N numeric array).
        Booleans become ``uint8``; other numeric dtypes are kept.

    Examples
    --------
    >>> manager = nglui.skeletons.SkeletonManager(
    ...     client, "gs://bucket/skeletons", vertex_attributes=["radius", "compartment"]
    ... )
    >>> for root_id, cell in ossify.load_cells(paths, n_threads=8):
    ...     manager.upload_skeleton(
    ...         root_id, **ossify.export_skeleton_arrays(cell, ["radius", "compartment"])
    ...     )
    """
    if isinstance(source, GraphLayer):
        resolved = source
    elif isinstance(source, Cell):
        if layer not in source.layers:
            raise KeyError(
                f"Cell {source.name} has no layer {layer!r}. "
                f"Available layers: {source.layers.names}"
            )
        resolved = source.layers[layer]
        if not isinstance(resolved, GraphLayer):
            raise TypeError(
                f"Layer {layer!r} is a {type(resolved).__name__}; only layers "
                "with edges (skeletons and graphs) can be exported as skeletons."
            )
    else:
        raise TypeError(f"Expected a Cell or GraphLayer, got {type(source).__name__}.")

    if features is None:
        names: list[str] = []
    elif isinstance(features, str):
        names = [features]
    else:
        names = list(features)
    categories = dict(categories or {})
    unused = set(categories) - set(names)
    if unused:
        raise ValueError(
            f"categories given for {sorted(unused)}, which are not in features."
        )
    missing = [name for name in names if name not in resolved.feature_names]
    if missing:
        raise KeyError(
            f"Layer has no feature(s) {missing}. "
            f"Available features: {resolved.feature_names}"
        )

    attributes = {}
    for name in names:
        values = resolved.get_feature(name)
        if name in categories:
            series = pd.Series(np.asarray(values, dtype=object))
            codes = series.map(dict(categories[name]))
            unmapped = codes.isna()
            if unmapped.any():
                bad = pd.unique(series[unmapped])[:10].tolist()
                raise ValueError(f"Values of {name!r} not in its codebook: {bad}")
            attributes[name] = codes.to_numpy().astype(np.int64)
            continue
        values = np.asarray(values)
        if values.dtype.kind == "b":
            values = values.astype(np.uint8)
        if values.dtype.kind not in "iuf":
            raise TypeError(
                f"Feature {name!r} has dtype {values.dtype}; pass a codebook in "
                "categories to export non-numeric features."
            )
        attributes[name] = values

    return {
        "vertices": np.asarray(resolved.vertices),
        "edges": np.asarray(resolved.edges_positional).reshape(-1, 2),
        "vertex_attribute_data": attributes,
    }


ANNOTATION_POSITION_COLUMNS = ("x", "y", "z")


def export_annotation_table(
    cell: Cell,
    annotation: str,
    features: Optional[Union[str, Sequence[str]]] = None,
    *,
    source_layers: Optional[Union[str, Sequence[str]]] = None,
) -> pd.DataFrame:
    """Flatten a point annotation into a table of positions and features.

    The output is format-neutral, one row per point, for annotation writers
    such as ``nglui.precomputed.PointAnnotationWriter``. Features can come from
    the annotation itself or from the cell's morphology: a feature the
    annotation does not have is mapped onto its points through their links,
    so synapses can carry, for example, the compartment of the skeleton
    vertex they sit on.

    Parameters
    ----------
    cell : Cell
        The cell holding the annotation.
    annotation : str
        Name of a point annotation, such as ``"pre_syn"``.
    features : str or sequence of str, optional
        Features to include. Names found on the annotation are copied; others
        are mapped from the morphology layers with `Cell.get_features`.
    source_layers : str or sequence of str, optional
        Morphology layers to map features from, when a feature name exists on
        more than one layer.

    Returns
    -------
    pd.DataFrame
        Indexed like the annotation (for synapses, the synapse ID), with
        position columns ``x``, ``y``, ``z`` followed by the features in the
        order given.

    Examples
    --------
    >>> table = ossify.export_annotation_table(cell, "post_syn", ["size", "compartment"])
    """
    if annotation not in cell.annotations.names:
        raise KeyError(
            f"Cell {cell.name} has no annotation {annotation!r}. "
            f"Available annotations: {cell.annotations.names}"
        )
    points = cell.annotations[annotation]
    if features is None:
        names: list[str] = []
    elif isinstance(features, str):
        names = [features]
    else:
        names = list(features)
    clash = [name for name in names if name in ANNOTATION_POSITION_COLUMNS]
    if clash:
        raise ValueError(f"Feature names {clash} clash with the position columns.")

    table = pd.DataFrame(
        np.asarray(points.vertices),
        index=points.nodes.index,
        columns=list(ANNOTATION_POSITION_COLUMNS),
    )
    own = [name for name in names if name in points.feature_names]
    mapped = [name for name in names if name not in own]
    for name in own:
        table[name] = points.nodes[name].to_numpy()
    if mapped:
        try:
            values = cell.get_features(
                mapped, target_layer=annotation, source_layers=source_layers
            )
        except ValueError as e:
            raise ValueError(
                f"Cannot map {mapped} onto annotation {annotation!r} of cell "
                f"{cell.name}: {e}. Features not on the annotation are mapped from "
                "the morphology, which needs the annotation to be linked to it."
            ) from e
        for name in mapped:
            table[name] = values[name].reindex(table.index).to_numpy()
    return table[list(ANNOTATION_POSITION_COLUMNS) + names]


def export_swc_dataframe(
    skeleton: SkeletonLayer,
    compartment: Optional[Union[str, list]] = None,
    compartment_mapping: Optional[dict] = None,
    radius: Optional[Union[str, list]] = None,
    rescale: Optional[float] = None,
    rescale_radius: bool = True,
    default_compartment_label: int = 0,
    default_radius: float = 1.0,
) -> pd.DataFrame:
    """Build a SWC-format DataFrame from a :class:`SkeletonLayer`.

    See https://swc-specification.readthedocs.io/en/latest/swc.html for
    the SWC format specification.

    Parameters
    ----------
    skeleton : SkeletonLayer
        Skeleton to export.
    compartment : str, list, or None, optional
        Feature name(s) to use for SWC type labels. If a string, looks up
        a single feature; if a list, tries each in order and uses the first
        found. If None, uses *default_compartment_label* for all nodes.
    compartment_mapping : dict, optional
        Mapping from original compartment values to SWC type integers.
        Applied after reading the feature. Unmapped values fall back to
        *default_compartment_label*.
    radius : str, list, or None, optional
        Feature name(s) to use for radius values. Same lookup rules as
        *compartment*. If None, uses *default_radius* for all nodes.
    rescale : float, optional
        Factor to multiply all coordinates by (e.g., 0.001 to convert
        nm → µm). Applied to radii as well unless *rescale_radius* is False.
    rescale_radius : bool, default True
        Whether to apply *rescale* to radius values.
    default_compartment_label : int, default 0
        SWC type code for nodes without a compartment annotation.
    default_radius : float, default 1.0
        Radius for nodes without a radius feature.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``["id", "type", "x", "y", "z", "radius",
        "parent"]`` in topological order (parents before children).
    """
    from collections import deque

    if isinstance(skeleton, Cell):
        skeleton = skeleton.skeleton
        if skeleton is None:
            raise ValueError("Cell has no skeleton layer.")
    elif not isinstance(skeleton, SkeletonLayer):
        raise ValueError("Object must be a Cell or a SkeletonLayer")

    n = skeleton.n_vertices
    verts = skeleton.vertices.copy()
    parent_arr = skeleton.parent_node_array

    # --- BFS from root for topological ordering ---
    root_pos = skeleton.root_positional
    if root_pos is None:
        raise ValueError("Skeleton has no root node.")

    children: list[list[int]] = [[] for _ in range(n)]
    for child_pos in range(n):
        p = parent_arr[child_pos]
        if p >= 0:
            children[p].append(child_pos)

    topo_order: list[int] = []
    queue: deque[int] = deque([root_pos])
    while queue:
        node = queue.popleft()
        topo_order.append(node)
        queue.extend(children[node])

    # Map positional index → 1-based SWC id in topo order
    pos_to_swc_id = np.empty(n, dtype=int)
    for swc_id_minus1, pos_idx in enumerate(topo_order):
        pos_to_swc_id[pos_idx] = swc_id_minus1 + 1

    # --- Resolve compartment ---
    comp_values = np.full(n, default_compartment_label, dtype=int)
    if compartment is not None:
        if isinstance(compartment, str):
            compartment = [compartment]
        for feat_name in compartment:
            try:
                raw = skeleton.get_feature(feat_name)
                if compartment_mapping is not None:
                    comp_values = np.array(
                        [
                            compartment_mapping.get(v, default_compartment_label)
                            for v in raw
                        ],
                        dtype=int,
                    )
                else:
                    comp_values = np.asarray(raw, dtype=int)
                break
            except KeyError:
                continue

    # --- Resolve radius ---
    rad_values = np.full(n, default_radius, dtype=float)
    if radius is not None:
        if isinstance(radius, str):
            radius = [radius]
        for feat_name in radius:
            try:
                rad_values = np.asarray(skeleton.get_feature(feat_name), dtype=float)
                break
            except KeyError:
                continue

    # --- Apply rescaling ---
    if rescale is not None:
        verts = verts * rescale
        if rescale_radius:
            rad_values = rad_values * rescale

    # --- Build output rows in topo order ---
    swc_ids = np.arange(1, n + 1)
    swc_parents = np.empty(n, dtype=int)
    swc_types = np.empty(n, dtype=int)
    swc_x = np.empty(n)
    swc_y = np.empty(n)
    swc_z = np.empty(n)
    swc_r = np.empty(n)

    for out_idx, pos_idx in enumerate(topo_order):
        swc_types[out_idx] = comp_values[pos_idx]
        swc_x[out_idx] = verts[pos_idx, 0]
        swc_y[out_idx] = verts[pos_idx, 1]
        swc_z[out_idx] = verts[pos_idx, 2]
        swc_r[out_idx] = rad_values[pos_idx]
        p = parent_arr[pos_idx]
        swc_parents[out_idx] = -1 if p < 0 else pos_to_swc_id[p]

    return pd.DataFrame(
        {
            "id": swc_ids,
            "type": swc_types,
            "x": swc_x,
            "y": swc_y,
            "z": swc_z,
            "radius": swc_r,
            "parent": swc_parents,
        }
    )


def export_swc(
    cell: Union[Cell, SkeletonLayer],
    file: Union[str, os.PathLike, BinaryIO, None] = None,
    resample_distance: Optional[float] = None,
    compartment: Optional[Union[str, list]] = None,
    compartment_mapping: Optional[dict] = None,
    radius: Optional[Union[str, list]] = None,
    rescale: Optional[float] = None,
    rescale_radius: bool = True,
    default_compartment_label: int = 0,
    default_radius: float = 1.0,
    header: Optional[str] = None,
) -> None:
    """Export the skeleton layer of a Cell as an SWC file.

    See https://swc-specification.readthedocs.io/en/latest/swc.html for
    the SWC format specification.

    Parameters
    ----------
    cell : Cell
        The Cell object containing the skeleton to export.
    file : str, path-like, binary file object, or None, optional
        Destination. If None, writes to ``"<cell.name>.swc"`` in the
        current directory. Strings and path-like objects are treated as
        file paths; anything else is treated as a writable file object.
    resample_distance : float, optional
        If provided, resample the skeleton to approximately this vertex
        spacing before export. Uses :meth:`SkeletonLayer.resample`.
        The distance is in the skeleton's native coordinate units
        (before any *rescale* is applied).
    compartment : str, list, or None, optional
        Feature name(s) to use for SWC type labels.
    compartment_mapping : dict, optional
        Mapping from feature values to SWC type integers.
    radius : str, list, or None, optional
        Feature name(s) to use for radius values.
    rescale : float, optional
        Factor to multiply coordinates by (e.g., 0.001 for nm → µm).
    rescale_radius : bool, default True
        Whether to apply *rescale* to radius values.
    default_compartment_label : int, default 0
        SWC type for nodes without compartment annotation.
    default_radius : float, default 1.0
        Radius for nodes without radius feature.
    header : str, optional
        Comment text prepended to the file (each line gets ``# `` prefix
        if not already present).
    """
    if isinstance(cell, Cell):
        sk = cell.skeleton
        if sk is None:
            raise ValueError("Cell has no skeleton layer.")
    elif not isinstance(cell, SkeletonLayer):
        raise ValueError("Object must be a Cell or a SkeletonLayer")
    else:
        sk = cell

    if resample_distance is not None:
        sk = sk.resample(spacing=resample_distance)

    df = export_swc_dataframe(
        sk,
        compartment=compartment,
        compartment_mapping=compartment_mapping,
        radius=radius,
        rescale=rescale,
        rescale_radius=rescale_radius,
        default_compartment_label=default_compartment_label,
        default_radius=default_radius,
    )

    lines: list[str] = []
    if header is not None:
        for line in header.splitlines():
            if not line.startswith("#"):
                line = f"# {line}"
            lines.append(line)

    for row in df.itertuples(index=False):
        lines.append(
            f"{row.id} {row.type} {row.x:.6g} {row.y:.6g} {row.z:.6g} "
            f"{row.radius:.6g} {row.parent}"
        )

    text = "\n".join(lines) + "\n"

    if file is None:
        file = f"{cell.name}.swc"

    try:
        path_str = os.fspath(file)
        with open(path_str, "w") as f:
            f.write(text)
    except TypeError:
        if hasattr(file, "write"):
            if "b" in getattr(file, "mode", ""):
                file.write(text.encode("utf-8"))
            else:
                file.write(text)
        else:
            raise TypeError(f"Cannot write to {type(file)}")


def load_swc(
    source: Union[str, os.PathLike, BinaryIO],
    name: Optional[str] = None,
    rescale: Optional[float] = None,
) -> SkeletonLayer:
    """Load an SWC file and return a :class:`SkeletonLayer`.

    See https://swc-specification.readthedocs.io/en/latest/swc.html for
    the SWC format specification.

    Parameters
    ----------
    source : str, path-like, or binary/text file object
        Path to an ``.swc`` file or an open file object.
    name : str, optional
        Name for the resulting skeleton layer. Defaults to the filename
        stem (without extension) or ``"swc"``.
    rescale : float, optional
        Factor to multiply coordinates and radii by after reading (e.g.,
        1000.0 to convert the standard SWC µm to nm).

    Returns
    -------
    SkeletonLayer
        Skeleton with ``"compartment"`` and ``"radius"`` features.
    """
    # --- Read lines ---
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if name is None:
            name = path.stem
        with open(path, "r") as f:
            raw_lines = f.readlines()
    else:
        raw_lines = source.read()
        if isinstance(raw_lines, bytes):
            raw_lines = raw_lines.decode("utf-8")
        raw_lines = raw_lines.splitlines(keepends=True)
        if name is None:
            name = "swc"

    # --- Parse data lines (skip comments) ---
    ids: list[int] = []
    types: list[int] = []
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    radii: list[float] = []
    parents: list[int] = []

    for line in raw_lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        ids.append(int(parts[0]))
        types.append(int(parts[1]))
        xs.append(float(parts[2]))
        ys.append(float(parts[3]))
        zs.append(float(parts[4]))
        radii.append(float(parts[5]))
        parents.append(int(parts[6]))

    n = len(ids)
    if n == 0:
        raise ValueError("No data points found in SWC file.")

    vertices = np.column_stack([xs, ys, zs])
    radii_arr = np.array(radii, dtype=float)

    # --- Map SWC IDs → positional indices ---
    id_to_pos = {swc_id: pos for pos, swc_id in enumerate(ids)}

    # --- Build edges as [child_positional, parent_positional] ---
    edge_list: list[list[int]] = []
    root_pos: Optional[int] = None
    for pos, parent_id in enumerate(parents):
        if parent_id == -1:
            root_pos = pos
        else:
            if parent_id not in id_to_pos:
                raise ValueError(
                    f"SWC node {ids[pos]} references undefined parent {parent_id}."
                )
            edge_list.append([pos, id_to_pos[parent_id]])

    edges = np.array(edge_list, dtype=int) if edge_list else np.empty((0, 2), dtype=int)

    # --- Apply rescaling ---
    if rescale is not None:
        vertices = vertices * rescale
        radii_arr = radii_arr * rescale

    return SkeletonLayer(
        name=name,
        vertices=vertices,
        edges=edges,
        root=root_pos,
        features={
            "compartment": np.array(types, dtype=int),
            "radius": radii_arr,
        },
    )


class MeshworkImporter:
    NULL_VERSION = 1

    def __init__(self, filename: Union[str, BinaryIO], l2_skeleton: bool = True):
        try:
            import h5py

            self.h5py = h5py
        except ImportError:
            self.h5py = None
            raise ImportError(
                "h5py is required to import legacy MeshWork files. Install ossify with `pip install ossify[legacy]` to enable importing legacy meshwork files."
            )
        self.file = filename
        self.l2_skeleton = l2_skeleton

        self.meta = None
        self.cell = None
        self.mesh_mask = None
        self.node_mask = None
        self.anno_load_function = {
            1: self._load_dataframe_pandas,
            2: self._load_dataframe_generic,
        }
        self.annotation_dfs = None

    def import_cell(self, process_pcg_skel: bool = False) -> tuple[Cell, np.ndarray]:
        self.import_metadata()
        self.cell = Cell(name=self.meta.get("seg_id", "unknown"), meta=self.meta)

        self.import_mesh(self.l2_skeleton)
        self.import_skeleton()
        self.import_annotations()
        if process_pcg_skel:
            cell_out = _process_pcg_skel_import(self.cell)
            return cell_out, self.node_mask
        else:
            return self.cell, self.node_mask

    @property
    def version(self):
        return self.meta.get("version", self.NULL_VERSION)

    def _load_dataframe_generic(self, table_name):
        key = f"annotations/{table_name}/data"
        with self.h5py.File(self.file, "r") as f:
            dat = f[key][()].tobytes()
            df = pd.DataFrame.from_records(orjson.loads(dat))
            try:
                df.index = np.array(df.index, dtype="int")
            except:
                pass
        return df

    def _load_dataframe_pandas(self, table_name):
        return pd.read_hdf(self.file, f"annotations/{table_name}/data")

    def import_metadata(self):
        meta = {}
        with self.h5py.File(self.file, "r") as f:
            meta["seg_id"] = f.attrs.get("seg_id", None)
            meta["voxel_resolution"] = f.attrs.get("voxel_resolution", None)
            meta["version"] = f.attrs.get("version", self.NULL_VERSION)
        self.meta = meta

    def import_mesh(self, l2_skeleton: bool = True):
        with self.h5py.File(self.file, "r") as f:
            verts = f["mesh/vertices"][()]
            faces = f["mesh/faces"][()]
            if len(faces.shape) == 1:
                faces = faces.reshape(-1, 3)

            if "link_edges" in f["mesh"].keys():
                link_edges = f["mesh/link_edges"][()]
            else:
                link_edges = None

            node_mask = f["mesh/node_mask"][()]
            voxel_scaling = f["mesh"].attrs.get("voxel_scaling", None)
            mesh_mask = f["mesh/mesh_mask"][()]

        if voxel_scaling is None:
            voxel_scaling = np.atleast_2d(np.asarray([1.0, 1.0, 1.0]))
        verts = verts * voxel_scaling

        if l2_skeleton:
            self.cell.add_graph(
                vertices=verts,
                edges=link_edges,
            )
        else:
            self.cell.add_mesh(
                vertices=verts,
                faces=faces,
            )
        self.mesh_mask = mesh_mask
        self.node_mask = node_mask

    def import_skeleton(self):
        with self.h5py.File(self.file, "r") as f:
            if "skeleton" not in f:
                return

            if "meta" in f["skeleton"].keys():
                meta = orjson.loads(f["skeleton/meta"][()].tobytes())
            else:
                meta = {}

            verts = f["skeleton/vertices"][()]
            edges = f["skeleton/edges"][()]
            root = f["skeleton/root"][()]
            mesh_to_skel_map = f["skeleton/mesh_to_skel_map"][()]

            if "radius" in f["skeleton"].keys():
                radius = f["skeleton/radius"][()]
            else:
                radius = None
            voxel_scaling = f["skeleton"].attrs.get("voxel_scaling", None)

            if voxel_scaling is None:
                voxel_scaling = np.atleast_2d(np.asarray([1.0, 1.0, 1.0]))
            verts = verts * voxel_scaling

        if self.l2_skeleton:
            source_layer = "graph"
        else:
            source_layer = "mesh"
        self.cell.add_skeleton(
            vertices=verts,
            edges=edges,
            root=root,
            features={"radius": radius} if radius is not None else None,
            linkage=Link(
                mesh_to_skel_map, source=source_layer, map_value_is_index=False
            ),
        )

    def import_annotations(self):
        with self.h5py.File(self.file, "r") as f:
            if "annotations" not in f:
                return {}
            table_names = list(f["annotations"].keys())

            annotation_dfs = {}
            for table_name in table_names:
                annotation_dfs[table_name] = {}
                annotation_dfs[table_name]["data"] = self.anno_load_function[
                    self.version
                ](table_name)
                dset = f[f"annotations/{table_name}"]
                annotation_dfs[table_name]["anchor_to_mesh"] = bool(
                    dset.attrs.get("anchor_to_mesh")
                )
                annotation_dfs[table_name]["point_column"] = dset.attrs.get(
                    "point_column", None
                )
                annotation_dfs[table_name]["max_distance"] = dset.attrs.get(
                    "max_distance"
                )
                if bool(dset.attrs.get("defined_index", False)):
                    annotation_dfs[table_name]["index_column"] = dset.attrs.get(
                        "index_column", None
                    )
        for name, df_info in annotation_dfs.items():
            df = df_info["data"]

            pt_col = df.get("point_column", None)
            if pt_col is None:
                vertices_from_linkage = True
                spatial_cols = None
            else:
                vertices_from_linkage = False
                spatial_cols = utils.process_spatial_columns(pt_col)
                for ii, c in enumerate(spatial_cols):
                    df[c] = df[pt_col].values[:, ii]
                df.drop(columns=[pt_col], inplace=True)

            linkage_col = df_info.get("index_column")
            mapping = df[linkage_col].values
            df.drop(columns=[linkage_col], inplace=True)

            if self.l2_skeleton:
                target = "graph"
            else:
                target = "mesh"

            self.cell.add_point_annotations(
                name,
                vertices=df,
                spatial_columns=None,
                linkage=Link(
                    mapping=mapping,
                    target=target,
                    map_value_is_index=False,
                ),
                vertices_from_linkage=vertices_from_linkage,
            )
