import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator, Optional, Union

import fastremap
import numpy as np
import pandas as pd
from scipy import sparse, stats

from ._sync.base import DEFAULT_SPATIAL_COLUMNS


def majority_agg() -> Callable:
    """Return the most common value in x, ignoring NaNs. Used for "majority" aggregation"""

    def mode_func(x, nan_policy="omit"):
        return stats.mode(x, nan_policy=nan_policy)[0]

    return mode_func


def single_path_length(
    path: np.ndarray, vertices: np.ndarray, edges: np.ndarray
) -> float:
    """Path length of a single set of vertices specified by `path`."""
    vertices = np.asarray(vertices)
    edges = np.asarray(edges)
    return np.linalg.norm(vertices[path[1:]] - vertices[path[:-1]], axis=1).sum()


def remap_vertices_and_edges(
    id_list: np.ndarray,
    edgelist: np.ndarray,
) -> tuple[dict, np.ndarray]:
    """Remap unique ids in a list to 0-N-1 range and remap edges accordingly."""

    id_map = {int(lid): ii for ii, lid in enumerate(id_list)}
    edgelist_new = fastremap.remap(
        edgelist,
        id_map,
    )
    return id_map, edgelist_new


def process_spatial_columns(
    col_names: Optional[Union[str, list]] = None,
) -> list[str]:
    """
    Process spatial column names into a standard format.
    """
    if col_names is None:
        col_names = DEFAULT_SPATIAL_COLUMNS
    if isinstance(col_names, str):
        col_names = [
            f"{col_names}_x",
            f"{col_names}_y",
            f"{col_names}_z",
        ]
    return col_names


def process_vertices(
    vertices: Union[np.ndarray, pd.DataFrame],
    spatial_columns: Optional[list] = None,
    features: Optional[Union[dict, pd.DataFrame]] = None,
    vertex_index: Optional[Union[str, np.ndarray]] = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    "Process vertices and features into a DataFrame and column features."
    if isinstance(vertices, np.ndarray) or isinstance(vertices, list):
        spatial_columns = ["x", "y", "z"]
        vertices = pd.DataFrame(np.array(vertices), columns=spatial_columns)

    if spatial_columns is None:
        if vertices.shape[1] != 3:
            raise ValueError(
                '"Vertices must have 3 columns for x, y, z coordinates if no spatial_columns are provided.'
            )
        spatial_columns = vertices.columns
    else:
        # Only a string names a column to hold out of the implicit features; an
        # array-like vertex_index supplies the ids directly. Plain truthiness
        # raises on an array of more than one element.
        if isinstance(vertex_index, str):
            implicit_feature_columns = list(
                vertices.columns[
                    ~vertices.columns.isin(spatial_columns + [vertex_index])
                ]
            )
        else:
            implicit_feature_columns = list(
                vertices.columns[~vertices.columns.isin(spatial_columns)]
            )

    if isinstance(features, dict):
        features = pd.DataFrame(features, index=vertices.index)
        if features.shape[0] != vertices.shape[0]:
            raise ValueError("features must have the same number of rows as vertices.")
    elif features is None:
        features = pd.DataFrame(index=vertices.index)

    feature_columns = list(features.columns) + implicit_feature_columns

    vertices = vertices.merge(
        features,
        left_index=True,
        right_index=True,
        how="left",
    )
    if vertex_index is not None:
        vertices = vertices.set_index(vertex_index)

    # Ensure spatial coordinates are stored as float. A single non-numeric or
    # object-dtype column would otherwise force the whole (N, 3) block to
    # object dtype when accessed via `.values`, which breaks downstream
    # consumers (e.g. scipy interpolators reject object arrays).
    for col in spatial_columns:
        try:
            vertices[col] = vertices[col].astype(float)
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"Spatial column {col!r} could not be cast to float: {e}"
            ) from e

    return vertices, spatial_columns, feature_columns


def build_csgraph(
    vertices: np.ndarray,
    edges: np.ndarray,
    euclidean_weight: bool = True,
    directed: bool = False,
) -> sparse.csr_matrix:
    """
    Builds a csr graph from vertices and edges, with optional control
    over weights as boolean or based on Euclidean distance.
    """
    edges = edges[edges[:, 0] != edges[:, 1]]
    if euclidean_weight:
        xs = vertices[edges[:, 0]]
        ys = vertices[edges[:, 1]]
        weights = np.linalg.norm(xs - ys, axis=1)
        use_dtype = np.float32
    else:
        weights = np.ones((len(edges),)).astype(np.int8)
        use_dtype = np.int8

    if directed:
        edges = edges.T
    else:
        edges = np.concatenate([edges.T, edges.T[[1, 0]]], axis=1)
        weights = np.concatenate([weights, weights]).astype(dtype=use_dtype)

    csgraph = sparse.csr_matrix(
        (weights, edges),
        shape=[
            len(vertices),
        ]
        * 2,
        dtype=use_dtype,
    )

    return csgraph


def connected_component_slice(
    G: sparse.csr_matrix, ind: Optional[int] = None, return_boolean: bool = False
) -> np.ndarray:
    """
    Gets a numpy slice of the connected component corresponding to a
    given index. If no index is specified, the slice is of the largest
    connected component.
    """
    _, features = sparse.csgraph.connected_components(G)
    if ind is None:
        feature_vals, cnt = np.unique(features, return_counts=True)
        ind = np.argmax(cnt)
        feature = feature_vals[ind]
    else:
        feature = features[ind]

    if return_boolean:
        return features == feature
    else:
        return np.flatnonzero(features == feature)


def find_far_points_graph(
    mesh_graph: sparse.csr_matrix,
    start_ind: Optional[int] = None,
    multicomponent: bool = False,
) -> tuple:
    """
    Finds the maximally far point along a graph by bouncing from farthest point
    to farthest point.
    """
    d = 0
    dn = 1

    if start_ind is None:
        if multicomponent:
            a = connected_component_slice(mesh_graph)[0]
        else:
            a = 0
    else:
        a = start_ind
    b = 1

    k = 0
    pred = None
    ds = None
    while 1:
        k += 1
        dsn, predn = sparse.csgraph.dijkstra(
            mesh_graph, False, a, return_predecessors=True
        )
        if multicomponent:
            dsn[np.isinf(dsn)] = -1
        bn = np.argmax(dsn)
        dn = dsn[bn]
        if dn > d:
            b = a
            a = bn
            d = dn
            pred = predn
            ds = dsn
        else:
            break

    return b, a, pred, d, ds


def get_supervoxel_column(pt_column: str) -> str:
    return pt_column.replace("_root_id", "_supervoxel_id")


def get_l2id_column(pt_column: str) -> str:
    return pt_column.replace("_root_id", "_l2_id")


# Logger names whose records suppress_output is dropping in the current thread
# (or task). "" stands for every logger. Kept per context, so a thread inside
# suppress_output never silences another.
_suppressed_loggers: ContextVar[frozenset] = ContextVar(
    "ossify_suppressed_loggers", default=frozenset()
)


class _SuppressFilter(logging.Filter):
    """Drop records from loggers that suppress_output silences in this context.

    Installed on handlers and left there: it passes everything when the
    current context suppresses nothing.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        names = _suppressed_loggers.get()
        if not names:
            return True
        return not any(
            name == "" or record.name == name or record.name.startswith(name + ".")
            for name in names
        )


_suppress_filter = _SuppressFilter()


def _install_suppress_filter() -> None:
    """Attach the filter to every handler a record could reach.

    Filtering at the handlers rather than the loggers catches records from
    child loggers too, including ones created later: a logger's own filters
    see only what is logged on it, but every handler a record propagates to
    runs its filters. Called on each use, to pick up handlers added since.
    """
    loggers = [logging.getLogger()] + [
        logger
        for logger in list(logging.Logger.manager.loggerDict.values())
        if isinstance(logger, logging.Logger)
    ]
    handlers = {id(h): h for logger in loggers for h in logger.handlers}
    if logging.lastResort is not None:
        handlers[id(logging.lastResort)] = logging.lastResort
    for handler in handlers.values():
        handler.addFilter(_suppress_filter)  # no-op if already there


@contextmanager
def suppress_output(package: Optional[str] = None) -> Iterator[None]:
    """Silence log records from the current thread while the block runs.

    Used around CAVEclient calls, which report through ``logging``. Only
    records logged by the thread inside the block are dropped: other threads,
    and output that does not go through ``logging``, are untouched, and no
    stream or logger level is changed.

    Parameters
    ----------
    package : Optional[str]
        Name of the logger to silence, along with its descendants. If None,
        every logger is silenced.

    Notes
    -----
    Records logged by threads that the block's code starts itself are not
    silenced, since they do not share its context, and nor are records sent
    to a handler first added inside the block.

    Examples
    --------
    >>> with suppress_output("caveclient"):
    ...     df = client.materialize.live_live_query(...)
    """
    name = package or ""
    _install_suppress_filter()
    token = _suppressed_loggers.set(_suppressed_loggers.get() | {name})
    try:
        yield
    finally:
        _suppressed_loggers.reset(token)
