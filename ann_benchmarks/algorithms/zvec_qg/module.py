"""ANN-Benchmarks adapter for read-only Zvec Collection internal-ID queries."""
import inspect
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..base.module import BaseANN

# Pin the measured defaults even when a future native wheel changes its own.
SEARCH_DEFAULTS = {"capacity": 128, "route_beam": 1, "uncertainty_bonus": 0.0}


def load_profile(metric, dimension, preset):
    datasets = {("euclidean", 128): "sift", ("euclidean", 960): "gist", ("angular", 100): "glove"}
    dataset = datasets.get((metric, dimension))
    if not dataset:
        raise ValueError(f"No Zvec QG preset for metric={metric!r}, dimension={dimension}")
    if preset in ("n32", "n64"):
        preset = f"{dataset}-{preset}-gaussian.json"

    defaults = Path(__file__).with_name("configs")
    directory = Path(os.environ.get("ZVEC_QG_PRESET_DIR", defaults))
    profile = json.loads((directory / preset).read_text())
    if (metric, dimension) != (profile["metric"], profile["dimension"]):
        raise ValueError("Dataset metric/dimension differs from the QG preset")
    return Path(preset).stem, profile


class ZvecCollectionInternalIds(BaseANN):
    batch_size = 32

    def __init__(self, metric, dimension, preset):
        import zvec

        if "vectors" not in inspect.signature(zvec.Collection.query_internal_ids).parameters:
            raise RuntimeError("Install a zvec build with the NumPy overload of Collection.query_internal_ids")
        self.zvec = zvec
        self.preset, self.profile = load_profile(metric, dimension, preset)
        self.metric = {"angular": zvec.MetricType.COSINE, "euclidean": zvec.MetricType.L2}[metric]
        self.name = f"zvec_qg {self.profile['dataset']} {self.preset}"
        self.collection = None
        self.temp = None
        self.setting = None

    def _build(self, path, X):
        zvec = self.zvec
        schema = zvec.CollectionSchema("benchmark", vectors=zvec.VectorSchema(
            "v", zvec.DataType.VECTOR_FP32, X.shape[1], index_param=zvec.FlatIndexParam(self.metric)))
        writer = zvec.create_and_open(str(path), schema)
        try:
            for start in range(0, len(X), 1024):
                docs = [zvec.Doc(id=str(start + j), vectors={"v": row})
                        for j, row in enumerate(X[start:start + 1024])]
                for result in writer.insert(docs):
                    if not result.ok():
                        raise RuntimeError(str(result))
            writer.optimize()
            writer.create_index("v", zvec.QuantizedGraphIndexParam(self.metric, self.profile["build"]))
        finally:
            writer.close()

    def fit(self, X):
        if self.collection is not None:
            raise RuntimeError("Close the current collection before fitting again")
        if X.dtype != np.float32 or not X.flags.c_contiguous or list(X.shape) != self.profile["train_shape"]:
            raise ValueError("Expected contiguous FP32 training vectors matching the preset shape")
        try:
            self.temp = TemporaryDirectory()
            path = Path(self.temp.name) / "collection"
            self._build(path, X)
            self.collection = self.zvec.open(str(path), self.zvec.CollectionOption(read_only=True))
            field = self.collection.schema.vector("v")
            if (self.collection.stats.doc_count != len(X) or field is None or
                    field.dimension != X.shape[1] or field.data_type != self.zvec.DataType.VECTOR_FP32 or
                    field.index_param.type != self.zvec.IndexType.QUANTIZED_GRAPH or
                    field.index_param.metric_type != self.metric or field.index_param.options != self.profile["build"]):
                raise ValueError("Collection schema, graph options or row count differs from the preset")
            for start in range(0, len(X), 8192):
                rows = range(start, min(start + 8192, len(X)))
                if self.collection.resolve_internal_ids(list(rows)) != [str(i) for i in rows]:
                    raise ValueError(f"Collection internal IDs differ from training ordinals at block {start}")
            self.set_query_arguments(0)
        except Exception:
            self.done()
            raise

    def set_query_arguments(self, setting):
        settings = self.profile["settings"]
        if self.collection is None or type(setting) is not int or not 0 <= setting < len(settings):
            raise ValueError("Expected an open collection and a valid query setting")
        self.param = self.zvec.QuantizedGraphQueryParam(**{**SEARCH_DEFAULTS, **settings[setting]["options"]})
        self.setting = setting

    def query(self, q, n):
        ids = self.collection.query_internal_ids("v", q, topk=n, param=self.param)
        return ids if ids[-1] >= 0 else ids[ids >= 0]

    def batch_query(self, X, n):
        ids = np.empty((len(X), n), dtype=np.int64)
        for start in range(0, len(X), self.batch_size):
            chunk = slice(start, start + self.batch_size)
            ids[chunk] = self.collection.query_internal_ids("v", X[chunk], topk=n, param=self.param)
        self.res = ids if np.all(ids[:, -1] >= 0) else [row[row >= 0] for row in ids]

    def get_additional(self):
        return dict(entry="Collection.query_internal_ids", fit_mode="build", preset=self.preset,
                    target_recall=self.profile["settings"][self.setting]["target"], query_threads=1,
                    batch_chunk_size=self.batch_size)

    def done(self):
        if self.collection is not None:
            self.collection.close()
            self.collection = None
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None
        self.res = None
