# Zvec Quantized Graph on r7i

The ANN-Benchmarks algorithm name is `zvec_qg_internal_ids`. It queries a
read-only Zvec Collection through `Collection.query_internal_ids` in batches
of up to 32 FP32 vectors. Use a Zvec Python build with the NumPy batch overload
and Quantized Graph support.

Place the ANN-Benchmarks HDF5 datasets in `data/`. From the repository root run

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for dataset in sift-128-euclidean gist-960-euclidean glove-100-angular; do
  taskset -c 0 python run.py --local --algorithm zvec_qg_internal_ids \
    --dataset "$dataset" --count 10 --runs 5
done
```

Batch mode is the default. Use `plot.py --batch` to read the results.
The runner skips existing result files by default.

## Presets

[config.yml](config.yml) runs both graph degrees for each dataset.
The six [profiles](configs/) use a Gaussian codebook, rank 8 and one rotation
view. N32 and N64 limit the outgoing edges per node to 32 and 64 respectively.
Each index serves seven query settings targeting Recall@10 floors of
30%, 50%, 70%, 85%, 90%, 95% and 99%, in that order. Measure actual recall
after a rebuild because the graph may change.

| Dataset | N32 | N64 | Block dimension |
| --- | --- | --- | ---: |
| SIFT | [SIFT N32](configs/sift-n32-gaussian.json) | [SIFT N64](configs/sift-n64-gaussian.json) | 2 |
| GIST | [GIST N32](configs/gist-n32-gaussian.json) | [GIST N64](configs/gist-n64-gaussian.json) | 8 |
| GloVe | [GloVe N32](configs/glove-n32-gaussian.json) | [GloVe N64](configs/glove-n64-gaussian.json) | 2 |

By default the adapter builds a temporary Collection from the training rows,
creates the QG index and reopens it read-only. To reuse a measured Collection,
set the environment variable named by its profile's `collection.env` to the
Collection directory. Its sealed index must match `collection.sha256`.
The adapter checks the training corpus, schema, build options and mapping of
internal IDs to training rows before timing queries. Results include the
profile name, recall target, fit mode and index and runtime fingerprints.

The bundled profiles work with `ZVEC_QG_PRESET_DIR` unset. For a separate
parameter sweep, set it to a directory containing profiles with the same
filenames and seven settings.
