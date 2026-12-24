# Zvec Quantized Graph

The ANN-Benchmarks algorithm name is `zvec_qg`. It queries a
read-only Zvec Collection through `Collection.query_internal_ids` in batches
of up to 32 FP32 vectors. Use a Zvec Python build with the NumPy batch overload
and Quantized Graph support.

## Run locally

Place the ANN-Benchmarks HDF5 datasets in `data/`. From the repository root,
run the following commands to evaluate both graph degrees on all three datasets.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for dataset in sift-128-euclidean gist-960-euclidean glove-100-angular; do
  python run.py --local --algorithm zvec_qg \
    --dataset "$dataset" --count 10 --runs 5
done
```

A full run builds six indexes and evaluates 42 query settings. Each fit creates
a temporary Collection from the training rows, builds the QG index and reopens
it read-only. The adapter checks the input shape, schema, build options and
internal ID mapping before timing queries. All seven settings and their repeats
share that index. The runner removes the temporary Collection after the profile
finishes.

The runner skips settings whose result files already exist. File names depend
on the dataset, degree and setting number. Editing the JSON or upgrading Zvec
does not change those names. Resuming an interrupted run builds a new index for
the missing settings, so a directory can contain results from different builds.
To measure all settings on the same build per profile, move the old results
aside or add `--force` to overwrite the matching files.

## Timing and results

The example runs one profile at a time and leaves CPU affinity unchanged.
Keep `--parallelism 1` for isolated measurements. The build thread count is
set in each profile. The batch size of 32 controls how many queries cross
the Python interface in one call.
Wrapping the whole command in `taskset -c 0` would also restrict construction
to one logical CPU. For a pinned query benchmark, set affinity after `fit()`
and before warm-up in the measurement driver.

The standard runner times a full batch query pass and reports the fastest of
the five passes per setting. Index construction and the runner's distance
checks are outside the query timer. A separate regression protocol can warm
up each setting, repeat the five passes three times on the same index and
report the median of the three best throughputs. The command above performs
one five-pass run.

Batch mode is enabled by default. Results are saved under
`results/<dataset>/10/zvec_qg-batch/`. To plot SIFT recall against log-scale QPS, run

```bash
python plot.py --batch --dataset sift-128-euclidean --count 10 --y-scale log
```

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

The bundled profiles work with `ZVEC_QG_PRESET_DIR` unset. For a separate
parameter sweep, set it to a directory containing profiles with the same
filenames and seven settings.
