# Simpson Dissimilarity

Computes **pairwise Simpson dissimilarity** between microbial community samples from OTU/ASV abundance tables. Four implementations are provided — R (reference), Python, and two Rust binaries — with a comparison harness to validate numerical agreement.

---

## Background

Two dissimilarity formulas are supported:

- **Abundance** (default) — abundance-weighted Simpson dissimilarity (Chao et al., 2006). Rows are normalized to relative abundances; for each pair the shared-species sums `U` and `V` drive the formula `1 - UV / (UV + min(U−UV, V−UV))`.
- **Presence-absence** — binary Simpson dissimilarity (Lennon et al., 2001), equivalent to the abundance-weighted form with all positive counts replaced by 1.

The core logic lives in `scripts/dist_simpson.R` and is faithfully reproduced in every other implementation.

---

## Input format

Tab-separated file (`.tsv`) or Parquet (`.parquet`) where:
- **First column**: species/OTU identifiers (row names)
- **Remaining columns**: one column per sample with raw abundance counts

```
species    sample_A    sample_B    sample_C
OTU_1      12          0           5
OTU_2      0           7           3
OTU_3      4           4           0
```

Example test file: `data/test/GloSED__OTU_table_sample_100.tsv`

---

## Output format

Tab-separated file, one row per unique sample pair (upper triangle of the distance matrix):

```
sample_1    sample_2    distance
sample_A    sample_B    0.6923076923076923
sample_A    sample_C    0.4117647058823529
sample_B    sample_C    0.7142857142857143
```

For *n* samples the output contains *n(n−1)/2* rows.

---

## Implementations

### R — `scripts/base.R` (reference)

Calls `scripts/dist_simpson.R` which uses `vegan`. Correct by definition; used as ground truth. Slow for large inputs — loops over all pairs.

```bash
# Abundance mode (default)
Rscript scripts/base.R <file_in.tsv> <file_out.tsv>

# Presence-absence mode
Rscript scripts/base.R <file_in.tsv> <file_out.tsv> --presence-absence
```

### Python — `scripts/base.py`

Vectorized NumPy implementation. Matches R output to floating-point precision, ~360× faster.

```bash
python scripts/base.py <file_in.tsv> <file_out.tsv>
python scripts/base.py <file_in.tsv> <file_out.tsv> --presence-absence
```

### Rust dense — `dist_simpson/src/bin/dense.rs`

Matrix-based implementation linked against OpenBLAS via `ndarray`'s `blas` feature. The bulk of the work is a single `gemm` call (`p_bin.t().dot(&p)`), accelerated by BLAS. Best choice for small-to-medium or dense inputs.

**Dependency:** system OpenBLAS. On Debian/Ubuntu: `sudo apt install libopenblas-dev`.

### Rust sparse — `dist_simpson/src/bin/sparse.rs`

Parallel sparse implementation using Rayon. For each upper-triangle pair `(i,j)` it does a two-pointer merge of the two sorted sparse rows, computing both `U[i,j]` and `U[j,i]` in a single `O(nnz_i + nnz_j)` pass with the distance formula fused inline. No `n×n` intermediate matrices are ever allocated. Beats BLAS-accelerated dense on large, sparse OTU tables.

---

## Build (Rust)

```bash
cd dist_simpson
cargo build --release
```

Binaries are placed at:
- `dist_simpson/target/release/dense`
- `dist_simpson/target/release/sparse`

---

## Run (Rust)

```bash
# Abundance mode (default)
./dist_simpson/target/release/dense  <file_in> <file_out>
./dist_simpson/target/release/sparse <file_in> <file_out>

# Presence-absence mode
./dist_simpson/target/release/dense  <file_in> <file_out> --presence-absence
./dist_simpson/target/release/sparse <file_in> <file_out> --presence-absence
```

Both binaries print per-phase timing to `stderr`.

---

## Comparison harness

`compare.py` runs all four implementations on every file in `data/test/`, compares outputs against the R baseline, and reports timing and numerical differences. Outputs are saved in `out/`.

```bash
python compare.py
```

Numerical tolerance: max absolute difference ≤ 10e-12.

---



## Which to use

- **Dense input or small `n_species`** → use `dense` (BLAS matmul is hard to beat).
- **Large, sparse OTU table** (< ~5% density) → use `sparse`.
---

## Numerical agreement

All non-R implementations match the R reference to floating-point precision.

| Comparison                        | Max diff  |
|-----------------------------------|-----------|
| `dense` vs R reference            | ~5.6e-16  |
| `sparse` vs `dense+BLAS` (8.6 M pairs) | ~9.2e-15 |
| Pearson r                         | 1.0       |

Project tolerance: 1e-12.

---

## References

Chao, A., Chazdon, R.L., Colwell, R.K., & Shen, T.-J. (2006). Abundance-based similarity indices and their estimation when there are unseen species in samples. *Biometrics*, 62(2), 361–371.

Lennon, J.J., Koleff, P., Greenwood, J.J.D., & Gaston, K.J. (2001). The geographical structure of British bird distributions: diversity, spatial turnover and scale. *Journal of Animal Ecology*, 70(6), 966–979.
