# dist_simpson — pairwise Simpson dissimilarity

Computes **pairwise Simpson dissimilarity** between microbial community samples
from an OTU/ASV abundance table.

Two dissimilarity formulas are supported:

- **Abundance** (default) — abundance-weighted Simpson dissimilarity (Chao et al., 2006)
- **Presence/absence** — binary Simpson dissimilarity (Lennon et al., 2001)

Two binaries are provided:

| Binary | Best for |
|---|---|
| `dense` | Small-to-medium or dense inputs; leverages OpenBLAS for a fast matrix multiply |
| `sparse` | Large, sparse OTU tables (< ~5% density); avoids allocating n×n matrices |

---

## Build

Requires [Rust](https://rustup.rs/) (stable, 2024 edition).

The `dense` binary links against system OpenBLAS. On Debian/Ubuntu:

```bash
sudo apt install libopenblas-dev
```

```bash
cd dist_simpson
cargo build --release          # builds both binaries
# or build individually:
cargo build --release --bin dense
cargo build --release --bin sparse
```

Binaries are placed at `target/release/dense` and `target/release/sparse`.

---

## Usage

Both binaries share the same interface:

```bash
dense  <input> <output> [--presence-absence]
sparse <input> <output> [--presence-absence]
```

| Argument | Description |
|---|---|
| `<input>` | Input file — `.tsv` or `.parquet` (see format below) |
| `<output>` | Output `.tsv` file path (created or overwritten) |
| `--presence-absence` | Use presence/absence mode instead of abundance mode |

### Examples

```bash
# Dense — abundance mode (default)
./target/release/dense data/my_otu_table.tsv out/distances.tsv

# Dense — presence/absence mode
./target/release/dense data/my_otu_table.tsv out/distances_pa.tsv --presence-absence

# Sparse — abundance mode (default)
./target/release/sparse data/my_otu_table.tsv out/distances.tsv

# Sparse — presence/absence mode
./target/release/sparse data/my_otu_table.tsv out/distances_pa.tsv --presence-absence

# Parquet input also accepted
./target/release/sparse data/my_otu_table.parquet out/distances.tsv
```

---

## Input format

Tab-separated file (`.tsv`) where:
- **First column**: species/OTU identifiers (row names, not used in computation)
- **Remaining columns**: one column per sample, with raw abundance counts

```
species    sample_A    sample_B    sample_C
OTU_1      12          0           5
OTU_2      0           7           3
OTU_3      4           4           0
```

Parquet files must follow the same layout (one column per sample, first column for species IDs).

---

## Output format

Tab-separated file with one row per unique sample pair (upper triangle of the
distance matrix):

```
sample_1    sample_2    distance
sample_A    sample_B    0.6923076923076923
sample_A    sample_C    0.4117647058823529
sample_B    sample_C    0.7142857142857143
```

| Column | Description |
|---|---|
| `sample_1` | Name of the first sample (from the input column header) |
| `sample_2` | Name of the second sample |
| `distance` | Simpson dissimilarity ∈ [0, 1]. 0 = identical, 1 = completely dissimilar |

For *n* samples the output contains *n(n−1)/2* rows.

---

## Implementation details

### `dense` — BLAS-accelerated matrix approach

The dense binary works on a full `(n_species × n_samples)` floating-point matrix `P`.

**Steps:**
1. Read input into a flat `Vec<f64>` buffer; reshape into `P` (ndarray, row-major).
2. In presence/absence mode, binarize every element of `P` (0 → 0, >0 → 1).
3. Normalize each column (sample) so its values sum to 1.
4. Build `P_bin` — a binary copy of `P` (1.0 where `P > 0`, else 0.0).
5. Compute `U = P_bin^T · P` via a single BLAS `gemm` call (OpenBLAS, multi-threaded).  
   `U[i,j]` is the sum of sample *i*'s normalized abundances restricted to species present in sample *j*.  
   `V = U^T` is obtained for free (transposed view).
6. Fuse the distance formula in a single `Zip` pass over the three matrices:  
   `dist[i,j] = 1 − UV / (UV + min(U−UV, V−UV) + ε)`.
7. Write the upper triangle to the output TSV.

The bottleneck on large inputs is the `gemm` call in step 5 (~74% of total time on a 50k-species × 4k-samples table). OpenBLAS parallelises this across all cores automatically.

Memory scales with `n_species × n_samples` (the full dense matrix) — avoid for very large, sparse inputs.

---

### `sparse` — parallel two-pointer merge approach

The sparse binary never materialises an `n×n` intermediate matrix. Instead it works directly on per-sample sparse vectors.

**Steps:**
1. Read input into a flat `Vec<f64>` buffer (same shared reader as dense).
2. Convert to per-sample sparse rows: `Vec<Vec<(species_idx, value)>>`, sorted by species index. In presence/absence mode, values are stored as 1.0. The flat buffer is dropped immediately after to free memory.
3. Normalize each sparse row in parallel (Rayon `par_iter_mut`).
4. For each pair `(i, j)` in the upper triangle (parallelised over rows via Rayon):
   - Run a **two-pointer merge** over `sparse_p[i]` and `sparse_p[j]` in `O(nnz_i + nnz_j)`.
   - On matching species, accumulate `uij += p[i,k]` and `uji += p[j,k]`.
   - Compute the distance inline: `dist = 1 − uv / (uv + min(uij−uv, uji−uv) + ε)`.
5. Write the upper triangle to the output TSV.

Memory scales with the total number of nonzeros (`nnz × 16 bytes`) plus `n_samples² × 4 bytes` for the collected output rows — far cheaper than the dense path on low-density inputs.

---

## Performance notes

- Both binaries print per-step timing to `stderr` so you can profile your own inputs directly.
- The sparse binary parallelises over rows via [Rayon](https://github.com/rayon-rs/rayon).  
  Set `RAYON_NUM_THREADS=N` to limit core usage (e.g. in a SLURM job).
- The dense binary's parallelism comes from OpenBLAS; set `OMP_NUM_THREADS=N` to limit it.

### Which to use

- **Dense input or small `n_species`** → use `dense` (BLAS matmul is hard to beat).
- **Large, sparse OTU table** (< ~5% density) → use `sparse`.
- If unsure, run both — each binary logs per-phase timings to `stderr`.


## References

Chao, A. et al. (2006). *Abundance-based similarity indices and their estimation
when there are unseen species in samples.* Biometrics, 62(2), 361–371.

Lennon, J.J. et al. (2001). *The geographical structure of British bird
distributions: diversity, spatial turnover and scale.* Journal of Animal
Ecology, 70(6), 966–979.
