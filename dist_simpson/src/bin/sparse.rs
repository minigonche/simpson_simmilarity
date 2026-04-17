use clap::Parser;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Compute Simpson similarity distances between samples (sparse + parallel version)")]
struct Args {
    /// Input TSV file path
    file_in: String,
    /// Output TSV file path
    file_out: String,
    /// Use presence/absence mode instead of abundance
    #[arg(long)]
    presence_absence: bool,
}

/// Sparse row: Vec of (species_index, value). Always sorted by species_index.
type SparseRow = Vec<(usize, f64)>;

fn main() {
    let args = Args::parse();
    let abundance = !args.presence_absence;

    let eps: f64 = 10e-18;

    let t_total = Instant::now();

    let t0 = Instant::now();
    let (sample_ids, n_species, flat) = dist_simpson::read_input(&args.file_in);
    let n_samples = sample_ids.len();
    eprintln!(
        "[1/7] read_input: {:.3?}  (n_species={}, n_samples={})",
        t0.elapsed(),
        n_species,
        n_samples
    );

    // Build per-sample sparse rows from the row-major (species × samples) flat buffer.
    // We iterate species in the outer loop, so each sample's entries end up sorted
    // by species index automatically — no post-hoc sort needed.
    let t0 = Instant::now();
    let mut sparse_p: Vec<SparseRow> = vec![Vec::new(); n_samples];
    for species_idx in 0..n_species {
        let base = species_idx * n_samples;
        for sample_j in 0..n_samples {
            let val = flat[base + sample_j];
            if val > 0.0 {
                let stored = if abundance { val } else { 1.0 };
                sparse_p[sample_j].push((species_idx, stored));
            }
        }
    }
    let total_nnz: usize = sparse_p.iter().map(|r| r.len()).sum();
    eprintln!(
        "[2/7] build sparse rows: {:.3?}  (total nnz={}, density={:.2}%)",
        t0.elapsed(),
        total_nnz,
        100.0 * total_nnz as f64 / (n_species as f64 * n_samples as f64)
    );
    // Free the flat buffer (~n_species * n_samples * 8 bytes) before the
    // parallel merge phase. Without this it would stay alive until end of
    // main, roughly doubling peak memory for no benefit.
    drop(flat);

    // Normalize each sample's entries to sum to 1 (in parallel, in place).
    let t0 = Instant::now();
    sparse_p.par_iter_mut().for_each(|entries| {
        let sum: f64 = entries.iter().map(|(_, v)| *v).sum();
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for (_, v) in entries.iter_mut() {
                *v *= inv;
            }
        }
    });
    eprintln!("[3/7] column normalization (parallel, in place): {:.3?}", t0.elapsed());

    // Compute pair distances in parallel over the upper triangle (i < j).
    //
    // For each (i, j) we need:
    //   U[i,j] = sum of p[i,k]  over species k where p[j,k] > 0
    //   U[j,i] = sum of p[j,k]  over species k where p[i,k] > 0
    // Both are obtained in a single O(nnz_i + nnz_j) two-pointer merge
    // of sparse_p[i] and sparse_p[j]: on matching species, accumulate
    // the i-value into uij and the j-value into uji. No global U matrix
    // is ever materialized.
    //
    // dist = 1 - uv / (uv + min(uij-uv, uji-uv) + eps),  where uv = uij * uji.
    //
    // Parallelism: one task per row i in the upper triangle. Each task
    // produces a Vec<f64> of length (n_samples - 1 - i) containing the
    // distances for that row. Results are collected in row order so the
    // final write loop is a simple sequential traversal.
    let t0 = Instant::now();
    let rows: Vec<Vec<f64>> = (0..n_samples)
        .into_par_iter()
        .map(|i| {
            let row_i = &sparse_p[i];
            let mut out = Vec::with_capacity(n_samples.saturating_sub(i + 1));
            for j in (i + 1)..n_samples {
                let row_j = &sparse_p[j];
                // Two-pointer merge over the two sorted sparse rows.
                let mut a = 0usize;
                let mut b = 0usize;
                let mut uij = 0.0f64;
                let mut uji = 0.0f64;
                while a < row_i.len() && b < row_j.len() {
                    let (ka, va) = row_i[a];
                    let (kb, vb) = row_j[b];
                    if ka == kb {
                        uij += va;
                        uji += vb;
                        a += 1;
                        b += 1;
                    } else if ka < kb {
                        a += 1;
                    } else {
                        b += 1;
                    }
                }
                let uv = uij * uji;
                let u_diff = uij - uv;
                let v_diff = uji - uv;
                let dist = 1.0 - (uv / (uv + u_diff.min(v_diff) + eps));
                out.push(dist);
            }
            out
        })
        .collect();
    eprintln!(
        "[4/7] upper-triangle distances (merge + parallel): {:.3?}",
        t0.elapsed()
    );

    // Write upper triangle pairs.
    let t0 = Instant::now();
    let file = File::create(&args.file_out).expect("Failed to create output file");
    let mut writer = BufWriter::new(file);
    writeln!(writer, "sample_1\tsample_2\tdistance").unwrap();
    for i in 0..n_samples {
        let row = &rows[i];
        for (off, &dist) in row.iter().enumerate() {
            let j = i + 1 + off;
            let val = format!("{}", dist);
            let val = if val.contains('.') { val } else { format!("{}.0", val) };
            writeln!(writer, "{}\t{}\t{}", sample_ids[i], sample_ids[j], val).unwrap();
        }
    }
    eprintln!("[5/7] write upper triangle: {:.3?}", t0.elapsed());

    // Phases 6 and 7 are intentionally absent in this rewrite (no separate
    // build-U / build-V / elementwise-intermediates phase). Kept as no-op
    // markers so the timing log order is obviously comparable to the dense
    // version's 8-step layout.
    eprintln!("[6/7] (skipped — no intermediate U/V/UV matrices allocated)");
    eprintln!("[7/7] (skipped — distance fused into merge pass)");

    eprintln!("TOTAL: {:.3?}", t_total.elapsed());
}
