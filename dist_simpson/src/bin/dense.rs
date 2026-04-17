use clap::Parser;
use ndarray::{Array2, Axis, Zip};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Compute Simpson similarity distances between samples (dense version)")]
struct Args {
    /// Input TSV file path
    file_in: String,
    /// Output TSV file path
    file_out: String,
    /// Use presence/absence mode instead of abundance
    #[arg(long)]
    presence_absence: bool,
}

fn main() {
    let args = Args::parse();
    let abundance = !args.presence_absence;

    let eps: f64 = 10e-18;

    let t_total = Instant::now();

    let t0 = Instant::now();
    let (sample_ids, n_species, flat) = dist_simpson::read_input(&args.file_in);
    let n_samples = sample_ids.len();
    eprintln!(
        "[1/8] read_input: {:.3?}  (n_species={}, n_samples={})",
        t0.elapsed(),
        n_species,
        n_samples
    );

    let t0 = Instant::now();
    let p_data = ndarray::Array1::from(flat);
    let mut p = p_data
        .into_shape_with_order((n_species, n_samples))
        .expect("Shape mismatch");
    eprintln!(
        "[2/8] reshape to (n_species, n_samples): {:.3?}",
        t0.elapsed()
    );

    // Presence/absence mode
    let t0 = Instant::now();
    if !abundance {
        p.mapv_inplace(|v| if v > 0.0 { 1.0 } else { 0.0 });
    }
    eprintln!(
        "[3/8] presence/absence pass (abundance={}): {:.3?}",
        abundance,
        t0.elapsed()
    );

    // Normalize columns (each sample) to sum to 1
    // Vectorized: compute column sums in a single axis reduction, then
    // broadcast-multiply by the reciprocal (0 for zero-sum columns).
    let t0 = Instant::now();
    let col_sums = p.sum_axis(Axis(0));
    let inv_sums = col_sums.mapv(|s| if s > 0.0 { 1.0 / s } else { 0.0 });
    p *= &inv_sums; // broadcasts (n_samples,) across rows
    eprintln!(
        "[4/8] column normalization (vectorized): {:.3?}",
        t0.elapsed()
    );

    // Binary matrix: P > 0
    let t0 = Instant::now();
    let p_bin = p.mapv(|v| if v > 0.0 { 1.0 } else { 0.0 });
    eprintln!("[5/8] build p_bin (P > 0): {:.3?}", t0.elapsed());

    // U = (P > 0)^T . P  and  V = U^T
    let t0 = Instant::now();
    let u = p_bin.t().dot(&p);
    let v = u.t().to_owned();
    eprintln!("[6/8] U = p_bin^T . p  and  V = U^T: {:.3?}", t0.elapsed());

    // dist = 1 - UV / (UV + min(U - UV, V - UV) + eps)
    // Fused in a single Zip pass so intermediates are not materialized.
    let t0 = Instant::now();
    let uv = &u * &v;
    let u_minus_uv = &u - &uv;
    let v_minus_uv = &v - &uv;

    let n = n_samples;
    let mut dist = Array2::<f64>::zeros((n, n));
    Zip::from(&mut dist)
        .and(&uv)
        .and(&u_minus_uv)
        .and(&v_minus_uv)
        .for_each(|d, &uv_val, &u_diff, &v_diff| {
            *d = 1.0 - (uv_val / (uv_val + u_diff.min(v_diff) + eps));
        });
    eprintln!("[7/8] distance matrix (fused Zip): {:.3?}", t0.elapsed());

    // Write upper triangle pairs
    let t0 = Instant::now();
    let file = File::create(&args.file_out).expect("Failed to create output file");
    let mut writer = BufWriter::new(file);
    writeln!(writer, "sample_1\tsample_2\tdistance").unwrap();
    for i in 0..n {
        for j in (i + 1)..n {
            let val = format!("{}", dist[[i, j]]);
            let val = if val.contains('.') {
                val
            } else {
                format!("{}.0", val)
            };
            writeln!(writer, "{}\t{}\t{}", sample_ids[i], sample_ids[j], val).unwrap();
        }
    }
    eprintln!("[8/8] write upper triangle: {:.3?}", t0.elapsed());

    eprintln!("TOTAL: {:.3?}", t_total.elapsed());
}
