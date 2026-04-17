// Link BLAS backend (OpenBLAS) so ndarray's `.dot()` routes through it.
// Without this `extern crate`, the blas-src/openblas-src linkage isn't pulled in.
extern crate blas_src;

use csv::ReaderBuilder;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::fs::File;
use std::path::Path;

/// Read an input file (csv/tsv/parquet) and return:
/// - sample_ids: column names (skipping the first species-id column)
/// - n_species:  number of species rows
/// - flat:       raw abundance values, row-major (species × samples)
pub fn read_input(path: &str) -> (Vec<String>, usize, Vec<f64>) {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    match ext.as_str() {
        "csv" => read_delimited(path, b','),
        "tsv" => read_delimited(path, b'\t'),
        "parquet" => read_parquet(path),
        other => panic!("Unsupported file extension: .{other}"),
    }
}

fn read_delimited(path: &str, delimiter: u8) -> (Vec<String>, usize, Vec<f64>) {
    let mut reader = ReaderBuilder::new()
        .delimiter(delimiter)
        .from_path(path)
        .expect("Failed to open input file");

    let headers = reader.headers().expect("Failed to read headers").clone();
    let sample_ids: Vec<String> = headers.iter().skip(1).map(String::from).collect();
    let n_samples = sample_ids.len();

    let mut flat: Vec<f64> = Vec::new();
    let mut n_species = 0usize;
    for result in reader.records() {
        let record = result.expect("Failed to read record");
        flat.extend(
            record
                .iter()
                .skip(1)
                .take(n_samples)
                .map(|v| v.parse::<f64>().unwrap_or(0.0)),
        );
        n_species += 1;
    }

    (sample_ids, n_species, flat)
}

fn read_parquet(path: &str) -> (Vec<String>, usize, Vec<f64>) {
    use arrow_array::{Array, Float32Array, Float64Array, Int32Array, Int64Array};
    use arrow_schema::DataType;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReader;

    let file = File::open(path).expect("Failed to open parquet file");
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).expect("Failed to open parquet reader");

    // Extract sample IDs from Arrow schema (skip first column = species IDs)
    let schema = builder.schema().clone();
    let sample_ids: Vec<String> = schema
        .fields()
        .iter()
        .skip(1)
        .map(|f| f.name().clone())
        .collect();
    let n_samples = sample_ids.len();

    let reader: ParquetRecordBatchReader = builder.build().expect("Failed to build parquet reader");

    // Collect all batches. We need row-major (species × samples) output.
    // For each batch we iterate sample columns (contiguous arrays) and scatter into flat.
    let mut batches = Vec::new();
    let mut n_species = 0usize;
    for batch in reader {
        let batch = batch.expect("Failed to read parquet batch");
        n_species += batch.num_rows();
        batches.push(batch);
    }

    let mut flat = vec![0.0f64; n_species * n_samples];
    let mut row_offset = 0usize;

    for batch in &batches {
        let n_rows = batch.num_rows();
        // Iterate sample columns (skip col 0 = species id), read each as a contiguous f64 slice
        for (col_pos, col_idx) in (1..=n_samples).enumerate() {
            let array = batch.column(col_idx);
            let vals: Vec<f64> = match array.data_type() {
                DataType::Float64 => {
                    let arr = array.as_any().downcast_ref::<Float64Array>().unwrap();
                    (0..n_rows).map(|i| if arr.is_null(i) { 0.0 } else { arr.value(i) }).collect()
                }
                DataType::Float32 => {
                    let arr = array.as_any().downcast_ref::<Float32Array>().unwrap();
                    (0..n_rows).map(|i| if arr.is_null(i) { 0.0 } else { arr.value(i) as f64 }).collect()
                }
                DataType::Int64 => {
                    let arr = array.as_any().downcast_ref::<Int64Array>().unwrap();
                    (0..n_rows).map(|i| if arr.is_null(i) { 0.0 } else { arr.value(i) as f64 }).collect()
                }
                DataType::Int32 => {
                    let arr = array.as_any().downcast_ref::<Int32Array>().unwrap();
                    (0..n_rows).map(|i| if arr.is_null(i) { 0.0 } else { arr.value(i) as f64 }).collect()
                }
                dt => panic!("Unsupported parquet column type: {dt}"),
            };
            for (row_in_batch, val) in vals.into_iter().enumerate() {
                flat[(row_offset + row_in_batch) * n_samples + col_pos] = val;
            }
        }
        row_offset += n_rows;
    }

    (sample_ids, n_species, flat)
}
