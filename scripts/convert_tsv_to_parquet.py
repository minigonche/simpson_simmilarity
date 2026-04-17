#!/usr/bin/env python3
import sys
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path

def convert(input_path: str, output_path: str = None, chunksize: int = 25000):
    input_path = Path(input_path)
    if output_path is None:
        output_path = input_path.with_suffix(".parquet")
    else:
        output_path = Path(output_path)

    print(f"Reading: {input_path}")

    writer = None
    total_rows = 0

    for i, chunk in enumerate(pd.read_csv(input_path, sep="\t", chunksize=chunksize)):
        try:
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema)
            writer.write_table(table)
            total_rows += len(chunk)
            print(f"  Chunk {i+1}: {total_rows:,} rows processed", flush=True)
        except Exception as e:
            print(f"  ERROR in chunk {i+1} (rows {i*chunksize}–{(i+1)*chunksize}): {e}", flush=True)
            raise

    if writer is not None:
        writer.close()

    print(f"Shape: {total_rows:,} rows")
    print(f"Saved: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python convert_tsv_to_parquet.py input.tsv [output.parquet]")
        sys.exit(1)
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    convert(input_file, output_file)