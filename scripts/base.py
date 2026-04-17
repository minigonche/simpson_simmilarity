import pandas as pd
import numpy as np
import argparse
from pathlib import Path

def main(file_in, file_out, abundance = True):
    
    eps = 10e-18

    ext = Path(file_in).suffix.lower()

    if ext == ".csv":
        P = pd.read_csv(file_in)
    elif ext == ".tsv":
        P = pd.read_csv(file_in, sep="\t")        
    elif ext == ".parquet":
        P = pd.read_parquet(file_in)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    sample_ids = P.columns[1:].values


    # Transposes
    P = P.iloc[:,1:].values
    if not abundance:
        P = np.sign(P)

    # Normalizes        
    P = P.astype(float)
    P /= np.sum(P, axis=0)
    

    U = np.matmul(np.transpose(P > 0), P)
    V = np.transpose(U)

    

    UV = U * V
    

    dist_matrix = 1 - (UV / (UV + np.minimum(U - UV, V - UV) + eps))
    
    n = len(sample_ids)

    i_idx, j_idx = np.triu_indices(n, k=1)

    pairs_df = pd.DataFrame({
        "sample_1": sample_ids[i_idx],
        "sample_2": sample_ids[j_idx],
        "distance": dist_matrix[i_idx, j_idx]
    })

    pairs_df.to_csv(file_out, sep="\t", index = False)
    

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Compute Simpson similarity distances between samples.")
    parser.add_argument("file_in", help="Input TSV file path")
    parser.add_argument("file_out", help="Output TSV file path")
    parser.add_argument("--presence-absence", action="store_true", default=False,
                        help="Use presence/absence mode instead of abundance (default: abundance)")
    args = parser.parse_args()

    main(args.file_in, args.file_out, abundance=not args.presence_absence)

