library("tibble")
library("vegan")
library("arrow")

source("dist_simpson.R")

main <- function(file_in, file_out, abundance = TRUE) {
    # Detect extension and read accordingly
    ext <- tools::file_ext(file_in)

    df <- if (ext == "csv") {
        read.csv2(file_in, check.names = FALSE)
    } else if (ext == "tsv") {
        read.csv2(file_in, sep = "\t", check.names = FALSE)
    } else if (ext == "parquet") {
        read_parquet(file_in)
    } else {
        stop(paste("Unsupported file extension:", ext))
    }

    sample_ids <- colnames(df)
    col_otu <- sample_ids[1]
    sample_ids <- sample_ids[2:length(sample_ids)]

    df <- df |>
        column_to_rownames(var = col_otu) |> # move first column to rownames
        t() |>
        as_tibble()

    resp <- dist_simpson(df, abundance = abundance)
    baseline_matrix <- as.matrix(resp)

    # Extract upper triangle as pairs
    idx <- which(upper.tri(baseline_matrix), arr.ind = TRUE)

    pairs_df <- data.frame(
        sample_1 = sample_ids[idx[, 1]],
        sample_2 = sample_ids[idx[, 2]],
        distance = baseline_matrix[idx],
        stringsAsFactors = FALSE
    )

    write.table(
        pairs_df,
        file_out,
        sep = "\t",
        row.names = FALSE,
        quote = FALSE
    )
}

# --- CLI entry point ---
args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 2) {
    cat("Usage: Rscript base.R <file_in> <file_out> [--presence-absence]\n")
    cat("  file_in           Input TSV file path\n")
    cat("  file_out          Output CSV file path\n")
    cat(
        "  --presence-absence  Use presence/absence mode instead of abundance (default: abundance)\n"
    )
    quit(status = 1)
}

file_in <- args[1]
file_out <- args[2]
abundance <- !("--presence-absence" %in% args)

main(file_in, file_out, abundance = abundance)
