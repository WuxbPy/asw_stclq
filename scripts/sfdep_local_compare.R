#!/usr/bin/env Rscript
# Run sfdep::local_colocation() on an edge list exported by asw_stclq
# (scripts/sfdep_identical_weights.py), with exactly those neighbours and weights.
#
# Two calls are made because sfdep decides the denominator convention with
# identical(A, B): when A and B are the same factor it uses (N_b - 1) / (N - 1)
# for every target column; passing a differently ordered factor for B makes the
# check false so the columns use N_b / (N - 1). Both use the same nb/wt list.
#
# Usage: Rscript sfdep_local_compare.R edges.csv types.csv outdir nsim

args <- commandArgs(trailingOnly = TRUE)
edges_path <- args[[1]]
types_path <- args[[2]]
outdir <- args[[3]]
nsim <- as.integer(args[[4]])

suppressPackageStartupMessages(library(sfdep))

edges <- read.csv(edges_path)
types <- read.csv(types_path)$type
n <- length(types)

nb <- split(as.integer(edges$j), factor(edges$i, levels = seq_len(n)))
wt <- split(as.numeric(edges$w), factor(edges$i, levels = seq_len(n)))
names(nb) <- NULL
names(wt) <- NULL
# rows with no neighbour are marked NA so that sfdep's own NA check returns NA
nb <- lapply(nb, function(v) if (length(v) == 0L) NA_integer_ else v)
wt <- lapply(wt, function(v) if (length(v) == 0L) NA_real_ else v)
class(nb) <- "nb"

B <- factor(types)
A <- factor(types)
B_rev <- factor(types, levels = rev(levels(B)))

t0 <- Sys.time()
res_same <- suppressWarnings(sfdep::local_colocation(A, B, nb, wt, nsim))
t_same <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

t0 <- Sys.time()
res_diff <- suppressWarnings(sfdep::local_colocation(A, B_rev, nb, wt, nsim))
t_diff <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

cols <- levels(B)
write.table(res_same[, cols, drop = FALSE], file.path(outdir, "sfdep_same.csv"),
            sep = ",", row.names = FALSE, col.names = TRUE, quote = FALSE, na = "NA")
write.table(res_diff[, cols, drop = FALSE], file.path(outdir, "sfdep_diff.csv"),
            sep = ",", row.names = FALSE, col.names = TRUE, quote = FALSE, na = "NA")

meta <- c(sprintf("n=%d", n), sprintf("nsim=%d", nsim),
          sprintf("t_same_s=%.2f", t_same), sprintf("t_diff_s=%.2f", t_diff),
          sprintf("sfdep=%s", as.character(packageVersion("sfdep"))))
writeLines(meta, file.path(outdir, "sfdep_meta.txt"))
cat(paste(meta, collapse = " | "), "\n")
