# The variance components of code/63's division fits, which the cluster fits saved but did not summarize.
# Reads out_ref/division/fit_<panel>_<cell>.rds (each a list of comps() results by spec) and writes one row per component. 
# Rscript code/72_division_extract.R <division dir> <out csv>
a <- commandArgs(TRUE)
rows <- list()
for (f in list.files(a[1], "^fit_.*\\.rds$", full.names = TRUE)) {
  p <- sub("^fit_([a-z]+)_(.*)\\.rds$", "\\1 \\2", basename(f)); p <- strsplit(p, " ")[[1]]
  res <- readRDS(f)
  for (sp in names(res)) { v <- res[[sp]]$v
    rows[[length(rows) + 1]] <- data.frame(panel = p[1], cell = p[2], spec = sp, term = names(v), value = unname(v)) } }
write.csv(do.call(rbind, rows), a[2], row.names = FALSE)
cat("rows", sum(sapply(rows, nrow)), "\n")
