# Regions from social connectedness against the 22 heroin markets and the 200 placebo maps.
# For each connectedness map and hidden value: the regional variance, lasting and by window, its share of all variance, the state
# variance beside it, and, at 5, the share of the 200 placebo maps whose regional variance is below it. The heroin markets come from
# code/38's fits at the same hidden value (fit_windows_<b>.rds, base model); the placebo maps from code/82 (placebo_<i>.rds, hidden at 5).
# Rscript 94_sci_summary.R <code/38 out dir> <sci out dir> <csv to write>
a <- commandArgs(TRUE)
share <- function(v) v / sum(v[c("time", "st", "market", "fips", "st:tf", "market:tf", "fips:tf")])
P <- do.call(rbind, lapply(list.files(a[1], "^placebo_[0-9]+\\.rds$", full.names = TRUE), readRDS))
cat("placebo maps", nrow(P), "\n")
rows <- list()
for (b in c(1, 5, 9)) {
  f <- file.path(a[1], sprintf("fit_windows_%d.rds", b))
  if (file.exists(f)) { v <- readRDS(f)$base$v; s <- share(v)
    rows[[length(rows) + 1]] <- data.frame(map = "heroin markets", regions = 22, hidden = b, region = v[["market"]], region_by_window = v[["market:tf"]], state = v[["st"]],
      region_share = s[["market"]], region_by_window_share = s[["market:tf"]], state_share = s[["st"]],
      placebos_below = if (b == 5) mean(P[, "market"] < v[["market"]]) else NA, placebos_below_by_window = if (b == 5) mean(P[, "market:tf"] < v[["market:tf"]]) else NA) } }
for (f in list.files(a[2], "^sci_sci[0-9]+_[0-9]\\.rds$", full.names = TRUE)) {
  v <- readRDS(f); s <- share(v); k <- regmatches(basename(f), regexec("^sci_sci([0-9]+)_([0-9])\\.rds$", basename(f)))[[1]]
  b <- as.integer(k[3])
  rows[[length(rows) + 1]] <- data.frame(map = "social connectedness", regions = as.integer(k[2]), hidden = b, region = v[["market"]], region_by_window = v[["market:tf"]], state = v[["st"]],
    region_share = s[["market"]], region_by_window_share = s[["market:tf"]], state_share = s[["st"]],
    placebos_below = if (b == 5) mean(P[, "market"] < v[["market"]]) else NA, placebos_below_by_window = if (b == 5) mean(P[, "market:tf"] < v[["market:tf"]]) else NA) }
r <- do.call(rbind, rows); r <- r[order(r$hidden, r$map, r$regions), ]
cat("placebo regional variance at 5: median", round(median(P[, "market"]), 4), "; 2.5th to 97.5th", round(quantile(P[, "market"], c(.025, .975)), 4), "\n")
write.csv(r, a[3], row.names = FALSE); print(r, digits = 3)
