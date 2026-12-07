# Each map of regions drawn from social ties against placebo maps of its own number of
# regions, hidden cells at 5: the regional variance, lasting and by window, and how many of the placebo maps hold less.
# Rscript 100_placebo_k_summary.R <code/38 out dir, with placebo_<i>.rds> <sci out dir> <placebo-k out dir> <csv to write>
a <- commandArgs(TRUE)
rd <- function(fs) do.call(rbind, lapply(fs, readRDS))
P <- list(`22` = rd(list.files(a[1], "^placebo_[0-9]+\\.rds$", full.names = TRUE)),
          `10` = rd(list.files(a[3], "^sci_p10_[0-9]+_5\\.rds$", full.names = TRUE)), `50` = rd(list.files(a[3], "^sci_p50_[0-9]+_5\\.rds$", full.names = TRUE)))
share <- function(v) v / sum(v[c("time", "st", "market", "fips", "st:tf", "market:tf", "fips:tf")])
rows <- lapply(c("10", "22", "50"), function(k) { v <- readRDS(file.path(a[2], sprintf("sci_sci%s_5.rds", k))); p <- P[[k]]
  data.frame(regions = as.integer(k), placebo_maps = nrow(p), region_share = share(v)[["market"]], placebo_share_median = median(apply(p, 1, function(x) share(x)[["market"]])),
             maps_beaten = sum(p[, "market"] < v[["market"]]), by_window_share = share(v)[["market:tf"]], maps_beaten_by_window = sum(p[, "market:tf"] < v[["market:tf"]])) })
r <- do.call(rbind, rows); write.csv(r, a[4], row.names = FALSE); print(r, digits = 3)
