# The multilevel models of change after arrival on the half-year arrival dates. 
# prep:    Rscript 55_ml_halfyear.R prep <ds4a_ml data dir> <half-year clock csv> <new data dir>
#          copies the panels and replaces the years panel's "post", which came from the older annual dates, with the share of the year after
#          the state's half-year arrival date. code/38_multilevel_us.R then runs unchanged on the new data dir.
# extract: Rscript 55_ml_halfyear.R extract <fit dir> <out csv>
a <- commandArgs(TRUE)
if (a[1] == "prep") {
  dir.create(a[4], showWarnings = FALSE)
  for (f in c("counties.csv", "panel_windows.csv", "units_all.csv")) file.copy(file.path(a[2], f), file.path(a[4], f), overwrite = TRUE)
  p <- read.csv(file.path(a[2], "panel_years.csv"), colClasses = c(fips = "character")); h <- read.csv(a[3])
  arr <- h$arr_p1_persist[match(as.integer(substr(p$fips, 1, 2)), h$st_fips)]; stopifnot(!anyNA(arr))
  cat("years panel: post was annual, mean", mean(p$post), "; half-year share, mean", mean(pmin(pmax(p$t + 1 - arr, 0), 1)), "\n")
  p$post <- pmin(pmax(p$t + 1 - arr, 0), 1); write.csv(p, file.path(a[4], "panel_years.csv"), row.names = FALSE)
} else {
  L <- c("time", "st", "market", "fips", "st:tf", "market:tf", "fips:tf"); o <- list()
  for (f in list.files(a[2], "^fit_years_.*rds$")) { r <- readRDS(file.path(a[2], f)); cell <- sub("fit_years_(.*)\\.rds", "\\1", f)
    for (sp in names(r)) { v <- r[[sp]]$v; b <- r[[sp]]$b; se <- r[[sp]]$se; k <- grep("post:|:post", names(b))
      o[[length(o) + 1]] <- data.frame(cell, spec = sp, kind = "variance", term = L, value = v[L], se = NA)
      if (length(k)) o[[length(o) + 1]] <- data.frame(cell, spec = sp, kind = "coefficient", term = names(b)[k], value = b[k], se = se[names(b)[k]]) } }
  write.csv(do.call(rbind, o), a[3], row.names = FALSE)
}
