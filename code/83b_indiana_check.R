# A second fit of code/83's Indiana models, in R with fixest, from the county-window panel code/83 writes.
# lo_full and hi_full: the interval when the county effects count as parameters in the small-sample correction; the models of change only.
# Rscript code/83b_indiana_check.R out_ref/strengthen/g_in_panel.csv out_ref/strengthen/g_in_check_fixest.csv
a <- commandArgs(TRUE); library(fixest); library(data.table); setFixest_notes(FALSE)
p <- fread(a[1], colClasses = list(character = "fips")); r <- list()
add <- function(spec, fill, m, keep) { ct <- as.data.table(coeftable(m), keep.rownames = "term")[grepl(keep, term)]
  full <- if (is.null(m$fixef_vars)) NA_real_ else coeftable(m, cluster = ~fips, ssc = ssc(K.fixef = "full"))[ct$term, 2]
  r[[length(r) + 1]] <<- data.table(spec = spec, fill = fill, term = ct$term, b = ct$Estimate, se = ct$`Std. Error`, se_full = full) }
for (fill in c(1, 5, 9)) { p[, y := ifelse(hidden == 1, fill, n)]; p[, late := as.numeric(t == 2017)]
  add("L 2017: distress alone", fill, fepois(y ~ distress, p[t == 2017], offset = ~log(py), vcov = "hetero"), "distress")
  add("L 2017: with the market", fill, fepois(y ~ distress + H + P + V, p[t == 2017], offset = ~log(py), vcov = "hetero"), "distress|^H|^P|^V")
  add("C: change, with the market", fill, fepois(y ~ distress:late + H:late + P:late + V:late | fips + t, p[t != 2014], offset = ~log(py), cluster = ~fips), "late")
  add("S: counties with F", fill, fepois(y ~ distress:late + H:late + P:late + V:late + F:late | fips + t, p[t != 2014 & !is.na(F)], offset = ~log(py), cluster = ~fips), "late") }
r <- rbindlist(r); r[, `:=`(lo = b - 1.96 * se, hi = b + 1.96 * se, lo_full = b - 1.96 * se_full, hi_full = b + 1.96 * se_full)]; fwrite(r, a[2]); print(r[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 4) else v)])
