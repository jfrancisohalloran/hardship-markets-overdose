# Refit the Connecticut town models of code/75_ct_towns.py with fixest::fepois, a different estimator code path,
# on the town-year panel that code/75 writes to data/. Same specification: Poisson, log population offset, county-by-year fixed effects,
# SE clustered by town; distress per SD across towns; before and after 2016 (the takeover year in out_ref/strengthen/c_year_totals.csv).
# Also a negative binomial (fenegbin) version, which code/75 does not fit. Output is coefficients only.
# Usage: Rscript code/75b_ct_towns_check.R <panel csv> <takeover year> <out csv>
suppressPackageStartupMessages({library(fixest); library(data.table)})
a <- commandArgs(TRUE)
p <- fread(a[1], colClasses = list(character = c("cousub", "county2000", "region2022")))
ty <- as.integer(a[2])
p[, after := as.integer(year >= ty)]
p[, cy := paste(county2000, year)]
rows <- list()
for (y in c("all_drugs", "fentanyl", "no_fentanyl")) {
  for (per in c("before", "after", "change")) {
    d <- if (per == "before") p[after == 0] else if (per == "after") p[after == 1] else p
    f <- if (per == "change") as.formula(paste(y, "~ distress_town + distress_town:after | cy")) else as.formula(paste(y, "~ distress_town | cy"))
    term <- if (per == "change") "distress_town:after" else "distress_town"
    for (est in c("poisson", "negbin")) {
      m <- if (est == "poisson") fepois(f, data = d, offset = ~log(pop), cluster = ~cousub) else fenegbin(f, data = d, offset = ~log(pop), cluster = ~cousub)
      ct <- coeftable(m)
      rows[[length(rows) + 1]] <- data.table(outcome = y, period = per, estimator = est, term = term, b = round(ct[term, 1], 4), se = round(ct[term, 2], 4),
                                             lo = round(ct[term, 1] - 1.96 * ct[term, 2], 4), hi = round(ct[term, 1] + 1.96 * ct[term, 2], 4), n_obs = nobs(m))
    }
  }
}
out <- rbindlist(rows)
fwrite(out, a[3])
print(out)
