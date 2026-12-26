# The change at arrival on the older annual dates, saved with five decimals.
#
# Why: code/33 saved its estimates at three decimals, so four cells of Table S8 were rounded twice (the distress gradient of synthetic-opioid
# deaths with hidden counts at 5 is .0154 and printed .01, where Table S26 gives .02). These are code/33's models "arrival, net of calendar"
# and its two rows with one hidden value before arrival and another after, unchanged; code/57 puts them in place of the rounded rows and
# stops if any differs from code/33's by more than its rounding.
#
#   Rscript code/126_older_dates.R <frame.csv> <out csv>
# Coefficients only.
suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); setFixest_nthreads(2)
a <- commandArgs(TRUE)
f <- fread(a[1], colClasses = list(character = "fips")); f[, fips := formatC(as.integer(fips), width = 5, flag = "0")]; f[, rx := as.numeric(scale(rx_log))]
fit <- function(d, run, oc, b) {
  m <- fepois(y ~ post:econ_distress + post:interstate | fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density], d, offset = ~log(wpop), cluster = ~st)
  s <- coeftable(m); s <- s[grepl("econ_distress|interstate", rownames(s)), , drop = FALSE]
  data.table(run = run, outcome = oc, bound = b, term = gsub("post:|:post", "", rownames(s)), b = s[, 1], se = s[, 2])
}
out <- list()
for (oc in c("synthetic", "heroin", "prescription")) for (b in c(1, 3, 5, 9)) { d <- f[outcome == oc]; d[, y := ifelse(supp, b, deaths)]; out[[length(out) + 1]] <- fit(d, "arrival, net of calendar", oc, b) }
for (cn in list(c(1, 9), c(9, 1))) { d <- f[outcome == "synthetic"]; d[, y := fifelse(supp, fifelse(post == 0, cn[1], cn[2]), as.numeric(deaths))]
  out[[length(out) + 1]] <- fit(d, sprintf("corner: hidden %d before arrival, %d after", cn[1], cn[2]), "synthetic", NA) }
r <- rbindlist(out); r[, `:=`(b = round(b, 5), se = round(se, 5))]; fwrite(r, a[2], na = "NA"); print(r)
