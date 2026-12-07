# Does the hardship gradient steepen when fentanyl arrives if hardship is measured in 2008-2012 rather than 2000?
# The synthetic-opioid runs of code/33, with the same formulas, hidden cells at 1, 3, 5 and 9, once with the 2000 index (which reproduces code/33) and once
# with the 2010 index from code/46: arrival net of calendar, the half-year clock net of calendar, stacked on not-yet-arrived states, and hardship by
# connectivity. Coefficients only. 
# Rscript code/48_index_2010_arrival.R <frame.csv> <half-year clock csv> <index_2010 csv> <out csv> [lib]
a <- commandArgs(TRUE); if (length(a) > 4) .libPaths(c(a[5], .libPaths()))
library(fixest); library(data.table); setFixest_notes(FALSE)
f <- fread(a[1], colClasses = list(character = "fips")); f[, fips := formatC(as.integer(fips), width = 5, flag = "0")]; f[, rx := as.numeric(scale(rx_log))]
hc <- fread(a[2])[, .(st = st_fips, harr = arr_p1_persist)]; f <- merge(f, hc, by = "st"); f[, post_h := pmin(pmax(year + 1 - harr, 0), 1)]
ix <- fread(a[3], colClasses = list(character = "fips")); f <- merge(f, ix[, .(fips, index_2010)], by = "fips", all.x = TRUE)
if (anyNA(f$index_2010)) stop(sprintf("%d frame rows without a 2010 index", sum(is.na(f$index_2010))))
cat("counties", uniqueN(f$fips), " r(2000, 2010) over counties", round(f[, .(a = first(econ_distress), b = first(index_2010)), by = fips][, cor(a, b)], 3), "\n")
out <- list()
tidy <- function(m, run, idx, b, keep) { s <- coeftable(m); s <- s[grepl(keep, rownames(s)), , drop = FALSE]
  out[[length(out) + 1]] <<- data.table(run, index = idx, bound = b, term = rownames(s), b = round(s[, 1], 4), se = round(s[, 2], 4), p = round(s[, 4], 4)) }
for (idx in c("2000", "2010")) for (b in c(1, 3, 5, 9)) {
  d <- f[outcome == "synthetic"]; d[, hard := if (idx == "2000") econ_distress else index_2010]; d[, y := ifelse(supp, b, deaths)]
  tidy(fepois(y ~ post:hard + post:interstate | fips + st^year + urbrur^year + year[hard, interstate, rx, urban, density], d, offset = ~log(wpop), cluster = ~st), "arrival, net of calendar", idx, b, "hard|interstate")
  tidy(fepois(y ~ post:hard + post:interstate + post:hard:interstate + post:rx + post:urban + post:density | fips + st^year + urbrur^year, d, offset = ~log(wpop), cluster = ~st), "hardship by connectivity", idx, b, "hard|interstate")
  tidy(fepois(y ~ post_h:hard + post_h:interstate | fips + st^year + urbrur^year + year[hard, interstate, rx, urban, density], d, offset = ~log(wpop), cluster = ~st), "half-year clock, net of calendar", idx, b, "hard|interstate")
  st_ <- rbindlist(lapply(2012:2016, function(g) { x <- d[(arrival == g | arrival >= g + 2) & year >= g - 3 & year <= g + 1]; x[, `:=`(stack = g, tr = as.numeric(arrival == g), po = as.numeric(year >= g))]; x })); st_[, `:=`(tp_d = tr * po * hard, tp_i = tr * po * interstate)]
  tidy(fepois(y ~ tp_d + tp_i | stack^fips + stack^st^year + stack^urbrur^year + stack^year[hard, interstate, rx, urban, density], st_, offset = ~log(wpop), cluster = ~st), "stacked on not-yet-arrived states", idx, b, "tp_")
}
r <- rbindlist(out); r[, term := fcase(term == "tp_d", "hardship", term == "tp_i", "interstate", grepl("hard:interstate|interstate:hard", term), "hardship by interstate", grepl("hard", term), "hardship", default = "interstate")]
fwrite(r, a[4]); options(width = 170); print(r)
