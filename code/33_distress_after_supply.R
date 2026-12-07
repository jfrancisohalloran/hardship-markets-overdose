# Does distress matter only once fentanyl supply is present? If so, the distress gradient in synthetic-opioid deaths is flat before a state's dated arrival, grows after it, follows arrival rather than the calendar, and doesn't appear for deaths without the new supply.
# The frame's annual dates treat 2018 as "not yet"; the companion study's half-year clock (mean 2.2 years later) and stacked comparisons against not-yet-arrived states are the checks. Hidden synthetic cells average about 3, so 3 is the realistic value; one hidden value before and after doesn't bound a change, so mixed corners are shown too.
# Rscript code/33_distress_after_supply.R <frame.csv> <companion unsuppressed folder> <out csv> <half-year clock csv> [lib]
a <- commandArgs(TRUE); if (length(a) > 4) .libPaths(c(a[5], .libPaths()))
library(fixest); library(data.table); setFixest_notes(FALSE)
f <- fread(a[1], colClasses = list(character = "fips")); f[, fips := formatC(as.integer(fips), width = 5, flag = "0")]; f[, rx := as.numeric(scale(rx_log))]
f[, kb := fcase(k <= -3, "m3", k == -2, "m2", k == -1, "m1", k == 0, "p0", k == 1, "p1", k == 2, "p2", k == 3, "p3", default = "p4")]
f[, kb := relevel(factor(kb), ref = "m1")]
hc <- fread(a[4])[, .(st = st_fips, harr = arr_p1_persist)]; f <- merge(f, hc, by = "st"); f[, post_h := pmin(pmax(year + 1 - harr, 0), 1)]
out <- list()
tidy <- function(m, run, oc, b, keep) { s <- coeftable(m); s <- s[grepl(keep, rownames(s)), , drop = FALSE]
  out[[length(out) + 1]] <<- data.table(run, outcome = oc, bound = b, term = rownames(s), b = round(s[, 1], 3), se = round(s[, 2], 3), p = round(s[, 4], 3)) }
for (oc in c("synthetic", "heroin", "prescription")) for (b in c(1, 3, 5, 9)) {
  d <- f[outcome == oc]; d[, y := ifelse(supp, b, deaths)]
  tidy(fepois(y ~ i(kb, econ_distress, ref = "m1") + i(kb, interstate, ref = "m1") | fips + st^year + urbrur^year + year[rx, urban, density], d, offset = ~log(wpop), cluster = ~st), "years since arrival", oc, b, "econ_distress|interstate")
  # arrival against the calendar: a free distress slope for each year, so only timing differences between states identify post
  tidy(fepois(y ~ post:econ_distress + post:interstate | fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density], d, offset = ~log(wpop), cluster = ~st), "arrival, net of calendar", oc, b, "econ_distress|interstate")
  tidy(fepois(y ~ post:econ_distress + post:interstate + post:econ_distress:interstate + post:rx + post:urban + post:density | fips + st^year + urbrur^year, d, offset = ~log(wpop), cluster = ~st), "distress by connectivity", oc, b, "econ_distress|interstate")
  tidy(fepois(y ~ post_h:econ_distress + post_h:interstate | fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density], d, offset = ~log(wpop), cluster = ~st), "half-year clock, net of calendar", oc, b, "econ_distress|interstate")
  st_ <- rbindlist(lapply(2012:2016, function(g) { x <- d[(arrival == g | arrival >= g + 2) & year >= g - 3 & year <= g + 1]; x[, `:=`(stack = g, tr = as.numeric(arrival == g), po = as.numeric(year >= g))]; x })); st_[, `:=`(tp_d = tr * po * econ_distress, tp_i = tr * po * interstate)]
  tidy(fepois(y ~ tp_d + tp_i | stack^fips + stack^st^year + stack^urbrur^year + stack^year[econ_distress, interstate, rx, urban, density], st_, offset = ~log(wpop), cluster = ~st), "stacked on not-yet-arrived states", oc, b, "tp_")
  if (oc == "synthetic" && b == 1) for (cn in list(c(1, 9), c(9, 1))) { d[, y2 := fifelse(supp, fifelse(post == 0, cn[1], cn[2]), deaths)]; tidy(fepois(y2 ~ post:econ_distress + post:interstate | fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density], d, offset = ~log(wpop), cluster = ~st), sprintf("corner: hidden %d before arrival, %d after", cn[1], cn[2]), oc, NA, "econ_distress|interstate") }
}
# clean counts
A <- fread(file.path(a[2], "annual.csv"), colClasses = list(character = "place")); P <- fread(file.path(a[2], "places.csv"), colClasses = list(character = "place"))
S <- c("TN", "VA", "WI", "KY", "MN", "MD"); P <- P[source %in% S & outcome == "fentanyl"]; A <- A[source %in% S]
A[, fips := sprintf("%05s", place)]; A[, fips := gsub(" ", "0", fips)]; P[, fips := gsub(" ", "0", sprintf("%05s", place))]
x <- unique(f[year == 2020, .(fips, econ_distress, interstate, wpop, rx, urban, density)]); D <- merge(A, x, by = "fips"); D <- merge(D, P[, .(fips, source, arrival)], by = c("fips", "source"))
cat("clean counts: arrivals", paste(D[, .(a = round(first(arrival), 2)), by = source][, paste(source, a)], collapse = "; "), " years", paste(range(D$year), collapse = "-"), " counties", uniqueN(D$fips), "\n")
print(D[, .(y1 = min(year), y2 = max(year)), by = source])
D[, k := floor(year + .5 - arrival)]; D[, kb := fcase(k <= -4, "m4", k == -3, "m3", k == -2, "m2", k == -1, "m1", k == 0, "p0", k == 1, "p1", k == 2, "p2", k == 3, "p3", k == 4, "p4", default = "p5")]; D[, kb := relevel(factor(kb), ref = "m1")]; D[, post := pmin(pmax(year + 1 - arrival, 0), 1)]  # the share of the year after arrival
for (c in c("lo", "hi")) { D[, y := get(c)]
  tidy(fepois(y ~ i(kb, econ_distress, ref = "m1") + i(kb, interstate, ref = "m1") | fips + source^year + year[rx, urban, density], D, offset = ~log(wpop), cluster = ~fips), "clean counts, years since arrival", "fentanyl", c, "econ_distress|interstate")
  tidy(fepois(y ~ post:econ_distress + post:interstate | fips + source^year + year[econ_distress, interstate, rx, urban, density], D, offset = ~log(wpop), cluster = ~fips), "clean counts, arrival net of calendar", "fentanyl", c, "econ_distress|interstate")
  tidy(fepois(y ~ post:econ_distress + post:interstate + post:econ_distress:interstate + post:rx + post:urban + post:density | fips + source^year, D, offset = ~log(wpop), cluster = ~fips), "clean counts, distress by connectivity", "fentanyl", c, "econ_distress|interstate")
}
r <- rbindlist(out); r[, term := fcase(term == "tp_d", "econ_distress", term == "tp_i", "interstate", grepl("econ_distress:interstate|interstate:econ_distress", term), "distress by interstate", default = gsub("kb::|:econ_distress|econ_distress:|post_h:|post:", "", term))]; fwrite(r, a[3])
options(width = 170, datatable.print.nrows = 300)
print(r[run == "years since arrival" & outcome == "synthetic" & bound %in% c(1, 3, 9) & grepl("^(m|p)", term)])
print(r[run == "clean counts, years since arrival" & !grepl("interstate", term)])
print(r[run == "clean counts, years since arrival" & grepl("interstate", term)])
print(r[grepl("net of calendar|by connectivity|stacked|corner", run) & outcome %in% c("synthetic", "fentanyl")])
print(dcast(r[run == "years since arrival" & bound %in% c(1, 9) & !grepl("interstate", term)], term ~ outcome + bound, value.var = "b"))
