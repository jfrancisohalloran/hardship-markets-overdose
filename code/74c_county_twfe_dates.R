# The county two-way fixed-effects change in the
# hardship and interstate gradients of synthetic-opioid deaths at fentanyl's arrival (code/55_review_reruns.R, "half-year dates, net of
# calendar"; the paper's Table S8 row), rerun on each arrival date of code/74_arrival_first_detection.R.
# Model, unchanged from code/55: fepois(y ~ post_h:econ_distress + post_h:interstate | fips + st^year + urbrur^year
#   + year[econ_distress, interstate, rx, urban, density]), offset log(wpop), errors clustered by state; post_h = the share of the year
#   after the state's half-year date, pmin(pmax(year + 1 - date, 0), 1). Hidden WONDER cells (supp) filled at 1, 3, 5 and 9, as in code/55.
# The frame is the companion county study's county frame (frame.csv, md5 fafd295de1b5a7389c3ad8827fcd6d7b, in data/strengthen/b/;
# built from CDC WONDER). On arr_p1_persist the run must reproduce out/arrival_halfyear_designs.csv.
# Also reported per rule: how many states have post_h > 0 in the frame's first year, and how many county-years are partly or fully
# after arrival. Output is coefficients only.
# Writes <out dir>/b_county_twfe.csv and <out dir>/b_county_twfe_reproduce.csv.
# Rscript code/74c_county_twfe_dates.R <frame.csv> <b_arrival_halfyear.csv> <out/arrival_halfyear_designs.csv> <out dir>
a <- commandArgs(TRUE)
suppressMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); setFixest_nthreads(4)
f <- fread(a[1], colClasses = list(character = "fips")); f <- f[outcome == "synthetic"]; f[, rx := as.numeric(scale(rx_log))]
dates <- fread(a[2])
rules <- c("arr_p1_persist", "arr_p1", "arr_first1", "arr_first3", "arr_first1_persist", "arr_count10")
cal <- "| fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]"
fm_h <- as.formula(paste("y ~ post_h:econ_distress + post_h:interstate", cal))
cat("frame: synthetic rows", nrow(f), "; years", min(f$year), "to", max(f$year), "; states", uniqueN(f$st), "; counties", uniqueN(f$fips), "\n")
rows <- list()
for (r in rules) {
  hc <- dates[, .(st = st_fips, harr = get(r))]; d0 <- merge(f, hc, by = "st"); stopifnot(nrow(d0) == nrow(f), !anyNA(d0$harr))
  d0[, post_h := pmin(pmax(year + 1 - harr, 0), 1)]
  y0 <- min(d0$year)
  info <- list(states = uniqueN(d0$st), distinct_dates = uniqueN(d0$harr),
               states_after_in_first_year = uniqueN(d0[year == y0 & post_h > 0, st]),
               share_county_years_post_gt0 = mean(d0$post_h > 0), share_county_years_post_1 = mean(d0$post_h == 1))
  for (b in c(1, 3, 5, 9)) {
    d <- copy(d0); d[, y := ifelse(supp, b, deaths)]
    m <- fepois(fm_h, d, offset = ~log(wpop), cluster = ~st)
    s <- coeftable(m); s <- s[grepl("econ_distress|interstate", rownames(s)), , drop = FALSE]
    rows[[length(rows) + 1]] <- data.table(rule = r, bound = b, term = ifelse(grepl("econ_distress", rownames(s)), "hardship", "interstate"),
                                           b = s[, 1], se = s[, 2], p = s[, 4], lo95 = s[, 1] - 1.96 * s[, 2], hi95 = s[, 1] + 1.96 * s[, 2],
                                           nobs = nobs(m), as.data.table(info))
  }
  cat(r, "done\n")
}
out <- rbindlist(rows); fwrite(out, file.path(a[4], "b_county_twfe.csv"))
ref <- fread(a[3])[run == "half-year dates, net of calendar", .(bound, term, b_paper = b, se_paper = se)]
rep <- merge(ref, out[rule == "arr_p1_persist", .(bound, term, b_this = b, se_this = se)], by = c("bound", "term"))
rep[, `:=`(abs_diff_b = abs(b_paper - b_this), abs_diff_se = abs(se_paper - se_this))]
fwrite(rep, file.path(a[4], "b_county_twfe_reproduce.csv"))
print(rep); print(out[, .(rule, bound, term, b = round(b, 4), se = round(se, 4), p = signif(p, 3), states_after_in_first_year, share_county_years_post_gt0 = round(share_county_years_post_gt0, 3))])
