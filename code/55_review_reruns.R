# Reruns the county arrival designs on the half-year arrival dates, with a no-effect simulation. 
# 1. The county arrival designs on the half-year arrival dates throughout. Until now only one design used them; the stacked design, the
#    interaction and the multilevel models used the frame's older annual dates (first year with one fentanyl report per 100,000 residents).
# 2. A no-effect simulation: what does filling hidden counts alone do to the change in the hardship and interstate gradients at arrival?
#    Deaths are drawn from a model with no change at arrival, counts of 1-9 are hidden and filled with 1, 3, 5 or 9, and the designs are refitted.
# Rscript 55_review_reruns.R <frame.csv> <half-year clock csv> <out dir> <sims> [lib]
a <- commandArgs(TRUE); if (length(a) > 4) .libPaths(c(a[5], .libPaths()))
library(fixest); library(data.table); setFixest_notes(FALSE); setFixest_nthreads(8)
f <- fread(a[1], colClasses = list(character = "fips")); f <- f[outcome == "synthetic"]; f[, rx := as.numeric(scale(rx_log))]
hc <- fread(a[2])[, .(st = st_fips, harr = arr_p1_persist)]; f <- merge(f, hc, by = "st")
f[, post_h := pmin(pmax(year + 1 - harr, 0), 1)]; f[, hy := floor(harr)]
out <- a[3]; nsim <- as.integer(a[4]); rows <- list()
keep <- function(m, run, b, pat) { s <- coeftable(m); s <- s[grepl(pat, rownames(s)), , drop = FALSE]
  rows[[length(rows) + 1]] <<- data.table(run, bound = b, term = rownames(s), b = s[, 1], se = s[, 2], p = s[, 4]) }
cal <- "| fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]"
fm_h <- as.formula(paste("y ~ post_h:econ_distress + post_h:interstate", cal))
fm_a <- as.formula(paste("y ~ post:econ_distress + post:interstate", cal))

# 1. every county design on the half-year dates
for (b in c(1, 3, 5, 9)) {
  d <- copy(f); d[, y := ifelse(supp, b, deaths)]
  keep(fepois(fm_h, d, offset = ~log(wpop), cluster = ~st), "half-year dates, net of calendar", b, "econ_distress|interstate")
  keep(fepois(y ~ post_h:econ_distress + post_h:interstate + post_h:econ_distress:interstate + post_h:rx + post_h:urban + post_h:density | fips + st^year + urbrur^year,
              d, offset = ~log(wpop), cluster = ~st), "half-year dates, hardship by interstate", b, "econ_distress|interstate")
  s <- rbindlist(lapply(2014:2019, function(g) { x <- d[(hy == g | hy >= g + 2) & year >= g - 3 & year <= g + 1]; x[, `:=`(stack = g, tr = as.numeric(hy == g))]; x }))
  s[, `:=`(tp_d = tr * post_h * econ_distress, tp_i = tr * post_h * interstate)]
  keep(fepois(y ~ tp_d + tp_i | stack^fips + stack^st^year + stack^urbrur^year + stack^year[econ_distress, interstate, rx, urban, density],
              s, offset = ~log(wpop), cluster = ~st), "half-year dates, stacked on states reached two or more years later", b, "tp_")
}
r <- rbindlist(rows); r[, term := fcase(term == "tp_d", "hardship", term == "tp_i", "interstate", grepl("econ_distress:interstate|interstate:econ_distress", term), "hardship by interstate",
                                         grepl("econ_distress", term), "hardship", default = "interstate")]
fwrite(r, file.path(out, "arrival_halfyear_designs.csv")); print(r)

# 2. no-effect simulation
d <- copy(f); d[, y := ifelse(supp, 3, deaths)]
m0 <- fepois(as.formula(paste("y ~ 1", cal)), d, offset = ~log(wpop))
d[, mu := predict(m0, newdata = d, type = "response")]; d[is.na(mu), mu := 0]
cat("null model: mean of fitted", mean(d$mu), "share of cells that would be hidden", mean(d$mu > 0 & ppois(9, d$mu) - dpois(0, d$mu) > .5), "\n")
set.seed(20261113); sim <- list()
for (i in seq_len(nsim)) {
  d[, ys := rpois(.N, mu)]; d[, hid := ys >= 1 & ys <= 9]
  for (b in c(0, 1, 3, 5, 9)) {   # 0 = nothing hidden, the truth of the simulated world
    d[, y := if (b == 0) ys else ifelse(hid, b, ys)]
    for (dn in c("half-year", "annual")) {
      m <- tryCatch(fepois(if (dn == "half-year") fm_h else fm_a, d, offset = ~log(wpop)), error = function(e) NULL); if (is.null(m)) next
      cf <- coef(m); sim[[length(sim) + 1]] <- data.table(sim = i, design = dn, fill = b, hardship = cf[grep("econ_distress", names(cf))], interstate = cf[grep("interstate", names(cf))])
    }
  }
  if (i %% 10 == 0) { fwrite(rbindlist(sim), file.path(out, "noeffect_sim_draws.csv")); cat("sim", i, format(Sys.time()), "\n"); flush.console() }
}
s <- rbindlist(sim); fwrite(s, file.path(out, "noeffect_sim_draws.csv"))
z <- melt(s, id.vars = c("sim", "design", "fill"), variable.name = "term")[, .(sims = .N, mean = mean(value), sd = sd(value), q05 = quantile(value, .05), q95 = quantile(value, .95)), by = .(design, fill, term)]
fwrite(z, file.path(out, "noeffect_sim_summary.csv")); print(z)
