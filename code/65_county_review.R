# The county arrival designs of code/55, extended. code/55 stays as the record. 
# 1. Corners on the half-year dates: hidden cells at 1 before arrival and 9 after, and the reverse, so the bounds on the change no
#    longer rest on the older annual dates (Table S8's corner rows).
# 2. The no-effect simulation for every county design (the rule shared with the companion county study: "beyond the fill" means observed
#    outside the 5th to 95th percentile of the no-effect worlds in the same design). code/55 simulated only the design net of calendar;
#    this adds the stacked design and the hardship-by-interstate model, on the half-year dates, for both gradients, from the same null model
#    (deaths drawn with no change at arrival, hidden cells at 3 for the fit that generates them), with the same seed.
# 3. Table S26 on the half-year dates (verifier's addition): code/48 ran its stacked and interaction rows on the older annual dates, so its
#    note that the 2000 rows reproduce Table S8 was false for them. With an index_2010 file this refits those rows with post_h, for the 2000
#    and the 2010 index, and also writes the net-of-calendar row so all three can be checked against Table S8.
# Rscript code/65_county_review.R <frame.csv> <half-year clock csv> <out dir> <sims> [<index_2010 csv> | none] [lib]
a <- commandArgs(TRUE); if (length(a) > 5) .libPaths(c(a[6], .libPaths()))
library(fixest); library(data.table); setFixest_notes(FALSE); setFixest_nthreads(8)
f <- fread(a[1], colClasses = list(character = "fips")); f <- f[outcome == "synthetic"]; f[, rx := as.numeric(scale(rx_log))]
hc <- fread(a[2])[, .(st = st_fips, harr = arr_p1_persist)]; f <- merge(f, hc, by = "st")
f[, post_h := pmin(pmax(year + 1 - harr, 0), 1)]; f[, hy := floor(harr)]
out <- a[3]; dir.create(out, showWarnings = FALSE, recursive = TRUE); nsim <- as.integer(a[4]); rows <- list()
keep <- function(m, run, b, pat, extra = list()) { s <- coeftable(m); s <- s[grepl(pat, rownames(s)), , drop = FALSE]
  rows[[length(rows) + 1]] <<- data.table(run, bound = b, term = rownames(s), b = s[, 1], se = s[, 2], p = s[, 4], as.data.table(extra)) }
lab <- function(r) r[, term := fcase(term == "tp_d", "hardship", term == "tp_i", "interstate", grepl("econ_distress:interstate|interstate:econ_distress|hard:interstate|interstate:hard", term),
  "hardship by interstate", grepl("econ_distress|hard", term), "hardship", default = "interstate")]
cal <- "| fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]"
fm_h <- as.formula(paste("y ~ post_h:econ_distress + post_h:interstate", cal))
fm_x <- y ~ post_h:econ_distress + post_h:interstate + post_h:econ_distress:interstate + post_h:rx + post_h:urban + post_h:density | fips + st^year + urbrur^year
stack <- function(d) { s <- rbindlist(lapply(2014:2019, function(g) { x <- d[(hy == g | hy >= g + 2) & year >= g - 3 & year <= g + 1]; x[, `:=`(stack = g, tr = as.numeric(hy == g))]; x }))
  s[, `:=`(tp_d = tr * post_h * econ_distress, tp_i = tr * post_h * interstate)]; s }
fm_s <- y ~ tp_d + tp_i | stack^fips + stack^st^year + stack^urbrur^year + stack^year[econ_distress, interstate, rx, urban, density]

# 1. corners on the half-year dates
for (cn in list(c(1, 9), c(9, 1))) { d <- copy(f); d[, y := ifelse(supp, ifelse(post_h > 0, cn[2], cn[1]), deaths)]
  nm <- sprintf("half-year dates, hidden %d before and %d after", cn[1], cn[2])
  keep(fepois(fm_h, d, offset = ~log(wpop), cluster = ~st), paste0(nm, ", net of calendar"), NA, "econ_distress|interstate")
  keep(fepois(fm_s, stack(d), offset = ~log(wpop), cluster = ~st), paste0(nm, ", stacked"), NA, "tp_") }
r <- lab(rbindlist(rows, fill = TRUE)); fwrite(r, file.path(out, "corners_halfyear.csv")); print(r); rows <- list()

# 3. Table S26 on the half-year dates
if (length(a) > 4 && a[5] != "none") {
  ix <- fread(a[5], colClasses = list(character = "fips")); g <- copy(f); g[, fips := formatC(as.integer(fips), width = 5, flag = "0")]
  g <- merge(g, ix[, .(fips, index_2010)], by = "fips", all.x = TRUE); if (anyNA(g$index_2010)) stop("frame rows without a 2010 index")
  for (idx in c("2000", "2010")) for (b in c(1, 3, 5, 9)) { d <- copy(g); d[, econ_distress := if (idx == "2000") econ_distress else index_2010]; d[, y := ifelse(supp, b, deaths)]
    keep(fepois(fm_h, d, offset = ~log(wpop), cluster = ~st), "half-year dates, net of calendar", b, "econ_distress|interstate", list(index = idx))
    keep(fepois(fm_x, d, offset = ~log(wpop), cluster = ~st), "half-year dates, hardship by interstate", b, "econ_distress|interstate", list(index = idx))
    keep(fepois(fm_s, stack(d), offset = ~log(wpop), cluster = ~st), "half-year dates, stacked", b, "tp_", list(index = idx)) }
  r <- lab(rbindlist(rows, fill = TRUE)); fwrite(r, file.path(out, "index_2010_arrival_halfyear.csv")); print(r); rows <- list() }

# 2. the no-effect simulation for every county design
d <- copy(f); d[, y := ifelse(supp, 3, deaths)]
m0 <- fepois(as.formula(paste("y ~ 1", cal)), d, offset = ~log(wpop))
d[, mu := predict(m0, newdata = d, type = "response")]; d[is.na(mu), mu := 0]
set.seed(20261113); sim <- list()
for (i in seq_len(nsim)) {
  d[, ys := rpois(.N, mu)]; d[, hid := ys >= 1 & ys <= 9]
  for (b in c(0, 1, 3, 5, 9)) { d[, y := if (b == 0) ys else ifelse(hid, b, ys)]
    fits <- list(`net of calendar` = function() fepois(fm_h, d, offset = ~log(wpop)), stacked = function() fepois(fm_s, stack(d), offset = ~log(wpop)),
                 `hardship by interstate` = function() fepois(fm_x, d, offset = ~log(wpop)))
    for (dn in names(fits)) { m <- tryCatch(fits[[dn]](), error = function(e) NULL); if (is.null(m)) next; cf <- coef(m)
      hk <- grep("^(tp_d|post_h:econ_distress|econ_distress:post_h)$", names(cf)); ik <- grep("^(tp_i|post_h:interstate|interstate:post_h)$", names(cf))
      xk <- grep("econ_distress:interstate|interstate:econ_distress", names(cf))
      sim[[length(sim) + 1]] <- data.table(sim = i, design = dn, fill = b, hardship = cf[hk], interstate = cf[ik], hardship_by_interstate = if (length(xk)) cf[xk] else NA_real_) } }
  if (i %% 10 == 0) { fwrite(rbindlist(sim), file.path(out, "noeffect_sim_designs_draws.csv")); cat("sim", i, format(Sys.time()), "\n"); flush.console() } }
s <- rbindlist(sim); fwrite(s, file.path(out, "noeffect_sim_designs_draws.csv"))
z <- melt(s, id.vars = c("sim", "design", "fill"), variable.name = "term")[!is.na(value), .(sims = .N, mean = mean(value), sd = sd(value), q05 = quantile(value, .05), q95 = quantile(value, .95)), by = .(design, fill, term)]
fwrite(z, file.path(out, "noeffect_sim_designs_summary.csv")); print(z)
