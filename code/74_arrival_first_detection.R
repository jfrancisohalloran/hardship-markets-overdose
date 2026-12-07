# State fentanyl arrival dates by half-year
# from the NFLIS-Drug Public Data Query System, with dates that do not rest on fentanyl's share of reports.
#
# A frozen copy of the agenda's shared script code/arrival_halfyear.R (repository root, last changed in commit 906f3db, md5
# e0f36c850947244c9522a7481650f46d), which stays unchanged; the series step is copied from code/nflis_halfyear_series.R (md5
# 842a1383f97bfcf925041cb0281611c3). Edits here, and nothing else: paths are arguments; the input may be the products' series csv
# or the folder of the two half-year extracts; outputs are named b_*.csv; four count rules are added. Every function and rule
# of the root script is unchanged, so arr_p1 and arr_p1_persist (the paper's clock, the companion county study's analogue_state_timing.csv) are
# reproduced exactly when the input is products v5's series.
#
# Input (first argument), one of:
#   a csv with one row per state and half-year: st_fips, state, year, half (1 = Jan-Jun, 2 = Jul-Dec), fent (reports in the
#     "Fentanyl and Fentanyl-related" category), denom (reports of the 50 base drugs), by submission date; products v5's
#     nflis_dqs_state_halfyear.csv (md5 f8e2cf33a242a48400a652e517103a2f);
#   or the folder of the half-year pull of 2026-10-29 (nflis_dqs_20261029/), holding fentanyl_state_halfyear.csv and top50_state_halfyear.csv, which are
#     merged as code/nflis_halfyear_series.R merges them. Both are public NFLIS-DQS aggregates.
# Rules, per state (the 50 states and DC), as in the root script (its header gives the details): hinge, zoorob (needs the R
#   package changepoint; without it the zoorob columns are empty and the threshold draws are unaffected, because they are drawn
#   first), the first half-year with a raw share of at least 0.5%, 1% and 2%, p1_persist, share_2022h2, and the bootstrap.
# New rules, counts of fentanyl-category reports, not shares; half-years with no top-50 reports are dropped, as
#   for every rule; the series begins in 2011H1, so a state whose date is 2011H1 may have been reached earlier (left-censored,
#   flagged in *_censored):
#   arr_first1          the first half-year with at least one fentanyl report (first detection);
#   arr_first3          the first half-year with at least three;
#   arr_first1_persist  the first half-year h with at least one report in h and in the next calendar half-year;
#   arr_count10         the first half-year with at least ten reports (a count date).
#   Each has a *_label column (e.g. 2014H2) and the count of reports in that half-year (*_n).
# Writes OUT_DIR/b_arrival_halfyear.csv (one row per state), OUT_DIR/b_arrival_halfyear_fits.csv (every hinge tried) and
#   OUT_DIR/b_arrival_halfyear_draws.csv (each state's bootstrap dates for the share rules). Uses no deaths.
# Usage: Rscript code/74_arrival_first_detection.R <series csv | extract dir> <out dir>
suppressMessages(library(data.table))

mid <- function(year, half) year + ifelse(half == 1, 0.25, 0.75)
lab <- function(year, half) sprintf("%dH%d", year, half)
# TRUE where the next row of d (ordered by time) is the next calendar half-year.
next_adjacent <- function(d) { k <- d$year * 2 + d$half; c(diff(k) == 1, FALSE) }

# Hinge fits for one state's series d (ordered by time, with columns year, half, fent, denom).
hinge_fits <- function(d, first_hinge = 2012, min_after = 2, cap = 0.10, last_year = 2022) {
  d <- copy(d)[order(year, half)]
  d[, `:=`(t = seq_len(.N) - 1L, share = fent / denom, p = (fent + 0.5) / (denom + 1), wt = denom + 1)]
  last <- min(suppressWarnings(d[share >= cap, min(t)]), d[year <= last_year, max(t)])
  win <- d[t <= last]
  cand <- win[year >= first_hinge & t <= last - min_after, t]
  rbindlist(lapply(cand, function(h) {
    m <- suppressWarnings(glm(p ~ pmax(0, t - h), family = quasibinomial, weights = wt, data = win))
    data.table(t = h, year = win[t == h, year], half = win[t == h, half], deviance = deviance(m),
               dispersion = summary(m)$dispersion, slope = unname(coef(m)[2]), n_used = nrow(win))
  }))
}

# Smooth of a state's share in time (mgcv GAM, quasi-binomial, REML), with each half-year's squared count residual
# (inflated for the smooth's degrees of freedom) and binomial variance, for the dispersion.
smooth_share <- function(d, k_max = 15L) {
  tt <- d$year + (d$half - 1) / 2
  g <- mgcv::gam(cbind(fent, denom - fent) ~ s(tt, k = min(k_max, length(unique(tt)) - 1L)), family = quasibinomial,
                 method = "REML", data = data.frame(fent = d$fent, denom = d$denom, tt = tt))
  mu <- unname(fitted(g))
  data.table(year = d$year, mu = mu, r2 = (d$fent - d$denom * mu)^2 * length(mu) / (length(mu) - sum(g$edf)),
             vb = d$denom * mu * (1 - mu))
}

# Pearson dispersion over the half-years of s (one smooth_share table, or several bound) with smoothed share in
# [lo, hi); at least 1; NA if fewer than min_n half-years.
pearson_phi <- function(s, lo, hi, min_n = 1L) {
  b <- s[mu >= lo & mu < hi]
  if (nrow(b) < min_n || sum(b$vb) <= 0) NA_real_ else max(1, sum(b$r2) / sum(b$vb))
}

# Bands of smoothed share for the threshold (p) and zoorob (z) dispersions; zoorob's ends with 2022, like its series.
PHI_BANDS <- list(p = c(0.002, 0.05), z = c(0.05, 1))
pooled_phis <- function(sm) {
  s <- rbindlist(sm); ph <- c(p = pearson_phi(s, PHI_BANDS$p[1], PHI_BANDS$p[2]), z = pearson_phi(s[year <= 2022], PHI_BANDS$z[1], PHI_BANDS$z[2]))
  replace(ph, is.na(ph), 1)
}
# A state's own dispersions where it has at least 5 half-years in the band, else the pooled ones.
state_phis <- function(s, pooled) {
  own <- c(p = pearson_phi(s, PHI_BANDS$p[1], PHI_BANDS$p[2], 5L), z = pearson_phi(s[year <= 2022], PHI_BANDS$z[1], PHI_BANDS$z[2], 5L))
  ifelse(is.na(own), pooled, own)
}

# B x T matrix of bootstrap shares: beta-binomial around the shares p, denominators n, dispersion phi (variance
# n p (1 - p) phi). A share of 0 stays 0.
boot_shares <- function(n, p, phi, B) {
  rho <- pmin(pmax((phi - 1) / pmax(n - 1, 1), 0), 0.999)
  P <- matrix(p, B, length(n), byrow = TRUE)
  for (j in which(rho > 0 & p > 0 & p < 1)) P[, j] <- rbeta(B, p[j] * (1 / rho[j] - 1), (1 - p[j]) * (1 / rho[j] - 1))
  matrix(rbinom(B * length(n), rep(n, each = B), P), B) / rep(n, each = B)
}

# 2.5% and 97.5% of bootstrap dates v and their SD; NA (never reached) counts as later than the series.
boot_summary <- function(v) {
  w <- sort(replace(v, is.na(v), Inf)); q <- if (length(w)) w[ceiling(c(0.025, 0.975) * length(w))] else c(NA, NA)
  q[!is.finite(q)] <- NA_real_
  c(lo = q[1], hi = q[2], sd = if (sum(is.finite(v)) > 1) sd(v[is.finite(v)]) else NA_real_)
}

# phi: dispersions for the threshold draws (p) and the zoorob draws (z).
boot_dates <- function(d, sm, phi, B = 2000L, seed = 20261029L) {
  set.seed(seed + if ("st_fips" %in% names(d)) d$st_fips[1] else 0L)
  S <- boot_shares(d$denom, d$fent / d$denom, phi[["p"]], B)
  at <- function(i) mid(d$year[i], d$half[i])
  first_col <- function(hit) { i <- max.col(hit + 0, ties.method = "first"); i[rowSums(hit) == 0L] <- NA_integer_; at(i) }
  cross <- function(x) first_col(S >= x)
  adj <- matrix(next_adjacent(d), B, nrow(d), byrow = TRUE)
  persist <- function(x) { hit <- S >= x; first_col(hit & cbind(hit[, -1, drop = FALSE], FALSE) & adj) }
  z <- rep(NA_real_, B)
  if (requireNamespace("changepoint", quietly = TRUE)) {
    e <- which(d$year <= 2022)
    Z <- boot_shares(d$denom[e], d$fent[e] / d$denom[e], phi[["z"]], B)
    cp <- changepoint::cpt.mean(100 * Z, method = "AMOC", penalty = "MBIC")
    k <- vapply(cp, function(o) { v <- changepoint::cpts(o); if (length(v) == 1 && v < length(e)) v else NA_real_ }, 0)
    z <- at(e[k + 1])
  }
  dr <- data.table(draw = seq_len(B), arr_p05 = cross(0.005), arr_p1 = cross(0.01), arr_p2 = cross(0.02),
                   arr_p1_persist = persist(0.01), arr_zoorob = z)
  b <- c(p05 = boot_summary(dr$arr_p05), p1 = boot_summary(dr$arr_p1), p2 = boot_summary(dr$arr_p2),
         zoorob = boot_summary(z[!is.na(z)]), p1_persist = boot_summary(dr$arr_p1_persist))
  r <- as.data.table(as.list(b)); setnames(r, paste0("arr_", sub("\\.", "_", names(b))))
  r[, `:=`(zoorob_found = mean(!is.na(z)), arr_p1_smooth = at(which(sm$mu >= 0.01)[1]), boot_phi = phi[["p"]], boot_phi_z = phi[["z"]])]
  list(row = r, draws = dr)
}

# New in this copy: count dates. d is one state's series, ordered, with denom > 0.
count_dates <- function(d) {
  first_where <- function(ok) which(ok)[1]
  one <- function(i, nm) {
    if (is.na(i)) return(setNames(data.table(NA_real_, NA_character_, NA_integer_, NA), paste0(nm, c("", "_label", "_n", "_censored"))))
    setNames(data.table(mid(d$year[i], d$half[i]), lab(d$year[i], d$half[i]), as.integer(d$fent[i]), i == 1L),
             paste0(nm, c("", "_label", "_n", "_censored")))
  }
  any1 <- d$fent >= 1
  cbind(one(first_where(any1), "arr_first1"),
        one(first_where(d$fent >= 3), "arr_first3"),
        one(first_where(any1 & c(any1[-1], FALSE) & next_adjacent(d)), "arr_first1_persist"),
        one(first_where(d$fent >= 10), "arr_count10"),
        series_start = lab(d$year[1], d$half[1]))
}

# d: one state's series. sm: its smooth; pooled: the dispersions pooled over all states (from d alone if not given).
date_state <- function(d, sm = NULL, pooled = NULL, B = 2000L) {
  d <- copy(d)[denom > 0][order(year, half)]
  if (is.null(sm)) sm <- smooth_share(d)
  if (is.null(pooled)) pooled <- pooled_phis(list(sm))
  phi <- state_phis(sm, pooled)
  d[, share := fent / denom]
  f <- hinge_fits(d)
  best <- f[which.min(deviance)]
  ok <- f[deviance - best$deviance <= 3.84 * best$dispersion]
  first_at <- function(x) { i <- which(d$share >= x)[1]; if (is.na(i)) NA_real_ else mid(d$year[i], d$half[i]) }
  first_persist <- function(x) { ok <- d$share >= x; i <- which(ok & c(ok[-1], FALSE) & next_adjacent(d))[1]
    if (is.na(i)) NA_real_ else mid(d$year[i], d$half[i]) }
  z <- NA_real_; z_lab <- NA_character_
  if (requireNamespace("changepoint", quietly = TRUE)) {
    e <- d[year <= 2022]   # Zoorob et al.'s series ended in 2022
    cp <- changepoint::cpts(changepoint::cpt.mean(100 * e$share, method = "AMOC", penalty = "MBIC"))
    if (length(cp) == 1 && cp < nrow(e)) { z <- mid(e$year[cp + 1], e$half[cp + 1]); z_lab <- lab(e$year[cp + 1], e$half[cp + 1]) }
  }
  s22 <- d[year == 2022 & half == 2, share]
  row <- data.table(
    arr_hinge = mid(best$year, best$half), arr_hinge_label = lab(best$year, best$half),
    arr_lo = min(mid(ok$year, ok$half)), arr_hi = max(mid(ok$year, ok$half)), n_in_interval = nrow(ok),
    arr_sd = (max(mid(ok$year, ok$half)) - min(mid(ok$year, ok$half))) / 4, hinge_slope = best$slope,
    halfyears_used = best$n_used, arr_zoorob = z, arr_zoorob_label = z_lab,
    arr_p05 = first_at(0.005), arr_p1 = first_at(0.01), arr_p2 = first_at(0.02),
    share_2022h2 = if (length(s22)) s22 else NA_real_)
  bd <- boot_dates(d, sm, phi, B)
  row <- cbind(row, bd$row)
  row[, arr_p1_persist := first_persist(0.01)]
  pc <- c("arr_p1_persist", paste0("arr_p1_persist_", c("lo", "hi", "sd"))); setcolorder(row, c(setdiff(names(row), pc), pc))
  for (x in c("p05", "p1", "p2", "p1_persist")) if (is.na(row[[paste0("arr_", x)]])) row[, paste0("arr_", x, c("_lo", "_hi", "_sd")) := NA_real_]
  row <- cbind(row, count_dates(d))   # new
  list(fits = f, row = row, draws = bd$draws)
}

# The series, from the products' csv or from the two extracts (as code/nflis_halfyear_series.R builds it).
read_series <- function(path) {
  if (!dir.exists(path)) return(fread(path))
  f <- fread(file.path(path, "fentanyl_state_halfyear.csv")); d <- fread(file.path(path, "top50_state_halfyear.csv"))
  k <- c("st_fips", "year", "half")
  stopifnot(!anyDuplicated(f, by = k), !anyDuplicated(d, by = k), nrow(f[!d, on = k]) == 0)
  x <- merge(d, f, by = c(k, "state"), all.x = TRUE)
  x[is.na(fent_category_reports), `:=`(fent_category_reports = 0L, fent_named_reports = 0L)]
  out <- x[, .(st_fips, state, year, half, fent = fent_category_reports, fent_named = fent_named_reports, denom = top50_reports)]
  setorder(out, st_fips, year, half); out
}

main <- function(a) {
  stopifnot(length(a) == 2)
  x <- read_series(a[1])
  stopifnot(all(c("st_fips", "state", "year", "half", "fent", "denom") %in% names(x)), x[, all(half %in% 1:2)])
  x <- x[st_fips >= 1 & st_fips <= 56]   # 50 states and DC; drops territories and unknown state (0)
  xs <- lapply(split(x, by = "st_fips"), function(d) copy(d)[denom > 0][order(year, half)])
  sm <- lapply(xs, smooth_share); pooled <- pooled_phis(sm)
  cat(sprintf("pooled dispersion (for states with fewer than 5 half-years in a band): %.2f at smoothed shares %g-%g (threshold draws), %.2f at %g and above (zoorob draws)\n",
              pooled[["p"]], PHI_BANDS$p[1], PHI_BANDS$p[2], pooled[["z"]], PHI_BANDS$z[1]))
  res <- lapply(setNames(names(xs), names(xs)), function(s) date_state(xs[[s]], sm[[s]], pooled))
  out <- rbindlist(lapply(names(res), function(s) cbind(st_fips = as.integer(s), state = x[st_fips == as.integer(s), state[1]], res[[s]]$row)))
  fits <- rbindlist(lapply(names(res), function(s) cbind(st_fips = as.integer(s), res[[s]]$fits)))
  draws <- rbindlist(lapply(names(res), function(s) cbind(st_fips = as.integer(s), state = out[st_fips == as.integer(s), state], res[[s]]$draws)))
  setorder(out, st_fips); setorder(fits, st_fips, t); setorder(draws, st_fips, draw)
  dir.create(a[2], showWarnings = FALSE, recursive = TRUE)
  fwrite(out, file.path(a[2], "b_arrival_halfyear.csv"), eol = "\n"); fwrite(fits, file.path(a[2], "b_arrival_halfyear_fits.csv"), eol = "\n")
  fwrite(draws, file.path(a[2], "b_arrival_halfyear_draws.csv"), eol = "\n")
  cat(nrow(out), "states and DC; changepoint package", if (requireNamespace("changepoint", quietly = TRUE)) "found" else "MISSING: no zoorob dates", "\n")
  print(out[, .N, by = arr_hinge_label][order(arr_hinge_label)])
  print(summary(out[, .(arr_hinge, arr_sd, arr_zoorob, arr_zoorob_sd, arr_p1, arr_p1_sd, share_2022h2)]))
  for (r in c("arr_first1", "arr_first3", "arr_first1_persist", "arr_count10"))
    cat(sprintf("%-19s range %s to %s; at the series start (censored) %d; never %d\n", r, out[, min(get(r), na.rm = TRUE)], out[, max(get(r), na.rm = TRUE)],
                out[, sum(get(paste0(r, "_censored")), na.rm = TRUE)], out[, sum(is.na(get(r)))]))
}

if (sys.nframe() == 0L) main(commandArgs(TRUE))
