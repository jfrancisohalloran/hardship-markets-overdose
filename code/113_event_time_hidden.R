# The gradient by years since fentanyl arrived (Table S44, code/84)
# under three more treatments of hidden counts.
#   "3"       every hidden count set to 3, the value the Methods call realistic;
#   "none"    no value chosen: a hidden count enters the likelihood as a number from 1 to 9 (EM, as code/110 and code/112);
#   "totals"  no value chosen, and in each state and year the expected hidden counts are moved up or down together until they sum to the
#             deaths the state's published total leaves for its hidden counties (the total, less the counties shown).
# Why: with one value for every hidden count in every year, Table S44 shows a fall after arrival and a return by the sixth year. State
# totals show that the average hidden count rose as fentanyl spread, so a constant value gives small counties too many deaths early.
# The totals cover every county of a state and the panel holds the paper's 3,055 counties. Where the panel holds under 99.5% of a state's
# people in some year (Colorado, South Dakota, North Dakota), and where the state's own total is hidden, "totals" leaves the state-year as
# "none" does. Deaths shown in counties outside the panel (known for 2018-2024) are taken off the total first.
# Model: Table S44's, Poisson with a log population offset, state-by-year effects, the controls by year and urban class by year.
# Errors: clustered by state for "3". For "none" and "totals" that error treats expected counts as data and is too small, so `boot`
# resamples states (a state drawn twice enters as two states) and refits by EM; `sum` puts the bootstrap SD in place of the error.
#
#   Rscript code/113_event_time_hidden.R <data/strengthen> <county-year tsv> <state totals folder> <out folder> est
#   Rscript code/113_event_time_hidden.R <data/strengthen> <county-year tsv> <state totals folder> <out folder> boot <first> <last>
#   Rscript code/113_event_time_hidden.R <data/strengthen> <county-year tsv> <state totals folder> <out folder> sum <boot csv> [<boot csv> ...]
# est writes h_event_hidden_est.csv and h_event_hidden_means.csv; boot writes h_event_hidden_boot_<first>_<last>.csv;
# sum writes h_event_gradient_hidden.csv, which code/117 reads for Table S65. Outputs are coefficients and means over hundreds of cells.
suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); setFixest_nthreads(as.integer(Sys.getenv("P7_THREADS", "4"))); options(width = 200)
a <- commandArgs(TRUE); S <- a[1]; OUT <- a[4]; mode <- a[5]
co <- fread(file.path(S, "counties.csv"), colClasses = list(character = c("fips", "st")))
hc <- fread(file.path(S, "analogue_state_timing.csv"))[, .(st = sprintf("%02d", st_fips), state, harr = arr_p1_persist)]
p <- fread(file.path(S, "panel_years.csv"), colClasses = list(character = "fips"))[, .(fips, year = t, n = as.numeric(n), hid = hidden == 1, py)]
w <- fread(a[2], sep = "\t", quote = "\"", fill = TRUE, colClasses = "character")
setnames(w, c("notes", "county", "fips", "yl", "yc", "deaths", "pop", "cr", "lo", "hi")[seq_along(names(w))])
w <- w[grepl("^[0-9]{5}$", fips) & grepl("^20(1[89]|2[0-4])$", yc)]
w[, `:=`(year = as.integer(yc), hid = deaths == "Suppressed", n = suppressWarnings(as.numeric(deaths)), py = suppressWarnings(as.numeric(pop)), st = substr(fips, 1, 2))]
rd <- function(f) fread(file.path(a[3], f), colClasses = "character")[, .(st = sub(".*\\(([0-9]{2})\\).*", "\\1", state), year = as.integer(year),
  tot = suppressWarnings(as.numeric(gsub(",", "", deaths))), spop = suppressWarnings(as.numeric(gsub(",", "", population))))]
s <- rbind(rd("wonder_t404_state_year_1999_2020.tsv"), rd("wonder_t404_state_year_2018_2024.tsv")[year > 2020])[st %in% co$st]

d <- rbind(p, w[year > 2020 & fips %in% co$fips, .(fips, year, n, hid, py)])
d <- merge(merge(d[!is.na(py) & py > 0 & (hid | !is.na(n))], co, by = "fips"), hc, by = "st"); stopifnot(!anyNA(d$harr))
d[, e := year - as.integer(floor(harr))][, eb := pmin(pmax(e, -4L), 6L)]

# what each state's total leaves for the panel's hidden counties
cv <- merge(d[, .(py = sum(py)), by = .(st, year)], s, by = c("st", "year")); cv[, cover := py / spop]
bad <- cv[, .(m = min(cover, na.rm = TRUE)), by = st][m < .995, st]
k <- d[, .(shown = sum(n[!hid]), nh = sum(hid)), by = .(st, year)]
k <- merge(k, w[!(fips %in% co$fips), .(out_shown = sum(n[!hid], na.rm = TRUE)), by = .(st, year)], by = c("st", "year"), all.x = TRUE); k[is.na(out_shown), out_shown := 0]
k <- merge(k, s[, .(st, year, tot)], by = c("st", "year"), all.x = TRUE)
k[, Th := fifelse(!is.na(tot) & nh > 0 & !(st %in% bad), tot - shown - out_shown, NA_real_)]
d <- merge(d, k[, .(st, year, Th, nhs = nh)], by = c("st", "year"))
per <- function(e) fcase(e < 0, "before arrival", e <= 2, "years 0 to 2", e <= 5, "years 3 to 5", default = "year 6 or later")

K9 <- 1:9; LG9 <- lgamma(K9 + 1)
cmean <- function(mu) { A <- outer(log(pmax(mu, 1e-300)), K9) - rep(LG9, each = length(mu)); A <- exp(A - do.call(pmax, as.data.frame(A))); as.numeric(A %*% K9) / rowSums(A) }  # E[Y | 1 <= Y <= 9]
tilt <- function(mu, T) {   # expected counts given 1 to 9, with the state-year's level moved until they sum to T
  if (is.na(T)) return(cmean(mu)); n <- length(mu)
  if (T <= n + 1e-8) return(rep(1, n)); if (T >= 9 * n - 1e-8) return(rep(9, n))
  la <- uniroot(function(l) sum(cmean(exp(l) * mu)) - T, c(-40, 40), tol = 1e-10)$root; cmean(exp(la) * mu) }
FL <- y ~ i(eb, distress) + i(year, age65) + i(year, nhw) + i(year, lpop) + i(year, lpop2) + i(year, rx) | sb^year + urbrur^year
em <- function(x, held, tol = 2e-4, maxit = 80) { x <- copy(x); x[, y := fifelse(hid, 3, n)]; last <- NULL; it <- 0
  repeat { it <- it + 1; m <- fepois(FL, x, offset = ~log(py), warn = FALSE, cluster = ~sb); x[, mu := predict(m, newdata = x, type = "response")]
    x[hid == TRUE & !is.finite(mu), mu := y]
    if (held) x[hid == TRUE, y := tilt(mu, Th[1]), by = .(sb, year)] else x[hid == TRUE, y := cmean(mu)]
    cf <- coef(m)[grep("^eb::", names(coef(m)))]; if ((!is.null(last) && max(abs(cf - last)) < tol) || it >= maxit) break; last <- cf }
  list(m = m, x = x, it = it) }
quant <- function(m) {   # the eleven levels and the three contrasts of Table S44, with their errors
  kk <- grep("^eb::", names(coef(m)), value = TRUE); ev <- as.integer(sub("eb::(-?[0-9]+):distress", "\\1", kk)); b <- coef(m)[kk]; V <- vcov(m)[kk, kk]
  L <- rbind(diag(length(ev)), (ev %in% 0:2) / 3 - (ev %in% -3:-1) / 3, (ev %in% 3:5) / 3 - (ev %in% -3:-1) / 3, (ev == 6) - (ev %in% -3:-1) / 3)
  data.table(kind = c(rep("level", length(ev)), "years 0 to 2 against -3 to -1", "years 3 to 5 against -3 to -1", "year 6 and later against -3 to -1"),
             e = c(ev, NA, NA, NA), b = as.numeric(L %*% b), se = sqrt(pmax(diag(L %*% V %*% t(L)), 0))) }

if (mode == "est") {
  d[, sb := st]; out <- list(); hm <- list()
  cat("county-years", nrow(d), "counties", uniqueN(d$fips), "states", uniqueN(d$st), "hidden share", round(mean(d$hid), 3), "\n")
  cat("states where the panel holds under 99.5% of the people:", paste(hc[st %in% bad, state], collapse = ", "), "\n")
  cat("hidden cells:", sum(d$hid), "; in state-years held to a total:", d[hid == TRUE & !is.na(Th), .N], "; totals below one or above nine a hidden county:", k[!is.na(Th) & (Th < nh | Th > 9 * nh), .N], "of", k[!is.na(Th), .N], "state-years\n")
  x <- copy(d); x[, y := fifelse(hid, 3, n)]; m <- fepois(FL, x, offset = ~log(py), cluster = ~sb)
  out[["3"]] <- cbind(fill = "3", quant(m), it = 1L); hm[["3"]] <- x[hid == TRUE, .(fill = "3", v = mean(y), cells = .N), keyby = .(period = per(e))]
  for (f in c("none", "totals")) { z <- em(d, f == "totals"); out[[f]] <- cbind(fill = f, quant(z$m), it = z$it)
    hm[[f]] <- z$x[hid == TRUE, .(fill = f, v = mean(y), cells = .N), keyby = .(period = per(e))]; cat(f, ": EM iterations", z$it, "\n") }
  r <- rbindlist(out); fwrite(r, file.path(OUT, "h_event_hidden_est.csv")); h <- rbindlist(hm); fwrite(h, file.path(OUT, "h_event_hidden_means.csv"))
  print(dcast(r, kind + e ~ fill, value.var = "b")[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)]); print(h[, .(fill, period, v = round(v, 2), cells)])
  # the deaths a state's total leaves, per hidden county, by period: the average that state totals imply
  tm <- unique(d[hid == TRUE & !is.na(Th), .(st, year, e, Th, nhs)]); print(tm[, .(left_per_hidden_county = round(sum(Th) / sum(nhs), 2), hidden_cells = sum(nhs)), keyby = .(period = per(e))])
} else if (mode == "boot") {
  from <- as.integer(a[6]); to <- as.integer(a[7]); setkey(d, st); sts <- sort(unique(d$st)); res <- list(); f_out <- file.path(OUT, sprintf("h_event_hidden_boot_%d_%d.csv", from, to))
  for (r in from:to) { set.seed(20261223 + r); dr <- sample(sts, length(sts), replace = TRUE)
    x <- rbindlist(lapply(seq_along(dr), function(j) { z <- d[.(dr[j])]; z[, sb := j]; z }))
    for (f in c("none", "totals")) { z <- tryCatch(em(x, f == "totals"), error = function(e) NULL)
      if (!is.null(z)) res[[length(res) + 1]] <- cbind(draw = r, fill = f, quant(z$m)[, .(kind, e, b)], it = z$it) }
    if (r %% 10 == 0 || r == to) { fwrite(rbindlist(res), f_out); cat("draw", r, format(Sys.time()), "\n") } }
} else if (mode == "sum") {
  r <- fread(file.path(OUT, "h_event_hidden_est.csv"), colClasses = list(character = "fill")); bt <- rbindlist(lapply(a[6:length(a)], fread)); bt <- unique(bt, by = c("draw", "fill", "kind", "e"))
  bs <- bt[, .(se_boot = sd(b), lo = quantile(b, .025), hi = quantile(b, .975), draws = .N), by = .(fill, kind, e)]
  r <- merge(r, bs, by = c("fill", "kind", "e"), all.x = TRUE); r[, se_cluster := se]; r[!is.na(se_boot), se := se_boot]
  r[is.na(lo), `:=`(lo = b - 1.96 * se, hi = b + 1.96 * se)]
  fwrite(r[order(fill, kind != "level", e)], file.path(OUT, "h_event_gradient_hidden.csv"))
  print(r[is.na(e), .(fill, kind, b = round(b, 3), se = round(se, 3), se_cluster = round(se_cluster, 3), lo = round(lo, 3), hi = round(hi, 3), draws)])
} else stop("mode must be est, boot or sum")
