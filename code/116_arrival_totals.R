# The change in the hardship gradient at arrival, in the paper's
# county design (code/110, part A; Table S62), when no value is chosen for hidden counts and each state-year's expected hidden counts
# are matched to the deaths the state's published total leaves for its hidden counties. It answers whether the fall against the national
# path survives the treatment of hidden counts that removes the dip of Table S44 (code/113 explains the treatment and its limits:
# Colorado, South Dakota and North Dakota, where the sample holds under 99.5% of the state's people, and state-years whose own total is
# hidden, are left as "no value chosen").
#   Rscript code/116_arrival_totals.R <data/strengthen> <county-year tsv> <state totals folder> <out folder> est
#   Rscript code/116_arrival_totals.R <data/strengthen> <county-year tsv> <state totals folder> <out folder> boot <first> <last>
#   Rscript code/116_arrival_totals.R <data/strengthen> <county-year tsv> <state totals folder> <out folder> sum <boot csv> [...]
# est writes r3_arrival_totals_est.csv; boot resamples states as code/112 does and writes r3_arrival_totals_boot_<first>_<last>.csv;
# sum writes r3_arrival_totals.csv with percentile intervals. Coefficients only.
suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); setFixest_nthreads(as.integer(Sys.getenv("P7_THREADS", "4"))); options(width = 200)
a <- commandArgs(TRUE); S <- a[1]; OUT <- a[4]; mode <- a[5]
f <- fread(file.path(S, "b/frame.csv"), colClasses = list(character = "fips")); f <- f[outcome == "synthetic"]
f[, fips := formatC(as.integer(fips), width = 5, flag = "0")]; f[, rx := as.numeric(scale(rx_log))]; f[, `:=`(hid = as.logical(supp), y0 = as.numeric(deaths), st = sprintf("%02d", as.integer(st)))]
hc <- fread(file.path(S, "analogue_state_timing.csv"))[, .(st = sprintf("%02d", st_fips), harr = arr_p1_persist)]
f <- merge(f, hc, by = "st"); f[, post := pmin(pmax(year + 1 - harr, 0), 1)]
# state totals, and what each leaves for the frame's hidden counties
p <- fread(file.path(S, "panel_years.csv"), colClasses = list(character = "fips"))[, .(fips, year = t, py)]
w <- fread(a[2], sep = "\t", quote = "\"", fill = TRUE, colClasses = "character")
setnames(w, c("notes", "county", "fips", "yl", "yc", "deaths", "pop", "cr", "lo", "hi")[seq_along(names(w))]); w <- w[grepl("^[0-9]{5}$", fips) & grepl("^20(1[89]|20)$", yc)]
w[, `:=`(year = as.integer(yc), n = suppressWarnings(as.numeric(deaths)), st = substr(fips, 1, 2))]
rd <- function(x) fread(file.path(a[3], x), colClasses = "character")[, .(st = sub(".*\\(([0-9]{2})\\).*", "\\1", state), year = as.integer(year),
  tot = suppressWarnings(as.numeric(gsub(",", "", deaths))), spop = suppressWarnings(as.numeric(gsub(",", "", population))))]
s <- rd("wonder_t404_state_year_1999_2020.tsv")
cv <- merge(p[fips %in% f$fips, .(py = sum(py)), by = .(st = substr(fips, 1, 2), year)], s, by = c("st", "year")); bad <- cv[, .(m = min(py / spop, na.rm = TRUE)), by = st][m < .995, st]
k <- f[, .(shown = sum(y0[!hid]), nh = sum(hid)), by = .(st, year)]
k <- merge(k, w[!(fips %in% f$fips), .(out_shown = sum(n, na.rm = TRUE)), by = .(st, year)], by = c("st", "year"), all.x = TRUE); k[is.na(out_shown), out_shown := 0]
k <- merge(k, s[, .(st, year, tot)], by = c("st", "year"), all.x = TRUE); k[, Th := fifelse(!is.na(tot) & nh > 0 & !(st %in% bad), tot - shown - out_shown, NA_real_)]
f <- merge(f, k[, .(st, year, Th)], by = c("st", "year"))

K9 <- 1:9; LG9 <- lgamma(K9 + 1)
cmean <- function(mu) { A <- outer(log(pmax(mu, 1e-300)), K9) - rep(LG9, each = length(mu)); A <- exp(A - do.call(pmax, as.data.frame(A))); as.numeric(A %*% K9) / rowSums(A) }
tilt <- function(mu, T) { if (is.na(T)) return(cmean(mu)); n <- length(mu); if (T <= n + 1e-8) return(rep(1, n)); if (T >= 9 * n - 1e-8) return(rep(9, n))
  la <- uniroot(function(l) sum(cmean(exp(l) * mu)) - T, c(-40, 40), tol = 1e-10)$root; cmean(exp(la) * mu) }
cal <- "| cty + sb^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]"
des <- c(paper = "y ~ post:econ_distress + post:interstate", added = "y ~ post:econ_distress + post:interstate + post:urban + post:density + post:rx")
wk <- "^(post:econ_distress|econ_distress:post)$"
fit <- function(fm, d, held, tol = 1e-5, maxit = 200) { d <- copy(d); d[, y := fifelse(hid, 3, y0)]; last <- NULL
  for (it in seq_len(maxit)) { m <- fepois(fm, d, offset = ~log(wpop), warn = FALSE); d[, mu := predict(m, newdata = d, type = "response")]; d[hid == TRUE & !is.finite(mu), mu := y]
    if (held) d[hid == TRUE, y := tilt(mu, Th[1]), by = .(sb, year)] else d[hid == TRUE, y := cmean(mu)]
    cf <- coef(m)[grep(wk, names(coef(m)))]; if (!is.null(last) && abs(cf - last) < tol) break; last <- cf }
  c(b = unname(cf), it = it, mean_hidden = mean(d$y[d$hid])) }

if (mode == "est") {
  f[, `:=`(sb = st, cty = fips)]; cat("counties", uniqueN(f$fips), "states", uniqueN(f$st), "hidden cells", sum(f$hid), "; held to a total:", f[hid == TRUE & !is.na(Th), .N], "; states left as no value chosen:", paste(bad, collapse = " "), "\n")
  r <- rbindlist(lapply(names(des), function(dn) rbindlist(lapply(c("none", "totals"), function(h) { z <- fit(as.formula(paste(des[[dn]], cal)), f, h == "totals"); data.table(design = dn, hidden = h, b = z[["b"]], iterations = z[["it"]], mean_hidden = z[["mean_hidden"]]) }))))
  fwrite(r, file.path(OUT, "r3_arrival_totals_est.csv")); print(r[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 4) else v)])
} else if (mode == "boot") {
  from <- as.integer(a[6]); to <- as.integer(a[7]); setkey(f, st); sts <- sort(unique(f$st)); res <- list(); fo <- file.path(OUT, sprintf("r3_arrival_totals_boot_%d_%d.csv", from, to))
  for (r in from:to) { set.seed(20261211 + r); dr <- sample(sts, length(sts), replace = TRUE)   # code/112's seeds, so draw r is the same sample of states
    x <- rbindlist(lapply(seq_along(dr), function(j) { z <- f[.(dr[j])]; z[, `:=`(sb = j, cty = paste(j, fips))]; z }))
    for (dn in names(des)) { z <- tryCatch(fit(as.formula(paste(des[[dn]], cal)), x, TRUE, tol = 1e-4, maxit = 100), error = function(e) NULL)
      if (!is.null(z)) res[[length(res) + 1]] <- data.table(draw = r, design = dn, hidden = "totals", est = z[["b"]]) }
    if (r %% 10 == 0 || r == to) { fwrite(rbindlist(res), fo); cat("draw", r, format(Sys.time()), "\n") } }
} else if (mode == "sum") {
  r <- fread(file.path(OUT, "r3_arrival_totals_est.csv")); bt <- unique(rbindlist(lapply(a[6:length(a)], fread)), by = c("draw", "design", "hidden"))
  r <- merge(r, bt[, .(draws = .N, lo = quantile(est, .025), hi = quantile(est, .975), sd = sd(est)), by = .(design, hidden)], by = c("design", "hidden"), all.x = TRUE)
  fwrite(r, file.path(OUT, "r3_arrival_totals.csv")); print(r[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 4) else v)])
} else stop("mode must be est, boot or sum")
