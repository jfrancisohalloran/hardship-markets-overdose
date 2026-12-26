# How the hardship gradient of synthetic-opioid deaths changed inside states, when each state keeps a gradient
# of its own or each county a level of its own.
#
# Why: code/79 (by calendar year) and code/84 and code/113 (by years since arrival) give all states one gradient at each step. States
# differ widely in their gradients, so the shared gradient moves when deaths move between states although no state's gradient does.
#   part arrival   years since fentanyl arrived, 2010-2024 (Tables S44 and S65): three contrasts against the three years before arrival
#   part late      calendar years 2018-2024: the change from 2018 to 2022, from 2022 to 2024 and from 2018-2020 to 2021-2024
#   part path      the gradient against the national path at each year since arrival, 2010-2024: code/98b's model (Table S52), in which
#                  distress, interstate access, prescribing, urban share and density have a slope of their own in every year
# Models: Poisson, log population offset, state-by-year effects. "own" adds a fixed gradient for each state, "county" an effect for each
# county. The controls enter by year, with urban class by year.
# Hidden counts: 1, 3, 5 or 9 for every one; "none", no value, so that a hidden count enters as a number from 1 to 9 (EM); "totals", the
# same with each state-year's expected hidden counts moved together until they sum to what the state's published total leaves for them.
# Errors: clustered by state for one value. For none and totals that error treats expected counts as data, so `boot` resamples states and
# refits by EM, and `sum` gives the standard deviation and percentile interval over the draws.
#
#   Rscript 121_own_gradients.R <data/strengthen> <t404 county-year tsv> <state totals folder> <all-drug county-year tsv> <out> <part> <mode> [...]
# P7_DROP=37:2023 leaves out one state's year (here North Carolina's, whose 2023 deaths are incomplete); est then writes own_<part>_est_without_37_2023.csv.
# part is arrival, late or path; mode is est, boot <first> <last>, sum, and for part late also states (each state alone) and null <first> <last>
# (data sets with no change, and with the change as estimated). Outputs are coefficients, counts of counties and states, and averages over hundreds of cells.
suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); setFixest_nthreads(as.integer(Sys.getenv("P7_THREADS", "3"))); options(width = 200)
a <- commandArgs(TRUE); S <- a[1]; OUT <- a[5]; part <- a[6]; mode <- a[7]; dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
drop <- strsplit(Sys.getenv("P7_DROP", ""), ":")[[1]]; tag <- if (length(drop) == 2) paste0("_without_", drop[1], "_", drop[2]) else ""
without <- function(x) if (length(drop) == 2) x[!(st == drop[1] & year == as.integer(drop[2]))] else x
co <- fread(file.path(S, "counties.csv"), colClasses = list(character = c("fips", "st")))
hc <- fread(file.path(S, "analogue_state_timing.csv"))[, .(st = sprintf("%02d", st_fips), state, harr = arr_p1_persist)]
wread <- function(f) { w <- fread(f, sep = "\t", quote = "\"", fill = TRUE, colClasses = "character")
  fc <- grep("county.*code", names(w), ignore.case = TRUE, value = TRUE)[1]; yc <- grep("^year code$", names(w), ignore.case = TRUE, value = TRUE)[1]
  o <- w[, .(fips = get(fc), yc = get(yc), deaths = Deaths, pop = Population)][grepl("^[0-9]{5}$", fips) & grepl("^20(1[89]|2[0-4])$", yc)]
  o[, .(fips, st = substr(fips, 1, 2), year = as.integer(yc), hid = deaths == "Suppressed", n = suppressWarnings(as.numeric(deaths)), py = suppressWarnings(as.numeric(pop)))] }
w <- wread(a[2])
rd <- function(f) fread(file.path(a[3], f), colClasses = "character")[, .(st = sub(".*\\(([0-9]{2})\\).*", "\\1", state), year = as.integer(year),
  tot = suppressWarnings(as.numeric(gsub(",", "", deaths))), spop = suppressWarnings(as.numeric(gsub(",", "", population))))]

K9 <- 1:9; LG9 <- lgamma(K9 + 1)
cmean <- function(mu) { A <- outer(log(pmax(mu, 1e-300)), K9) - rep(LG9, each = length(mu)); A <- exp(A - do.call(pmax, as.data.frame(A))); as.numeric(A %*% K9) / rowSums(A) }
tilt <- function(mu, T) { if (is.na(T)) return(cmean(mu)); n <- length(mu); if (T <= n + 1e-8) return(rep(1, n)); if (T >= 9 * n - 1e-8) return(rep(9, n))
  la <- uniroot(function(l) sum(cmean(exp(l) * mu)) - T, c(-40, 40), tol = 1e-10)$root; cmean(exp(la) * mu) }
CT <- "+ i(year, age65) + i(year, nhw) + i(year, lpop) + i(year, lpop2) + i(year, rx)"
em <- function(FL, x, held, watch, tol = 1e-4, maxit = 100, vc = ~sb) { x <- copy(x); x[, y := fifelse(hid, 3, n)]; last <- NULL; it <- 0
  repeat { it <- it + 1; m <- fepois(FL, x, offset = ~log(py), warn = FALSE, vcov = vc); x[, mu := predict(m, newdata = x, type = "response")]; x[hid == TRUE & !is.finite(mu), mu := y]
    if (held) x[hid == TRUE, y := tilt(mu, Th[1]), by = .(sb, year)] else x[hid == TRUE, y := cmean(mu)]
    cf <- coef(m)[grep(watch, names(coef(m)))]; if ((!is.null(last) && max(abs(cf - last)) < tol) || it >= maxit) break; last <- cf }
  list(m = m, x = x, it = it) }
contrast <- function(m, on, off, nm) { b <- coef(m); V <- vcov(m); L <- setNames(rep(0, length(b)), names(b))      # mean over `on` less mean over `off`; a term left out is the reference, zero
  for (e in on) if (nm(e) %in% names(b)) L[nm(e)] <- L[nm(e)] + 1 / length(on); for (e in off) if (nm(e) %in% names(b)) L[nm(e)] <- L[nm(e)] - 1 / length(off)
  c(b = sum(L * b), se = sqrt(max(0, as.numeric(t(L) %*% V[names(b), names(b)] %*% L)))) }
fitone <- function(FL, x, fill, watch, tol) { if (fill %in% c("none", "totals")) return(em(FL, x, fill == "totals", watch, tol)); x <- copy(x); x[, y := fifelse(hid, as.numeric(fill), n)]
  list(m = fepois(FL, x, offset = ~log(py), cluster = ~sb), x = x, it = 1L) }
draw <- function(d, r) { setkey(d, st); sts <- sort(unique(d$st)); set.seed(20261224 + r); dr <- sample(sts, length(sts), replace = TRUE)
  rbindlist(lapply(seq_along(dr), function(j) { z <- d[.(dr[j])]; z[, `:=`(sb = j, cty = paste(j, fips))]; z })) }

# ---------------------------------------------------------------- the panels
if (part %in% c("arrival", "path")) {
  # code/113's panel: the paper's county panel for 2010-2020 and the final county counts for 2021-2024
  p <- fread(file.path(S, "panel_years.csv"), colClasses = list(character = "fips"))[, .(fips, year = t, n = as.numeric(n), hid = hidden == 1, py)]
  s <- rbind(rd("wonder_t404_state_year_1999_2020.tsv"), rd("wonder_t404_state_year_2018_2024.tsv")[year > 2020])[st %in% co$st]
  d <- rbind(p, w[year > 2020 & fips %in% co$fips, .(fips, year, n, hid, py)]); d <- merge(merge(d[!is.na(py) & py > 0 & (hid | !is.na(n))], co, by = "fips"), hc, by = "st")
  d[, eb := pmin(pmax(year - as.integer(floor(harr)), -4L), if (part == "path") 8L else 6L)][, g := as.integer(floor(harr))]
  cv <- merge(d[, .(py = sum(py)), by = .(st, year)], s, by = c("st", "year")); cv[, cover := py / spop]; bad <- cv[, .(m = min(cover, na.rm = TRUE)), by = st][m < .995, st]
  k <- d[, .(shown = sum(n[!hid]), nh = sum(hid)), by = .(st, year)]; k <- merge(k, w[!(fips %in% co$fips), .(out_shown = sum(n[!hid], na.rm = TRUE)), by = .(st, year)], by = c("st", "year"), all.x = TRUE); k[is.na(out_shown), out_shown := 0]
  k <- merge(k, s[, .(st, year, tot)], by = c("st", "year"), all.x = TRUE); k[, Th := fifelse(!is.na(tot) & nh > 0 & !(st %in% bad), tot - shown - out_shown, NA_real_)]
  d <- without(merge(d, k[, .(st, year, Th)], by = c("st", "year"))); d[, `:=`(sb = st, cty = fips)]
  FL <- list(one = paste("y ~ i(eb, distress)", CT, "| sb^year + urbrur^year"), own = paste("y ~ i(sb, distress) + i(eb, distress, ref = -1)", CT, "| sb^year + urbrur^year"),
             county = paste("y ~ i(eb, distress, ref = -1)", CT, "| cty + sb^year + urbrur^year"))
  nm <- function(e) sprintf("eb::%d:distress", e); watch <- "^eb::"
  quant <- function(m) rbindlist(lapply(list(list("years 0 to 2 against -3 to -1", 0:2), list("years 3 to 5 against -3 to -1", 3:5), list("year 6 and later against -3 to -1", 6)),
    function(z) { v <- contrast(m, z[[2]], -3:-1, nm); data.table(kind = z[[1]], b = v[["b"]], se = v[["se"]]) }))
  if (part == "path") {
    FL <- list(path = "y ~ i(eb, distress, ref = -1) | cty + sb^year + urbrur^year + year[distress, interstate, rx, urban, density]")
    quant <- function(m) rbindlist(lapply(c(lapply(c(-4:-2, 0:8), function(e) list(sprintf("year %d against -1", e), e, -1)), list(list("years 1 to 8 against -3 to -1", 1:8, -3:-1))),
      function(z) { v <- contrast(m, z[[2]], z[[3]], nm); data.table(kind = z[[1]], b = v[["b"]], se = v[["se"]]) }))
  }
} else {
  # the final county counts for 2018-2024; a state's hidden deaths are shared between the panel's hidden counties and the few outside it by population
  prep <- function(v, tots) { v <- v[!is.na(py) & py > 0 & (hid | !is.na(n))]; k <- v[, .(shown = sum(n[!hid]), hp = sum(py[hid]), php = sum(py[hid & fips %in% co$fips])), by = .(st, year)]
    if (!is.null(tots)) { k <- merge(k, tots, by = c("st", "year"), all.x = TRUE); k[, Th := (tot - shown) * php / hp] } else k[, Th := NA_real_]
    x <- merge(v[fips %in% co$fips, .(fips, year, n, hid, py)], co, by = "fips"); x <- merge(x, k[, .(st, year, Th)], by = c("st", "year")); x[, `:=`(sb = st, cty = fips)]; x }
  d <- prep(w, rd("wonder_t404_state_year_2018_2024.tsv")[, .(st, year, tot)]); od <- wread(a[4]); o <- prep(od, NULL); d <- without(d); o <- without(o)
  sh <- merge(w[year == 2018 & !hid & n > 0, .(fips, f = n)], od[year == 2018 & !hid & n > 0, .(fips, a = n)], by = "fips")[f / a >= .7, fips]   # fentanyl in 70% or more of 2018 overdose deaths
  FL <- list(one = paste("y ~ i(year, distress)", CT, "| sb^year + urbrur^year"), own = paste("y ~ i(sb, distress) + i(year, distress, ref = 2018)", CT, "| sb^year + urbrur^year"),
             county = "y ~ i(year, distress, ref = 2018) | cty + sb^year", county_controls = paste("y ~ i(year, distress, ref = 2018)", CT, "| cty + sb^year + urbrur^year"))
  nm <- function(e) sprintf("year::%d:distress", e); watch <- "^year::[0-9]+:distress$"
  quant <- function(m) rbindlist(lapply(list(list("2018 to 2022", 2022, 2018), list("2022 to 2024", 2024, 2022), list("2018-2020 to 2021-2024", 2021:2024, 2018:2020)),
    function(z) { v <- contrast(m, z[[2]], z[[3]], nm); data.table(kind = z[[1]], b = v[["b"]], se = v[["se"]]) }))
}
FL <- lapply(FL, as.formula)

# every estimate of one data set; expected counts of the full panel serve the counties where fentanyl was already in most deaths
late <- function(d, o, fills, models, tol) { r <- list()
  for (md in models) for (f in fills) { z <- fitone(FL[[md]], d, f, watch, tol); r[[length(r) + 1]] <- cbind(outcome = "synthetic opioids", model = md, fill = f, quant(z$m), counties = uniqueN(z$x$cty), it = z$it)
    if (md == "county" && f %in% c("none", "totals")) { m <- fepois(FL$county, z$x[fips %in% sh], offset = ~log(py), cluster = ~sb)
      r[[length(r) + 1]] <- cbind(outcome = "synthetic opioids, fentanyl in 70% or more of 2018 deaths", model = md, fill = f, quant(m), counties = uniqueN(z$x[fips %in% sh, cty]), it = z$it) } }
  if (!is.null(o)) for (md in intersect(models, c("county", "county_controls"))) { z <- fitone(FL[[md]], o, "none", watch, tol); r[[length(r) + 1]] <- cbind(outcome = "all drugs", model = md, fill = "none", quant(z$m), counties = uniqueN(z$x$cty), it = z$it) }
  rbindlist(r) }
arrival <- function(d, fills, models, tol, sample = "all states") rbindlist(lapply(models, function(md) rbindlist(lapply(fills, function(f) { z <- fitone(FL[[md]], d, f, watch, tol)
  cbind(sample = sample, model = md, fill = f, quant(z$m), it = z$it) }))))
short <- function(r) print(r[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)], nrows = 200)

if (mode == "est" && part == "path") {
  cat("county-years", nrow(d), "counties", uniqueN(d$fips), "states", uniqueN(d$st), "hidden share", round(mean(d$hid), 3), "\n")
  r <- arrival(d, c("1", "3", "5", "9", "none", "totals"), names(FL), 1e-4); fwrite(r, file.path(OUT, paste0("own_path_est", tag, ".csv"))); short(r)
} else if (mode == "est" && part == "arrival") {
  cat("county-years", nrow(d), "counties", uniqueN(d$fips), "states", uniqueN(d$st), "hidden share", round(mean(d$hid), 3), "\n")
  r <- rbind(arrival(d, c("1", "3", "5", "9", "none", "totals"), names(FL), 1e-4), arrival(d[g >= 2014 & g <= 2018], "5", names(FL), 1e-4, "balanced, arrived 2014-2018"))
  fwrite(r, file.path(OUT, paste0("own_arrival_est", tag, ".csv"))); short(r)
} else if (mode == "est") {
  cat("county-years", nrow(d), "counties", uniqueN(d$fips), "states", uniqueN(d$st), "hidden share", round(mean(d$hid), 3), "; all drugs", round(mean(o$hid), 3), "; counties at 70% or more", length(intersect(sh, d$fips)), "in", uniqueN(d[fips %in% sh, st]), "states\n")
  r <- late(d, o, c("1", "3", "5", "9", "none", "totals"), names(FL), 1e-4); fwrite(r, file.path(OUT, paste0("own_late_est", tag, ".csv"))); short(r)
} else if (mode == "states") {
  # state by state: each state's own gradient in each year, hidden counts matched to its totals; states with ten or more counties
  g <- rbindlist(lapply(split(d, d$st), function(x) { if (uniqueN(x$fips) < 10 || !all(c(2018, 2022, 2024) %in% x$year)) return(NULL)
    z <- tryCatch(em(y ~ i(year, distress) | year, x, TRUE, watch, vc = "iid"), error = function(e) NULL); if (is.null(z)) return(NULL)
    data.table(st = x$st[1], year = 2018:2024, g = unname(coef(z$m)[nm(2018:2024)]), D = z$x[, sum(y), keyby = year]$V1) }))
  q <- dcast(g, st ~ year, value.var = "g"); D <- dcast(g, st ~ year, value.var = "D"); mean_g <- function(G, H) sum(q[[as.character(G)]] * D[[as.character(H)]]) / sum(D[[as.character(H)]])
  u <- data.table(states = nrow(q), rose_2018_2022 = sum(q[["2022"]] > q[["2018"]]), share_of_2018_deaths = sum(D[["2018"]][q[["2022"]] > q[["2018"]]]) / sum(D[["2018"]]), rose_2022_2024 = sum(q[["2024"]] > q[["2022"]]),
                  mean_2018 = mean_g(2018, 2018), mean_2022 = mean_g(2022, 2022), mean_2024 = mean_g(2024, 2024), mean_2022_at_2018_deaths = mean_g(2022, 2018), mean_2024_at_2022_deaths = mean_g(2024, 2022))
  fwrite(u, file.path(OUT, "own_late_states.csv")); short(u)
} else if (mode == "boot") {
  from <- as.integer(a[8]); to <- as.integer(a[9]); res <- list(); fo <- file.path(OUT, sprintf("own_%s_boot_%04d_%04d.csv", part, from, to))
  for (r in from:to) { x <- draw(d, r)
    z <- tryCatch(if (part != "late") arrival(x, c("none", "totals"), if (part == "path") names(FL) else c("own", "county"), 2e-4) else late(x, draw(o, r), c("none", "totals"), c("own", "county", "county_controls"), 2e-4), error = function(e) NULL)
    if (!is.null(z)) res[[length(res) + 1]] <- cbind(draw = r, z[, !"se"]); fwrite(rbindlist(res), fo); cat(part, "draw", r, format(Sys.time()), "\n") }
} else if (mode == "null") {
  # part late. "no change": each county keeps its expected 2022 rate, moved only by its state's total. "as estimated": the fitted means of the county model
  # with hidden counts matched to state totals. Deaths are Poisson draws, counts of 1 to 9 are hidden, and the state totals are the draws' own.
  from <- as.integer(a[8]); to <- as.integer(a[9]); z <- fitone(FL$county, d, "totals", watch, 1e-4); x <- z$x; x[, fitted := predict(z$m, newdata = x, type = "response")]; x[!is.finite(fitted), fitted := 0]
  x <- merge(x, x[year == 2022, .(fips, r22 = y / py)], by = "fips"); x[, still := r22 * py][, still := still * sum(y) / sum(still), by = .(st, year)]; res <- list()
  for (r in from:to) for (tr in c("no change", "as estimated")) { set.seed(20261224 + 10 * r + (tr == "no change")); q <- copy(x); q[, true := rpois(.N, if (tr == "no change") still else fitted)][, `:=`(hid = true >= 1 & true <= 9, n = as.numeric(true))]
    q[, Th := sum(true[hid]), by = .(st, year)]; for (f in c("none", "totals", "3")) for (md in c("county", "county_controls")) { v <- tryCatch(fitone(FL[[md]], q, f, watch, 2e-4), error = function(e) NULL)
      if (!is.null(v)) res[[length(res) + 1]] <- cbind(world = r, truth = tr, model = md, fill = f, quant(v$m)) }
    fwrite(rbindlist(res), file.path(OUT, sprintf("own_late_null_%04d_%04d.csv", from, to))) }
} else if (mode == "sum") {
  key <- if (part != "late") c("sample", "model", "fill", "kind") else c("outcome", "model", "fill", "kind")
  e <- fread(file.path(OUT, sprintf("own_%s_est.csv", part)), colClasses = list(character = "fill")); fs <- list.files(OUT, sprintf("^own_%s_boot_.*csv$", part), full.names = TRUE)
  bt <- unique(rbindlist(lapply(fs, fread, colClasses = list(character = "fill"))), by = c("draw", key)); r <- merge(e, bt[, .(draws = .N, se_boot = sd(b), lo = quantile(b, .025), hi = quantile(b, .975)), by = key], by = key, all.x = TRUE)
  r[, se_cluster := se][!is.na(se_boot), se := se_boot][is.na(lo), `:=`(lo = b - 1.96 * se, hi = b + 1.96 * se)]; fwrite(r, file.path(OUT, sprintf("own_%s.csv", part))); short(r)
  fs <- list.files(OUT, "^own_late_null_.*csv$", full.names = TRUE)
  if (part == "late" && length(fs)) { v <- rbindlist(lapply(fs, fread, colClasses = list(character = "fill"))); v <- v[, .(worlds = .N, mean = mean(b), q05 = quantile(b, .05), q95 = quantile(b, .95)), by = .(truth, model, fill, kind)]
    fwrite(v, file.path(OUT, "own_late_null.csv")); short(v) }
} else stop("mode must be est, states, boot, null or sum")
