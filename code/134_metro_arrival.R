# The hardship gradient of synthetic-opioid deaths in metropolitan and in nonmetropolitan counties, in
# models with an effect for each county: its change when fentanyl arrived, and its change from 2018 to 2022.
#
#   part arrival   county-years 2010-2020: code/110's design with no value for hidden counts (Table S62), in which every measure has a slope of its own in every year,
#                  so the change at arrival is net of the national path. "paper": distress and interstate access change at arrival; "added": urban share,
#                  density and prescribing too.
#   part late      county-years 2018-2024: code/121's models with an effect for each county (Table S69), hidden counts matched to state totals: each state-year's
#                  expected hidden counts move together until they sum to what the state's published total leaves for them. "county": state-by-year
#                  effects; "county_controls": the controls and urban class by year too.
# Two ways: "shared", one model with a gradient for each group of counties, a year effect for each group and, at arrival, a national path of the gradient for each group;
# "alone", every term of its own for each group. At arrival each group of counties is fitted by itself; for 2018-2024 one model holds both, because a state's metropolitan and
# nonmetropolitan counties share the hidden deaths that its total leaves.
#
#   Rscript code/134_metro_arrival.R <data/strengthen> <t404 county-year tsv> <state totals folder> <out> <part> est
#   Rscript code/134_metro_arrival.R <data/strengthen> <t404 county-year tsv> <state totals folder> <out> <part> boot <first> <last>       (draws of whole states)
#   Rscript code/134_metro_arrival.R <data/strengthen> <t404 county-year tsv> <state totals folder> <out> <part> sum
# <data/strengthen> holds counties.csv, analogue_state_timing.csv and b/frame.csv. Writes coefficients only.
suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); setFixest_nthreads(as.integer(Sys.getenv("P7_THREADS", "3"))); options(width = 200)
a <- commandArgs(TRUE); S <- a[1]; OUT <- a[4]; part <- a[5]; mode <- a[6]; dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
co <- fread(file.path(S, "counties.csv"), colClasses = list(character = c("fips", "st")))[, metro := as.integer(urbrur %in% c("lg_metro", "sm_metro"))]
K9 <- 1:9; LG9 <- lgamma(K9 + 1)
cmean <- function(mu) { A <- outer(log(pmax(mu, 1e-300)), K9) - rep(LG9, each = length(mu)); A <- exp(A - do.call(pmax, as.data.frame(A))); as.numeric(A %*% K9) / rowSums(A) }      # the expected count given 1 to 9
tilt <- function(mu, T) { if (is.na(T)) return(cmean(mu)); n <- length(mu); if (T <= n + 1e-8) return(rep(1, n)); if (T >= 9 * n - 1e-8) return(rep(9, n))
  la <- uniroot(function(l) sum(cmean(exp(l) * mu)) - T, c(-40, 40), tol = 1e-10)$root; cmean(exp(la) * mu) }
em <- function(f, x, held, tol) { x <- copy(x); x[, y := fifelse(hid, 3, n)]; last <- NULL      # expected counts and the Poisson model in turn, until the watched slopes stand still
  for (it in 1:200) { m <- fepois(as.formula(f), x, offset = ~log(py), warn = FALSE, vcov = ~sb); x[, mu := predict(m, newdata = x, type = "response")]
    if (held) { x[hid == TRUE & !is.finite(mu), mu := y]; x[hid == TRUE, y := tilt(mu, Th[1]), by = .(sb, year)] } else x[hid == TRUE & !is.na(mu), y := cmean(mu)]
    cf <- coef(m)[grep(watch, names(coef(m)))]; if (!is.null(last) && max(abs(cf - last)) < tol) break; last <- cf }
  m }
again <- function(d, seed) { set.seed(seed); setkey(d, st); sts <- sort(unique(d$st)); dr <- sample(sts, length(sts), replace = TRUE)
  rbindlist(lapply(seq_along(dr), function(j) { z <- d[.(dr[j])]; z[, `:=`(sb = j, cty = paste(j, fips))]; z })) }

if (part == "arrival") {
  f <- fread(file.path(S, "b/frame.csv"), colClasses = list(character = "fips")); f <- f[outcome == "synthetic"]; f[, fips := formatC(as.integer(fips), width = 5, flag = "0")]
  hc <- fread(file.path(S, "analogue_state_timing.csv"))[, .(st = st_fips, harr = arr_p1_persist)]
  n0 <- uniqueN(f$fips); f <- merge(merge(f, hc, by = "st"), co[, .(fips, metro)], by = "fips"); stopifnot(uniqueN(f$fips) == n0)
  d <- f[, .(fips, st, year, hid = as.logical(supp), n = as.numeric(deaths), py = wpop, distress = econ_distress, interstate, rx = as.numeric(scale(rx_log)), urban, density, urbrur, metro, post = pmin(pmax(year + 1 - harr, 0), 1))]
  held <- FALSE; tol <- c(est = 1e-5, boot = 1e-4); seed <- 20261211; watch <- "(^|:)(distress|dM|dN)(:|$)"
  more <- c(paper = "", added = " + post:urban + post:density + post:rx")
  own <- paste0("y ~ post:distress + post:interstate", more, " | cty + sb^year + urbrur^year + year[distress, interstate, rx, urban, density]")
  both <- paste0("y ~ post:dM + post:dN + post:interstate", more, " | cty + sb^year + urbrur^year + yg + yg[[distress]] + year[[interstate, rx, urban, density]]")
  names(own) <- names(both) <- names(more)
  read <- function(m, g) { b <- coef(m); k <- grep(watch, names(b)); data.table(kind = "at arrival", group = if (is.null(g)) ifelse(grepl("dM", names(b)[k]), "metropolitan", "nonmetropolitan") else g, b = unname(b[k])) }
} else {
  w <- fread(a[2], sep = "\t", quote = "\"", fill = TRUE, colClasses = "character"); fc <- grep("county.*code", names(w), ignore.case = TRUE, value = TRUE)[1]; yc <- grep("^year code$", names(w), ignore.case = TRUE, value = TRUE)[1]
  w <- w[, .(fips = get(fc), yc = get(yc), deaths = Deaths, pop = Population)][grepl("^[0-9]{5}$", fips) & grepl("^20(1[89]|2[0-4])$", yc)]
  w <- w[, .(fips, st = substr(fips, 1, 2), year = as.integer(yc), hid = deaths == "Suppressed", n = suppressWarnings(as.numeric(deaths)), py = suppressWarnings(as.numeric(pop)))][!is.na(py) & py > 0 & (hid | !is.na(n))]
  tot <- fread(file.path(a[3], "wonder_t404_state_year_2018_2024.tsv"), colClasses = "character")[, .(st = sub(".*\\(([0-9]{2})\\).*", "\\1", state), year = as.integer(year), tot = suppressWarnings(as.numeric(gsub(",", "", deaths))))]
  # a state's hidden deaths are shared between the panel's hidden counties and the few outside it by population
  k <- merge(w[, .(shown = sum(n[!hid]), hp = sum(py[hid]), php = sum(py[hid & fips %in% co$fips])), by = .(st, year)], tot, by = c("st", "year"), all.x = TRUE)[, Th := (tot - shown) * php / hp]
  d <- merge(w[fips %in% co$fips, .(fips, year, n, hid, py)], co, by = "fips"); d <- merge(d, k[, .(st, year, Th)], by = c("st", "year"))
  held <- TRUE; tol <- c(est = 1e-4, boot = 2e-4); seed <- 20261224; watch <- "^year::[0-9]+:(dM|dN)$"
  ct <- "+ i(year, age65) + i(year, nhw) + i(year, lpop) + i(year, lpop2) + i(year, rx)"
  own <- c(county = "y ~ i(year, dM, ref = 2018) + i(year, dN, ref = 2018) | cty + sb^yg",
           county_controls = paste("y ~ i(year, dM, ref = 2018) + i(year, dN, ref = 2018)", gsub("year", "yg", ct), "| cty + sb^yg + urbrur^yg"))
  both <- c(county = "y ~ i(year, dM, ref = 2018) + i(year, dN, ref = 2018) + i(year, metro, ref = 2018) | cty + sb^year",
            county_controls = paste("y ~ i(year, dM, ref = 2018) + i(year, dN, ref = 2018) + i(year, metro, ref = 2018)", ct, "| cty + sb^year + urbrur^year"))
  read <- function(m, g) { b <- coef(m); v <- c(metropolitan = "dM", nonmetropolitan = "dN")
    at <- function(e, k) { q <- sprintf("year::%d:%s", e, k); if (q %in% names(b)) b[[q]] else 0 }                 # the reference year is zero
    rbindlist(lapply(names(v), function(g) data.table(kind = c("2018 to 2022", "2022 to 2024"), group = g, b = c(at(2022, v[[g]]), at(2024, v[[g]]) - at(2022, v[[g]]))))) }
}
d[, `:=`(sb = st, cty = fips, dM = distress * metro, dN = distress * (1 - metro), yg = paste(year, metro))]

every <- function(x, tol) rbindlist(c(
  lapply(names(both), function(k) cbind(way = "shared", model = k, read(em(both[[k]], x, held, tol), NULL))),
  unlist(lapply(names(own), function(k) if (part == "late") list(cbind(way = "alone", model = k, read(em(own[[k]], x, held, tol), NULL))) else
    lapply(c("metropolitan", "nonmetropolitan"), function(g) cbind(way = "alone", model = k, read(em(own[[k]], x[metro == (g == "metropolitan")], held, tol), g)))), recursive = FALSE)))
key <- c("way", "model", "kind", "group")
if (mode == "est") {
  cat("county-years", nrow(d), "; counties", uniqueN(d[metro == 1, fips]), "metropolitan and", uniqueN(d[metro == 0, fips]), "nonmetropolitan; states", uniqueN(d$st), "\n")
  r <- every(d, tol[["est"]]); fwrite(cbind(draw = 0, r), file.path(OUT, sprintf("metro_%s_draws_0000.csv", part))); print(r[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 4) else v)])
} else if (mode == "boot") {
  from <- as.integer(a[7]); to <- as.integer(a[8]); R <- list()
  for (r in from:to) { z <- tryCatch(every(again(d, seed + r), tol[["boot"]]), error = function(e) { cat(part, "draw", r, "not fitted:", conditionMessage(e), "\n"); NULL })
    if (!is.null(z)) R[[length(R) + 1]] <- cbind(draw = r, z); fwrite(rbindlist(R), file.path(OUT, sprintf("metro_%s_draws_%04d_%04d.csv", part, from, to))); cat(part, "draw", r, format(Sys.time()), "\n") }
} else if (mode == "sum") {
  r <- unique(rbindlist(lapply(list.files(OUT, sprintf("^metro_%s_draws_.*csv$", part), full.names = TRUE), fread)), by = c("draw", key))
  l <- dcast(r, draw + way + model + kind ~ group, value.var = "b")[, .(draw, way, model, kind, group = "less", b = metropolitan - nonmetropolitan)]
  r <- rbind(r[, .(draw, way, model, kind, group = fifelse(group == "metropolitan", "metro", "nonmetro"), b)], l)
  s <- merge(r[draw == 0, c(key, "b"), with = FALSE], r[draw > 0, .(lo = quantile(b, .025, na.rm = TRUE), hi = quantile(b, .975, na.rm = TRUE), draws = sum(!is.na(b))), by = key], by = key)
  fwrite(cbind(part = part, s), file.path(OUT, sprintf("metro_%s.csv", part))); print(s[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)])
} else stop("mode must be est, boot or sum")
