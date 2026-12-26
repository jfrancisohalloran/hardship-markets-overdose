# The change in the hardship gradient of all overdose deaths inside counties, in metropolitan and in nonmetropolitan counties.
#
# Why: code/132 gives all states one gradient in each group of counties. States differ in their gradients, so a shared gradient can move when deaths move between states although no state's
# gradient does (code/121). Here each county has an effect of its own, beside state-by-period effects, so only changes inside counties count.
# One Poisson model for each pair of periods, windows of three years or single years, with log person-years as the offset. "county": no controls. "county_controls": the controls and urban
# class by period. "shared": the controls and the state-by-period effects act alike in both groups; "alone": they are of their own in each group; "one": one gradient for all counties, for the
# two pairs of periods in Table S72. A hidden count is a number from 1 to 9.
#
#   Rscript code/134b_metro_county_effects.R <data/strengthen> <all-drug county-year tsv> <out> est
#   Rscript code/134b_metro_county_effects.R <data/strengthen> <all-drug county-year tsv> <out> boot <first> <last> [way] (draws of whole states; only one way of fitting if it is named)
#   Rscript code/134b_metro_county_effects.R <data/strengthen> <all-drug county-year tsv> <out> sum
# <data/strengthen> holds counties.csv and panel_windows.csv. Writes coefficients only; est takes about a minute.
suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); setFixest_nthreads(as.integer(Sys.getenv("P7_THREADS", "1"))); options(width = 200)
a <- commandArgs(TRUE); S <- a[1]; OUT <- a[3]; mode <- a[4]; dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
co <- fread(file.path(S, "counties.csv"), colClasses = list(character = c("fips", "st")))[, metro := as.integer(urbrur %in% c("lg_metro", "sm_metro"))]
w <- fread(a[2], sep = "\t", quote = "\"", fill = TRUE, colClasses = "character"); fc <- grep("county.*code", names(w), ignore.case = TRUE, value = TRUE)[1]; yc <- grep("^year code$", names(w), ignore.case = TRUE, value = TRUE)[1]
w <- w[, .(fips = get(fc), t = get(yc), deaths = Deaths, py = suppressWarnings(as.numeric(Population)))][grepl("^[0-9]{5}$", fips) & t %in% c("2018", "2024")]
d <- rbind(fread(file.path(S, "panel_windows.csv"), colClasses = list(character = "fips"))[t %in% c(2005, 2014, 2017), .(fips, t, n = as.numeric(n), hid = hidden == 1, py)],
           w[, .(fips, t = as.integer(t), n = suppressWarnings(as.numeric(deaths)), hid = deaths == "Suppressed", py)])
d <- merge(d[!is.na(py) & py > 0 & (hid | !is.na(n))], co[, .(fips, st, metro, distress, age65, nhw, lpop, lpop2, rx, urbrur)], by = "fips")
d[, `:=`(sb = st, cty = fips, dM = distress * metro, dN = distress * (1 - metro), dA = distress, tg = paste(t, metro))]
PAIRS <- list(c(2005, 2017), c(2005, 2014), c(2014, 2017), c(2018, 2024), c(2005, 2024)); SHOWN <- PAIRS[c(1, 4)]

K9 <- 1:9; LG9 <- lgamma(K9 + 1)
cmean <- function(mu) { A <- outer(log(pmax(mu, 1e-300)), K9) - rep(LG9, each = length(mu)); A <- exp(A - do.call(pmax, as.data.frame(A))); as.numeric(A %*% K9) / rowSums(A) }      # the expected count given 1 to 9
em <- function(f, x, tol) { x <- copy(x); x[, y := fifelse(hid, 3, n)]; last <- NULL
  for (it in 1:300) { m <- fepois(f, x, offset = ~log(py), warn = FALSE, vcov = "iid"); mu <- predict(m, newdata = x, type = "response"); h <- which(x$hid & !is.na(mu)); set(x, h, "y", cmean(mu[h]))
    cf <- coef(m)[grep(":d[MNA]$", names(coef(m)))]; if (!is.null(last) && max(abs(cf - last)) < tol) break; last <- cf }
  cf }
CT <- "+ i(t, age65) + i(t, nhw) + i(t, lpop) + i(t, lpop2) + i(t, rx)"
F <- list(shared = c(county = "y ~ i(t, dM, ref = R) + i(t, dN, ref = R) + i(t, metro, ref = R) | cty + sb^t", county_controls = paste("y ~ i(t, dM, ref = R) + i(t, dN, ref = R)", CT, "| cty + sb^t + urbrur^t")),
          alone = c(county = "y ~ i(t, dM, ref = R) + i(t, dN, ref = R) | cty + sb^tg", county_controls = paste("y ~ i(t, dM, ref = R) + i(t, dN, ref = R)", gsub("t,", "tg,", CT, fixed = TRUE), "| cty + sb^tg + urbrur^tg")),
          one = c(county = "y ~ i(t, dA, ref = R) | cty + sb^t", county_controls = paste("y ~ i(t, dA, ref = R)", CT, "| cty + sb^t + urbrur^t")))
every <- function(x, tol, ways = names(F)) rbindlist(lapply(PAIRS, function(p) rbindlist(lapply(if (list(p) %in% SHOWN) ways else setdiff(ways, "one"), function(w) rbindlist(lapply(names(F[[w]]), function(k) {
  b <- em(as.formula(gsub("ref = R", paste0("ref = ", p[1]), F[[w]][[k]])), x[t %in% p], tol)
  g <- if (w == "one") c(all = "dA") else c(metro = "dM", nonmetro = "dN")
  data.table(way = w, model = k, kind = sprintf("%d to %d", p[1], p[2]), group = names(g), b = unname(b[sprintf("t::%d:%s", p[2], g)])) }))))))
again <- function(r) { set.seed(20261224 + r); setkey(d, st); sts <- sort(unique(d$st)); dr <- sample(sts, length(sts), replace = TRUE)
  rbindlist(lapply(seq_along(dr), function(j) { z <- d[.(dr[j])]; z[, `:=`(sb = j, cty = paste(j, fips))]; z })) }

key <- c("way", "model", "kind", "group")
if (mode == "est") { r <- every(d, 1e-5); fwrite(cbind(draw = 0, r), file.path(OUT, "metro_within_draws_0000.csv")); print(dcast(r, way + model + kind ~ group, value.var = "b")[, less := metro - nonmetro][]) } else
if (mode == "boot") { R <- list(); from <- as.integer(a[5]); to <- as.integer(a[6]); ways <- if (length(a) > 6) a[7] else names(F)
  for (r in from:to) { z <- tryCatch(every(again(r), 1e-4, ways), error = function(e) { cat("draw", r, "not fitted:", conditionMessage(e), "\n"); NULL })
    if (!is.null(z)) R[[length(R) + 1]] <- cbind(draw = r, z); fwrite(rbindlist(R), file.path(OUT, sprintf("metro_within_draws_%s%04d_%04d.csv", if (length(ways) == 1) paste0(ways, "_") else "", from, to))) } } else
if (mode == "sum") {
  r <- unique(rbindlist(lapply(list.files(OUT, "^metro_within_draws_.*csv$", full.names = TRUE), fread)), by = c("draw", key))
  r <- rbind(r, dcast(r[group != "all"], draw + way + model + kind ~ group, value.var = "b")[, .(draw, way, model, kind, group = "less", b = metro - nonmetro)])
  s <- merge(r[draw == 0, c(key, "b"), with = FALSE], r[draw > 0, .(lo = quantile(b, .025, na.rm = TRUE), hi = quantile(b, .975, na.rm = TRUE), draws = sum(!is.na(b))), by = key], by = key)
  fwrite(s, file.path(OUT, "metro_within.csv")); print(s[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)], nrows = 200)
} else stop("mode must be est, boot or sum")
