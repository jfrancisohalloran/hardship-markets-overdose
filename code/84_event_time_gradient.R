# The within-state economic distress gradient of
# synthetic-opioid deaths by years since fentanyl arrived in the state, from four years before to six or more years after.
#
# 
# Expected:
#   E1  before arrival the gradient is flat from year -4 to year -1, within about .05;
#   E2  it dips in years 0 to 2, by about .05 to .15 from its level before arrival;
#   E3  it recovers from year 3 or 4 and by year 6 or later is back at or above its level before arrival.
# Reading: the paper's "no steepening" stands for the short run if E2 holds or the gradient is flat in years 0 to 2;
# a later re-forming of the gradient is shown only if the year 6+ level exceeds the year -1 level with an interval above zero in the balanced
# cohorts; a fall that begins before year -1 means the flattening is not arrival's.
#
# Data: the paper's county panel for 2010-2020 (WONDER D77) and the county-by-year file for 2021-2024 (WONDER D176, final through 2024), as
# code/79 joins them. Hidden counts of 1-9 are set to 1, 5 and 9. Event year e = calendar year - floor(half-year arrival date), so year 0 is
# the calendar year in which fentanyl arrived and is partly exposed. Bins: -4 and earlier, -3 ... 5, 6 and later.
# Models: Poisson, log population offset, state-by-year effects, the index by event year; then with the paper's controls by calendar year
# and urban class by year. Errors clustered by state. "Balanced" keeps the states that arrived in 2014-2018, each seen from year -4 to year 6.
# The contrast rows give level(e) - level(-1) from the same model. Outputs are coefficients only.
# Rscript code/84_event_time_gradient.R data/strengthen $R/wonder_county_year/20261109/wonder_county_year_t404.tsv out_ref/strengthen
a <- commandArgs(TRUE); suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); options(width = 200)
p <- fread(file.path(a[1], "panel_years.csv"), colClasses = list(character = "fips"))[, .(fips, year = t, n = as.numeric(n), hidden, py)]
co <- fread(file.path(a[1], "counties.csv"), colClasses = list(character = c("fips", "st")))
hc <- fread(file.path(a[1], "analogue_state_timing.csv"))[, .(st = sprintf("%02d", st_fips), state, harr = arr_p1_persist)]
w <- fread(a[2], sep = "\t", quote = "\"", fill = TRUE, colClasses = "character")
setnames(w, c("notes", "county", "fips", "yl", "yc", "deaths", "pop", "cr", "lo", "hi")[seq_along(names(w))])
w <- w[grepl("^[0-9]{5}$", fips) & grepl("^202[1-4]$", yc)]
w[, `:=`(year = as.integer(yc), hidden = as.integer(deaths == "Suppressed"), n = suppressWarnings(as.numeric(deaths)), py = suppressWarnings(as.numeric(pop)))]
d <- rbind(p, w[fips %in% co$fips, .(fips, year, n, hidden, py)])
d <- merge(merge(d[!is.na(py) & py > 0], co, by = "fips"), hc, by = "st"); stopifnot(!anyNA(d$harr))
d[, g := as.integer(floor(harr))][, e := year - g][, eb := pmin(pmax(e, -4L), 6L)]
cat("county-years", nrow(d), "counties", uniqueN(d$fips), "states", uniqueN(d$st), "hidden share", round(mean(d$hidden), 3), "\n")
print(dcast(unique(d[, .(st, g)])[, .N, by = g], . ~ g, value.var = "N"))
print(d[, .(states = uniqueN(st), county_years = .N, hidden = round(mean(hidden), 2)), by = eb][order(eb)])
bal <- d[g >= 2014 & g <= 2018]; cat("balanced cohorts: states", uniqueN(bal$st), "\n")
print(bal[, .(states = uniqueN(st)), by = eb][order(eb)])
out <- list()
for (smp in c("all states", "balanced, arrived 2014-2018")) for (b in c(1, 5, 9)) for (ctl in c("none", "controls")) {
  x <- copy(if (smp == "all states") d else bal); x[, y := fifelse(hidden == 1, b, n)]
  f <- if (ctl == "none") y ~ i(eb, distress) | st^year else
    y ~ i(eb, distress) + i(year, age65) + i(year, nhw) + i(year, lpop) + i(year, lpop2) + i(year, rx) | st^year + urbrur^year
  m <- fepois(f, x, offset = ~log(py), cluster = ~st)
  k <- grep(":distress$", names(coef(m)), value = TRUE); ev <- as.integer(sub("eb::(-?[0-9]+):distress", "\\1", k))
  V <- vcov(m)[k, k]; bb <- coef(m)[k]; r <- which(ev == -1)
  out[[length(out) + 1]] <- data.table(sample = smp, fill = b, model = ctl, kind = "level", e = ev, b = bb, se = sqrt(diag(V)), n = nobs(m))
  cs <- sapply(seq_along(ev), function(i) sqrt(V[i, i] + V[r, r] - 2 * V[i, r]))
  out[[length(out) + 1]] <- data.table(sample = smp, fill = b, model = ctl, kind = "against year -1", e = ev, b = bb - bb[r], se = cs, n = nobs(m))
  # three contrasts as single numbers: years 0-2, 3-5 and 6+ against years -3 to -1
  L <- function(sel, ref) { v <- rep(0, length(ev)); v[ev %in% sel] <- 1 / sum(ev %in% sel); v[ev %in% ref] <- v[ev %in% ref] - 1 / sum(ev %in% ref); c(sum(v * bb), sqrt(drop(t(v) %*% V %*% v))) }
  for (s in list(list("years 0 to 2 against -3 to -1", 0:2), list("years 3 to 5 against -3 to -1", 3:5), list("year 6 and later against -3 to -1", 6))) {
    z <- L(s[[2]], -3:-1); out[[length(out) + 1]] <- data.table(sample = smp, fill = b, model = ctl, kind = s[[1]], e = NA_integer_, b = z[1], se = z[2], n = nobs(m)) } }
r <- rbindlist(out); r[, `:=`(lo = b - 1.96 * se, hi = b + 1.96 * se)]
fwrite(r, file.path(a[3], "h_event_gradient.csv"))
print(dcast(r[kind == "level"], sample + model + e ~ fill, value.var = "b")[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)], nrows = 100)
print(r[is.na(e), .(sample, fill, model, kind, b = round(b, 3), lo = round(lo, 3), hi = round(hi, 3))], nrows = 100)
# figure, greyscale: levels with controls, hidden at 5, both samples
pdf(file.path(a[3], "h_event_gradient.pdf"), width = 6.5, height = 3.6, family = "Helvetica"); par(mar = c(4, 4.2, 0.6, 0.6), las = 1, cex = 0.85)
q <- r[kind == "level" & model == "controls" & fill == 5]; yl <- range(c(q$lo, q$hi, 0))
plot(NA, xlim = c(-4.3, 6.3), ylim = yl, xlab = "Years since fentanyl arrived in the state", ylab = "Log rate per SD of economic distress", xaxt = "n")
axis(1, at = -4:6, labels = c("-4 or\nearlier", -3:5, "6 or\nlater"), padj = 0.4); abline(h = 0, col = "grey60"); abline(v = -0.5, lty = 3, col = "grey40")
for (i in 1:2) { s <- c("all states", "balanced, arrived 2014-2018")[i]; z <- q[sample == s][order(e)]; off <- c(-0.08, 0.08)[i]
  segments(z$e + off, z$lo, z$e + off, z$hi, col = c("black", "grey50")[i]); lines(z$e + off, z$b, col = c("black", "grey50")[i], lty = i)
  points(z$e + off, z$b, pch = c(16, 1)[i], col = c("black", "grey50")[i]) }
legend("topleft", c("All states", "States reached in 2014-2018"), pch = c(16, 1), lty = 1:2, col = c("black", "grey50"), bty = "n")
invisible(dev.off())
