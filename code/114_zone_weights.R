# Why two of the paper's commuting-zone results differ.
# Table S6 (multilevel, with controls) gives a hardship gradient between zones of .20. Table S16 (the same Poisson at every unit
# size, zones weighted by population) gives rate ratios of .86 to 1.01. This script refits Table S16's commuting-zone row for all overdose
# deaths, 2010-2020, three ways: zones weighted by population (as Table S16), the same without the zones of over one million people, and
# every zone counted equally. Definitions are code/39's: a zone belongs to the state most of its counties are in, hardship
# is the zone's person-year-weighted mean, scaled to one SD within states, and the controls are share 65+, non-Hispanic white share and
# log prescribing, with log population and its square.
# 2026-12-24: states as well, weighted by population (Table S16's row) and each counted equally, since Table S6 gives .42
# between states with the controls and Table S16 a rate ratio of 1.00.
#   Rscript code/114_zone_weights.R data/strengthen <county file of all overdose deaths, 2010-2020> out_ref/strengthen
# Writes r3_zone_weights.csv: coefficients, counts of zones and states, and the SD of the units' hardship on the county index (sd_index), by which a
# coefficient of Table S6 is multiplied to be read per SD across zones within states or across states.
suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); options(width = 200)
a <- commandArgs(TRUE)
co <- fread(file.path(a[1], "counties.csv"), colClasses = list(character = c("fips", "st", "zone")))
g <- fread(a[2], colClasses = "character"); g[, `:=`(hid = deaths == "Suppressed", n = suppressWarnings(as.numeric(gsub(",", "", deaths))), py = suppressWarnings(as.numeric(gsub(",", "", population))))]
g <- merge(g[!is.na(py) & py > 0, .(fips = sprintf("%05d", as.integer(fips)), n, hid, py)], co, by = "fips")
md <- co[, .N, by = .(zone, st)][order(zone, -N, st)][!duplicated(zone), .(zone, parent = st)]; g <- merge(g, md, by = "zone")
z1 <- function(v) (v - mean(v)) / sd(v)
out <- list()
for (b in c(1, 9)) {
  x <- copy(g)[, y := fifelse(hid, b, n)]
  z <- x[, .(y = sum(y), py = sum(py), x = weighted.mean(distress, py), age65 = weighted.mean(age65, py), nhw = weighted.mean(nhw, py), rx = weighted.mean(rx, py)), by = .(zone, parent)]
  z[, big := py / 11 > 1e6]
  fitz <- function(d, lab, wt) { d <- d[, if (.N >= 2 && sum(y) > 0) .SD, by = parent]
    d[, rxp := x - mean(x), by = parent]; sdi <- d[, sqrt(sum(rxp^2) / (.N - uniqueN(parent)))]; d[, v := rxp / sdi]
    d[, lp := z1(log(py))][, lp2 := z1(lp^2)]; for (k in c("age65", "nhw", "rx")) set(d, j = k, value = z1(d[[k]])); d[, rate := y / py]
    for (ctl in c("none", "yes")) { f <- if (ctl == "none") rate ~ v | parent else rate ~ v + age65 + nhw + rx + lp + lp2 | parent
      m <- if (wt) fepois(f, d, weights = ~py, cluster = ~parent) else fepois(f, d, cluster = ~parent)
      out[[length(out) + 1]] <<- data.table(hidden = b, zones = lab, controls = ctl, units = nrow(d), states = uniqueN(d$parent), b = coef(m)[["v"]], se = se(m)[["v"]], rr = exp(coef(m)[["v"]]), sd_index = sdi) } }
  fitz(copy(z), "all, weighted by population", TRUE)
  fitz(copy(z[big == FALSE]), "without zones of over 1 million people, weighted by population", TRUE)
  fitz(copy(z), "all, every zone counted equally", FALSE)
  s <- x[, .(y = sum(y), py = sum(py), x = weighted.mean(distress, py), age65 = weighted.mean(age65, py), nhw = weighted.mean(nhw, py), rx = weighted.mean(rx, py)), by = st]
  sdi <- sd(s$x); s[, v := z1(x)][, lp := z1(log(py))][, lp2 := z1(lp^2)][, rate := y / py]; for (k in c("age65", "nhw", "rx")) set(s, j = k, value = z1(s[[k]]))
  for (wt in c(TRUE, FALSE)) for (ctl in c("none", "yes")) { f <- if (ctl == "none") rate ~ v else rate ~ v + age65 + nhw + rx + lp + lp2
    m <- if (wt) fepois(f, s, weights = ~py, vcov = "HC1") else fepois(f, s, vcov = "HC1")
    out[[length(out) + 1]] <- data.table(hidden = b, zones = if (wt) "states, weighted by population" else "states, every state counted equally", controls = ctl, units = nrow(s), states = nrow(s), b = coef(m)[["v"]], se = se(m)[["v"]], rr = exp(coef(m)[["v"]]), sd_index = sdi) }
  if (b == 1) cat("zones", nrow(z), "; over 1 million people:", sum(z$big), "holding", round(100 * z[big == TRUE, sum(py)] / sum(z$py), 1), "% of person-years; SD of the states' mean hardship", round(sd(s$x), 4), "SD across counties\n") }
r <- rbindlist(out); fwrite(r, file.path(a[3], "r3_zone_weights.csv")); print(r[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)])
