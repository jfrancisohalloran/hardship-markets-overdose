# The paper's county panels, hidden counts
# at 1, 5 and 9; Poisson with a log person-years offset; errors clustered by county. Coefficients and counts of states only.
#   A. Which control uncovers the within-state gradient? code/85's state-by-state model with the controls added one at a
#      time, each by period: none; age 65 and over; white share; population and its square; urban class; prescribing; all.
#      Reported: of the 45 states with ten or more counties, how many have a positive slope, and the pooled within-state slope.
#   B. The county gradient within commuting zones: zone-by-period effects in place of state-by-period, so counties are
#      compared with others in their own labour market; and core against periphery, the slope among each zone's most populous
#      county and among the rest, from one model with state-by-period effects.
#   C. Does urban share by period account for the gradient's fall from its 2005-2007 peak? The pooled within-state slope
#      by window, with the controls, with and without urban share by window; all overdoses.
# Rscript code/99_r1_within.R data/strengthen out_ref/r1
a <- commandArgs(TRUE); suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); options(width = 200)
co <- fread(file.path(a[1], "counties.csv"), colClasses = list(character = c("fips", "st", "zone")))
pw <- fread(file.path(a[1], "panel_windows.csv"), colClasses = list(character = "fips"))[, .(fips, t, n = as.numeric(n), hidden, py)]
py <- fread(file.path(a[1], "panel_years.csv"), colClasses = list(character = "fips"))[t >= 2014, .(fips, t, n = as.numeric(n), hidden, py)]
big <- co[, .(nc = .N), by = st][nc >= 10, st]
co[, core := as.numeric(pop2000 == max(pop2000)), by = zone]; co[, nz := .N, by = zone]
sets <- list(none = "", age = "+ i(t, age65)", white = "+ i(t, nhw)", size = "+ i(t, lpop) + i(t, lpop2)", prescribing = "+ i(t, rx)",
             urban_class = "URB", all = "+ i(t, age65) + i(t, nhw) + i(t, lpop) + i(t, lpop2) + i(t, rx) URB")
A <- list(); B <- list(); C <- list()
for (oc in c("all overdoses, 1999-2019", "synthetic opioids, 2014-2020")) for (b in c(1, 5, 9)) {
  x <- merge((if (startsWith(oc, "all")) pw else py)[py > 0], co, by = "fips"); x[, y := fifelse(hidden == 1, b, n)]
  for (nm in names(sets)) { s <- sets[[nm]]; fe <- if (grepl("URB", s)) "| st^t + urbrur^t" else "| st^t"; s <- sub("URB", "", s)
    m <- fepois(as.formula(paste("y ~ i(st, distress)", s, fe)), x, offset = ~log(py), cluster = ~fips)
    k <- grep("^st::.*:distress$", names(coef(m)), value = TRUE); z <- data.table(st = sub("st::([0-9]+):distress", "\\1", k), b = coef(m)[k])[st %in% big]
    mp <- fepois(as.formula(paste("y ~ distress", s, fe)), x, offset = ~log(py), cluster = ~st)
    A[[length(A) + 1]] <- data.table(outcome = oc, fill = b, controls = nm, states = nrow(z), positive = sum(z$b > 0), median = median(z$b),
                                     pooled = coef(mp)[["distress"]], pooled_se = se(mp)[["distress"]]) }
  ctl <- "+ i(t, age65) + i(t, nhw) + i(t, lpop) + i(t, lpop2) + i(t, rx)"
  for (spec in c("within states", "within commuting zones")) for (cc in c("none", "controls")) {
    fe <- if (spec == "within states") "st^t" else "zone^t"; d <- if (spec == "within states") x else x[nz >= 2]
    m <- fepois(as.formula(paste("y ~ distress", if (cc == "controls") paste(ctl, "| urbrur^t +", fe) else paste("|", fe))), d, offset = ~log(py), cluster = ~st)
    B[[length(B) + 1]] <- data.table(outcome = oc, fill = b, spec = spec, controls = cc, term = "distress", b = coef(m)[["distress"]], se = se(m)[["distress"]],
                                     counties = uniqueN(d$fips), zones = uniqueN(d$zone)) }
  for (cc in c("none", "controls")) {
    m <- fepois(as.formula(paste("y ~ distress:i(core) ", if (cc == "controls") paste(ctl, "| urbrur^t + st^t + core^t") else "| st^t + core^t")), x, offset = ~log(py), cluster = ~st)
    cf <- coef(m); k <- grep("distress", names(cf))
    B[[length(B) + 1]] <- data.table(outcome = oc, fill = b, spec = "core and periphery counties, within states", controls = cc, term = names(cf)[k], b = cf[k], se = se(m)[k],
                                     counties = uniqueN(x$fips), zones = uniqueN(x$zone)) }
  if (startsWith(oc, "all")) for (u in c("without urban share by window", "with urban share by window")) {
    m <- fepois(as.formula(paste("y ~ i(t, distress)", ctl, if (startsWith(u, "with ")) "+ i(t, urban) + i(t, density)" else "", "| st^t + urbrur^t")), x, offset = ~log(py), cluster = ~st)
    cf <- coef(m); k <- grep("^t::.*:distress$", names(cf))
    C[[length(C) + 1]] <- data.table(fill = b, model = u, window = as.integer(sub("t::([0-9]+):distress", "\\1", names(cf)[k])), b = cf[k], se = se(m)[k]) } }
A <- rbindlist(A); B <- rbindlist(B); C <- rbindlist(C)
fwrite(A, file.path(a[2], "within_controls_one_at_a_time.csv")); fwrite(B, file.path(a[2], "within_commuting_zones.csv")); fwrite(C, file.path(a[2], "gradient_by_window_urban.csv"))
rd <- function(d) d[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)]
print(rd(A), nrows = 100); print(rd(B), nrows = 100); print(dcast(rd(C), fill + model ~ window, value.var = "b"))
