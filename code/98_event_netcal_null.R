# The event study in the net-of-calendar county design
# (county effects, year-specific slopes, bins of years since arrival -4 to 6, reference -1) shows the hardship gradient still lower
# at year 6, where code/84's levels design shows it back. Is that persistent drop a property of the data or of the design?
#   1. the observed event study at hidden 1, 3, 5, 9;
#   2. the same event study in no-effect worlds: deaths drawn from the null model of code/65 (no change at arrival; hidden cells at 3
#      for the fit that generates them), then hidden at 1-9 and filled at 3 or 5, or left unhidden (fill 0). If the bins drift
#      downward here, the drift comes from filling hidden counts or from the design, not from arrival;
#   3. the observed study with a linear trend in event time by distress taken out, since a linear event-time trend is weakly
#      identified beside year-specific slopes when most states are treated.
# Coefficients only. 
# Rscript code/98_event_netcal_null.R <frame.csv> <half-year clock csv> <out dir> <worlds>
a <- commandArgs(TRUE)
suppressMessages({library(fixest); library(data.table)}); setFixest_notes(FALSE); setFixest_nthreads(4)
f <- fread(a[1], colClasses = list(character = "fips"))[outcome == "synthetic"]; f[, rx := as.numeric(scale(rx_log))]
hc <- fread(a[2])[, .(st = st_fips, harr = arr_p1_persist)]; f <- merge(f, hc, by = "st")
f[, post_h := pmin(pmax(year + 1 - harr, 0), 1)]; f[, e := pmin(pmax(year - floor(harr), -4L), 6L)]
out <- a[3]; dir.create(out, showWarnings = FALSE, recursive = TRUE); nw <- as.integer(a[4])
cal <- "| fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]"
fm_e <- as.formula(paste("y ~ i(e, econ_distress, ref = -1)", cal))
ev <- function(d) { m <- tryCatch(fepois(fm_e, d, offset = ~log(wpop)), error = function(x) NULL); if (is.null(m)) return(NULL)
  cf <- coef(m); k <- grep("^e::", names(cf)); data.table(e = as.integer(sub("e::(-?\\d+):.*", "\\1", names(cf)[k])), b = cf[k]) }

# 1. observed
obs <- rbindlist(lapply(c(1, 3, 5, 9), function(fl) { d <- copy(f); d[, y := ifelse(supp, fl, deaths)]; r <- ev(d); r[, fill := fl]; r }))   # fl, not b: r has a column b
fwrite(obs, file.path(out, "event_netcal_observed.csv")); print(dcast(obs, fill ~ e, value.var = "b")[, lapply(.SD, round, 3)])

# 3. observed, with a linear event-time trend by distress added (bins then measure departures from that line; -1 and -4 are the references)
f[, etrend := e * econ_distress]
fm_t <- as.formula(paste("y ~ etrend + i(e, econ_distress, ref = c(-4, -1))", cal))
det <- rbindlist(lapply(c(3, 5), function(b) { d <- copy(f); d[, y := ifelse(supp, b, deaths)]; m <- fepois(fm_t, d, offset = ~log(wpop)); cf <- coef(m)
  data.table(fill = b, term = names(cf), b = cf) }))
fwrite(det, file.path(out, "event_netcal_detrended.csv")); print(det[, .(fill, term, b = round(b, 3))])

# 2. no-effect worlds
d <- copy(f); d[, y := ifelse(supp, 3, deaths)]
m0 <- fepois(as.formula(paste("y ~ 1", cal)), d, offset = ~log(wpop))
d[, mu := predict(m0, newdata = d, type = "response")]; d[is.na(mu), mu := 0]
set.seed(20261204); sim <- list()
for (i in seq_len(nw)) {
  d[, ys := rpois(.N, mu)]; d[, hid := ys >= 1 & ys <= 9]
  for (fl in c(0, 3, 5)) { d[, y := if (fl == 0) ys else ifelse(hid, fl, ys)]; r <- ev(d); if (is.null(r)) next; r[, `:=`(world = i, fill = fl)]; sim[[length(sim) + 1]] <- r }
  if (i %% 10 == 0) { fwrite(rbindlist(sim), file.path(out, "event_netcal_null_draws.csv")); cat("world", i, format(Sys.time()), "\n"); flush.console() } }
s <- rbindlist(sim); fwrite(s, file.path(out, "event_netcal_null_draws.csv"))
z <- s[, .(worlds = .N, mean = mean(b), q05 = quantile(b, .05), q95 = quantile(b, .95)), by = .(fill, e)][order(fill, e)]
fwrite(z, file.path(out, "event_netcal_null_summary.csv")); print(z[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)], nrows = 60)
