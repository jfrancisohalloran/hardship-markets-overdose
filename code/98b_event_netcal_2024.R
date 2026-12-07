# code/98's event study in the net-of-calendar county design carried
# to 2024, by joining the county panel of 2010-2020 to WONDER's final county counts for 2021-2024, as code/84 does. County effects,
# state-by-year and urban-class-by-year effects, year-specific slopes on distress, interstate access, prescribing, urban share and
# density; bins of years since arrival from -4 to 8 and later, reference -1. Observed at hidden 1, 3, 5 and 9, and in no-effect
# worlds: deaths drawn from the same model without the event bins (hidden cells at 3 for the fit that generates them), hidden again
# at 1-9 and filled at 3 or 5, or left unhidden. Coefficients only. 
# Rscript code/98b_event_netcal_2024.R data/strengthen <wonder county-year tsv, 2018 on> <out dir> <worlds>
a <- commandArgs(TRUE); suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); setFixest_nthreads(4)
p <- fread(file.path(a[1], "panel_years.csv"), colClasses = list(character = "fips"))[, .(fips, year = t, n = as.numeric(n), hidden, py)]
co <- fread(file.path(a[1], "counties.csv"), colClasses = list(character = c("fips", "st")))
hc <- fread(file.path(a[1], "analogue_state_timing.csv"))[, .(st = sprintf("%02d", st_fips), harr = arr_p1_persist)]
w <- fread(a[2], sep = "\t", quote = "\"", fill = TRUE, colClasses = "character")
setnames(w, c("notes", "county", "fips", "yl", "yc", "deaths", "pop", "cr", "lo", "hi")[seq_along(names(w))])
w <- w[grepl("^[0-9]{5}$", fips) & grepl("^202[1-4]$", yc)]
w[, `:=`(year = as.integer(yc), hidden = as.integer(deaths == "Suppressed"), n = suppressWarnings(as.numeric(deaths)), py = suppressWarnings(as.numeric(pop)))]
d <- rbind(p, w[fips %in% co$fips, .(fips, year, n, hidden, py)])
d <- merge(merge(d[!is.na(py) & py > 0], co, by = "fips"), hc, by = "st")
d[, e := pmin(pmax(year - as.integer(floor(harr)), -4L), 8L)]
cat("county-years", nrow(d), "years", paste(range(d$year), collapse = "-"), "hidden share", round(mean(d$hidden), 3), "\n")
out <- a[3]; dir.create(out, showWarnings = FALSE, recursive = TRUE); nw <- as.integer(a[4])
cal <- "| fips + st^year + urbrur^year + year[distress, interstate, rx, urban, density]"
fm_e <- as.formula(paste("y ~ i(e, distress, ref = -1)", cal))
ev <- function(x) { m <- tryCatch(fepois(fm_e, x, offset = ~log(py)), error = function(z) NULL); if (is.null(m)) return(NULL)
  cf <- coef(m); k <- grep("^e::", names(cf)); data.table(e = as.integer(sub("e::(-?\\d+):.*", "\\1", names(cf)[k])), est = cf[k]) }
obs <- rbindlist(lapply(c(1, 3, 5, 9), function(fl) { x <- copy(d); x[, y := fifelse(hidden == 1, fl, n)]; r <- ev(x); r[, fill := fl]; r }))
fwrite(obs, file.path(out, "event_netcal_2024_observed.csv")); print(dcast(obs, fill ~ e, value.var = "est")[, lapply(.SD, round, 3)])
x <- copy(d); x[, y := fifelse(hidden == 1, 3, n)]
m0 <- fepois(as.formula(paste("y ~ 1", cal)), x, offset = ~log(py))
x[, mu := predict(m0, newdata = x, type = "response")]; x[is.na(mu), mu := 0]
set.seed(20261205); sim <- list()
for (i in seq_len(nw)) {
  x[, ys := rpois(.N, mu)]; x[, hid := ys >= 1 & ys <= 9]
  for (fl in c(0, 3, 5)) { x[, y := if (fl == 0) ys else fifelse(hid, fl, ys)]; r <- ev(x); if (is.null(r)) next; r[, `:=`(world = i, fill = fl)]; sim[[length(sim) + 1]] <- r }
  if (i %% 10 == 0) { fwrite(rbindlist(sim), file.path(out, "event_netcal_2024_null_draws.csv")); cat("world", i, format(Sys.time()), "\n"); flush.console() } }
s <- rbindlist(sim); fwrite(s, file.path(out, "event_netcal_2024_null_draws.csv"))
z <- s[, .(worlds = .N, mean = mean(est), q05 = quantile(est, .05), q95 = quantile(est, .95)), by = .(fill, e)][order(fill, e)]
fwrite(z, file.path(out, "event_netcal_2024_null_summary.csv")); print(z[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)], nrows = 60)
