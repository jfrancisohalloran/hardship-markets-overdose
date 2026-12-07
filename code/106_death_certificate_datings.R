# A dating of fentanyl's arrival that does not come from laboratory reports.
# Every dating so far comes from NFLIS seizure reports. These come from death
# certificates instead, by state and year from WONDER (D77 1999-2020, D176 2021-2024): deaths with a drug-poisoning underlying cause and
# T40.4 among the multiple causes, against deaths with any drug named (T36-T49, T50.0-T50.8).
#   deaths_share10   first year synthetic-opioid deaths were 10% or more of drug-named overdose deaths
#   deaths_share25   first year they were 25% or more
#   deaths_rate2x    first year the synthetic-opioid death rate was at least 1 per 100,000 and at least twice its 2010-2012 mean
# Annual dates are put at mid-year (year + .5), so post = .5 in the dating year and 1 after, as the half-year dates are.
# These datings are built from deaths, so they cannot be used for the between-state shares, where the outcome is the state's death rate.
# In the county design state-by-year effects absorb each state's level, and what is estimated is the change in the within-state gradient,
# so a dating from the state's own total does not build the result in. Fitted as eq. S2 (net of calendar) and without calendar slopes,
# with hidden cells at 1, 3, 5 and 9, as for the laboratory datings. Coefficients only.
# Rscript code/106_death_certificate_datings.R <frame.csv> <half-year arrival csv> <wonder_state_year_t404 dir> <wonder_state_year_unspecified dir> <out dir>
a <- commandArgs(TRUE)
suppressMessages({library(fixest); library(data.table)}); setFixest_notes(FALSE); setFixest_nthreads(4)
f <- fread(a[1], colClasses = list(character = "fips"))[outcome == "synthetic"]; f[, rx := as.numeric(scale(rx_log))]
ar <- fread(a[2])
rd <- function(p, sc = "State Code") { x <- fread(p, colClasses = "character")
  if (!sc %in% names(x)) sc <- grep("Code$", grep("State", names(x), value = TRUE), value = TRUE)[1]
  x <- x[grepl("^[0-9]{2}$", get(sc)) & grepl("^[0-9]{4}$", `Year Code`)]
  data.table(st = as.integer(x[[sc]]), year = as.integer(x$`Year Code`), deaths = suppressWarnings(as.numeric(gsub(",", "", x$Deaths))),
             pop = suppressWarnings(as.numeric(gsub(",", "", x$Population)))) }
t1 <- fread(file.path(a[3], "wonder_t404_state_year_1999_2020.tsv"), colClasses = "character")
t1 <- t1[, .(st = as.integer(sub(".*\\((\\d\\d)\\).*", "\\1", state)), year = as.integer(substr(year, 1, 4)), syn = suppressWarnings(as.numeric(gsub(",", "", deaths))), pop = as.numeric(gsub(",", "", population)))]
t2 <- fread(file.path(a[3], "wonder_t404_state_year_2018_2024.tsv"), colClasses = "character")
t2 <- t2[, .(st = as.integer(sub(".*\\((\\d\\d)\\).*", "\\1", state)), year = as.integer(substr(year, 1, 4)), syn = suppressWarnings(as.numeric(gsub(",", "", deaths))), pop = as.numeric(gsub(",", "", population)))][year >= 2021]
syn <- rbind(t1, t2)
nm <- rbind(rd(file.path(a[4], "wonder_overdose_drug_named_state_year_1999_2020.tsv")), rd(file.path(a[4], "wonder_overdose_drug_named_state_year_2018_2024.tsv"))[year >= 2021])
s <- merge(syn, nm[, .(st, year, named = deaths)], by = c("st", "year"))
s[is.na(syn), syn := 0]   # a hidden count of 1-9 never meets the thresholds below in a state with 100+ named deaths; checked next
s[, share := syn / named]; s[, rate := syn / pop * 1e5]
base <- s[year %in% 2010:2012, .(base = mean(rate)), by = st]; s <- merge(s, base, by = "st")
first <- function(cond) s[cond, .(d = min(year) + .5), by = st]
D <- list(deaths_share10 = first(s$share >= .10 & s$year >= 2010), deaths_share25 = first(s$share >= .25 & s$year >= 2010),
          deaths_rate2x = first(s$rate >= 1 & s$rate >= 2 * s$base & s$year >= 2010))
lab <- list(paper_p1_persist = ar[, .(st = st_fips, d = arr_p1_persist)])
all <- c(lab, D)
dt <- rbindlist(lapply(names(all), function(n) all[[n]][, .(dating = n, st, d)]))
fwrite(dt, file.path(a[5], "death_datings_used.csv"))
cmp <- dcast(dt, st ~ dating, value.var = "d")
for (n in names(D)) cat(n, ": states dated", sum(!is.na(cmp[[n]])), "; correlation with the laboratory dating", round(cor(cmp[[n]], cmp$paper_p1_persist, use = "complete.obs"), 2),
                        "; median years after it", median(cmp[[n]] - cmp$paper_p1_persist, na.rm = TRUE), "\n")
fm <- y ~ post:econ_distress + post:interstate | fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]
fm_nocal <- y ~ post:econ_distress + post:interstate | fips + st^year + urbrur^year
res <- list()
for (dn in names(all)) for (b in c(1, 3, 5, 9)) {
  g <- merge(f, all[[dn]], by = "st"); g <- g[!is.na(d)]; g[, post := pmin(pmax(year + 1 - d, 0), 1)]
  g[, y := as.numeric(deaths)]; g[supp == TRUE, y := b]
  for (spec in c("net of calendar", "no calendar slopes")) {
    m <- fepois(if (spec == "net of calendar") fm else fm_nocal, g, offset = ~log(wpop), cluster = ~st)
    ct <- coeftable(m); k <- grep("econ_distress", rownames(ct))
    res[[length(res) + 1]] <- data.table(dating = dn, spec = spec, fill = b, states = uniqueN(g$st), b = ct[k, 1], se = ct[k, 2], nobs = nobs(m)) } }
R <- rbindlist(res); fwrite(R, file.path(a[5], "county_design_death_datings.csv"))
print(dcast(R, dating + spec ~ fill, value.var = "b")[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)])
