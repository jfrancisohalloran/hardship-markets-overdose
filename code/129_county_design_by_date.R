# The change in the distress gradient at fentanyl's arrival in the county-effects design, under other arrival dates and other
# specifications (Table S53). Synthetic-opioid deaths by county and year, 2010-2020; hidden counts at 1, 3, 5 and 9; errors clustered by state.
#   1. Nine sets of dates: the paper's, 1%, 0.5% and 2% of a state's reports, the hinge date, Zoorob's date and the annual date, all read
#      from files, and two dates per resident built here, the first of two half-years in a row with at least 0.5 or 1 fentanyl report per
#      100,000 residents. Each with and without year-specific slopes. code/110 reads the dates written here (datings_used.csv).
#   2. The paper's date with distress slopes by Census region and year, or by division and year; with terms after arrival for urban share,
#      density and prescribing; and without each Census region in turn.
# Coefficients only, no death counts.
# Rscript code/129_county_design_by_date.R data/strengthen/b $R/wonder_state_year_t404/20261112 out_ref/r1/county
a <- commandArgs(TRUE); B <- a[1]; RAW <- a[2]; out <- a[3]
suppressMessages({library(fixest); library(data.table)}); setFixest_notes(FALSE); setFixest_nthreads(4)
dir.create(out, showWarnings = FALSE, recursive = TRUE)
f <- fread(file.path(B, "frame.csv"), colClasses = list(character = "fips"))[outcome == "synthetic"]
f[, rx := as.numeric(scale(rx_log))]
ar <- fread(file.path(B, "products_v5_arrival_halfyear.csv"))
# per-capita half-year dating from the NFLIS half-year counts and WONDER state populations (population only)
nf <- fread(file.path(B, "products_v5_nflis_dqs_state_halfyear.csv"))[st_fips > 0]
pp <- fread(file.path(RAW, "wonder_t404_state_year_1999_2020.tsv"), colClasses = "character")
pp[, `:=`(st_fips = as.integer(sub(".*\\((\\d\\d)\\).*", "\\1", state)), year = as.integer(substr(year, 1, 4)), pop = as.numeric(gsub(",", "", population)))]
pp <- pp[year == 2015, .(st_fips, pop)]
nf <- merge(nf, pp, by = "st_fips"); setorder(nf, st_fips, year, half)
nf[, t := year + (half - 1) / 2 + 0.25]   # same convention as the paper's dates (H1 = .25, H2 = .75)
pc_date <- function(k) nf[, { r <- 1e5 * fent / pop >= k; hit <- which(r & shift(r, -1, fill = FALSE)); .(d = if (length(hit)) t[hit[1]] else NA_real_) }, by = st_fips]
datings <- list(paper_p1_persist = ar[, .(st = st_fips, d = arr_p1_persist)], p1 = ar[, .(st = st_fips, d = arr_p1)],
                p05 = ar[, .(st = st_fips, d = arr_p05)], p2 = ar[, .(st = st_fips, d = arr_p2)], hinge = ar[, .(st = st_fips, d = arr_hinge)],
                zoorob = ar[, .(st = st_fips, d = arr_zoorob)],
                annual_frame = unique(f[, .(st, d = arrival + 0.0)]),   # frame's annual date: post = year >= arrival
                percap_0.5 = pc_date(0.5)[, .(st = st_fips, d)], percap_1 = pc_date(1)[, .(st = st_fips, d)])
fwrite(rbindlist(lapply(names(datings), function(n) datings[[n]][, .(dating = n, st, d)])), file.path(out, "datings_used.csv"))
h <- which(f$supp)
fm <- y ~ post:econ_distress + post:interstate | fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]
fm_nocal <- y ~ post:econ_distress + post:interstate | fips + st^year + urbrur^year
res <- list()
for (dn in names(datings)) for (b in c(1, 3, 5, 9)) {
  g <- merge(f, datings[[dn]], by = "st"); if (anyNA(g$d)) g <- g[!is.na(d)]
  if (dn == "annual_frame") g[, post := as.numeric(year >= d)] else g[, post := pmin(pmax(year + 1 - d, 0), 1)]
  g[, y := as.numeric(deaths)]; g[supp == TRUE, y := b]
  for (spec in c("net of calendar", "no calendar slopes")) {
    m <- fepois(if (spec == "net of calendar") fm else fm_nocal, g, offset = ~log(wpop), cluster = ~st)
    ct <- coeftable(m); k <- grep("econ_distress", rownames(ct))
    res[[length(res) + 1]] <- data.table(dating = dn, spec = spec, fill = b, states = uniqueN(g$st), b = ct[k, 1], se = ct[k, 2], nobs = nobs(m)) } }
R <- rbindlist(res); fwrite(R, file.path(out, "county_design_by_dating.csv"))
print(dcast(R, dating + spec ~ fill, value.var = "b")[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)])

# ---- 2. the paper's date with regional slopes, added terms, or a region left out
f <- merge(f, datings$paper_p1_persist, by = "st"); f[, post := pmin(pmax(year + 1 - d, 0), 1)]
# Census divisions by state FIPS
div <- c(`9`=1,`23`=1,`25`=1,`33`=1,`44`=1,`50`=1, `34`=2,`36`=2,`42`=2, `17`=3,`18`=3,`26`=3,`39`=3,`55`=3, `19`=4,`20`=4,`27`=4,`29`=4,`31`=4,`38`=4,`46`=4,
         `10`=5,`11`=5,`12`=5,`13`=5,`24`=5,`37`=5,`45`=5,`51`=5,`54`=5, `1`=6,`21`=6,`28`=6,`47`=6, `5`=7,`22`=7,`40`=7,`48`=7,
         `4`=8,`8`=8,`16`=8,`30`=8,`32`=8,`35`=8,`49`=8,`56`=8, `6`=9,`41`=9,`53`=9)
f[, division := div[as.character(st)]]; stopifnot(!anyNA(f$division))
f[, region := c(1, 1, 2, 2, 3, 3, 3, 4, 4)[division]]
base <- "fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]"
specs <- list(
  `paper (eq. S2)` = paste("y ~ post:econ_distress + post:interstate |", base),
  `+ region-by-year distress slopes` = paste("y ~ post:econ_distress + post:interstate |", base, "+ region^year[econ_distress]"),
  `+ division-by-year distress slopes` = paste("y ~ post:econ_distress + post:interstate |", base, "+ division^year[econ_distress]"),
  `+ post x urban, density, rx` = paste("y ~ post:econ_distress + post:interstate + post:urban + post:density + post:rx |", base))
res <- list()
for (b in c(1, 3, 5, 9)) {
  g <- copy(f); g[, y := as.numeric(deaths)]; g[supp == TRUE, y := b]
  for (sn in names(specs)) { m <- fepois(as.formula(specs[[sn]]), g, offset = ~log(wpop), cluster = ~st)
    res[[length(res) + 1]] <- data.table(spec = sn, fill = b, b = coef(m)[["post:econ_distress"]], se = se(m)[["post:econ_distress"]]) }
  for (r in 1:4) { m <- fepois(as.formula(specs[[1]]), g[region != r], offset = ~log(wpop), cluster = ~st)
    res[[length(res) + 1]] <- data.table(spec = paste("paper, without Census region", r), fill = b, b = coef(m)[["post:econ_distress"]], se = se(m)[["post:econ_distress"]]) } }
R <- rbindlist(res); fwrite(R, file.path(out, "county_design_region.csv"))
R[, cell := sprintf("%.3f (%.3f)", b, se)]
print(dcast(R, spec ~ fill, value.var = "cell"))
