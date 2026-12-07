# Does distress predict overdose deaths within racial groups, using each county's deaths and population for that group? Non-Hispanic white and Black, WONDER D76, 1999-2007, 2008-2013, 2014-2020; hidden cells at 1 and 9.
# Levels: state and urban-class effects, errors by state. Rise: county effects, state-by-period and urban-by-period effects, errors by state.
# Rscript code/36_within_race.R <wonder_race dir> <frame.csv> <demography csv> <out csv> [lib]
a <- commandArgs(TRUE); if (length(a) > 4) .libPaths(c(a[5], .libPaths()))
library(fixest); library(data.table); setFixest_notes(FALSE)
x <- fread(a[2], colClasses = list(character = "fips"), select = c("fips", "st", "urbrur", "econ_distress", "rx_log", "interstate", "mail_near", "urban", "density", "year", "outcome"))[year == 2020 & outcome == "all_overdose"]
x[, fips := formatC(as.integer(fips), width = 5, flag = "0")]; x <- unique(x, by = "fips"); x[, rx := as.numeric(scale(rx_log))]; x <- merge(x, fread(a[3], colClasses = list(character = "fips")), by = "fips")
W <- c("1999_2007", "2008_2013", "2014_2020"); L <- rbindlist(lapply(c("nhwhite", "nhblack"), function(g) rbindlist(lapply(W, function(w) { d <- fread(file.path(a[1], sprintf("ucd_od_%s_%s_county.tsv", g, w)), colClasses = "character"); d[, `:=`(group = g, window = w)] }))))
L[, py := suppressWarnings(as.numeric(population))]; L[, hidden := deaths == "Suppressed"]; L[, n := suppressWarnings(as.numeric(deaths))]; L <- merge(L, x, by = "fips")
L <- L[!is.na(py) & py > 0]
print(L[, .(counties = .N, person_years_m = round(sum(py) / 1e6), hidden = round(mean(hidden), 2), zero_all = round(sum(n == 0, na.rm = TRUE) / .N, 2)), by = .(group, window)])
out <- list(); add <- function(m, g, part, b, sp) { s <- coeftable(m); s <- s[grepl("distress|interstate|mail|black|hisp|a2554", rownames(s)), , drop = FALSE]
  out[[length(out) + 1]] <<- data.table(group = g, part, bound = b, spec = sp, term = sub("post:", "", rownames(s)), b = round(s[, 1], 3), se = round(s[, 2], 3), p = round(s[, 4], 3), n = m$nobs) }
base <- c("econ_distress", "interstate", "mail_near", "rx", "urban", "density"); more <- c(base, "black", "hisp", "a2554")
for (g in c("nhwhite", "nhblack")) for (b in c(1, 3, 9)) { d <- L[group == g]; d[, y := ifelse(hidden, b, n)]
  for (w in W) for (sp in c("base", "share")) { v <- if (sp == "base") base else more
    add(fepois(as.formula(paste("y ~", paste(v, collapse = "+"), "| st + urbrur")), d[window == w], offset = ~log(py), cluster = ~st), g, paste("level", w), b, sp) }
  for (pr in list(c("2008_2013", "2014_2020"), c("1999_2007", "2008_2013"))) for (sp in c("base", "share")) { v <- if (sp == "base") base else more
    k <- d[window %in% pr]; k[, post := as.numeric(window == pr[2])]
    add(fepois(as.formula(paste0("y ~ post:(", paste(v, collapse = "+"), ") | fips + st^window + urbrur^window")), k, offset = ~log(py), cluster = ~st), g, paste("rise", pr[1], "to", pr[2]), b, sp) } }
r <- rbindlist(out); fwrite(r, a[4]); options(width = 150, datatable.print.nrows = 200)
print(dcast(r[term == "econ_distress"], group + part + spec ~ bound, value.var = c("b", "se", "p")))
print(dcast(r[term == "interstate"], group + part + spec ~ bound, value.var = c("b", "p")))
print(dcast(r[term == "black"], group + part ~ bound, value.var = c("b", "p")))
