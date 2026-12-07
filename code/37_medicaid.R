# Did Medicaid expansion reduce overdose deaths, especially where distress or uninsurance was higher? A test of whether services change how deadly distress is.
# County by year, 2010-2020. A state counts as expanded from the year of its date, or the next year if the date falls after June. Errors by state.
# Rscript code/37_medicaid.R <frame.csv> <kff dates csv> <sahie csv> <out csv> [lib]
a <- commandArgs(TRUE); if (length(a) > 4) .libPaths(c(a[5], .libPaths()))
library(fixest); library(data.table); setFixest_notes(FALSE)
f <- fread(a[1], colClasses = list(character = "fips")); f[, fips := formatC(as.integer(fips), width = 5, flag = "0")]; f[, rx := as.numeric(scale(rx_log))]; f[, sf := substr(fips, 1, 2)]
k <- fread(a[2], colClasses = list(character = c("fips", "implementation_date")))
k[, d := as.IDate(implementation_date)]; k[, g := ifelse(is.na(d), 9999L, year(d) + as.integer(month(d) > 6))]
f <- merge(f, k[, .(sf = fips, g, adopted = !is.na(d))], by = "sf"); f[, ex := as.numeric(year >= g)]
s <- fread(a[3], colClasses = list(character = "fips")); setnames(s, "PCTUI_PT", "pctui")
EARLY <- c("10", "11", "25", "36", "50")  # had broad coverage before 2014, from the literature
ui <- s[year == 2013, .(fips, ui13 = pctui)]; ui[, ui13 := as.numeric(scale(ui13))]; f <- merge(f, ui, by = "fips", all.x = TRUE); cat("no 2013 uninsurance:", f[is.na(ui13), uniqueN(fips)], "\n")
print(unique(f[, .(sf, g)])[, .N, by = g][order(g)])
out <- list(); add <- function(m, oc, b, run, keep = "ex|distress|ui13|interstate") { x <- coeftable(m); x <- x[grepl(keep, rownames(x)), , drop = FALSE]
  out[[length(out) + 1]] <<- data.table(run, outcome = oc, bound = b, term = rownames(x), b = round(x[, 1], 3), se = round(x[, 2], 3), p = round(x[, 4], 3)) }
FE <- "fips + st^year + urbrur^year + year[econ_distress, interstate, mail_near, rx, urban, density]"
for (oc in c("all_overdose", "synthetic", "heroin", "prescription")) for (b in c(1, 3, 5, 9)) { d <- f[outcome == oc]; d[, y := ifelse(supp, b, deaths)]
  add(fepois(as.formula(paste("y ~ ex | fips + year + urbrur^year + year[econ_distress, rx, urban, density, interstate] + post")), d[, post := factor(post)], offset = ~log(wpop), cluster = ~st), oc, b, "average effect of expansion")
  add(fepois(as.formula(paste("y ~ ex:econ_distress + ex:interstate |", FE)), d, offset = ~log(wpop), cluster = ~st), oc, b, "by distress")
  add(fepois(as.formula(paste("y ~ ex:econ_distress + ex:interstate + ex:ui13 |", FE, "+ year[ui13]")), d[!is.na(ui13)], offset = ~log(wpop), cluster = ~st), oc, b, "by distress and uninsurance")
  add(fepois(as.formula(paste("y ~ ex:econ_distress + ex:interstate |", FE)), d[!sf %in% EARLY], offset = ~log(wpop), cluster = ~st), oc, b, "by distress, without early expanders")
  c14 <- d[g %in% c(2014L, 9999L) & !sf %in% EARLY]; c14[, tr := as.numeric(g == 2014L)]
  add(fepois(y ~ i(year, tr * econ_distress, ref = 2013) | fips + st^year + urbrur^year + year[econ_distress, rx, urban, density, interstate], c14, offset = ~log(wpop), cluster = ~st), oc, b, "2014 expanders, distress by year", "year")
  add(fepois(y ~ i(year, tr, ref = 2013) | fips + year + urbrur^year + year[econ_distress, rx, urban, density, interstate], c14, offset = ~log(wpop), cluster = ~st), oc, b, "2014 expanders, average by year", "year")
}
# expanders are concentrated in the Northeast and Midwest, so compare within census division
DV <- list(NE = c("09", "23", "25", "33", "44", "50"), MA = c("34", "36", "42"), ENC = c("17", "18", "26", "39", "55"), WNC = c("19", "20", "27", "29", "31", "38", "46"), SA = c("10", "11", "12", "13", "24", "37", "45", "51", "54"), ESC = c("01", "21", "28", "47"), WSC = c("05", "22", "40", "48"), MT = c("04", "08", "16", "30", "32", "35", "49", "56"), PC = c("02", "06", "15", "41", "53"))
f[, dv := names(DV)[sapply(sf, function(x) which(sapply(DV, function(v) x %in% v)))]]
for (oc in c("all_overdose", "synthetic", "heroin", "prescription")) for (b in c(1, 9)) { d <- f[outcome == oc]; d[, y := ifelse(supp, b, deaths)]
  add(fepois(y ~ ex | fips + dv^year + urbrur^year + year[econ_distress, rx, urban, density, interstate], d, offset = ~log(wpop), cluster = ~st), oc, b, "average effect, within division")
  c14 <- d[g %in% c(2014L, 9999L) & !sf %in% EARLY]; c14[, tr := as.numeric(g == 2014L)]
  add(fepois(y ~ i(year, tr, ref = 2013) | fips + dv^year + urbrur^year + year[econ_distress, rx, urban, density, interstate], c14, offset = ~log(wpop), cluster = ~st), oc, b, "2014 expanders by year, within division", "year")
}
# did uninsurance fall where expected?
u <- merge(unique(f[outcome == "all_overdose", .(fips, st, urbrur, econ_distress, ui13, g, sf)]), s[year %in% 2010:2019, .(fips, year, pctui)], by = "fips"); u[, ex := as.numeric(year >= g)]
m0 <- feols(pctui ~ ex | fips + year, u, cluster = ~st); m1 <- feols(pctui ~ ex:econ_distress + ex:ui13 | fips + st^year + year[econ_distress, ui13], u, cluster = ~st)
cat("uninsured: expansion, percentage points", round(coef(m0), 2), "SE", round(se(m0), 2), "\n"); print(round(coeftable(m1)[, c(1, 2, 4)], 3))
r <- rbindlist(out); fwrite(r, a[4]); options(width = 170, datatable.print.nrows = 300)
print(dcast(r[!grepl("by year", run)], run + outcome + term ~ bound, value.var = c("b", "p"))[order(run, outcome)])
print(dcast(r[run == "2014 expanders, distress by year" & bound %in% c(1, 9) & outcome %in% c("all_overdose", "synthetic")], term ~ outcome + bound, value.var = "b"))
print(dcast(r[run == "2014 expanders, average by year" & bound %in% c(1, 9) & outcome %in% c("all_overdose", "synthetic")], term ~ outcome + bound, value.var = "b"))
print(dcast(r[run == "average effect, within division"], outcome ~ bound, value.var = c("b", "se", "p")))
print(dcast(r[run == "2014 expanders by year, within division" & outcome %in% c("all_overdose", "synthetic")], term ~ outcome + bound, value.var = "b"))
print(r[run == "by distress" & term == "ex:econ_distress"][, .(outcome, bound, b, se)])
