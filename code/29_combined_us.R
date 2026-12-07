# Distress, earlier deaths and connectivity in one US model. Who starts out worse (levels before fentanyl's dated state arrival), and who rises most after it.
# Rscript code/29_combined_us.R <frame.csv> <earlier deaths csv> <out csv> [lib]
a <- commandArgs(TRUE); if (length(a) > 3) .libPaths(c(a[4], .libPaths()))
library(fixest); library(data.table); setFixest_notes(FALSE)
f <- fread(a[1], colClasses = list(character = "fips")); f[, fips := formatC(as.integer(fips), width = 5, flag = "0")]  # the companion study's frame drops leading zeros
e <- fread(a[2], colClasses = list(character = "fips"))
f <- merge(f, e, by = "fips"); f[, rx := as.numeric(scale(rx_log))]
terms <- c("econ_distress", "EARLY", "interstate", "mail_near", "rx", "urban", "density")
out <- list()
add <- function(m, outcome, b, part, hist) {
  s <- coeftable(m); s <- s[grepl(paste(c(terms, "early"), collapse = "|"), rownames(s)), , drop = FALSE]
  out[[length(out) + 1]] <<- data.table(outcome, bound = b, part, history = hist, term = sub("post:|:post", "", rownames(s)), b = round(s[, 1], 4), se = round(s[, 2], 4), p = round(s[, 4], 4), nobs = m$nobs)
}
# Later and earlier deaths each get their own hidden value, since sharing one would itself create an association. Hidden synthetic cells average about 2.3-3.1 (national totals against shown cells), so 3 is the realistic value and 1 and 9 the range.
for (oc in c("synthetic", "all_overdose", "prescription", "heroin")) for (b in c(1, 3, 9)) for (hb in c(1, 9)) for (h in c("c", "z")) {
  d <- f[outcome == oc]; d[, y := ifelse(supp, b, deaths)]; d[, early := get(paste0("early_", h, hb))]; hist <- paste0(h, hb)
  add(fepois(as.formula("y ~ econ_distress + early + interstate + mail_near + rx + urban + density | st^year + urbrur^year"), d[post == 0], offset = ~log(wpop), cluster = ~st), oc, b, "level before arrival", hist)
  add(fepois(as.formula("y ~ post:(econ_distress + early + interstate + mail_near + rx + urban + density) | fips + st^year + urbrur^year"), d, offset = ~log(wpop), cluster = ~st), oc, b, "rise after arrival", hist)
}
r <- rbindlist(out); fwrite(r, a[3])
options(width = 200, datatable.print.nrows = 300); print(dcast(r[history %in% c("z1", "z9") & outcome %in% c("synthetic", "all_overdose")], outcome + part + term + history ~ bound, value.var = c("b", "p")))
print(dcast(r[history %in% c("z1", "z9") & outcome %in% c("prescription", "heroin") & part != "level before arrival" & term %in% c("econ_distress", "interstate", "early")], outcome + term + history ~ bound, value.var = c("b", "p")))
# when: how large is the jump at the dated arrival, and does the dated arrival beat the calendar?
d <- f[outcome == "synthetic"]; for (b in c(1, 3, 9)) { d[, y := ifelse(supp, b, deaths)]
  m1 <- fepois(y ~ post | fips + year, d, offset = ~log(wpop), cluster = ~st); cat("synthetic jump at arrival, bound", b, ":", round(coef(m1), 3), "SE", round(se(m1), 3), "\n")
  m0 <- fepois(y ~ 1 | fips, d, offset = ~log(wpop)); my <- fepois(y ~ 1 | fips + year, d, offset = ~log(wpop)); msy <- fepois(y ~ 1 | fips + st^year, d, offset = ~log(wpop))
  mx <- fepois(y ~ post:(econ_distress + early_z9 + interstate + mail_near + rx + urban + density) | fips + st^year, d, offset = ~log(wpop))
  cat("deviance, within county: none", round(deviance(m0)), "year", round(deviance(my)), "state by year", round(deviance(msy)), "state by year plus place terms after arrival", round(deviance(mx)), "\n") }
