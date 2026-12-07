# How much of the urban term in the fentanyl-era rise comes from hidden cells or county size? Rise after arrival, with hidden cells at 1, 3, 5 and 9, then on counties with nothing hidden.
# Rscript code/29_urban_check.R <frame.csv> <earlier deaths csv> <out csv> [lib]
a <- commandArgs(TRUE); if (length(a) > 3) .libPaths(c(a[4], .libPaths()))
library(fixest); library(data.table); setFixest_notes(FALSE)
f <- fread(a[1], colClasses = list(character = "fips")); f[, fips := formatC(as.integer(fips), width = 5, flag = "0")]; e <- fread(a[2], colClasses = list(character = "fips")); f <- merge(f, e, by = "fips"); f[, rx := as.numeric(scale(rx_log))]
out <- list(); add <- function(m, run, oc, b) { s <- coeftable(m); s <- s[grepl("urban|interstate|mail|distress|lpop", rownames(s)), , drop = FALSE]; out[[length(out) + 1]] <<- data.table(run, outcome = oc, bound = b, term = sub("post:", "", rownames(s)), b = round(s[, 1], 3), se = round(s[, 2], 3), p = round(s[, 4], 3), counties = uniqueN(m$fixef_vector[1]), nobs = m$nobs) }
X <- "econ_distress + interstate + mail_near + rx + urban + density"; FE <- "| fips + st^year + urbrur^year"; d0 <- f[outcome == "synthetic"]
for (b in c(1, 3, 5, 9)) { d <- copy(d0); d[, y := ifelse(supp, b, deaths)]
  add(fepois(as.formula(paste0("y ~ post:(", X, ")", FE)), d, offset = ~log(wpop), cluster = ~st), "synthetic", "synthetic", b)
  add(fepois(as.formula(paste0("y ~ post:(", X, " + lpop + I(lpop^2))", FE)), d, offset = ~log(wpop), cluster = ~st), "synthetic, with size", "synthetic", b) }
n <- f[outcome == "all_overdose"]; keep <- n[, .(none = !any(supp)), by = fips][none == TRUE, fips]; d <- n[fips %in% keep]; d[, y := deaths]; cat("all overdoses, counties with nothing hidden:", length(keep), "\n")
add(fepois(as.formula(paste0("y ~ post:(", X, ")", FE)), d, offset = ~log(wpop), cluster = ~st), "nothing hidden", "all_overdose", NA)
add(fepois(as.formula(paste0("y ~ post:(", X, " + lpop)", FE)), d, offset = ~log(wpop), cluster = ~st), "nothing hidden, with size", "all_overdose", NA)
r <- rbindlist(out); r[, counties := NULL]; fwrite(r, a[3]); options(width = 150, datatable.print.nrows = 100); print(r[term %in% c("urban", "econ_distress", "interstate", "mail_near")])
