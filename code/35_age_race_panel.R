# Does the fentanyl-era rise in the distress gradient survive age and race? County-year synthetic deaths with county, state-by-year and urban-by-year effects.
# Rscript code/35_age_race_panel.R <frame.csv> <demography csv> <out csv> [lib]
a <- commandArgs(TRUE); if (length(a) > 3) .libPaths(c(a[4], .libPaths()))
library(fixest); library(data.table); setFixest_notes(FALSE)
f <- fread(a[1], colClasses = list(character = "fips")); f[, fips := formatC(as.integer(fips), width = 5, flag = "0")]; f <- merge(f, fread(a[2], colClasses = list(character = "fips")), by = "fips"); f[, rx := as.numeric(scale(rx_log))]
out <- list()
for (oc in c("synthetic", "all_overdose", "heroin")) for (b in c(1, 3, 9)) { d <- f[outcome == oc]; d[, y := ifelse(supp, b, deaths)]
  for (sp in c("base", "race_age")) { x <- c("econ_distress", "interstate", "mail_near", "rx", "urban", "density", if (sp == "race_age") c("black", "hisp", "a2554"))
    m <- fepois(as.formula(paste0("y ~ post:(", paste(x, collapse = " + "), ") | fips + st^year + urbrur^year")), d, offset = ~log(wpop), cluster = ~st)
    s <- coeftable(m); s <- s[grepl("distress|interstate|black|hisp|a2554", rownames(s)), , drop = FALSE]
    out[[length(out) + 1]] <- data.table(outcome = oc, bound = b, spec = sp, term = sub("post:", "", rownames(s)), b = round(s[, 1], 3), se = round(s[, 2], 3), p = round(s[, 4], 3)) } }
r <- rbindlist(out); fwrite(r, a[3]); options(width = 150); print(r[term %in% c("econ_distress", "interstate", "black", "hisp", "a2554")], nrows = 80)
