# No-effect worlds for the county arrival design with post-arrival urban
# share, density and prescribing added (Table S53's "+ post x urban, density, rx" row). Without them the observed change cannot be set
# against its own fill artifact, so "the added terms halved it" says nothing about whether what is left is beyond the fill.
# Same null as code/65 part 2: the calendar model without any arrival term, fitted with hidden cells at 3, gives each county-year's
# expected count; each world draws Poisson counts from it, hides 1-9 as WONDER does, fills them at 0 (none hidden), 1, 3, 5 and 9, and
# fits both the paper's design (eq. S2) and the design with the added terms, so the two bands come from the same worlds.
# Worlds are seeded one by one (20261205 + world) so array tasks can split them. The observed estimates on the same frame and clock
# are written by task 1.  
# Rscript code/103_noeffect_added_terms.R <frame.csv> <half-year clock csv> <out dir> <first world> <last world>
a <- commandArgs(TRUE)
library(fixest); library(data.table); setFixest_notes(FALSE); setFixest_nthreads(8)
f <- fread(a[1], colClasses = list(character = "fips")); f <- f[outcome == "synthetic"]; f[, rx := as.numeric(scale(rx_log))]
hc <- fread(a[2])[, .(st = st_fips, harr = arr_p1_persist)]; f <- merge(f, hc, by = "st")
f[, post_h := pmin(pmax(year + 1 - harr, 0), 1)]
out <- a[3]; dir.create(out, showWarnings = FALSE, recursive = TRUE); w1 <- as.integer(a[4]); w2 <- as.integer(a[5])
cal <- "| fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]"
fm <- list(`paper (eq. S2)` = as.formula(paste("y ~ post_h:econ_distress + post_h:interstate", cal)),
           `+ post x urban, density, rx` = as.formula(paste("y ~ post_h:econ_distress + post_h:interstate + post_h:urban + post_h:density + post_h:rx", cal)))
hk <- function(cf) grep("^(post_h:econ_distress|econ_distress:post_h)$", names(cf))
if (w1 == 1) {
  obs <- list()
  for (b in c(1, 3, 5, 9)) { d <- copy(f); d[, y := ifelse(supp, b, deaths)]
    for (sn in names(fm)) { m <- fepois(fm[[sn]], d, offset = ~log(wpop), cluster = ~st); k <- hk(coef(m))
      obs[[length(obs) + 1]] <- data.table(spec = sn, fill = b, b = coef(m)[k], se = se(m)[k]) } }
  fwrite(rbindlist(obs), file.path(out, "observed_added_terms.csv")); print(rbindlist(obs)) }
d <- copy(f); d[, y := ifelse(supp, 3, deaths)]
m0 <- fepois(as.formula(paste("y ~ 1", cal)), d, offset = ~log(wpop))
d[, mu := predict(m0, newdata = d, type = "response")]; d[is.na(mu), mu := 0]
sim <- list(); fn <- file.path(out, sprintf("noeffect_added_terms_%04d_%04d.csv", w1, w2))
for (i in w1:w2) {
  set.seed(20261205 + i); d[, ys := rpois(.N, mu)]; d[, hid := ys >= 1 & ys <= 9]
  for (b in c(0, 1, 3, 5, 9)) { d[, y := if (b == 0) ys else ifelse(hid, b, ys)]
    for (sn in names(fm)) { m <- tryCatch(fepois(fm[[sn]], d, offset = ~log(wpop)), error = function(e) NULL); if (is.null(m)) next
      cf <- coef(m); sim[[length(sim) + 1]] <- data.table(world = i, fill = b, spec = sn, hardship = cf[hk(cf)]) } }
  if (i %% 10 == 0 || i == w2) { fwrite(rbindlist(sim), fn); cat("world", i, format(Sys.time()), "\n"); flush.console() } }
cat("done", w1, w2, "\n")
