# WONDER hides county-year counts of 1 to 9,
# and every county design fills them with one value. Here each draw fills every hidden synthetic-opioid county-year at random and
# refits the three county arrival designs of code/65 on the half-year dates, to show how far chance combinations of hidden values
# move the change at arrival. Two kinds of draw, from the same seed in each draw:
#   poisson  each hidden cell from its own Poisson mean, truncated to 1-9; the means come from the net-of-calendar model fitted with
#            hidden cells at 3, so the draws keep the observed pattern, the change at arrival included, and average near the 2.3 to
#            3.1 that national totals imply
#   uniform  each hidden cell equally likely to be any of 1 to 9, which ignores the national totals and so has a mean near 5
# The draws are independent across cells and of arrival, so they test chance combinations; Table S8's corners, 1 before arrival and
# 9 after and the reverse, test systematic ones. Fits are unclustered, as in code/65's simulation: only the estimates are kept.
# When the first draw is 1, the fixed fills 1, 3, 5 and 9 are refitted first; they must reproduce Table S8.
# Rscript code/91_random_fills.R <frame.csv> <half-year clock csv> <out dir> <first draw> <last draw> [lib]
a <- commandArgs(TRUE); if (length(a) > 5) .libPaths(c(a[6], .libPaths()))
library(fixest); library(data.table); setFixest_notes(FALSE); setFixest_nthreads(as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "4")))
f <- fread(a[1], colClasses = list(character = "fips")); f <- f[outcome == "synthetic"]; f[, rx := as.numeric(scale(rx_log))]
hc <- fread(a[2])[, .(st = st_fips, harr = arr_p1_persist)]; f <- merge(f, hc, by = "st")
f[, post_h := pmin(pmax(year + 1 - harr, 0), 1)]; f[, hy := floor(harr)]
out <- a[3]; dir.create(out, showWarnings = FALSE, recursive = TRUE); d1 <- as.integer(a[4]); d2 <- as.integer(a[5])

cal <- "| fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]"
fm_h <- as.formula(paste("y ~ post_h:econ_distress + post_h:interstate", cal))
fm_x <- y ~ post_h:econ_distress + post_h:interstate + post_h:econ_distress:interstate + post_h:rx + post_h:urban + post_h:density | fips + st^year + urbrur^year
stack <- function(d) { s <- rbindlist(lapply(2014:2019, function(g) { x <- d[(hy == g | hy >= g + 2) & year >= g - 3 & year <= g + 1]; x[, `:=`(stack = g, tr = as.numeric(hy == g))]; x }))
  s[, `:=`(tp_d = tr * post_h * econ_distress, tp_i = tr * post_h * interstate)]; s }
fm_s <- y ~ tp_d + tp_i | stack^fips + stack^st^year + stack^urbrur^year + stack^year[econ_distress, interstate, rx, urban, density]

est <- function(d) {
  fits <- list(`net of calendar` = function() fepois(fm_h, d, offset = ~log(wpop)), stacked = function() fepois(fm_s, stack(d), offset = ~log(wpop)),
               `hardship by interstate` = function() fepois(fm_x, d, offset = ~log(wpop)))
  rbindlist(lapply(names(fits), function(dn) { m <- tryCatch(fits[[dn]](), error = function(e) NULL); if (is.null(m)) return(NULL); cf <- coef(m)
    hk <- grep("^(tp_d|post_h:econ_distress|econ_distress:post_h)$", names(cf)); ik <- grep("^(tp_i|post_h:interstate|interstate:post_h)$", names(cf))
    xk <- grep("econ_distress:interstate|interstate:econ_distress", names(cf))
    data.table(design = dn, hardship = cf[hk], interstate = cf[ik], hardship_by_interstate = if (length(xk)) cf[xk] else NA_real_) })) }

h <- which(f$supp); cat("hidden county-years:", length(h), "of", nrow(f), "\n")
f[, y := as.numeric(deaths)]

if (d1 == 1) {  # the fixed fills, to be checked against Table S8
  fx <- rbindlist(lapply(c(1, 3, 5, 9), function(b) { g <- copy(f); set(g, h, "y", b); r <- est(g); r[, fill := b]; r }))
  fwrite(fx, file.path(out, "random_fills_fixed_check.csv")); print(fx) }

# Poisson means from the net-of-calendar model with hidden cells at 3
# 2026-12-04: with RFILL_NULL=1 the means come from the same model without the change in the hardship
# gradient at arrival, so the draws are made under no change and cannot restate a fitted flattening.
fm_mu <- if (Sys.getenv("RFILL_NULL") == "1") as.formula(paste("y ~ post_h:interstate", cal)) else fm_h
g <- copy(f); set(g, h, "y", 3); m3 <- fepois(fm_mu, g, offset = ~log(wpop))
mu <- predict(m3, newdata = g, type = "response")[h]
cat("hidden cells without a fitted mean:", sum(is.na(mu)), "\n"); mu[is.na(mu)] <- 3
mu <- pmax(mu, 1e-6)
P <- outer(mu, 1:9, function(m, k) dpois(k, m)); P <- P / rowSums(P); C <- t(apply(P, 1, cumsum))
cat("expected mean of the poisson draws:", round(mean(P %*% (1:9)), 3), "\n")
draw_tp <- function() pmin(1L + rowSums(runif(length(h)) > C), 9L)

res <- list(); fn <- file.path(out, sprintf("random_fills_%04d_%04d.csv", d1, d2))
for (i in d1:d2) {
  set.seed(20261202 + i)
  for (kind in c("poisson", "uniform")) {
    v <- if (kind == "poisson") draw_tp() else sample.int(9L, length(h), replace = TRUE)
    g <- copy(f); set(g, h, "y", as.numeric(v))
    r <- est(g); r[, `:=`(draw = i, kind = kind, hidden_mean = mean(v))]; res[[length(res) + 1]] <- r }
  if (i %% 5 == 0 || i == d2) { fwrite(rbindlist(res), fn); cat("draw", i, format(Sys.time()), "\n"); flush.console() } }
fwrite(rbindlist(res), fn)
cat("done", d1, d2, format(Sys.time()), "\n")
