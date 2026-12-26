# State bootstrap of the change in the hardship gradient at arrival when no
# value is chosen for hidden counts (code/110 gives the estimates). States are resampled with replacement, and a state drawn twice enters as
# two states with county and state-by-year effects of its own. Each draw is refitted by EM, so the interval carries both the
# clustering by state and the information lost to the hidden cells.
#
#   Rscript code/112_no_fill_bootstrap.R data/strengthen <out csv> <first draw> <last draw>
# Writes one coefficient per draw and design. The paper uses draws 1 to 1,000, run in two halves and joined.
suppressPackageStartupMessages({ library(fixest); library(data.table) })
a <- commandArgs(TRUE); S <- a[1]; OUT <- a[2]; from <- as.integer(a[3]); to <- as.integer(a[4]); setFixest_nthreads(4)
cmean <- function(mu) { mu <- pmax(mu, 1e-10); mu * ppois(8, mu) / (ppois(9, mu) - dpois(0, mu)) }
f <- fread(file.path(S, "b/frame.csv"), colClasses = list(character = "fips")); f <- f[outcome == "synthetic"]
f[, rx := as.numeric(scale(rx_log))]; f[, `:=`(hid = as.logical(supp), y0 = as.numeric(deaths))]
hc <- fread(file.path(S, "analogue_state_timing.csv"))[, .(st = st_fips, harr = arr_p1_persist)]
f <- merge(f, hc, by = "st"); f[, post := pmin(pmax(year + 1 - harr, 0), 1)]; setkey(f, st); sts <- sort(unique(f$st))
cal <- "| cty + sb^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]"
des <- c(paper = "y ~ post:econ_distress + post:interstate", added = "y ~ post:econ_distress + post:interstate + post:urban + post:density + post:rx")
wk <- "^(post:econ_distress|econ_distress:post)$"
fit <- function(fm, d) {
  d <- copy(d); d[, y := fifelse(hid, 3, y0)]; last <- NULL
  for (it in 1:100) {
    m <- fepois(fm, d, offset = ~log(wpop), notes = FALSE, warn = FALSE)
    mu <- predict(m, newdata = d, type = "response"); h <- which(d$hid & !is.na(mu)); set(d, h, "y", cmean(mu[h]))
    cf <- coef(m)[grep(wk, names(coef(m)))]; if (!is.null(last) && abs(cf - last) < 1e-4) break; last <- cf }
  unname(cf) }
res <- list()
for (r in from:to) {
  set.seed(20261211 + r); dr <- sample(sts, length(sts), replace = TRUE)
  x <- rbindlist(lapply(seq_along(dr), function(j) { z <- f[.(dr[j])]; z[, `:=`(sb = j, cty = paste(j, fips))]; z }))
  for (dn in names(des)) res[[length(res) + 1]] <- data.table(draw = r, design = dn, est = fit(as.formula(paste(des[[dn]], cal)), x))
  if (r %% 10 == 0) { fwrite(rbindlist(res), OUT); cat("draw", r, format(Sys.time()), "\n") } }
z <- rbindlist(res); fwrite(z, OUT)
print(z[, .(draws = .N, mean = round(mean(est), 4), lo = round(quantile(est, .025), 4), hi = round(quantile(est, .975), 4)), by = design])
