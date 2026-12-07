# The economic distress gradient within each state
# taken one state at a time, to show how far "gradients agree within markets" holds beyond the pooled average.
#
# 
# Expected:
#   S1  all overdoses, 1999-2019: the slope is positive in at least 35 of the 45 states with ten or more counties, median .15 to .25;
#   S2  synthetic opioids, 2014-2020: more scattered, positive in about 25 to 35 states, with negative slopes in states where fentanyl
#       concentrated in large cities;
#   S3  the spread between states' true slopes (tau, after taking out sampling error) is smaller than the median slope for all overdoses.
# Reading: "gradients agree within markets" is supported if S1 holds and the share of states below zero is under a fifth.
#
# Data: the paper's county panels, hidden counts of 1-9 set to 1, 5 and 9. Models, one per outcome and fill, all states together:
# Poisson, log person-years offset, state-by-period effects, the index interacted with state; then with the paper's controls by period,
# common across states, and urban class by period. Errors clustered by county (a state is one cluster of its own slope). States with fewer
# than ten counties are in the model and left out of the summary. Tau is DerSimonian and Laird's between-state SD. Coefficients only.
# Rscript code/85_state_slopes.R data/strengthen out_ref/strengthen
a <- commandArgs(TRUE); suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); options(width = 200)
co <- fread(file.path(a[1], "counties.csv"), colClasses = list(character = c("fips", "st")))
hc <- fread(file.path(a[1], "analogue_state_timing.csv"))[, .(st = sprintf("%02d", st_fips), state)]
pw <- fread(file.path(a[1], "panel_windows.csv"), colClasses = list(character = "fips"))[, .(fips, t, n = as.numeric(n), hidden, py)]
py <- fread(file.path(a[1], "panel_years.csv"), colClasses = list(character = "fips"))[t >= 2014, .(fips, t, n = as.numeric(n), hidden, py)]
nst <- co[, .(nc = .N), by = st]; big <- nst[nc >= 10, st]
out <- list(); sm <- list()
for (oc in c("all overdoses, 1999-2019", "synthetic opioids, 2014-2020")) for (b in c(1, 5, 9)) for (ctl in c("none", "controls")) {
  x <- merge((if (oc == "all overdoses, 1999-2019") pw else py)[py > 0], co, by = "fips"); x[, y := fifelse(hidden == 1, b, n)]
  f <- if (ctl == "none") y ~ i(st, distress) | st^t else
    y ~ i(st, distress) + i(t, age65) + i(t, nhw) + i(t, lpop) + i(t, lpop2) + i(t, rx) | st^t + urbrur^t
  m <- fepois(f, x, offset = ~log(py), cluster = ~fips)
  k <- grep("^st::.*:distress$", names(coef(m)), value = TRUE)
  r <- data.table(outcome = oc, fill = b, model = ctl, st = sub("st::([0-9]+):distress", "\\1", k), b = coef(m)[k], se = se(m)[k])
  r <- merge(merge(r, hc, by = "st"), nst, by = "st"); r[, `:=`(lo = b - 1.96 * se, hi = b + 1.96 * se)]
  out[[length(out) + 1]] <- r
  z <- r[st %in% big & is.finite(se) & se > 0]; wt <- 1 / z$se^2; mu <- sum(wt * z$b) / sum(wt); Q <- sum(wt * (z$b - mu)^2)
  tau2 <- max(0, (Q - (nrow(z) - 1)) / (sum(wt) - sum(wt^2) / sum(wt))); wr <- 1 / (z$se^2 + tau2); mur <- sum(wr * z$b) / sum(wr)
  sm[[length(sm) + 1]] <- data.table(outcome = oc, fill = b, model = ctl, states = nrow(z), positive = sum(z$b > 0), clearly_positive = sum(z$lo > 0),
    clearly_negative = sum(z$hi < 0), median = median(z$b), q25 = quantile(z$b, .25), q75 = quantile(z$b, .75), min = min(z$b), max = max(z$b),
    re_mean = mur, tau = sqrt(tau2), share_true_below_zero = pnorm(0, mur, sqrt(tau2)),
    lowest = paste(z[order(b)][1:5, state], collapse = " "), highest = paste(z[order(-b)][1:5, state], collapse = " ")) }
r <- rbindlist(out); s <- rbindlist(sm)
fwrite(r, file.path(a[2], "i_state_slopes.csv")); fwrite(s, file.path(a[2], "i_state_slopes_summary.csv"))
print(s[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)])
# figure, greyscale: the states' slopes with controls, hidden at 5, sorted, both outcomes
pdf(file.path(a[2], "i_state_slopes.pdf"), width = 6.5, height = 3.6, family = "Helvetica"); par(mfrow = c(1, 2), mar = c(4, 4.2, 1.6, 0.6), las = 1, cex = 0.8)
for (oc in unique(r$outcome)) { z <- r[outcome == oc & fill == 5 & model == "controls" & st %in% big][order(b)]
  plot(NA, xlim = c(1, nrow(z)), ylim = range(c(z$lo, z$hi)), xlab = "States, ordered by slope", ylab = "Log rate per SD of economic distress", main = "", xaxt = "n")
  mtext(sub(",.*", "", oc), side = 3, line = 0.3, cex = 0.8, adj = 0); abline(h = 0, col = "grey60")
  segments(seq_len(nrow(z)), z$lo, seq_len(nrow(z)), z$hi, col = "grey50"); points(seq_len(nrow(z)), z$b, pch = 16, cex = 0.6) }
invisible(dev.off())
