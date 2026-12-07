# Does hardship's share of the lasting differences
# between places, 5-12% in the main model of seven three-year windows (45% of county-windows hidden; Table 1 of the paper), hold on pulls
# pooled over eleven years, which hide far fewer counties (code/107: 27% in 1999-2009, 17% in 2010-2020)?
# The model sequence is code/38's: (1) period effects only; (2) + the controls age65, nhw, lpop, lpop2, urbrur, rx; (3) + economic distress.
# Random intercepts for state, drug market and county, and with two pulls each also by period, log person-years as offset, nAGQ = 0.
# Lasting = state + market + county. Reported, as in the paper: the controls' share removed (1 - L2/L1), hardship's share removed after
# the controls (1 - L3/L2), and hardship's share of all the lasting variance ((L2 - L3)/L1); with distress's coefficient. Hidden at 1, 3, 5, 9.
# Variance components and coefficients only.  
# Rscript code/108_pooled_hardship_share.R <counties.csv> <out csv> <label=pooled tsv> [<label=pooled tsv> ...]
a <- commandArgs(TRUE)
suppressMessages({library(lme4); library(data.table)})
cty <- fread(a[1], colClasses = list(character = "fips"))
cty[, `:=`(st = as.character(st), market = as.character(market))]
out <- a[2]; files <- a[-(1:2)]
rd <- function(p) { x <- fread(p, colClasses = "character")
  x[, .(fips, hidden = deaths == "Suppressed", n = suppressWarnings(as.numeric(deaths)), py = as.numeric(population))] }
ctl <- "age65 + nhw + lpop + lpop2 + urbrur + rx"
cl <- glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, check.conv.singular = "ignore", check.rankX = "silent.drop.cols")
lasting <- function(m) { v <- as.data.frame(VarCorr(m)); s <- setNames(v$vcov, v$grp); c(state = s[["st"]], market = s[["market"]], county = s[["fips"]]) }
pan <- list()
for (fl in files) { lab <- sub("=.*", "", fl); x <- merge(cty, rd(sub("^[^=]*=", "", fl)), by = "fips"); pan[[lab]] <- x[py > 0][, t := lab] }
sets <- c(lapply(names(pan), function(l) l), if (length(pan) >= 2) list(names(pan)))
res <- list()
for (s in sets) {
  x <- rbindlist(pan[s]); x[, tf := factor(t)]; two <- length(s) >= 2
  fe0 <- if (two) "tf" else "1"
  re <- if (two) "(1 | st) + (1 | market) + (1 | fips) + (1 | st:tf) + (1 | market:tf) + (1 | fips:tf)" else "(1 | st) + (1 | market) + (1 | fips)"
  for (b in c(1, 3, 5, 9)) {
    x[, y := ifelse(hidden, b, n)]
    f <- function(fx) glmer(as.formula(paste("y ~", fx, "+", re)), data = x, family = poisson, offset = log(py), nAGQ = 0, control = cl)
    m1 <- f(fe0); m2 <- f(paste(fe0, "+", ctl)); m3 <- f(paste(fe0, "+", ctl, "+ distress"))
    L <- rbind(lasting(m1), lasting(m2), lasting(m3)); T <- rowSums(L)
    res[[length(res) + 1]] <- data.table(pull = paste(s, collapse = " + "), fill = b, counties = uniqueN(x$fips), hidden_share = mean(x$hidden),
      lasting_base = T[1], lasting_ctl = T[2], lasting_distress = T[3], controls_removed = 1 - T[2] / T[1], distress_removed_after_controls = 1 - T[3] / T[2],
      distress_share_of_lasting = (T[2] - T[3]) / T[1], distress_b = fixef(m3)[["distress"]], distress_se = sqrt(vcov(m3)["distress", "distress"]),
      state_removed = 1 - L[3, "state"] / L[2, "state"], county_removed = 1 - L[3, "county"] / L[2, "county"])
    cat(paste(s, collapse = "+"), b, "done\n"); flush.console() } }
R <- rbindlist(res); fwrite(R, out)
print(R[, .(pull, fill, hidden = round(hidden_share, 3), ctl = round(controls_removed, 3), dist_after = round(distress_removed_after_controls, 3),
            dist_share = round(distress_share_of_lasting, 3), b = round(distress_b, 3))])
