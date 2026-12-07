# One multilevel model across settings. Log death rate on within-parent distress, with a mean slope, a slope for each setting, and setting and parent intercepts.
# Poisson with an observation-level term and person-years, so zeros and small places are handled by the likelihood. Outcomes are each setting's own measure, so nothing here compares levels between settings. Europe's deaths are rates times population, rounded.
# Rscript code/40_multilevel_settings.R <units csv from 39_scale_ladder.py> <out csv>
a <- commandArgs(TRUE); suppressMessages(library(lme4))
u <- read.csv(a[1]); u <- u[is.finite(u$deaths) & is.finite(u$x) & u$py > 0, ]; u$obs <- factor(seq_len(nrow(u)))
fit <- function(d) glmer(deaths ~ x + (1 + x | setting) + (1 | setting:parent) + (1 | obs), data = d, family = poisson, offset = log(py), nAGQ = 0, control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, check.conv.singular = "ignore"))
one <- function(d, lab) { m <- fit(d); v <- as.data.frame(VarCorr(m)); sl <- v$sdcor[v$grp == "setting" & v$var1 == "x" & is.na(v$var2)]; b <- fixef(m)["x"]; se <- sqrt(vcov(m)["x", "x"]); re <- ranef(m)$setting; total <- b + re$x; stopifnot(length(total) == nrow(re))
  cat(lab, ": units", nrow(d), "settings", length(unique(d$setting)), "mean slope", round(b, 3), "SE", round(se, 3), "slope SD", round(sl, 3), "share of settings predicted negative", round(pnorm(-b / sl), 2), "prediction", round(exp(b - 1.96 * sqrt(sl^2 + se^2)), 2), round(exp(b + 1.96 * sqrt(sl^2 + se^2)), 2), "\n")
  data.frame(sample = lab, setting = rownames(re), slope = round(total, 3), rr = round(exp(total), 3), mean_slope = round(b, 3), se = round(se, 3), slope_sd = round(sl, 3)) }
r <- rbind(one(u, "all settings"), one(u[u$setting != "Canada", ], "without Canada"), one(u[!grepl("^US$", u$setting), ], "without the US"), one(u[grepl("^Europe", u$setting), ], "Europe only"))
write.csv(r, a[2], row.names = FALSE); print(r[r$sample == "all settings", c("setting", "rr")], row.names = FALSE)
