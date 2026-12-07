# Each drug market's own lasting effect and its average change
# by window, from code/38's model of seven windows, so a market-level measure can be set against them (code/102_heroin_prices_1987.py).
# Models: base (window effects only) and distress (code/38's controls and the economic distress index), hidden cells at 1, 5 and 9.
# Writes the market random effects only: market name, model, fill, effect and its conditional SD. No death count leaves the fit.
# Rscript 102_market_effects.R <data dir with counties.csv and panel_windows.csv> <csv to write>
a <- commandArgs(TRUE)
suppressMessages(library(lme4))
cc <- read.csv(file.path(a[1], "counties.csv"), colClasses = c(fips = "character"))
p <- read.csv(file.path(a[1], "panel_windows.csv"), colClasses = c(fips = "character"))
p <- merge(p, cc, by = "fips"); p <- p[p$py > 0, ]; p$tf <- factor(p$t)
re <- "(1 | st) + (1 | market) + (1 | fips) + (1 | st:tf) + (1 | market:tf) + (1 | fips:tf)"
ctl <- "age65 + nhw + lpop + lpop2 + urbrur + rx"
SPECS <- list(base = "tf", distress = paste("tf", ctl, "distress", sep = " + "))
fit1 <- function(fx, d) glmer(as.formula(paste("y ~", fx, "+", re)), data = d, family = poisson, offset = log(py), nAGQ = 0,
  control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, check.conv.singular = "ignore", check.rankX = "silent.drop.cols"))
rows <- list()
for (b in c(1, 5, 9)) for (sp in names(SPECS)) {
  d <- p; d$y <- ifelse(d$hidden == 1, b, d$n)
  m <- fit1(SPECS[[sp]], d)
  r <- ranef(m, condVar = TRUE)
  mk <- r$market; sd <- sqrt(attr(mk, "postVar")[1, 1, ])
  bw <- r$`market:tf`; key <- sub(":[0-9]+$", "", rownames(bw))
  chg <- tapply(bw[, 1], key, function(v) diff(range(v)))
  late <- tapply(seq_len(nrow(bw)), key, function(i) mean(bw[i, 1][grepl(":(2014|2017)$", rownames(bw)[i])]))
  rows[[length(rows) + 1]] <- data.frame(market = rownames(mk), model = sp, fill = b, lasting = mk[, 1], lasting_sd = sd,
    window_range = as.numeric(chg[rownames(mk)]), late_windows = as.numeric(late[rownames(mk)]))
  cat(sp, b, "fitted\n")
}
write.csv(do.call(rbind, rows), a[2], row.names = FALSE)
cat("all done\n")
