# The split of lasting variance between states, drug markets and counties swings with the value given to hidden
# cells (Table S3: states 9-23%, counties 24-47%). A pull pooled over many years hides far fewer counties: 17% of counties in the
# 2010-2020 pool against 37-55% in the three-year windows. This fits the cross-classified Poisson model of code/38 (random intercepts for
# state, drug market and county, log person-years offset, nAGQ = 0) to each pooled pull given, with hidden counts at 1, 3, 5 and 9, and
# reports each level's share of the between-place variance. With two or more pools it also fits the model across them, with period
# effects and random period slopes by state, market and county, and reports the lasting split as code/38 does. The three-year windows
# 2011-2013 and 2017-2019 are fitted the same way as a contrast, since they hide more. Variance components only.  
# Rscript code/107_pooled_pull_variance.R <counties.csv> <out csv> <label=pooled tsv> [<label=pooled tsv> ...]
a <- commandArgs(TRUE)
suppressMessages({library(lme4); library(data.table)})
cty <- fread(a[1], colClasses = list(character = "fips"))[, .(fips, st = as.character(st), market = as.character(market))]
out <- a[2]; files <- a[-(1:2)]
rd <- function(p) { x <- fread(p, colClasses = "character"); x[, .(fips, hidden = deaths == "Suppressed", n = suppressWarnings(as.numeric(deaths)), py = as.numeric(population))] }
ctl <- glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE)
res <- list(); pan <- list()
for (fl in files) {
  lab <- sub("=.*", "", fl); x <- merge(cty, rd(sub("^[^=]*=", "", fl)), by = "fips"); x <- x[py > 0]
  pan[[lab]] <- x[, t := lab]
  for (b in c(1, 3, 5, 9)) {
    x[, y := ifelse(hidden, b, n)]
    m <- glmer(y ~ 1 + (1 | st) + (1 | market) + (1 | fips), data = x, family = poisson, offset = log(py), nAGQ = 0, control = ctl)
    v <- as.data.frame(VarCorr(m)); s <- setNames(v$vcov, v$grp)
    res[[length(res) + 1]] <- data.table(pull = lab, model = "one pull", fill = b, counties = nrow(x), hidden_share = mean(x$hidden),
                                         state = s[["st"]], market = s[["market"]], county = s[["fips"]]) } }
if (length(pan) >= 2) {
  x <- rbindlist(pan); x[, tf := factor(t)]
  for (b in c(1, 3, 5, 9)) {
    x[, y := ifelse(hidden, b, n)]
    m <- glmer(y ~ tf + (1 | st) + (1 | market) + (1 | fips) + (1 | st:tf) + (1 | market:tf) + (1 | fips:tf), data = x, family = poisson, offset = log(py), nAGQ = 0, control = ctl)
    v <- as.data.frame(VarCorr(m)); s <- setNames(v$vcov, v$grp)
    res[[length(res) + 1]] <- data.table(pull = paste(names(pan), collapse = " + "), model = "across pulls, lasting parts", fill = b, counties = uniqueN(x$fips),
                                         hidden_share = mean(x$hidden), state = s[["st"]], market = s[["market"]], county = s[["fips"]],
                                         state_by_period = s[["st:tf"]], market_by_period = s[["market:tf"]], county_by_period = s[["fips:tf"]]) } }
R <- rbindlist(res, fill = TRUE)
R[, between := state + market + county]
R[, `:=`(state_share = state / between, market_share = market / between, county_share = county / between)]
fwrite(R, out)
print(R[, .(pull, model, fill, hidden_share = round(hidden_share, 3), state_share = round(state_share, 3), market_share = round(market_share, 3), county_share = round(county_share, 3))])
