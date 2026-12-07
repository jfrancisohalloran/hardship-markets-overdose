# A placebo outcome for the county connectedness test (code/93, code/94), on the
# caution that ties can sort any outcome through reporting or shared regional conditions rather than drug supply. If regions drawn from social ties carry drug supply, they should sort overdose deaths more
# than alcohol-induced deaths and suicides, which the drug supply does not drive; if they sort all three alike, they mark regional
# mortality or reporting.
# For each outcome, county deaths pooled over 2010-2020 by underlying cause (CDC WONDER, the pulls of 2026-11-02, hidden cells at
# 1, 5 or 9), a cross-sectional Poisson model with random intercepts for state, region and county (the county term absorbs
# overdispersion) is fitted with each map as the region: the 22 heroin markets, the connectedness maps of 10, 22 and 50 regions and
# the 200 placebo maps of code/81. The statistic is the regional variance and its rank among the outcome's own 200 placebo maps.
# Rscript 95_sci_placebo_outcomes.R <counties.csv with placebo0-199> <sci_regions.csv> <dir with ucd_*_2010_2020_county.tsv> <csv to write>
suppressMessages({ library(lme4); library(parallel) })
a <- commandArgs(TRUE)
cc <- read.csv(a[1], colClasses = c(fips = "character")); sr <- read.csv(a[2], colClasses = c(fips = "character"))
sr$fips <- formatC(as.integer(sr$fips), width = 5, flag = "0"); cc <- merge(cc, sr, by = "fips"); stopifnot(nrow(cc) == 3055)
maps <- c("market", "sci10", "sci22", "sci50", paste0("placebo", 0:199)); stopifnot(all(maps %in% names(cc)))
cores <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "4"))
ctrl <- glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, check.conv.singular = "ignore")
res <- list()
for (oc in c("od", "alcohol", "suicide")) {
  w <- read.delim(file.path(a[3], sprintf("ucd_%s_2010_2020_county.tsv", oc)), colClasses = c(fips = "character", deaths = "character"))
  w <- w[w$deaths != "Missing", ]; w$hidden <- w$deaths == "Suppressed"; w$n <- suppressWarnings(as.numeric(w$deaths)); w$py <- as.numeric(w$population)
  d0 <- merge(cc, w[, c("fips", "hidden", "n", "py")], by = "fips"); d0 <- d0[d0$py > 0, ]
  cat(oc, ": counties", nrow(d0), "; hidden", sum(d0$hidden), "\n")
  for (b in c(1, 5, 9)) {
    d0$y <- ifelse(d0$hidden, b, d0$n)
    r <- mclapply(maps, function(mp) { d <- d0; d$region <- factor(d[[mp]])
      m <- tryCatch(glmer(y ~ 1 + (1 | st) + (1 | region) + (1 | fips), data = d, family = poisson, offset = log(py), nAGQ = 0, control = ctrl), error = function(e) NULL)
      if (is.null(m)) return(NULL); v <- as.data.frame(VarCorr(m)); s <- setNames(v$vcov, v$grp)
      data.frame(outcome = oc, hidden = b, map = mp, region = s[["region"]], state = s[["st"]], county = s[["fips"]]) }, mc.cores = cores)
    res[[length(res) + 1]] <- do.call(rbind, r) } }
r <- do.call(rbind, res); write.csv(r, sub("\\.csv$", "_fits.csv", a[4]), row.names = FALSE)
s <- do.call(rbind, lapply(split(r, list(r$outcome, r$hidden), drop = TRUE), function(g) { P <- g$region[grepl("^placebo", g$map)]
  k <- g[!grepl("^placebo", g$map), ]; k$placebos <- length(P); k$placebos_below <- sapply(k$region, function(x) mean(P < x))
  k$placebo_median <- median(P); k$region_share <- k$region / (k$region + k$state + k$county); k }))
write.csv(s, a[4], row.names = FALSE); print(s[order(s$hidden, s$outcome, s$map), ], digits = 3)
