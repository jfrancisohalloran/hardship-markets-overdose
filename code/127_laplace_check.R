# Do the multilevel shares depend on lme4's faster setting? code/38 and code/118 find the
# coefficients together with the random effects (nAGQ = 0). With nAGQ = 1 lme4 maximizes the Laplace approximation over the coefficients as
# well, which is slower and closer to the likelihood. This script fits three models of code/38's seven windows both ways: window effects
# only (base), the controls (ctl), and the controls with economic distress (distress), with every hidden count at one value.
# It writes variances, the coefficient of economic distress and the log-likelihood; no death count leaves the fit.
#   Rscript 127_laplace_check.R fit <data dir with counties.csv and panel_windows.csv> <out dir> <base | ctl | distress> <1 | 5 | 9>
#   Rscript 127_laplace_check.R sum <out dir> <csv to write>
a <- commandArgs(TRUE)
if (a[1] == "sum") {
  f <- list.files(a[2], "^laplace_.*csv$", full.names = TRUE)
  r <- do.call(rbind, lapply(f, read.csv, check.names = FALSE))
  L <- c("st", "market", "fips"); D <- c("st:tf", "market:tf", "fips:tf")
  g <- function(h, n, s, k) sum(r$value[r$hidden == h & r$nagq == n & r$spec == s & r$term %in% k])
  o <- do.call(rbind, lapply(sort(unique(r$hidden)), function(h) do.call(rbind, lapply(0:1, function(n) data.frame(
    hidden = h, nagq = n, lasting = 100 * g(h, n, "base", L) / g(h, n, "base", c("time", L, D)),
    national = 100 * g(h, n, "base", "time") / g(h, n, "base", c("time", L, D)),
    departures = 100 * g(h, n, "base", D) / g(h, n, "base", c("time", L, D)),
    removed_by_controls = 100 * (1 - g(h, n, "ctl", L) / g(h, n, "base", L)),
    distress_of_what_is_left = 100 * (1 - g(h, n, "distress", L) / g(h, n, "ctl", L)),
    distress_of_all_lasting = 100 * (g(h, n, "ctl", L) - g(h, n, "distress", L)) / g(h, n, "base", L),
    distress_coefficient = g(h, n, "distress", "distress"))))))
  write.csv(o, a[3], row.names = FALSE); print(round(o, 3)); quit(save = "no")
}
suppressMessages(library(lme4))
dir <- a[2]; out <- a[3]; spec <- a[4]; b <- as.numeric(a[5])
cc <- read.csv(file.path(dir, "counties.csv"), colClasses = c(fips = "character"))
p <- read.csv(file.path(dir, "panel_windows.csv"), colClasses = c(fips = "character"))
p <- merge(p, cc, by = "fips"); p <- p[p$py > 0, ]; p$tf <- factor(p$t); p$y <- ifelse(p$hidden == 1, b, p$n)
re <- "(1 | st) + (1 | market) + (1 | fips) + (1 | st:tf) + (1 | market:tf) + (1 | fips:tf)"
ctl <- "age65 + nhw + lpop + lpop2 + urbrur + rx"
fx <- c(base = "tf", ctl = paste("tf +", ctl), distress = paste("tf +", ctl, "+ distress"))[[spec]]
rows <- function(m, n, mins) {
  v <- as.data.frame(VarCorr(m)); f <- fixef(m); tb <- c(0, f[grepl("^tf[0-9]+$", names(f))])
  s <- c(setNames(v$vcov, v$grp), time = var(tb), loglik = as.numeric(logLik(m)), minutes = mins)
  if ("distress" %in% names(f)) s <- c(s, distress = f[["distress"]], distress_se = sqrt(vcov(m)["distress", "distress"]))
  data.frame(spec = spec, hidden = b, nagq = n, term = names(s), value = as.numeric(s))
}
fm <- as.formula(paste("y ~", fx, "+", re))
t0 <- Sys.time()
m0 <- glmer(fm, data = p, family = poisson, offset = log(py), nAGQ = 0,
            control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, check.conv.singular = "ignore", check.rankX = "silent.drop.cols"))
r0 <- rows(m0, 0, as.numeric(difftime(Sys.time(), t0, units = "mins")))
write.csv(r0, file.path(out, sprintf("laplace_%s_%g_0.csv", spec, b)), row.names = FALSE); print(r0); flush.console()
t0 <- Sys.time()
m1 <- glmer(fm, data = p, family = poisson, offset = log(py), nAGQ = 1, start = list(theta = getME(m0, "theta"), fixef = fixef(m0)),
            control = glmerControl(optimizer = "bobyqa", calc.derivs = FALSE, check.conv.singular = "ignore", check.rankX = "silent.drop.cols",
                                   optCtrl = list(maxfun = 200000)))
r1 <- rows(m1, 1, as.numeric(difftime(Sys.time(), t0, units = "mins")))
write.csv(r1, file.path(out, sprintf("laplace_%s_%g_1.csv", spec, b)), row.names = FALSE); print(r1)
cat("optimizer message:", paste(unlist(m1@optinfo$conv$opt), collapse = " "), paste(m1@optinfo$message, collapse = " "), "\n")
