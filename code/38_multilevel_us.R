# Where does the variation in US overdose deaths live? Cross-classified Poisson models with county, state and drug-market levels, each also by period, plus the observation-level term county by period.
# It splits log-rate variance into national time, lasting place (county, state, market) and place by time (county, state and market by period), then asks which part each predictor removes.
# Suppressed cells are set to 1, 5 or 9, or imputed from a truncated Poisson given the fitted model. Fits use nAGQ = 0 for speed.
# Rscript code/38_multilevel_us.R <data dir> <task> <out dir>     task: panel:cell, for example windows:1 or years:imputed, or windows:1x9 for later deaths hidden at 1 and earlier deaths hidden at 9; placebo:<i>; boot:<i>; period; split
a <- commandArgs(TRUE); dir <- a[1]; task <- a[2]; out <- a[3]
suppressMessages(library(lme4))
cc <- read.csv(file.path(dir, "counties.csv"), colClasses = c(fips = "character"))
load_panel <- function(name) { p <- read.csv(file.path(dir, paste0("panel_", name, ".csv")), colClasses = c(fips = "character")); p <- merge(p, cc, by = "fips"); p <- p[p$py > 0, ]; p$tf <- factor(p$t); p }
re <- "(1 | st) + (1 | market) + (1 | fips) + (1 | st:tf) + (1 | market:tf) + (1 | fips:tf)"
ctl <- "age65 + nhw + lpop + lpop2 + urbrur + rx"
conn <- "interstate + mail_near"
SPECS <- list(windows = list(
  base = "tf", demog = paste("tf", "age65 + nhw + lpop + lpop2 + urbrur", sep = " + "), ctl = paste("tf", ctl, sep = " + "),
  distress = paste("tf", ctl, "distress", sep = " + "), connect = paste("tf", ctl, conn, sep = " + "), early = paste("tf", ctl, "EARLY", sep = " + "),
  all = paste("tf", ctl, "distress", conn, "EARLY", sep = " + "),
  ctl_t = paste("tf", ctl, "distress", conn, "EARLY", "tf:(age65 + nhw + lpop + rx)", sep = " + "),
  distress_t = paste("tf", ctl, "distress", conn, "EARLY", "tf:(age65 + nhw + lpop + rx)", "tf:distress", sep = " + "),
  connect_t = paste("tf", ctl, "distress", conn, "EARLY", "tf:(age65 + nhw + lpop + rx)", "tf:(interstate + mail_near)", sep = " + "),
  both_t = paste("tf", ctl, "distress", conn, "EARLY", "tf:(age65 + nhw + lpop + rx)", "tf:distress", "tf:(interstate + mail_near)", sep = " + ")),
 years = list(
  base = "tf", ctl = paste("tf", ctl, sep = " + "),
  main = paste("tf", ctl, "distress", conn, "EARLY", sep = " + "),
  post = paste("tf", ctl, "distress", conn, "EARLY", "post", sep = " + "),
  post_ctl = paste("tf", ctl, "distress", conn, "EARLY", "post", "post:(age65 + nhw + lpop + rx)", sep = " + "),
  post_distress = paste("tf", ctl, "distress", conn, "EARLY", "post", "post:(age65 + nhw + lpop + rx)", "post:distress", sep = " + "),
  post_connect = paste("tf", ctl, "distress", conn, "EARLY", "post", "post:(age65 + nhw + lpop + rx)", "post:(interstate + mail_near)", sep = " + "),
  post_both = paste("tf", ctl, "distress", conn, "EARLY", "post", "post:(age65 + nhw + lpop + rx)", "post:distress", "post:(interstate + mail_near)", sep = " + "),
  cal_both = paste("tf", ctl, "distress", conn, "EARLY", "tf:(age65 + nhw + lpop + rx + distress + interstate + mail_near)", "post", "post:(age65 + nhw + lpop + rx)", "post:distress", "post:(interstate + mail_near)", sep = " + ")))
fit1 <- function(fx, d, re_ = re) glmer(as.formula(paste("y ~", fx, "+", re_)), data = d, family = poisson, offset = log(py), nAGQ = 0, control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, check.conv.singular = "ignore", check.rankX = "silent.drop.cols"))
comps <- function(m, d) { v <- as.data.frame(VarCorr(m)); s <- setNames(v$vcov, v$grp); b <- fixef(m); tb <- c(0, b[grepl("^tf[0-9]+$", names(b))]); X <- getME(m, "X"); keep <- !grepl("^tf[0-9]+$|^\\(Intercept\\)$", colnames(X)); fp <- if (any(keep)) drop(X[, keep, drop = FALSE] %*% b[keep]) else rep(0, nrow(X))
  list(v = c(time = var(tb), s[c("st", "market", "fips", "st:tf", "market:tf", "fips:tf")], fixed_other = var(fp)), b = b, se = sqrt(diag(as.matrix(vcov(m))))) }
impute <- function(m, d, g) { mu <- predict(m, type = "response"); h <- which(d$hidden == 1); pr <- sapply(1:9, function(k) dpois(k, mu[h])); pr <- pr / rowSums(pr); pr[!is.finite(pr)] <- 1 / 9; u <- g(length(h)); d$y[h] <- 1 + rowSums(u > t(apply(pr, 1, cumsum))); d }
run <- function(panel, cell) { d <- load_panel(panel); cross <- grepl("x", cell); parts <- strsplit(cell, "x")[[1]]; bd <- if (cell == "imputed") 5 else as.numeric(parts[1]); hb <- if (cross) as.numeric(parts[2]) else bd; d$EARLY <- if (hb >= 9) d$early_z9 else if (hb <= 1) d$early_z1 else (d$early_z1 + d$early_z9) / 2; d$y <- ifelse(d$hidden == 1, bd, d$n); res <- list()
  for (sp in names(SPECS[[panel]])) { t0 <- Sys.time(); fx <- SPECS[[panel]][[sp]]; m <- fit1(fx, d); dd <- d
    if (cell == "imputed") { draws <- list(); for (ch in 1:2) { set.seed(20261108 + ch); dd <- d; mm <- m; for (it in 1:3) { dd <- impute(mm, dd, runif); mm <- fit1(fx, dd) }; draws[[ch]] <- comps(mm, dd) }; cp <- list(v = rowMeans(sapply(draws, `[[`, "v")), b = rowMeans(sapply(draws, `[[`, "b")), se = rowMeans(sapply(draws, `[[`, "se"))) } else cp <- comps(m, d)
    res[[sp]] <- cp; cat(panel, cell, sp, "minutes", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "shares", round(100 * cp$v[1:7] / sum(cp$v[1:7]), 1), "\n"); flush.console() }
  saveRDS(res, file.path(out, paste0("fit_", panel, "_", cell, ".rds"))) }
placebo <- function(i) { d <- load_panel("windows"); d$y <- ifelse(d$hidden == 1, 5, d$n); d$market <- factor(d[[paste0("placebo", i)]]); m <- fit1("tf", d); saveRDS(comps(m, d)$v, file.path(out, paste0("placebo_", i, ".rds"))) }
boot <- function(i) { d <- load_panel("windows"); set.seed(20261200 + i); s <- unique(d$st); take <- sample(s, length(s), TRUE); d <- do.call(rbind, lapply(seq_along(take), function(j) { x <- d[d$st == take[j], ]; x$st <- paste0(take[j], "_", j); x$fips <- paste0(x$fips, "_", j); x })); d$EARLY <- (d$early_z1 + d$early_z9) / 2; d$y <- ifelse(d$hidden == 1, 5, d$n); o <- list(); for (sp in c("base", "ctl", "distress", "connect", "early", "all", "ctl_t", "distress_t", "connect_t", "both_t")) o[[sp]] <- comps(fit1(SPECS$windows[[sp]], d), d)$v; saveRDS(o, file.path(out, paste0("boot_", i, ".rds"))) }
period <- function() { d <- load_panel("windows"); d$EARLY <- (d$early_z1 + d$early_z9) / 2; o <- list(); for (b in c(1, 5, 9)) for (w in sort(unique(d$t))) { k <- d[d$t == w, ]; k$y <- ifelse(k$hidden == 1, b, k$n); m0 <- glmer(y ~ 1 + (1 | st) + (1 | market) + (1 | fips), data = k, family = poisson, offset = log(py), nAGQ = 0, control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE)); m1 <- update(m0, . ~ . + age65 + nhw + lpop + lpop2 + urbrur + rx + distress); v0 <- as.data.frame(VarCorr(m0)); v1 <- as.data.frame(VarCorr(m1)); o[[length(o) + 1]] <- data.frame(bound = b, window = w, level = v0$grp, var_base = v0$vcov, var_with_distress = v1$vcov[match(v0$grp, v1$grp)], distress = fixef(m1)["distress"], se = sqrt(vcov(m1)["distress", "distress"])) }; write.csv(do.call(rbind, o), file.path(out, "by_period.csv"), row.names = FALSE) }
# At which level does distress act? County distress split into its gap from the zone, the zone's gap from the state, and the state's mean, in the county index's own units so the three compare.
split_levels <- function() { o <- list(); wm <- function(x, w, g) ave(x * w, g, FUN = sum) / ave(w, g, FUN = sum)
  for (pn in c("windows", "years")) for (b in c(1, 5, 9)) for (era in c("all", "late")) for (ct in c("none", "ctl")) { d <- load_panel(pn); if (era == "late") d <- if (pn == "windows") d[d$t >= 2014, ] else d[d$post == 1, ]; d$tf <- droplevels(factor(d$t)); d$y <- ifelse(d$hidden == 1, b, d$n)
    zm <- wm(d$distress, d$pop2000, d$zone); sm <- wm(d$distress, d$pop2000, d$st); d$d_county <- d$distress - zm; d$d_zone <- zm - sm; d$d_state <- sm
    fx <- paste("y ~ tf + d_county + d_zone + d_state", if (ct == "ctl") paste("+", ctl) else "", "+ (1 | st) + (1 | market) + (1 | zone) + (1 | fips) + (1 | st:tf) + (1 | fips:tf)")
    m <- glmer(as.formula(fx), data = d, family = poisson, offset = log(py), nAGQ = 0, control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, check.conv.singular = "ignore", check.rankX = "silent.drop.cols")); k <- c("d_county", "d_zone", "d_state"); cat(pn, b, era, ct, round(fixef(m)[k], 3), "\n"); flush.console()
    o[[length(o) + 1]] <- data.frame(panel = pn, bound = b, era, controls = ct, term = k, b = fixef(m)[k], se = sqrt(diag(as.matrix(vcov(m))))[k]) }
  write.csv(do.call(rbind, o), file.path(out, "split_levels.csv"), row.names = FALSE) }
p <- strsplit(task, ":")[[1]]
if (p[1] == "placebo") placebo(as.integer(p[2])) else if (p[1] == "boot") boot(as.integer(p[2])) else if (p[1] == "period") period() else if (p[1] == "split") split_levels() else run(p[1], p[2])
