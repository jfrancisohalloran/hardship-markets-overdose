# How far the headline intervals of code/73 lean on single states.
#   1. The county Sun-Abraham x index Poisson (code/73's design 2 model, built by hand as in code/73_check.R), fill 5, rule half, with the never-treated
#      and the last-cohort controls: leave one state out across the 45 states; jackknife standard error beside the clustered one.
#   2. Design 1 relative gradient, Callaway-Sant'Anna not-yet-treated by hand: the overall change without the cells whose only controls are
#      the never-treated (t = 2020), and dropping each never-treated state in turn.
# Hidden counts (CDC WONDER cells of 1-9) are filled y = fill, as code/65 does. Outputs are coefficients only.
# Inputs: <data dir> counties.csv, panel_years.csv; <clock csv>; <check out dir> with chk_gradients.csv (from code/73_check.R).
# Outputs in <check out dir>: chk_jk_sa.csv, chk_d1_sd.csv.
# Rscript code/73_check_jk.R <data dir> <clock csv> <check out dir> [part: all | d1]
a <- commandArgs(TRUE); dd <- a[1]; out <- a[3]; part <- if (length(a) > 3) a[4] else "all"
suppressPackageStartupMessages({ library(data.table); library(fixest) })
setFixest_notes(FALSE); setFixest_nthreads(4); options(width = 200)
T0 <- 2010L; T1 <- 2020L; YRS <- T0:T1

# ---- part 2: design 1 relative gradient, CS not-yet by hand ------------------------------------------------------------------------------
GR <- fread(file.path(out, "chk_gradients.csv"), colClasses = list(character = "st"))
wmean <- function(v, w) sum(w * v) / sum(w)
cs_cells <- function(Y, G, ctrl) { yrs <- as.integer(colnames(Y)); C <- list()
  for (g in sort(unique(G[G > 0]))) { tr <- G == g; bc <- match(g - 1, yrs)
    for (t in yrs) { if (t < g) next
      cn <- if (ctrl == "never") G == 0 else (G == 0 | (G > max(t, g - 1) & G != g)); if (!any(cn)) next
      dY <- Y[, match(t, yrs)] - Y[, bc]; C[[length(C) + 1]] <- data.table(g = g, t = t, att = mean(dY[tr]) - mean(dY[cn]), pg = sum(tr), only_never = all(G[cn] == 0)) } }
  rbindlist(C) }
R2 <- list()
for (b in c(1, 3, 5, 9)) for (r in c("half", "any")) {
  S <- GR[fill == b, .(st, year, out = rel, g = if (r == "half") gh else ga)]; S <- S[!st %in% S[is.na(out), unique(st)]]
  W <- dcast(S, st ~ year, value.var = "out"); Y <- as.matrix(W[, -1]); G <- S[year == T0][match(W$st, st), g]
  C <- cs_cells(Y, G, "notyet")
  R2[[length(R2) + 1]] <- data.table(fill = b, rule = r, version = "all post cells", overall = C[, sum(pg * att) / sum(pg)], cells = nrow(C), share_weight_only_never = C[, sum(pg * only_never) / sum(pg)])
  R2[[length(R2) + 1]] <- data.table(fill = b, rule = r, version = "without cells whose only controls are never treated", overall = C[only_never == FALSE, sum(pg * att) / sum(pg)], cells = C[only_never == FALSE, .N], share_weight_only_never = 0)
  for (s in W$st[G == 0]) { k <- W$st != s; C2 <- cs_cells(Y[k, , drop = FALSE], G[k], "notyet")
    R2[[length(R2) + 1]] <- data.table(fill = b, rule = r, version = paste("drop never-treated state", s), overall = C2[, sum(pg * att) / sum(pg)], cells = nrow(C2), share_weight_only_never = C2[, sum(pg * only_never) / sum(pg)]) } }
R2 <- rbindlist(R2); fwrite(R2, file.path(out, "chk_d1_sd.csv")); print(R2[, lapply(.SD, function(x) if (is.numeric(x)) round(x, 4) else x)])
if (part == "d1") quit(save = "no")

# ---- part 1: leave one state out, county Sun-Abraham x index Poisson -----------------------------------------------------------------------
cc <- fread(file.path(dd, "counties.csv"), colClasses = list(character = c("fips", "st")))
p <- fread(file.path(dd, "panel_years.csv"), colClasses = list(character = "fips")); setnames(p, "t", "year")
hc <- fread(a[2]); hc[, st := sprintf("%02d", as.integer(st_fips))]
p <- merge(p, cc[, .(fips, st, distress, interstate, rx, urban, density, urbrur)], by = "fips"); p <- merge(p, hc[, .(st, harr = arr_p1_persist)], by = "st")
p[, g := as.integer(ceiling(harr - 0.5))][g > T1, g := 0L]
nc <- p[, .(n = uniqueN(fips)), by = st]; p <- p[st %in% nc[n >= 10, st]]
p[, y := ifelse(hidden == 1, 5, n)]
calc <- c(); for (v in c("distress", "interstate", "rx", "urban", "density")) for (yr in (T0 + 1):T1) { nm <- paste0("k_", v, "_", yr); p[, (nm) := get(v) * (year == yr)]; calc <- c(calc, nm) }
sa_pois <- function(q, ctl) { qq <- if (ctl > 0) q[year < ctl] else copy(q)
  qq[, key := fifelse(g %in% c(0L, ctl) | year - g == -1L, NA_character_, paste0(g, "_", year - g))]; keys <- sort(unique(na.omit(qq$key)))
  xd <- paste0("sd", seq_along(keys)); xi <- paste0("si", seq_along(keys))
  for (k in seq_along(keys)) { m1 <- as.numeric(!is.na(qq$key) & qq$key == keys[k]); set(qq, j = xd[k], value = m1 * qq$distress); set(qq, j = xi[k], value = m1 * qq$interstate) }
  cl <- calc[as.integer(sub(".*_", "", calc)) %in% unique(qq$year)]
  m <- fepois(as.formula(paste("y ~", paste(c(xd, xi, cl), collapse = " + "), "| fips + st^year + urbrur^year")), qq, offset = ~log(py), cluster = ~st)
  cf <- coef(m); V <- vcov(m); have <- xd[xd %in% names(cf)]; kk <- match(have, xd); ev <- as.integer(sub(".*_", "", keys[kk]))
  nall <- qq[!is.na(key), .N, by = key][match(keys[kk], key), N]; sel <- ev >= 0
  w <- setNames(rep(0, length(cf)), names(cf)); w[have[sel]] <- nall[sel] / sum(nall[sel]); c(b = sum(w * cf), se = sqrt(drop(t(w) %*% V %*% w))) }
sts <- sort(unique(p$st)); J <- list()
for (ctl in c(0L, 2020L)) { full <- sa_pois(p, ctl)
  J[[length(J) + 1]] <- data.table(ctrl = ctl, dropped = "none", b = full[["b"]], se_cluster = full[["se"]])
  for (s in sts) { x <- tryCatch(sa_pois(p[st != s], ctl), error = function(e) c(b = NA_real_, se = NA_real_))
    J[[length(J) + 1]] <- data.table(ctrl = ctl, dropped = s, b = x[["b"]], se_cluster = x[["se"]]) }
  cat("jackknife done, control", ctl, format(Sys.time(), "%H:%M:%S"), "\n"); flush.console() }
J <- rbindlist(J); fwrite(J, file.path(out, "chk_jk_sa.csv"))
for (ctl in c(0L, 2020L)) { x <- J[ctrl == ctl & dropped != "none" & !is.na(b), b]; G <- length(x); f <- J[ctrl == ctl & dropped == "none"]
  se_jk <- sqrt((G - 1) / G * sum((x - mean(x))^2))
  cat("control", ctl, ": full", round(f$b, 4), "clustered se", round(f$se_cluster, 4), "; jackknife se", round(se_jk, 4), "over", G, "states; leave-one-out range", round(min(x), 4), "to", round(max(x), 4),
      "; interval with the jackknife se", round(f$b - 1.96 * se_jk, 3), "to", round(f$b + 1.96 * se_jk, 3), "\n") }
print(J[order(ctrl, b)][, .SD[c(1:3, (.N - 2):.N)], by = ctrl])
