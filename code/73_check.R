# Recomputes code/73_staggered_gradient.R's headline numbers by other routes and compares
# them with its written outputs. Nothing here calls did, bacondecomp, didimputation, fixest::sunab or fixest's i(); estimators are coded by hand:
#   cohorts       from the clock's half-year date by stepping through the years (not ceiling/floor formulas)
#   anchor        the paper's county Poisson with explicit post x index columns and explicit year x covariate columns in place of year[...]
#   d1 gradients  weighted least squares by the covariance formula; Poisson slope by my own Newton iterations with step halving
#   d1 estimators TWFE by lm with dummies; Callaway-Sant'Anna ATT(g,t) as differences of means with did's control rules and aggregation;
#                 Sun-Abraham as 2x2 differences against the control cohort (exact in a balanced panel); Borusyak-Jaravel-Spiess by lm on
#                 untreated rows and imputation; Goodman-Bacon weights from the formulas in Goodman-Bacon (2021, Theorem 1);
#                 standard errors from a state bootstrap (999 draws; 199 for BJS and TWFE); HonestDiD bounds from the hand event study
#                 with the bootstrap covariance
#   d2            Callaway-Sant'Anna for the halves as weighted differences of means, the difference clustered by a state bootstrap (499);
#                 Sun-Abraham x index county Poisson with every cohort-by-event-time column built by hand, on the 45 states and on all 49
# Hidden counts (CDC WONDER cells of 1-9) are filled y = fill at 1, 3, 5, 9, as code/65 does. Outputs are coefficients only.
# Inputs: <data dir> counties.csv, panel_years.csv; <clock csv>; <paper csv> out_ref/county/index_2010_arrival_halfyear.csv;
#         <code/73 out dir> with a_*.csv; <check out dir>.
# Outputs in <check out dir>: chk_cohorts.csv, chk_anchor.csv, chk_gradients.csv, chk_d1.csv, chk_bacon.csv, chk_honest.csv, chk_d2_cs.csv,
#         chk_d2_sa.csv, and the comparisons cmp_*.csv.
# Rscript code/73_check.R <data dir> <clock csv> <paper csv> <code/73 out dir> <check out dir> [stage: all | d1 | d2]
a <- commandArgs(TRUE); dd <- a[1]; ao <- a[4]; out <- a[5]; stage <- if (length(a) > 5) a[6] else "all"
suppressPackageStartupMessages({ library(data.table); library(fixest); library(HonestDiD) })
setFixest_notes(FALSE); setFixest_nthreads(4); options(width = 220)
dir.create(out, showWarnings = FALSE, recursive = TRUE)
FILLS <- c(1, 3, 5, 9); T0 <- 2010L; T1 <- 2020L; YRS <- T0:T1; set.seed(73731)

# ---- data and cohorts -----------------------------------------------------------------------------------------------------------------------
cc <- fread(file.path(dd, "counties.csv"), colClasses = list(character = c("fips", "st")))
p <- fread(file.path(dd, "panel_years.csv"), colClasses = list(character = "fips")); setnames(p, "t", "year")
cat("panel rows", nrow(p), "; counties", uniqueN(p$fips), "; hidden rows", sum(p$hidden == 1), "; hidden rows with a non-zero n:", p[hidden == 1 & n != 0, .N],
    "; shown rows with n of 1 to 9 (should be 0):", p[hidden == 0 & n >= 1 & n <= 9, .N], "\n")
hc <- fread(a[2]); hc[, st := sprintf("%02d", as.integer(st_fips))]
p <- merge(p, cc[, .(fips, st, distress, interstate, rx, urban, density, urbrur, pop2000)], by = "fips")
p <- merge(p, hc[, .(st, state, harr = arr_p1_persist)], by = "st")
p[, post2 := pmin(pmax(year + 1 - harr, 0), 1)]
cat("largest gap between the panel's post and my own share from the clock:", max(abs(p$post - p$post2)), "\n")
firstyr <- function(h, strict, thr) { for (y in YRS) { s <- min(max(y + 1 - h, 0), 1); if (if (strict) s > thr else s >= thr) return(y) }; 0L }
co <- unique(p[, .(st, state, harr)]); co[, gh := sapply(harr, firstyr, strict = FALSE, thr = 0.5)][, ga := sapply(harr, firstyr, strict = TRUE, thr = 0)]
co <- merge(co, p[, .(nc = uniqueN(fips)), by = st], by = "st")
theirs <- fread(file.path(ao, "a_cohorts.csv"), colClasses = list(character = "st"))
cm <- merge(co, theirs, by = "st"); cat("cohorts: states", nrow(co), "; rule half disagreements", cm[gh != g_half, .N], "; rule any disagreements", cm[ga != g_any, .N],
  "; county count disagreements", cm[nc != ncounty, .N], "; never treated, half:", paste(co[gh == 0, state], collapse = " "), "; any:", paste(co[ga == 0, state], collapse = " "), "\n")
fwrite(co[order(harr)], file.path(out, "chk_cohorts.csv"))
p <- merge(p, co[, .(st, gh, ga, nc)], by = "st")
keep_st <- co[nc >= 10, st]; cat("states with ten or more counties:", length(keep_st), "; left out:", paste(co[nc < 10, state], collapse = " "), "\n")
fillv <- function(d, b) d[, y := ifelse(hidden == 1, b, n)]

# ---- anchor -----------------------------------------------------------------------------------------------------------------------------------
pap <- fread(a[3])[run == "half-year dates, net of calendar" & index == 2000 & term == "hardship", .(fill = bound, paper_b = b)]
calc <- c(); for (v in c("distress", "interstate", "rx", "urban", "density")) for (yr in (T0 + 1):T1) { nm <- paste0("k_", v, "_", yr); p[, (nm) := get(v) * (year == yr)]; calc <- c(calc, nm) }
p[, `:=`(Dh = as.numeric(gh > 0 & year >= gh), Da = as.numeric(ga > 0 & year >= ga))]
AN <- list()
if (stage %in% c("all", "anchor")) for (b in FILLS) { d <- copy(p); fillv(d, b)
  for (tv in c("post2", "Dh", "Da")) { d[, xd := get(tv) * distress][, xi := get(tv) * interstate]
    m <- fepois(as.formula(paste("y ~ xd + xi +", paste(calc, collapse = " + "), "| fips + st^year + urbrur^year")), d, offset = ~log(py), cluster = ~st)
    AN[[length(AN) + 1]] <- data.table(fill = b, treat = tv, b = coef(m)[["xd"]], se = se(m)[["xd"]], nobs = nobs(m)) } }
if (length(AN)) { AN <- merge(rbindlist(AN), pap, by = "fill"); fwrite(AN, file.path(out, "chk_anchor.csv"))
  ta <- fread(file.path(ao, "a_anchor.csv")); ta[, treat := fcase(grepl("^paper", model), "post2", grepl("rule half", model), "Dh", grepl("rule any", model), "Da")]
  ca <- merge(AN, ta[, .(fill, treat, b_theirs = b, se_theirs = se, nobs_theirs = nobs)], by = c("fill", "treat")); ca[, gap := b - b_theirs]
  fwrite(ca, file.path(out, "cmp_anchor.csv")); cat("\nANCHOR (mine against theirs and the paper's code/65 file)\n"); print(ca[, lapply(.SD, function(x) if (is.numeric(x)) signif(x, 5) else x)]) }

# ---- design 1 ---------------------------------------------------------------------------------------------------------------------------------
pois_slope <- function(y, x, off) {
  if (sum(y) == 0) return(NA_real_)
  ll <- function(bb) sum(y * (bb[1] + bb[2] * x + off) - exp(bb[1] + bb[2] * x + off))
  b <- c(log(sum(y) / sum(exp(off))), 0)
  for (it in 1:300) { mu <- exp(b[1] + b[2] * x + off); g <- c(sum(y - mu), sum(x * (y - mu)))
    H <- matrix(c(sum(mu), sum(x * mu), sum(x * mu), sum(x * x * mu)), 2); st <- tryCatch(solve(H, g), error = function(e) NULL); if (is.null(st)) return(NA_real_)
    l0 <- ll(b); s <- 1; repeat { nb <- b + s * st; if (ll(nb) >= l0 - 1e-12 || s < 1e-10) break; s <- s / 2 }
    b <- nb; if (max(abs(s * st)) < 1e-11) return(if (abs(b[2]) > 15) NA_real_ else b[2]) }
  NA_real_ }
wmean <- function(v, w) sum(w * v) / sum(w)
# Callaway-Sant'Anna by hand, universal base g-1; controls: never = G == 0; notyet = G == 0 or (G > max(t, g - 1) and G != g); aggregation as did:
# simple = cohort-weighted mean of post cells; dynamic e = cohort-weighted mean over cohorts; average = mean of dynamic e = 0..5
cs_hand <- function(Y, G, w, ctrl) { yrs <- as.integer(colnames(Y)); C <- list()
  for (g in sort(unique(G[G > 0 & w > 0]))) { tr <- G == g & w > 0; bc <- match(g - 1, yrs)
    for (t in yrs) { if (t == g - 1) next
      cn <- (if (ctrl == "never") G == 0 else (G == 0 | (G > max(t, g - 1) & G != g))) & w > 0; if (!any(cn)) next
      dY <- Y[, match(t, yrs)] - Y[, bc]; C[[length(C) + 1]] <- c(g, t, wmean(dY[tr], w[tr]) - wmean(dY[cn], w[cn]), sum(w[tr])) } }
  C <- as.data.table(do.call(rbind, C)); setnames(C, c("g", "t", "att", "pg")); C[, e := t - g]
  dy <- C[e >= -5 & e <= 5, .(att = sum(pg * att) / sum(pg)), keyby = e]
  c(overall = C[t >= g, sum(pg * att) / sum(pg)], avg05 = mean(dy[e >= 0, att]), setNames(dy$att, paste0("e=", dy$e))) }
# Sun-Abraham: 2x2 differences of each cohort against the control cohort(s), years before the last cohort when it is the control; cell-size weights
sa_hand <- function(Y, G, w, ctrl) { yrs <- as.integer(colnames(Y)); ky <- if (ctrl > 0) yrs[yrs < ctrl] else yrs; cn <- (G == 0 | G == ctrl) & w > 0; C <- list()
  for (g in sort(unique(G[G > 0 & G != ctrl & w > 0]))) { tr <- G == g & w > 0; bc <- match(g - 1, yrs)
    for (t in ky) { if (t == g - 1) next; dY <- Y[, match(t, yrs)] - Y[, bc]; C[[length(C) + 1]] <- c(g, t, wmean(dY[tr], w[tr]) - wmean(dY[cn], w[cn]), sum(w[tr])) } }
  C <- as.data.table(do.call(rbind, C)); setnames(C, c("g", "t", "att", "n")); C[, e := t - g]
  dy <- C[e >= -5 & e <= 5, .(att = sum(n * att) / sum(n)), keyby = e]
  c(overall = C[e >= 0, sum(n * att) / sum(n)], setNames(dy$att, paste0("e=", dy$e))) }
twfe_hand <- function(L, w) { L <- L[w[uid] > 0]; coef(lm(out ~ D + factor(uid) + factor(year), L, weights = w[L$uid]))[["D"]] }
bjs_hand <- function(L, w) { L <- L[w[uid] > 0]; L[, ww := w[uid]]
  m <- lm(out ~ factor(uid) + factor(year), L[D == 0], weights = ww); tr <- L[D == 1]
  pr <- tryCatch(predict(m, tr), error = function(e) NULL, warning = function(e) NULL); if (is.null(pr) || anyNA(pr)) return(NA_real_); wmean(tr$out - pr, tr$ww) }
# Goodman-Bacon (2021) Theorem 1 weights and 2x2 estimates, balanced panel, unweighted units, no always-treated
bacon_hand <- function(Y, G) { yrs <- as.integer(colnames(Y)); Tn <- length(yrs); N <- length(G); gs <- sort(unique(G[G > 0])); U <- G == 0
  Db <- function(g) mean(yrs >= g); nk <- function(g) sum(G == g) / N; mY <- function(g, sel) mean(Y[G == g, yrs %in% sel, drop = FALSE])
  R <- list()
  if (any(U)) { nU <- mean(U); for (k in gs) { pre <- yrs[yrs < k]; po <- yrs[yrs >= k]
    bt <- (mY(k, po) - mY(k, pre)) - (mean(Y[U, yrs %in% po]) - mean(Y[U, yrs %in% pre])); nkU <- nk(k) / (nk(k) + nU)
    R[[length(R) + 1]] <- data.table(type = "Treated vs Untreated", s = (nk(k) + nU)^2 * nkU * (1 - nkU) * Db(k) * (1 - Db(k)), est = bt) } }
  for (i in seq_along(gs)) for (j in seq_along(gs)) if (gs[i] < gs[j]) { k <- gs[i]; l <- gs[j]; Dk <- Db(k); Dl <- Db(l); nkl <- nk(k) / (nk(k) + nk(l))
    pre <- yrs[yrs < k]; mid <- yrs[yrs >= k & yrs < l]; po <- yrs[yrs >= l]
    bk <- (mY(k, mid) - mY(k, pre)) - (mY(l, mid) - mY(l, pre)); bl <- (mY(l, po) - mY(l, mid)) - (mY(k, po) - mY(k, mid))
    R[[length(R) + 1]] <- data.table(type = "Earlier vs Later Treated", s = ((nk(k) + nk(l)) * (1 - Dl))^2 * nkl * (1 - nkl) * (Dk - Dl) / (1 - Dl) * (1 - Dk) / (1 - Dl), est = bk)
    R[[length(R) + 1]] <- data.table(type = "Later vs Earlier Treated", s = ((nk(k) + nk(l)) * Dk)^2 * nkl * (1 - nkl) * (Dl / Dk) * (Dk - Dl) / Dk, est = bl) }
  R <- rbindlist(R); R[, s := s / sum(s)]; R }

if (stage %in% c("all", "d1")) {
q0 <- p[st %in% keep_st]; GR <- list()
for (b in FILLS) { q <- copy(q0); fillv(q, b); q[, rate := 1e5 * y / py]
  GR[[length(GR) + 1]] <- q[, { mx <- sum(py * distress) / sum(py); mr <- sum(py * rate) / sum(py)
    .(abs = sum(py * (distress - mx) * (rate - mr)) / sum(py * (distress - mx)^2), rel = pois_slope(y, distress, log(py)), gh = gh[1], ga = ga[1]) }, by = .(st, year)][, fill := b] }
GR <- rbindlist(GR); fwrite(GR, file.path(out, "chk_gradients.csv"))
tg <- fread(file.path(ao, "a_d1_gradients.csv"), colClasses = list(character = "st"))
cg <- merge(GR, tg[, .(st, year, fill, abs_t = abs, rel_t = rel)], by = c("st", "year", "fill"))
cat("\nGRADIENTS: state-years", nrow(GR), "(theirs", nrow(tg), "); largest abs gap", max(abs(cg$abs - cg$abs_t)), "; largest rel gap where both exist", max(abs(cg$rel - cg$rel_t), na.rm = TRUE),
    "; mine missing rel", cg[is.na(rel), .N], "(", paste(unique(cg[is.na(rel), paste(st, year, fill)]), collapse = ", "), "); theirs missing rel", cg[is.na(rel_t), .N],
    "(", paste(unique(cg[is.na(rel_t), paste(st, year, fill)]), collapse = ", "), ")\n")
print(cg[is.na(rel_t) | is.na(rel), .(st, year, fill, rel_mine = rel, rel_theirs = rel_t)])

D1 <- list(); BAC <- list(); HD <- list()
for (oc in c("abs", "rel")) for (b in FILLS) for (r in c("half", "any")) {
  S <- GR[fill == b, .(st, year, out = get(oc), g = if (r == "half") gh else ga)]
  dropst <- S[is.na(out), unique(st)]; S <- S[!st %in% dropst]; S[, uid := as.integer(factor(st))]; S[, D := as.numeric(g > 0 & year >= g)]
  W <- dcast(S, uid ~ year, value.var = "out"); Y <- as.matrix(W[, -1]); G <- S[year == T0][order(uid), g]; N <- nrow(Y); w1 <- rep(1, N)
  nnev <- sum(G == 0); ctl <- max(G)
  pt <- list(cs_ny = cs_hand(Y, G, w1, "notyet"), cs_nv = if (nnev > 0) cs_hand(Y, G, w1, "never") else NULL,
             sa_nv = if (nnev > 0) sa_hand(Y, G, w1, 0) else NULL, sa_lc = sa_hand(Y, G, w1, ctl))
  draws <- replicate(999, tabulate(sample(N, N, TRUE), N))
  for (nm in names(pt)) { if (is.null(pt[[nm]])) next
    f <- switch(nm, cs_ny = function(w) cs_hand(Y, G, w, "notyet"), cs_nv = function(w) cs_hand(Y, G, w, "never"), sa_nv = function(w) sa_hand(Y, G, w, 0), sa_lc = function(w) sa_hand(Y, G, w, ctl))
    bt <- t(apply(draws, 2, function(w) { x <- tryCatch(f(w), error = function(e) NULL); v <- setNames(rep(NA_real_, length(pt[[nm]])), names(pt[[nm]])); if (!is.null(x)) v[intersect(names(x), names(v))] <- x[intersect(names(x), names(v))]; v }))
    for (qn in names(pt[[nm]])) D1[[length(D1) + 1]] <- data.table(outcome = oc, fill = b, rule = r, n_states = N, n_never = nnev, est = nm, quantity = qn, b = pt[[nm]][[qn]],
      se_boot = sd(bt[, qn], na.rm = TRUE), lo_pct = quantile(bt[, qn], .025, na.rm = TRUE), hi_pct = quantile(bt[, qn], .975, na.rm = TRUE), boot_na = sum(is.na(bt[, qn])))
    if (nm == "cs_ny") {   # HonestDiD on the hand event study with the bootstrap covariance
      en <- paste0("e=", c(-5:-2, 0:5)); en <- en[en %in% names(pt[[nm]])]; bh <- pt[[nm]][en]; Bm <- bt[, en, drop = FALSE]; Bm <- Bm[complete.cases(Bm), , drop = FALSE]
      V <- cov(Bm); npre <- sum(grepl("=-", en)); npost <- length(en) - npre; lv <- rep(1 / npost, npost)
      hd <- tryCatch({ o <- constructOriginalCS(bh, V, npre, npost, l_vec = lv); h <- createSensitivityResults_relativeMagnitudes(bh, V, npre, npost, Mbarvec = c(0.25, 0.5, 1), l_vec = lv)
        rbind(data.table(Mbar = 0, lb = as.numeric(o$lb), ub = as.numeric(o$ub)), data.table(Mbar = h$Mbar, lb = as.numeric(h$lb), ub = as.numeric(h$ub))) }, error = function(e) NULL)
      if (!is.null(hd)) HD[[length(HD) + 1]] <- cbind(data.table(outcome = oc, fill = b, rule = r, boot_kept = nrow(Bm)), hd) } }
  L <- S[, .(uid, year, out, D)]
  for (nm in c("twfe", "bjs")) { f <- if (nm == "twfe") twfe_hand else bjs_hand; e0 <- f(L, w1); bt <- apply(draws[, 1:199], 2, function(w) f(L, w))
    D1[[length(D1) + 1]] <- data.table(outcome = oc, fill = b, rule = r, n_states = N, n_never = nnev, est = nm, quantity = "overall", b = e0, se_boot = sd(bt, na.rm = TRUE),
      lo_pct = quantile(bt, .025, na.rm = TRUE), hi_pct = quantile(bt, .975, na.rm = TRUE), boot_na = sum(is.na(bt))) }
  bc <- bacon_hand(Y, G); BAC[[length(BAC) + 1]] <- cbind(data.table(outcome = oc, fill = b, rule = r), bc[, .(weight = sum(s), avg_est = sum(s * est) / sum(s)), by = type],
    sum_all = sum(bc$s * bc$est), clean_only = bc[type != "Later vs Earlier Treated", sum(s * est) / sum(s)])
  cat("d1 check done", oc, b, r, format(Sys.time(), "%H:%M:%S"), "\n"); flush.console() }
D1 <- rbindlist(D1); fwrite(D1, file.path(out, "chk_d1.csv")); BAC <- rbindlist(BAC); fwrite(BAC, file.path(out, "chk_bacon.csv")); HD <- rbindlist(HD); fwrite(HD, file.path(out, "chk_honest.csv"))

# comparisons with code/73's design 1 file
E1 <- fread(file.path(ao, "a_d1_estimates.csv"))
E1[, est := fcase(estimator == "TWFE, binary post", "twfe", estimator == "Callaway-Sant'Anna (notyettreated)", "cs_ny", grepl("^Callaway-Sant'Anna \\(nevertreated", estimator), "cs_nv",
  grepl("^Sun-Abraham \\(control: never", estimator), "sa_nv", grepl("^Sun-Abraham \\(control: last", estimator), "sa_lc", estimator == "Borusyak-Jaravel-Spiess imputation", "bjs",
  grepl("^de Chaisemartin", estimator), "dcdh", default = NA_character_)]
E1[, quantity := fifelse(quantity == "average of e=0..5", "avg05", quantity)]
c1 <- merge(D1, E1[!is.na(est), .(outcome, fill, rule, est, quantity, b_theirs = b, se_theirs = se, lo_theirs = lo, hi_theirs = hi, n_states_t = n_states)], by = c("outcome", "fill", "rule", "est", "quantity"))
c1[, gap := b - b_theirs]; fwrite(c1, file.path(out, "cmp_d1.csv"))
dc <- merge(D1[est == "cs_ny", .(outcome, fill, rule, quantity, b)], E1[est == "dcdh", .(outcome, fill, rule, quantity, b_dcdh = b)], by = c("outcome", "fill", "rule", "quantity"))
cat("\nD1 point estimates: cells compared", nrow(c1), "; largest gap", max(abs(c1$gap), na.rm = TRUE), "; by estimator:\n"); print(c1[, .(cells = .N, max_gap = max(abs(gap), na.rm = TRUE)), by = est])
cat("their DID_l against my CS not-yet e=0..5: cells", nrow(dc), "largest gap", max(abs(dc$b - dc$b_dcdh)), "\n")
cat("\nD1 overall, relative and absolute, intervals: mine (bootstrap percentile) against theirs\n")
print(c1[quantity %in% c("overall", "avg05"), .(outcome, rule, est, quantity, fill, b = round(b, 4), mine = sprintf("[%.3f, %.3f]", lo_pct, hi_pct), theirs = sprintf("[%.3f, %.3f]", lo_theirs, hi_theirs),
  se_boot = round(se_boot, 4), se_theirs = round(se_theirs, 4), zero_in_mine = lo_pct < 0 & hi_pct > 0, zero_in_theirs = lo_theirs < 0 & hi_theirs > 0)][order(outcome, rule, est, quantity, fill)])
TB <- fread(file.path(ao, "a_d1_bacon.csv")); cb <- merge(BAC, TB[, .(outcome, fill, rule, type, weight_t = weight, avg_t = avg_est)], by = c("outcome", "fill", "rule", "type"))
twf <- c1[est == "twfe", .(outcome, fill, rule, twfe_mine = b)]; cb <- merge(cb, twf, by = c("outcome", "fill", "rule")); fwrite(cb, file.path(out, "cmp_bacon.csv"))
cat("\nBACON: largest weight gap", max(abs(cb$weight - cb$weight_t)), "; largest 2x2-average gap", max(abs(cb$avg_est - cb$avg_t)), "; largest gap of my weighted sum from my TWFE", max(abs(cb$sum_all - cb$twfe_mine)), "\n")
print(cb[rule == "half" & outcome == "rel", .(fill, type, weight = round(weight, 4), weight_t = round(weight_t, 4), avg = round(avg_est, 4), avg_t = round(avg_t, 4), clean_only = round(clean_only, 4))])
TH <- fread(file.path(ao, "a_d1_honestdid.csv")); ch <- merge(HD, TH[, .(outcome, fill, rule, Mbar, lb_t = lb, ub_t = ub)], by = c("outcome", "fill", "rule", "Mbar")); fwrite(ch, file.path(out, "cmp_honest.csv"))
cat("\nHONESTDID, relative outcome: mine (bootstrap V) against theirs (influence-function V)\n"); print(ch[outcome == "rel", lapply(.SD, function(x) if (is.numeric(x)) round(x, 3) else x)][order(rule, fill, Mbar)])
}

# ---- design 2 ---------------------------------------------------------------------------------------------------------------------------------
if (stage %in% c("all", "d2")) {
q0 <- p[st %in% keep_st]; q0[, hi := as.integer(distress > median(distress)), by = st]
c0 <- q0[year == T0]; dgap <- c0[hi == 1, sum(pop2000 * distress) / sum(pop2000)] - c0[hi == 0, sum(pop2000 * distress) / sum(pop2000)]
cat("\nD2: counties", nrow(c0), "; above the state median", sum(c0$hi), "; population-weighted index gap", dgap, "\n")
all_st <- sort(unique(c0$st)); D2 <- list()
for (b in FILLS) { q <- copy(q0); fillv(q, b); q[, rate := 1e5 * y / py]
  W <- dcast(q, fips ~ year, value.var = "rate"); Y <- as.matrix(W[, -1]); cinfo <- c0[match(W$fips, fips)]
  for (r in c("half", "any")) { G <- if (r == "half") cinfo$gh else cinfo$ga
    draws <- replicate(499, tabulate(sample(length(all_st), length(all_st), TRUE), length(all_st))); sidx <- match(cinfo$st, all_st)
    for (wn in c("pop2000", "none")) { if (r == "any" && wn == "none") next; bw <- if (wn == "none") rep(1, nrow(Y)) else cinfo$pop2000
      for (cg in c("notyet", "never")) { if (cg == "never" && sum(G[!duplicated(cinfo$st)] == 0) == 0) next
        f <- function(w) { H <- cs_hand(Y[cinfo$hi == 1, ], G[cinfo$hi == 1], w[cinfo$hi == 1], cg); L <- cs_hand(Y[cinfo$hi == 0, ], G[cinfo$hi == 0], w[cinfo$hi == 0], cg)
          k <- intersect(names(H), names(L)); list(H = H, L = L, Dd = H[k] - L[k]) }
        e0 <- tryCatch(f(bw), error = function(e) NULL); if (is.null(e0)) { cat("D2 failed", b, r, wn, cg, "\n"); next }
        bt <- lapply(seq_len(ncol(draws)), function(j) tryCatch(f(bw * draws[sidx, j]), error = function(e) NULL))
        for (pt in c("H", "L", "Dd")) for (qn in c("overall", "avg05", paste0("e=", c(-5:-2, 0:5)))) { if (!qn %in% names(e0[[pt]])) next
          v <- sapply(bt, function(x) if (is.null(x) || !qn %in% names(x[[pt]])) NA_real_ else x[[pt]][[qn]])
          D2[[length(D2) + 1]] <- data.table(fill = b, rule = r, weights = wn, ctrl = cg, part = pt, quantity = qn, b = e0[[pt]][[qn]], se_boot = sd(v, na.rm = TRUE),
            lo_pct = quantile(v, .025, na.rm = TRUE), hi_pct = quantile(v, .975, na.rm = TRUE), per_sd = if (pt == "Dd") e0[[pt]][[qn]] / dgap else NA_real_) } } }
    cat("d2 CS check done", b, r, format(Sys.time(), "%H:%M:%S"), "\n"); flush.console() } }
D2 <- rbindlist(D2); fwrite(D2, file.path(out, "chk_d2_cs.csv"))
E2 <- fread(file.path(ao, "a_d2_estimates.csv"))
E2c <- E2[grepl("^Callaway", estimator)][, `:=`(ctrl = fifelse(grepl("notyettreated", estimator), "notyet", "never"), part = fcase(grepl("^more", part), "H", grepl("^less", part), "L", grepl("^diff", part), "Dd"),
  quantity = fifelse(quantity == "average of e=0..5", "avg05", quantity))]
c2 <- merge(D2, E2c[, .(fill, rule, weights, ctrl, part, quantity, b_t = b, se_t = se, lo_t = lo, hi_t = hi, per_sd_t = per_sd)], by = c("fill", "rule", "weights", "ctrl", "part", "quantity"))
c2[, gap := b - b_t]; fwrite(c2, file.path(out, "cmp_d2_cs.csv"))
cat("\nD2 CS: cells", nrow(c2), "; largest point gap", max(abs(c2$gap)), "\n")
print(c2[part == "Dd" & quantity == "overall", .(fill, rule, weights, ctrl, b = round(b, 3), per_sd = round(per_sd, 3), per_sd_t = round(per_sd_t, 3), mine = sprintf("[%.3f, %.3f]", lo_pct, hi_pct),
  theirs = sprintf("[%.3f, %.3f]", lo_t, hi_t), se_boot = round(se_boot, 3), se_t = round(se_t, 3))][order(rule, weights, ctrl, fill)])

# Sun-Abraham x index, county Poisson, every cohort-by-event-time column built by hand; the 45 states of design 2, and all 49 states as the paper's model has
sa_pois <- function(q, ctl) { qq <- if (ctl > 0) q[year < ctl] else copy(q)
  qq[, key := fifelse(g %in% c(0L, ctl) | year - g == -1L, NA_character_, paste0(g, "_", year - g))]; keys <- sort(unique(na.omit(qq$key)))
  xd <- paste0("sd", seq_along(keys)); xi <- paste0("si", seq_along(keys))
  for (k in seq_along(keys)) { m1 <- as.numeric(!is.na(qq$key) & qq$key == keys[k]); set(qq, j = xd[k], value = m1 * qq$distress); set(qq, j = xi[k], value = m1 * qq$interstate) }
  cl <- calc[as.integer(sub(".*_", "", calc)) %in% unique(qq$year)]
  m <- fepois(as.formula(paste("y ~", paste(c(xd, xi, cl), collapse = " + "), "| fips + st^year + urbrur^year")), qq, offset = ~log(py), cluster = ~st)
  cf <- coef(m); V <- vcov(m); have <- xd[xd %in% names(cf)]; kk <- match(have, xd); ev <- as.integer(sub(".*_", "", keys[kk]))
  nall <- qq[!is.na(key), .N, by = key][match(keys[kk], key), N]; used <- qq[obs(m)][!is.na(key), .N, by = key][match(keys[kk], key), N]; used[is.na(used)] <- 0
  ag <- function(sel, wv) { w <- setNames(rep(0, length(cf)), names(cf)); w[have[sel]] <- wv[sel] / sum(wv[sel]); c(sum(w * cf), sqrt(drop(t(w) %*% V %*% w))) }
  R <- list(); for (wt in c("all rows", "rows used")) { wv <- if (wt == "all rows") nall else used
    x <- ag(ev >= 0, wv); R[[length(R) + 1]] <- data.table(cellw = wt, quantity = "overall", b = x[1], se = x[2])
    for (e in -5:5) if (any(ev == e)) { x <- ag(ev == e, wv); R[[length(R) + 1]] <- data.table(cellw = wt, quantity = paste0("e=", e), b = x[1], se = x[2]) } }
  cbind(rbindlist(R), cells = length(keys), cells_dropped = length(keys) - length(have), nobs = nobs(m)) }
SA <- list()
for (smp in c("45 states", "49 states")) for (b in FILLS) for (r in c("half", "any")) {
  q <- copy(if (smp == "45 states") q0 else p); fillv(q, b); q[, g := if (r == "half") gh else ga]; nnev <- uniqueN(q[g == 0, st])
  for (ctl in c(0L, max(q$g))) { if (ctl == 0 && nnev == 0) next
    SA[[length(SA) + 1]] <- cbind(data.table(sample = smp, fill = b, rule = r, ctrl = if (ctl == 0) "never" else "last", n_never = nnev), sa_pois(q, ctl)) }
  cat("SA Poisson check done", smp, b, r, format(Sys.time(), "%H:%M:%S"), "\n"); flush.console() }
SA <- rbindlist(SA); fwrite(SA, file.path(out, "chk_d2_sa.csv"))
E2s <- E2[grepl("^Sun-Abraham x index, county Poisson", estimator)][, ctrl := fifelse(grepl("control: never", estimator), "never", "last")]
c3 <- merge(SA[sample == "45 states" & cellw == "all rows"], E2s[, .(fill, rule, ctrl, quantity, b_t = b, se_t = se)], by = c("fill", "rule", "ctrl", "quantity")); c3[, gap := b - b_t]
fwrite(c3, file.path(out, "cmp_d2_sa.csv"))
cat("\nSA Poisson (45 states, all-row cell weights) against theirs: cells", nrow(c3), "; largest point gap", max(abs(c3$gap)), "; largest se gap", max(abs(c3$se - c3$se_t)), "\n")
print(dcast(SA[quantity == "overall"], rule + ctrl + n_never + sample + cellw ~ fill, value.var = "b", fun.aggregate = function(x) sprintf("%.3f", x[1])))
print(SA[quantity == "overall", .(sample, rule, ctrl, fill, cellw, b = round(b, 4), lo = round(b - 1.96 * se, 3), hi = round(b + 1.96 * se, 3), cells, cells_dropped, nobs)][order(rule, ctrl, sample, cellw, fill)])
print(SA[fill == 5 & rule == "half" & sample == "45 states" & cellw == "all rows", .(ctrl, quantity, b = round(b, 3), se = round(se, 3))])
}
cat("check done", format(Sys.time()), "\n")
