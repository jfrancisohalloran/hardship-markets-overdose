# Does the economic distress gradient of synthetic-opioid deaths
# change when fentanyl arrives in a state, once the estimator stops using already-treated states as controls?
#   anchor  the paper's county two-way fixed-effects change (code/65, "half-year dates, net of calendar"; Fig. 2's "County effects") refitted on
#           the half-year years panel, then the same model with a binary post-arrival indicator, and its event study.
#   d1      state-year gradient: for each state with at least ten counties and each year, the population-weighted slope of the county rate per
#           100,000 on the index (absolute) and the Poisson slope of deaths on the index with a log person-years offset (relative, log points per
#           SD, the paper's scale). Estimators: two-way fixed effects, the Goodman-Bacon decomposition, Callaway and Sant'Anna (not-yet-treated
#           and never-treated controls), Sun and Abraham (interacted regression), de Chaisemartin and D'Haultfoeuille DID_l by hand
#           (DIDmultiplegtDYN would not install from CRAN on this Mac: its dependency nloptr failed to compile), Borusyak, Jaravel and Spiess
#           imputation, and Rambachan and Roth bounds on the Callaway-Sant'Anna event study.
#   d2      county level: Callaway-Sant'Anna on the county rate per 100,000, separately for counties above and below their state's median index,
#           and the difference, clustered by state through the influence functions (multiplier bootstrap); Sun and Abraham with an index
#           interaction, as a linear rate model and as the paper's Poisson model with its fixed effects and calendar slopes.
# Hidden counts (CDC WONDER cells of 1-9) are filled as code/65 fills them, y = fill where hidden, at 1, 3, 5 and 9. Nothing written out is a count.
# Treatment cohort: the half-year arrival date (arr_p1_persist) gives a share of the year after arrival, post = min(max(year + 1 - date, 0), 1).
#   rule "half": the first year at least half after arrival, ceiling(date - 0.5); rule "any": the first year with any time after it, floor(date).
#   A cohort after 2020 is never treated within the 2010-2020 panel (six states under "half", South Dakota alone under "any"). Under "half" the base
#   year g - 1 of a state dated Y.75 already has a quarter of a year after arrival; under "any" the base year is clean but the first treated year
#   is partly exposed. Sun and Abraham are run with the never-treated as control and with the last cohort (2020, the never-treated beside it).
# Inputs: <data dir> with counties.csv and panel_years.csv;
#         <clock csv> analogue_state_timing.csv; <paper csv> out_ref/county/index_2010_arrival_halfyear.csv (code/65's output, for the anchor).
# Outputs in <out dir>: a_anchor.csv, a_anchor_es.csv, a_d1_gradients.csv, a_d1_estimates.csv, a_d1_bacon.csv, a_d1_honestdid.csv,
#         a_d2_estimates.csv, a_summary.csv, a_cohorts.csv.
# Rscript code/73_staggered_gradient.R <data dir> <clock csv> <paper csv> <out dir> [stage: all | anchor | d2 (reuses a_d1_estimates.csv)]
a <- commandArgs(TRUE); dd <- a[1]; out <- a[4]; stage <- if (length(a) > 4) a[5] else "all"
suppressPackageStartupMessages({ library(data.table); library(fixest); library(did); library(bacondecomp); library(HonestDiD); library(didimputation) })
setFixest_notes(FALSE); setFixest_nthreads(4); options(width = 200, datatable.print.nrows = 400)
dir.create(out, showWarnings = FALSE, recursive = TRUE)
FILLS <- c(1, 3, 5, 9); RULES <- c("half", "any"); T0 <- 2010; T1 <- 2020

# ---- data -------------------------------------------------------------------------------------------------------------------------------------
cc <- fread(file.path(dd, "counties.csv"), colClasses = list(character = c("fips", "st")))
p <- fread(file.path(dd, "panel_years.csv"), colClasses = list(character = "fips")); setnames(p, "t", "year")
p <- merge(p, cc[, .(fips, st, distress, interstate, rx, urban, density, urbrur, pop2000)], by = "fips")
cat("panel rows", nrow(p), "; rows with zero person-years dropped", p[py <= 0, .N], "\n"); p <- p[py > 0]
hc <- fread(a[2])[, .(st = sprintf("%02d", st_fips), state, harr = arr_p1_persist)]
p <- merge(p, hc, by = "st"); stopifnot(!anyNA(p$harr))
cat("largest gap between the panel's post and the clock's share:", max(abs(p$post - pmin(pmax(p$year + 1 - p$harr, 0), 1))), "\n")
stopifnot(max(abs(p$post - pmin(pmax(p$year + 1 - p$harr, 0), 1))) < 1e-9)
p[, g_half := as.integer(ceiling(harr - 0.5))][, g_any := as.integer(floor(harr))]
for (r in RULES) { g <- paste0("g_", r); p[get(g) > T1, (g) := 0L] }      # 0 = never treated within the panel
p[, cid := as.integer(factor(fips))][, sti := as.integer(factor(st))]
nst <- p[, .(nc = uniqueN(fips)), by = st]; keep_st <- nst[nc >= 10, st]
cat("counties", uniqueN(p$fips), "states", uniqueN(p$st), "; states with at least ten counties", length(keep_st), "; left out:",
    paste(hc[st %in% nst[nc < 10, st], state], collapse = " "), "\n")
cat("balanced panel:", all(p[, .N, by = fips]$N == 11), "; hidden share", round(mean(p$hidden), 3), "; missing covariates",
    p[, sum(!complete.cases(.SD)), .SDcols = c("distress", "interstate", "rx", "urban", "density", "urbrur")], "\n")
co <- unique(p[, .(st, state, harr, g_half, g_any, ncounty = uniqueN(fips)), by = st][, -1])
co[, in_d1 := st %in% keep_st]; fwrite(co[order(harr)], file.path(out, "a_cohorts.csv"))
print(co[, .(states = .N, states_10plus = sum(in_d1)), by = .(g_half)][order(g_half)])
print(co[, .(states = .N, states_10plus = sum(in_d1)), by = .(g_any)][order(g_any)])
fill <- function(d, b) { d[, y := fifelse(hidden == 1, as.numeric(b), as.numeric(n))]; d }
row <- function(...) data.table(...)
tab <- function(m, pat) { s <- coeftable(m); s <- s[grepl(pat, rownames(s)), , drop = FALSE]; data.table(term = rownames(s), b = s[, 1], se = s[, 2], p = s[, 4]) }

# ---- anchor: the paper's two-way fixed-effects change ----------------------------------------------------------------------------------------
cal <- "| fips + st^year + urbrur^year + year[distress, interstate, rx, urban, density]"
pap <- fread(a[3])[run == "half-year dates, net of calendar" & index == 2000 & term == "hardship", .(fill = bound, paper_b = b, paper_se = se)]
anc <- list(); aes <- list()
for (b in FILLS) { d <- fill(copy(p), b)
  m <- fepois(as.formula(paste("y ~ post:distress + post:interstate", cal)), d, offset = ~log(py), cluster = ~st)
  anc[[length(anc) + 1]] <- cbind(row(fill = b, model = "paper: post share, county Poisson, net of calendar"), tab(m, "distress"), nobs = nobs(m))
  for (r in RULES) { d[, D := as.numeric(get(paste0("g_", r)) > 0 & year >= get(paste0("g_", r)))]
    m <- fepois(as.formula(paste("y ~ D:distress + D:interstate", cal)), d, offset = ~log(py), cluster = ~st)
    anc[[length(anc) + 1]] <- cbind(row(fill = b, model = paste0("binary post (rule ", r, "), county Poisson, net of calendar")), tab(m, "distress"), nobs = nobs(m))
    g <- d[[paste0("g_", r)]]; d[, eb := fifelse(g == 0, -1000L, pmin(pmax(year - g, -5L), 5L))]
    m <- fepois(as.formula(paste("y ~ i(eb, distress, ref = c(-1, -1000)) + i(eb, interstate, ref = c(-1, -1000))", cal)), d, offset = ~log(py), cluster = ~st)
    s <- tab(m, "distress"); s[, e := as.integer(sub("eb::(-?[0-9]+):distress", "\\1", term))]
    aes[[length(aes) + 1]] <- cbind(row(fill = b, rule = r, model = "TWFE event study, county Poisson, net of calendar (ends binned at -5 and 5)"), s) } }
anc <- merge(rbindlist(anc), pap, by = "fill", all.x = TRUE); anc[grepl("^paper", model), diff_from_paper := b - paper_b]
fwrite(anc, file.path(out, "a_anchor.csv")); fwrite(rbindlist(aes), file.path(out, "a_anchor_es.csv"))
cat("\nANCHOR\n"); print(anc[, .(fill, model, b = round(b, 4), se = round(se, 4), paper_b = round(paper_b, 4), diff = signif(diff_from_paper, 3), nobs)])
if (stage == "anchor") quit(save = "no")

# ---- design 1: state-year gradients -------------------------------------------------------------------------------------------------------------
if (stage == "d2") E1 <- fread(file.path(out, "a_d1_estimates.csv")) else {   # stage d2 reuses design 1's written estimates
q0 <- p[st %in% keep_st]; GR <- list()
for (b in FILLS) { q <- fill(copy(q0), b); q[, rate := 1e5 * y / py]
  G <- q[, { ab <- coef(lm(rate ~ distress, weights = py))[["distress"]]
             re <- if (sum(y) > 0) tryCatch({ m <- glm(y ~ distress, family = poisson, offset = log(py)); if (m$converged) coef(m)[["distress"]] else NA_real_ }, error = function(e) NA_real_) else NA_real_
             .(abs = ab, rel = re, ncounty = .N) }, by = .(st, sti, year, harr, g_half, g_any, post)]
  GR[[length(GR) + 1]] <- G[, fill := b] }
GR <- rbindlist(GR); fwrite(GR, file.path(out, "a_d1_gradients.csv"))
cat("\nstate-years without a relative slope (no deaths, or no convergence):", GR[is.na(rel), .N], "in states", paste(unique(GR[is.na(rel), st]), collapse = " "), "\n")

# Callaway-Sant'Anna variance from the influence function, as did::getSE computes it without the bootstrap
ifV <- function(IF) crossprod(IF) / nrow(IF)^2
# de Chaisemartin-D'Haultfoeuille DID_l for an absorbing binary treatment, no covariates: long differences from g - 1 against units not yet treated at g - 1 + l
dcdh_wide <- function(S, oc, gcol) { W <- dcast(S, sti ~ year, value.var = oc); Fg <- S[year == T0][match(W$sti, sti), get(gcol)]; Fg[Fg == 0] <- Inf
  list(Y = as.matrix(W[, -1]), Fg = Fg) }
dcdh <- function(Y, Fg, L = 6, Lp = 4) {
  yrs <- as.integer(colnames(Y))
  one <- function(l, plac) { num <- 0; den <- 0
    for (g in sort(unique(Fg[is.finite(Fg)]))) { t_eff <- g - 1 + l; t_y <- if (plac) g - 1 - l else t_eff
      if (t_eff > T1 || g - 1 < T0 || t_y < T0) next
      sw <- which(Fg == g); ct <- which(Fg > t_eff); if (!length(ct)) next
      dY <- Y[, match(t_y, yrs)] - Y[, match(g - 1, yrs)]; num <- num + length(sw) * (mean(dY[sw]) - mean(dY[ct])); den <- den + length(sw) }
    c(est = if (den > 0) num / den else NA_real_, n = den) }
  e <- t(sapply(1:L, one, plac = FALSE)); pl <- t(sapply(1:Lp, one, plac = TRUE))
  c(setNames(e[, 1], paste0("e", 0:(L - 1))), avg = sum(e[, 1] * e[, 2], na.rm = TRUE) / sum(e[!is.na(e[, 1]), 2]), setNames(pl[, 1], paste0("pl", 1:Lp))) }

E1 <- list(); BA <- list(); HD <- list(); set.seed(20261119)
add <- function(x) E1[[length(E1) + 1]] <<- as.data.table(lapply(x, unname))
for (oc in c("abs", "rel")) for (b in FILLS) for (r in RULES) {
  gcol <- paste0("g_", r); S <- GR[fill == b, c("st", "sti", "year", "post", gcol, oc), with = FALSE]; setnames(S, c(gcol, oc), c("g", "out"))
  drop <- S[is.na(out), unique(sti)]; S <- S[!sti %in% drop]; S[, D := as.numeric(g > 0 & year >= g)]
  ns <- uniqueN(S$sti); nnev <- S[year == T0 & g == 0, .N]; key <- list(outcome = oc, fill = b, rule = r, n_states = ns, n_never = nnev)
  addk <- function(est, quantity, bb, se, lo = bb - 1.96 * se, hi = bb + 1.96 * se, note = "") add(c(key, list(estimator = est, quantity = quantity, b = bb, se = se, lo = lo, hi = hi, note = note)))
  # two-way fixed effects
  m <- feols(out ~ D | sti + year, S, cluster = ~sti); addk("TWFE, binary post", "overall", coef(m)[["D"]], se(m)[["D"]])
  m <- feols(out ~ post | sti + year, S, cluster = ~sti); addk("TWFE, post share", "overall", coef(m)[["post"]], se(m)[["post"]])
  S[, eb := fifelse(g == 0, -1000L, pmin(pmax(year - g, -5L), 5L))]
  m <- feols(out ~ i(eb, ref = c(-1, -1000)) | sti + year, S, cluster = ~sti); s <- tab(m, "eb::")
  for (k in seq_len(nrow(s))) addk("TWFE event study (ends binned)", paste0("e=", sub("eb::", "", s$term[k])), s$b[k], s$se[k])
  # Goodman-Bacon
  bd <- tryCatch(bacon(out ~ D, data = as.data.frame(S[, .(sti, year, out, D)]), id_var = "sti", time_var = "year", quietly = TRUE), error = function(e) NULL)
  if (!is.null(bd)) { bd <- as.data.table(bd); BA[[length(BA) + 1]] <- cbind(as.data.table(key), bd[, .(weight = sum(weight), avg_est = sum(estimate * weight) / sum(weight), n_pairs = .N), by = type])
    addk("Goodman-Bacon: weighted sum of 2x2s (equals TWFE)", "overall", sum(bd$estimate * bd$weight), NA_real_)
    addk("Goodman-Bacon: clean comparisons only (treated vs never and not-yet)", "overall",
         bd[!grepl("Later vs Earlier", type), sum(estimate * weight) / sum(weight)], NA_real_, note = paste0("share of weight on later vs earlier treated: ", round(bd[grepl("Later vs Earlier", type), sum(weight)], 3))) }
  # Callaway-Sant'Anna
  for (cg in c("notyettreated", "nevertreated")) { if (cg == "nevertreated" && nnev == 0) next
    cs <- tryCatch(att_gt(yname = "out", tname = "year", idname = "sti", gname = "g", data = as.data.frame(S), control_group = cg, base_period = "universal",
                          bstrap = FALSE, cband = FALSE, est_method = "reg", faster_mode = FALSE), error = function(e) { cat("CS failed", oc, b, r, cg, conditionMessage(e), "\n"); NULL })
    if (is.null(cs)) next
    nm <- paste0("Callaway-Sant'Anna (", cg, if (cg == "nevertreated") paste0(", ", nnev, " never-treated states") else "", ")")
    sa <- aggte(cs, type = "simple", bstrap = FALSE); addk(nm, "overall", sa$overall.att, sa$overall.se)
    es <- aggte(cs, type = "dynamic", min_e = -5, max_e = 5, bstrap = FALSE)
    addk(nm, "average of e=0..5", es$overall.att, es$overall.se)
    for (k in seq_along(es$egt)) if (es$egt[k] != -1) addk(nm, paste0("e=", es$egt[k]), es$att.egt[k], es$se.egt[k])
    if (cg == "notyettreated") {   # Rambachan-Roth relative-magnitude bounds on the average of e=0..5
      k <- es$egt != -1; bh <- es$att.egt[k]; V <- ifV(es$inf.function$dynamic.inf.func.e[, k, drop = FALSE]); npre <- sum(es$egt < -1); npost <- sum(es$egt >= 0)
      lv <- rep(1 / npost, npost)
      hd <- tryCatch({ o <- constructOriginalCS(bh, V, npre, npost, l_vec = lv); h <- createSensitivityResults_relativeMagnitudes(bh, V, npre, npost, Mbarvec = c(0.25, 0.5, 1, 1.5, 2), l_vec = lv)
        rbind(data.table(Mbar = 0, lb = as.numeric(o$lb), ub = as.numeric(o$ub), method = "original"), data.table(Mbar = h$Mbar, lb = as.numeric(h$lb), ub = as.numeric(h$ub), method = h$method)) }, error = function(e) { cat("HonestDiD failed", conditionMessage(e), "\n"); NULL })
      if (!is.null(hd)) HD[[length(HD) + 1]] <- cbind(as.data.table(key), hd, n_pre = npre, n_post = npost, target = "average of e=0..5") } }
  # Sun-Abraham, interacted regression: cohort-by-event-time cells, reference e = -1 and the control cohort: the never-treated, and separately the
  # last cohort (its treated years dropped, the never-treated kept as controls beside it), since one never-treated state is a thin control
  for (ctrl in unique(c(if (nnev > 0) 0L, max(S$g)))) {
  S2 <- copy(S); if (ctrl > 0) S2 <- S2[year < ctrl]
  S2[, cell := fifelse(g %in% c(0L, ctrl) | year - g == -1L, "ref", paste0(g, "_", year - g))]
  m <- feols(out ~ i(cell, ref = "ref") | sti + year, S2, cluster = ~sti); cf <- coef(m); V <- vcov(m)
  kk <- grep("^cell::", names(cf)); ge <- do.call(rbind, strsplit(sub("cell::", "", names(cf)[kk]), "_")); ev <- as.integer(ge[, 2])
  nobs_cell <- S2[cell != "ref", .N, by = cell]; w0 <- nobs_cell$N[match(sub("cell::", "", names(cf)[kk]), nobs_cell$cell)]
  agg <- function(sel) { w <- numeric(length(cf)); w[kk[sel]] <- w0[sel] / sum(w0[sel]); c(sum(w * cf), sqrt(drop(t(w) %*% V %*% w))) }
  ctl_lab <- if (ctrl == 0) paste0("control: never treated, ", nnev, " states") else paste0("control: last cohort ", ctrl, if (nnev > 0) " and never treated" else "", ", ", ctrl - 1, " and earlier")
  nm <- paste0("Sun-Abraham (", ctl_lab, ")")
  x <- agg(ev >= 0); addk(nm, "overall", x[1], x[2])
  for (e in sort(unique(ev))) if (e >= -5 && e <= 5) { x <- agg(ev == e); addk(nm, paste0("e=", e), x[1], x[2]) }
  sx <- tryCatch({ S3 <- copy(S2); S3[, gsa := fifelse(g %in% c(0L, ctrl), 10000L, g)]; ms <- feols(out ~ fixest:::sunab(gsa, year) | sti + year, S3, cluster = ~sti)
    as.numeric(coeftable(summary(ms, agg = "ATT"))["ATT", 1:2]) }, error = function(e) c(NA_real_, NA_real_))
  addk(paste0("Sun-Abraham, fixest sunab (cross-check; ", ctl_lab, ")"), "overall", sx[1], sx[2]) }
  # de Chaisemartin-D'Haultfoeuille by hand, state bootstrap
  wd <- dcdh_wide(S, "out", "g"); est <- dcdh(wd$Y, wd$Fg); nW <- nrow(wd$Y)
  bt <- t(replicate(499, { s <- sample(nW, nW, TRUE); dcdh(wd$Y[s, , drop = FALSE], wd$Fg[s]) }))
  for (nmq in names(est)) { v <- bt[, nmq]; addk("de Chaisemartin-D'Haultfoeuille DID_l (by hand, 499 state bootstraps)",
    fifelse(nmq == "avg", "average of e=0..5", fifelse(grepl("^pl", nmq), paste0("placebo ", sub("pl", "", nmq)), paste0("e=", sub("e", "", nmq)))),
    est[[nmq]], sd(v, na.rm = TRUE), quantile(v, .025, na.rm = TRUE), quantile(v, .975, na.rm = TRUE)) }
  # Borusyak-Jaravel-Spiess
  bj <- tryCatch(as.data.table(did_imputation(as.data.frame(S), yname = "out", gname = "g", tname = "year", idname = "sti", cluster_var = "sti")), error = function(e) { cat("BJS failed", conditionMessage(e), "\n"); NULL })
  if (!is.null(bj)) addk("Borusyak-Jaravel-Spiess imputation", "overall", bj$estimate[1], bj$std.error[1], bj$conf.low[1], bj$conf.high[1])
  bj <- tryCatch(as.data.table(did_imputation(as.data.frame(S), yname = "out", gname = "g", tname = "year", idname = "sti", cluster_var = "sti", horizon = 0:5, pretrends = -5:-1)), error = function(e) NULL)
  if (!is.null(bj)) for (k in seq_len(nrow(bj))) addk("Borusyak-Jaravel-Spiess imputation", paste0("e=", bj$term[k]), bj$estimate[k], bj$std.error[k], bj$conf.low[k], bj$conf.high[k])
  cat("d1 done:", oc, "fill", b, "rule", r, "states", ns, "never", nnev, format(Sys.time(), "%H:%M:%S"), "\n"); flush.console() }
E1 <- rbindlist(E1, fill = TRUE); fwrite(E1, file.path(out, "a_d1_estimates.csv")); fwrite(rbindlist(BA), file.path(out, "a_d1_bacon.csv")); fwrite(rbindlist(HD), file.path(out, "a_d1_honestdid.csv")) }

# ---- design 2: county level, more and less deprived halves ---------------------------------------------------------------------------------
q0 <- p[st %in% keep_st]; q0[, med := median(distress), by = st][, hi := as.integer(distress > med)]
dgap <- q0[year == T0, .(m = weighted.mean(distress, pop2000)), by = hi]; dgap <- dgap[hi == 1, m] - dgap[hi == 0, m]
cat("\ncounty design: counties", uniqueN(q0$fips), "above the state median", q0[year == T0, sum(hi)], "; population-weighted index gap between halves", round(dgap, 3), "SD\n")
E2 <- list(); add2 <- function(x) E2[[length(E2) + 1]] <<- as.data.table(lapply(x, unname))
csif <- function(d, cg, wn) { cs <- att_gt(yname = "rate", tname = "year", idname = "cid", gname = "g", data = as.data.frame(d), control_group = cg, base_period = "universal",
    weightsname = wn, bstrap = FALSE, cband = FALSE, est_method = "reg", faster_mode = FALSE)
  first <- as.data.table(cs$DIDparams$data)[year == T0]; stopifnot(nrow(first) == nrow(cs$inffunc))
  s <- aggte(cs, type = "simple", bstrap = FALSE); e <- aggte(cs, type = "dynamic", min_e = -5, max_e = 5, bstrap = FALSE)
  stm <- d[year == T0][match(first$cid, cid), st]; stopifnot(length(stm) == nrow(first), !anyNA(stm))   # did keeps only the columns it uses, so states come back through the county id
  list(st = stm, est =c(overall = s$overall.att, avg05 = e$overall.att, setNames(e$att.egt, paste0("e=", e$egt))),
       IF = { M <- cbind(s$inf.function$simple.att, e$inf.function$dynamic.inf.func, e$inf.function$dynamic.inf.func.e); stopifnot(ncol(M) == 2 + length(e$egt)); M }, cs = cs) }
clus <- function(parts, sgn) {   # state-summed influence contributions; analytic and Rademacher multiplier bootstrap SEs
  Ss <- Reduce(`+`, lapply(seq_along(parts), function(j) { x <- parts[[j]]; M <- rowsum(sgn[j] * x$IF / nrow(x$IF), x$st)
    M[match(all_st, rownames(M)), , drop = FALSE] |> (\(z) { z[is.na(z)] <- 0; z })() }))
  G <- nrow(Ss); an <- sqrt(colSums(Ss^2) * G / (G - 1))
  bt <- matrix(sample(c(-1, 1), 999 * G, TRUE), 999, G) %*% Ss; mb <- apply(bt, 2, function(v) diff(quantile(v, c(.25, .75))) / diff(qnorm(c(.25, .75))))
  list(an = an, mb = mb) }
all_st <- sort(unique(q0$st)); set.seed(20261120)
for (b in FILLS) for (r in RULES) for (wn in c("pop2000", "none")) {
  if (r == "any" && wn == "none") next
  gcol <- paste0("g_", r); q <- fill(copy(q0), b); q[, rate := 1e5 * y / py]; q[, g := get(gcol)]
  wv <- if (wn == "none") NULL else wn; key <- list(fill = b, rule = r, weights = wn, n_states = length(all_st), n_never = q[year == T0 & g == 0, uniqueN(st)])
  for (cg in c("notyettreated", "nevertreated")) { if (cg == "nevertreated" && key$n_never == 0) next
    H <- csif(q[hi == 1], cg, wv); L <- csif(q[hi == 0], cg, wv)
    if (b == 5 && r == "half" && wn == "pop2000" && cg == "notyettreated") {   # check the influence-function clustering against did's own clustered bootstrap
      cs_c <- att_gt(yname = "rate", tname = "year", idname = "cid", gname = "g", data = as.data.frame(q[hi == 1]), control_group = cg, base_period = "universal",
                     weightsname = wv, bstrap = TRUE, biters = 999, cband = FALSE, clustervars = "st", est_method = "reg", faster_mode = FALSE)
      chk <- aggte(cs_c, type = "simple", bstrap = TRUE, clustervars = "st", biters = 999); mine <- clus(list(H), 1)
      un_did <- aggte(H$cs, type = "simple", bstrap = FALSE)$overall.se; un_mine <- sqrt(mean(H$IF[, 1]^2) / nrow(H$IF))
      cat("cluster check, more deprived half, overall ATT", round(H$est[[1]], 4), "(did:", round(chk$overall.att, 4), "): unclustered analytic SE, did", round(un_did, 4), "mine", round(un_mine, 4),
          "; state-clustered, did's bootstrap", round(chk$overall.se, 4), "mine analytic", round(mine$an[1], 4), "mine multiplier", round(mine$mb[1], 4), "\n") }
    for (part in list(list("more deprived half", list(H), 1), list("less deprived half", list(L), 1), list("difference, more minus less deprived", list(H, L), c(1, -1)))) {
      est <- if (length(part[[2]]) == 1) part[[2]][[1]]$est else H$est - L$est; v <- clus(part[[2]], part[[3]])
      for (k in seq_along(est)) { if (grepl("e=-1$", names(est)[k])) next
        add2(c(key, list(estimator = paste0("Callaway-Sant'Anna (", cg, "), county rate per 100,000"), part = part[[1]],
          quantity = fifelse(names(est)[k] == "avg05", "average of e=0..5", names(est)[k]), b = est[[k]], se = v$mb[k], se_analytic = v$an[k],
          lo = est[[k]] - 1.96 * v$mb[k], hi = est[[k]] + 1.96 * v$mb[k], per_sd = if (length(part[[2]]) == 2) est[[k]] / dgap else NA_real_))) } } }
  # Sun-Abraham with an index interaction: cohort-by-event-time cells times the index (and times interstate, as the paper's model carries it)
  for (ctrl in unique(c(if (key$n_never > 0) 0L, max(q$g)))) {
  qq <- if (ctrl > 0) q[year < ctrl] else copy(q)
  qq[, cell := fifelse(g %in% c(0L, ctrl) | year - g == -1L, "ref", paste0(g, "_", year - g))]
  fits <- list(`Sun-Abraham x index, county Poisson with the paper's fixed effects and calendar slopes` =
                 function() fepois(as.formula(paste("y ~ i(cell, distress, ref = 'ref') + i(cell, interstate, ref = 'ref')", cal)), qq, offset = ~log(py), cluster = ~st),
               `Sun-Abraham x index, county rate per 100,000 (linear) with the same fixed effects` =
                 function() feols(as.formula(paste("rate ~ i(cell, distress, ref = 'ref') + i(cell, interstate, ref = 'ref')", cal)), qq, cluster = ~st, weights = if (wn == "none") NULL else ~py))
  if (wn == "none") fits <- fits[2]
  for (fn in names(fits)) { m <- fits[[fn]](); cf <- coef(m); V <- vcov(m); kk <- grep("^cell::.*:distress$", names(cf)); cl <- sub("cell::(.*):distress", "\\1", names(cf)[kk])
    ev <- as.integer(sub(".*_", "", cl)); w0 <- qq[cell != "ref", .N, by = cell][match(cl, cell), N]
    agg <- function(sel) { w <- numeric(length(cf)); w[kk[sel]] <- w0[sel] / sum(w0[sel]); c(sum(w * cf), sqrt(drop(t(w) %*% V %*% w))) }
    lab <- paste0(fn, " (", if (ctrl == 0) paste0("control: never treated, ", key$n_never, " states") else paste0("control: last cohort ", ctrl, if (key$n_never > 0) " and never treated" else "", ", ", ctrl - 1, " and earlier"), ")")
    x <- agg(ev >= 0); add2(c(key, list(estimator = lab, part = "change in the index gradient", quantity = "overall", b = x[1], se = x[2], se_analytic = NA_real_, lo = x[1] - 1.96 * x[2], hi = x[1] + 1.96 * x[2], per_sd = x[1])))
    for (e in -5:5) if (any(ev == e)) { x <- agg(ev == e); add2(c(key, list(estimator = lab, part = "change in the index gradient", quantity = paste0("e=", e), b = x[1], se = x[2], se_analytic = NA_real_, lo = x[1] - 1.96 * x[2], hi = x[1] + 1.96 * x[2], per_sd = x[1]))) } } }
  cat("d2 done: fill", b, "rule", r, "weights", wn, format(Sys.time(), "%H:%M:%S"), "\n"); flush.console() }
E2 <- rbindlist(E2, fill = TRUE); fwrite(E2, file.path(out, "a_d2_estimates.csv"))

# ---- summary: the overall post-arrival change per estimator and fill, beside the anchor ---------------------------------------------------
S1 <- E1[quantity %in% c("overall", "average of e=0..5"), .(design = paste("state-year gradient,", outcome), rule, estimator, quantity, fill, b, lo, hi)]
S2 <- E2[quantity %in% c("overall", "average of e=0..5") & (part != "more deprived half" & part != "less deprived half"), .(design = paste0("county, ", part, ", weights ", weights), rule, estimator, quantity, fill, b = fifelse(grepl("^difference", part), b / dgap, b), lo = fifelse(grepl("^difference", part), lo / dgap, lo), hi = fifelse(grepl("^difference", part), hi / dgap, hi))]
S2[grepl("difference", design), design := paste(design, "(divided by the halves' index gap)")]
S0 <- anc[, .(design = "county, paper's model", rule = fifelse(grepl("rule any", model), "any", fifelse(grepl("rule half", model), "half", "post share")), estimator = model, quantity = "overall", fill, b, lo = b - 1.96 * se, hi = b + 1.96 * se)]
SM <- rbindlist(list(S0, S1, S2), fill = TRUE); fwrite(SM, file.path(out, "a_summary.csv"))
print(dcast(SM, design + rule + estimator + quantity ~ fill, value.var = "b", fun.aggregate = function(x) round(x[1], 3)))
cat("done", format(Sys.time()), "\n")
