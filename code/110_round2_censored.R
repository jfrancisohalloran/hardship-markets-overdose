# The hardship gradient, and its change at arrival, when no
# value is chosen for hidden counts. It feeds Tables S62 and S63 through code/111. WONDER shows a count of 0 or of 10 or more and hides 1 to 9. A hidden cell then
# contributes P(1 <= Y <= 9 | mu) to the likelihood, and no fill value is chosen. The maximum is found by EM: each hidden count is
# replaced by its expected value given 1 to 9 at the current fitted mean, and the Poisson model is refitted.
#
# The expected value uses the closed form mu * P(Y <= 8) / (P(Y <= 9) - P(Y = 0)); the loop stops
# when no coefficient moves by 1e-6; and each arrival model is started from hidden cells at 1 and at 9, which must reach the same
# estimate if the likelihood has one maximum. Models are the paper's own: code/33's county design (Equation S2) and code/103's added
# terms for the change at arrival, code/99's within-state models for the gradient.
#
#   Rscript code/110_round2_censored.R data/strengthen out_ref/r1/county out_ref/r2
# Writes coefficients and counts of states only: own_arrival.csv, own_datings.csv, own_within.csv, own_by_window.csv.
suppressPackageStartupMessages({ library(fixest); library(data.table) })
a <- commandArgs(TRUE); S <- a[1]; R1 <- a[2]; OUT <- a[3]; dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
setFixest_nthreads(4); options(width = 200)

cmean <- function(mu) { mu <- pmax(mu, 1e-10); mu * ppois(8, mu) / (ppois(9, mu) - dpois(0, mu)) }
em <- function(fm, d, off, start, cl = NULL, maxit = 400, tol = 1e-6) {
  d <- copy(d); d[, y := fifelse(hid, start, y0)]; d[, o__ := log(get(off))]; last <- NULL
  for (it in seq_len(maxit)) {
    m <- fepois(fm, d, offset = ~o__, notes = FALSE, warn = FALSE)
    mu <- predict(m, newdata = d, type = "response"); h <- which(d$hid & !is.na(mu)); set(d, h, "y", cmean(mu[h]))
    cf <- coef(m); if (!is.null(last) && max(abs(cf - last)) < tol) break; last <- cf }
  if (!is.null(cl)) m <- fepois(fm, d, offset = ~o__, cluster = cl, notes = FALSE, warn = FALSE)
  list(m = m, it = it, mean_hidden = mean(d$y[d$hid])) }

# ---- A. change at arrival, the paper's dating, two starts
f <- fread(file.path(S, "b/frame.csv"), colClasses = list(character = "fips")); f <- f[outcome == "synthetic"]
f[, rx := as.numeric(scale(rx_log))]; f[, `:=`(hid = as.logical(supp), y0 = as.numeric(deaths))]
hc <- fread(file.path(S, "analogue_state_timing.csv"))[, .(st = st_fips, harr = arr_p1_persist)]
cal <- "| fips + st^year + urbrur^year + year[econ_distress, interstate, rx, urban, density]"
des <- c(paper = "y ~ post:econ_distress + post:interstate", added = "y ~ post:econ_distress + post:interstate + post:urban + post:density + post:rx")
pick <- function(m) { k <- grep("^(post:econ_distress|econ_distress:post)$", names(coef(m))); c(b = unname(coef(m)[k]), se = unname(se(m)[k])) }
g <- merge(f, hc, by = "st"); g[, post := pmin(pmax(year + 1 - harr, 0), 1)]
A <- list()
for (dn in names(des)) for (s0 in c(1, 9)) {
  e <- em(as.formula(paste(des[[dn]], cal)), g, "wpop", s0, ~st); p <- pick(e$m)
  A[[length(A) + 1]] <- data.table(design = dn, start = s0, b = p[["b"]], se_clustered = p[["se"]], iterations = e$it, mean_hidden = e$mean_hidden) }
A <- rbindlist(A); fwrite(A, file.path(OUT, "own_arrival.csv")); print(A[, lapply(.SD, round, 4), .SDcols = is.numeric, by = design])

# ---- B. every dating of Table S53
dt <- rbind(fread(file.path(R1, "datings_used.csv")), fread(file.path(R1, "death_datings_used.csv"))[dating != "paper_p1_persist"])
B <- list()
for (dn in unique(dt$dating)) {
  x <- merge(f, dt[dating == dn, .(st, d)], by = "st"); x <- x[!is.na(d)]
  if (dn == "annual_frame") x[, post := as.numeric(year >= d)] else x[, post := pmin(pmax(year + 1 - d, 0), 1)]
  for (sn in names(des)) { e <- em(as.formula(paste(des[[sn]], cal)), x, "wpop", 3, ~st, tol = 1e-5); p <- pick(e$m)
    B[[length(B) + 1]] <- data.table(dating = dn, design = sn, states = uniqueN(x$st), b = p[["b"]], se_clustered = p[["se"]], iterations = e$it) } }
B <- rbindlist(B); fwrite(B, file.path(OUT, "own_datings.csv")); print(dcast(B, dating ~ design, value.var = "b")[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)])

# ---- C. the gradient within states, with and without the controls
co <- fread(file.path(S, "counties.csv"), colClasses = list(character = c("fips", "st", "zone")))
pw <- fread(file.path(S, "panel_windows.csv"), colClasses = list(character = "fips"))[, .(fips, t, n = as.numeric(n), hidden, py)]
py <- fread(file.path(S, "panel_years.csv"), colClasses = list(character = "fips"))[t >= 2014, .(fips, t, n = as.numeric(n), hidden, py)]
big <- co[, .N, by = st][N >= 10, st]
ctl <- "+ i(t, age65) + i(t, nhw) + i(t, lpop) + i(t, lpop2) + i(t, rx)"
C <- list(); D <- list()
for (oc in c("all overdoses, windows 1999-2019", "synthetic opioids, years 2014-2020")) {
  x <- merge((if (startsWith(oc, "all")) pw else py)[py > 0], co, by = "fips"); x[, `:=`(hid = hidden == 1, y0 = n)]
  for (cc in c("none", "controls")) {
    fe <- if (cc == "controls") paste(ctl, "| st^t + urbrur^t") else "| st^t"
    e <- em(as.formula(paste("y ~ distress", fe)), x, "py", 3, ~st, tol = 1e-5)
    e2 <- em(as.formula(paste("y ~ i(st, distress)", fe)), x, "py", 3, tol = 1e-5)
    k <- grep("^st::.*:distress$", names(coef(e2$m)), value = TRUE); z <- data.table(st = sub("st::([0-9]+):distress", "\\1", k), b = coef(e2$m)[k])[st %in% big]
    C[[length(C) + 1]] <- data.table(outcome = oc, controls = cc, pooled_b = coef(e$m)[["distress"]], pooled_se = se(e$m)[["distress"]], states = nrow(z), positive = sum(z$b > 0), median_state = median(z$b))
    if (startsWith(oc, "all")) {
      e3 <- em(as.formula(paste("y ~ i(t, distress)", if (cc == "controls") paste(ctl, "| st^t + urbrur^t") else "| st^t")), x, "py", 3, ~st, tol = 1e-5)
      k <- grep("^t::.*:distress$", names(coef(e3$m)))
      D[[length(D) + 1]] <- data.table(controls = cc, window = as.integer(sub("t::([0-9]+):distress", "\\1", names(coef(e3$m))[k])), b = coef(e3$m)[k], se = se(e3$m)[k]) } } }
C <- rbindlist(C); D <- rbindlist(D); fwrite(C, file.path(OUT, "own_within.csv")); fwrite(D, file.path(OUT, "own_by_window.csv"))
print(C[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)]); print(dcast(D, controls ~ window, value.var = "b")[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)])
cat("done\n")
