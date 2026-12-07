# How much of the lasting differences between places economic distress removes, depending on order.
# Reads the 16 order fits of code/63 (set order, panel windows) for each hidden-cell treatment and reports, for distress and the other blocks
# (demography, prescribing, connectivity), the share of lasting variance (state + drug market + county intercepts) each removes:
#   first    entered alone, against the model with window effects only
#   last     entered after the other three blocks
#   shapley  the average of its added removal over all orders of the four blocks
#   no_rx    distress after demography and connectivity, with prescribing left out
# Removal is in percent of the window-effects-only model's lasting variance, so the four blocks' Shapley shares add to the removal of all
# four together. A negative value means the lasting variance grew. 
# Rscript code/64_shapley.R <order fit dir> <out csv>
a <- commandArgs(TRUE); L <- c("st", "market", "fips")
fs <- list.files(a[1], "^fit_windows_.*\\.rds$", full.names = TRUE); stopifnot(length(fs) > 0)
B <- c("D", "P", "H", "C"); nm <- function(s) paste0("o_", if (length(s)) paste(B[B %in% s], collapse = "") else "none")
rows <- list()
for (f in fs) { r <- readRDS(f); cell <- sub("^fit_windows_(.*)\\.rds$", "\\1", basename(f))
  lv <- function(s) { k <- nm(s); stopifnot(k %in% names(r)); sum(r[[k]]$v[L]) }
  v0 <- lv(character(0)); rem <- function(s) 100 * (1 - lv(s) / v0)
  for (b in B) { others <- setdiff(B, b); sh <- 0
    for (k in 0:7) { s <- others[bitwAnd(k, c(1, 2, 4)) > 0]; w <- factorial(length(s)) * factorial(3 - length(s)) / factorial(4); sh <- sh + w * (rem(c(s, b)) - rem(s)) }
    rows[[length(rows) + 1]] <- data.frame(cell, block = b, first = rem(b), last = rem(B) - rem(others), shapley = sh,
      no_rx = if (b == "H") rem(c("D", "C", "H")) - rem(c("D", "C")) else NA, all_four = rem(B)) } }
s <- do.call(rbind, rows); s$block <- c(D = "demography", P = "prescribing", H = "economic distress", C = "connectivity")[s$block]
num <- sapply(s, is.numeric); s[num] <- round(s[num], 1); write.csv(s, a[2], row.names = FALSE); print(s, row.names = FALSE)
