# The change among Connecticut's and Massachusetts' towns when each county keeps a gradient of its own
# or each town an effect of its own, as code/121 does for US counties, and Connecticut's change over 2018-2022 and 2022-2024.
#
# Why: Tables S41 and S42 give one gradient to the towns of every county, and that gradient could move when deaths move between counties whose
# gradients differ. Every death is counted in both states. The registered Massachusetts model stays the result (Table S42); these are checks.
#
#   Rscript code/123_towns_own_gradient.R <Connecticut town panel, code/75> <Massachusetts town panel, code/80> <out csv>
# Coefficients only.
suppressPackageStartupMessages({ library(fixest); library(data.table) }); setFixest_notes(FALSE); setFixest_nthreads(2); options(width = 200)
a <- commandArgs(TRUE)
ct <- fread(a[1], colClasses = list(character = c("cousub", "county2000")))[, .(town = cousub, cty = county2000, year, pop, y = all_drugs, y0 = no_fentanyl, d = distress_town, after = post)]
ma <- fread(a[2], colClasses = list(character = c("key", "county")))[, .(town = key, cty = county, year, pop, y = n, d = distress_town, after = late)]
FL <- list(published = "d + d:after | cty^year", county = "i(cty, d) + d:after | cty^year", town = "d:after | town + cty^year")
change <- function(p, y, what) rbindlist(lapply(names(FL), function(k) { m <- fepois(as.formula(paste(y, "~", FL[[k]])), p, offset = ~log(pop), cluster = ~town); j <- "d:after"
  data.table(what = what, model = k, b = coef(m)[[j]], se = se(m)[[j]], towns = uniqueN(p$town)) }))
nm <- function(e) sprintf("year::%d:d", e)
path <- function(k) { m <- fepois(as.formula(paste("y ~", c(published = "d +", county = "i(cty, d) +", town = "")[[k]], "i(year, d, ref = 2018) |", c(published = "cty^year", county = "cty^year", town = "town + cty^year")[[k]])), ct, offset = ~log(pop), cluster = ~town)
  b <- coef(m); V <- vcov(m)
  rbindlist(lapply(list(list("2018 to 2022", 2022, 2018), list("2022 to 2024", 2024, 2022), list("2018-2020 to 2021-2024", 2021:2024, 2018:2020)), function(z) { L <- setNames(rep(0, length(b)), names(b))
    for (e in z[[2]]) if (nm(e) %in% names(b)) L[nm(e)] <- L[nm(e)] + 1 / length(z[[2]]); for (e in z[[3]]) if (nm(e) %in% names(b)) L[nm(e)] <- L[nm(e)] - 1 / length(z[[3]])
    data.table(what = paste("Connecticut, all drugs,", z[[1]]), model = k, b = sum(L * b), se = sqrt(as.numeric(t(L) %*% V[names(b), names(b)] %*% L)), towns = uniqueN(ct$town)) })) }
r <- rbind(change(ct, "y", "Connecticut, all drugs, 2012-2015 to 2016-2024"), change(ct, "y0", "Connecticut, no fentanyl found, 2012-2015 to 2016-2024"),
           change(ma, "y", "Massachusetts, opioids, 2012-2016 to 2017-2021"), rbindlist(lapply(names(FL), path)))
r[, `:=`(lo = b - 1.96 * se, hi = b + 1.96 * se)]; fwrite(r, a[3]); print(r[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)])
