# Do 1987-91 heroin prices in the market cities predict the markets'
# lasting overdose levels of 1999-2020? Reads ICPSR 6567 part 2 (Caulkins, city prices from STRIDE, 21 DUF cities, 1987-91) from
# a copy licensed from ICPSR, and the market random effects of code/102_market_effects.R. ICPSR terms: the data and anything
# that reproduces them stay out of git, packages and shared storage; the output here holds correlations and slopes only.
# Rscript 102_heroin_prices_1987.R <ICPSR 06567-0002-Data.por> <market_effects.csv> <market_city_2000_2003.csv> <out dir>
a <- commandArgs(TRUE)
suppressMessages(library(haven))
x <- read_por(a[1]); names(x) <- toupper(names(x))
cityf <- as_factor(x$CITY); x <- as.data.frame(zap_labels(x)); x$CITY <- cityf
for (v in c("HPRICE", "HPURITY", "CPRICE", "CPURITY")) x[[v]][x[[v]] >= 999] <- NA
x$city <- toupper(trimws(as.character(x$CITY)))
x$city[x$city == "NEW YORK CITY"] <- "NEW YORK"
x$city[x$city %in% c("WASHINGTON, DC", "WASHINGTON DC", "WASHINGTON")] <- "WASHINGTON, DC"
cat("ICPSR cities:", sort(unique(x$city)), sep = "\n  ")
cat("years:", range(x$YEAR, na.rm = TRUE), "; rows:", nrow(x), "; heroin price rows:", sum(!is.na(x$HPRICE)), "\n")
w <- function(v, n) { k <- !is.na(v) & !is.na(n) & n > 0; if (!any(k)) NA else sum(v[k] * n[k]) / sum(n[k]) }
city <- do.call(rbind, lapply(split(x, x$city), function(k) data.frame(city = k$city[1], quarters = sum(!is.na(k$HPRICE)), obs = sum(k$HEROBS, na.rm = TRUE),
  hprice = w(log(k$HPRICE), k$HEROBS), hpurity = w(k$HPURITY, k$HEROBS), cprice = w(log(k$CPRICE), k$COKEOBS))))
mc <- read.csv(a[3]); mc$city <- toupper(mc$city)
me <- read.csv(a[2]); me$market <- toupper(me$market)
j <- merge(merge(me, mc, by.x = "market", by.y = "city"), city, by.x = "market", by.y = "city", all.x = TRUE)
cat("market cities with 1987-91 heroin prices:", sort(unique(j$market[!is.na(j$hprice)])), sep = "\n  ")
cat("market cities without:", sort(unique(j$market[is.na(j$hprice)])), sep = "\n  ")
sp <- function(u, v) { k <- complete.cases(u, v); if (sum(k) < 5) return(c(NA, NA, sum(k))); t <- suppressWarnings(cor.test(u[k], v[k], method = "spearman")); c(unname(t$estimate), t$p.value, sum(k)) }
res <- list()
for (g in split(j, list(j$model, j$fill), drop = TRUE)) {
  for (pr in c("hprice", "hpurity", "cprice", "price_usd_per_mg_pure", "purity_pct", "sa_share")) for (oc in c("lasting", "late_windows")) {
    s <- sp(g[[pr]], g[[oc]])
    k <- complete.cases(g[[pr]], g[[oc]])
    sl <- if (sum(k) >= 5) { f <- lm(g[[oc]][k] ~ scale(g[[pr]][k]), weights = 1 / g$lasting_sd[k]^2); c(coef(f)[2], summary(f)$coefficients[2, 4]) } else c(NA, NA)
    res[[length(res) + 1]] <- data.frame(model = g$model[1], fill = g$fill[1], measure = pr, outcome = oc, n = s[3], spearman = s[1], p_spearman = s[2], slope_per_sd = sl[1], p_slope = sl[2])
  }
  # does 1987-91 price add to the white-powder share among the matched cities?
  k <- complete.cases(g$hprice, g$sa_share, g$lasting)
  if (sum(k) >= 6) { f <- lm(lasting ~ scale(sa_share) + scale(hprice), data = g[k, ], weights = 1 / g$lasting_sd[k]^2); cf <- summary(f)$coefficients
    res[[length(res) + 1]] <- data.frame(model = g$model[1], fill = g$fill[1], measure = "hprice_given_sa_share", outcome = "lasting", n = sum(k), spearman = NA, p_spearman = NA, slope_per_sd = cf[3, 1], p_slope = cf[3, 4]) }
}
r <- do.call(rbind, res)
dir.create(a[4], showWarnings = FALSE, recursive = TRUE)
write.csv(r, file.path(a[4], "heroin_prices_1987_tests.csv"), row.names = FALSE)
print(r[r$fill == 5, ], digits = 2, row.names = FALSE)
