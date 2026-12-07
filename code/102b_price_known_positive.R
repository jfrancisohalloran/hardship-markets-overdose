# A known-positive check for code/102. Do the 1987-91 city heroin prices and purity (ICPSR 6567)
# separate the white-powder markets from the black-tar ones among the same 15 cities, and does the 2000-03 white-powder share,
# restricted to those 15, still predict the late-window market effects? If both hold, the null for the 1987-91 prices is not a
# matter of too few cities alone. Prints correlations only; nothing from ICPSR is written.
# Rscript 102b_price_known_positive.R <ICPSR 06567-0002-Data.por> <market_effects.csv> <market_city_2000_2003.csv>
a <- commandArgs(TRUE)
suppressMessages(library(haven))
x <- read_por(a[1]); names(x) <- toupper(names(x)); cityf <- as_factor(x$CITY); x <- as.data.frame(zap_labels(x))
x$city <- toupper(as.character(cityf)); x$city[x$city == "WASHINGTON, DC"] <- "WASHINGTON, DC"
w <- function(v, n) { k <- !is.na(v) & !is.na(n) & n > 0; sum(v[k] * n[k]) / sum(n[k]) }
cy <- do.call(rbind, lapply(split(x, x$city), function(k) data.frame(city = k$city[1], hprice = w(log(k$HPRICE), k$HEROBS), hpurity = w(k$HPURITY, k$HEROBS))))
mc <- read.csv(a[3]); mc$city <- toupper(mc$city)
j <- merge(mc, cy, by = "city")
cat("cities:", nrow(j), "\n")
for (v in c("hprice", "hpurity")) { t <- cor.test(j[[v]], j$sa_share, method = "spearman", exact = FALSE); cat(sprintf("1987-91 %s against 2000-03 white-powder share: rho %.2f, p %.3f\n", v, t$estimate, t$p.value)) }
for (v in c("hprice", "hpurity")) { t <- wilcox.test(j[[v]][j$region == "EAST"], j[[v]][j$region == "WEST"], exact = FALSE)
  cat(sprintf("1987-91 %s, east median %.2f against west %.2f, p %.3f\n", v, median(j[[v]][j$region == "EAST"]), median(j[[v]][j$region == "WEST"]), t$p.value)) }
me <- read.csv(a[2]); me$market <- toupper(me$market)
for (b in c(1, 5, 9)) for (md in c("base", "distress")) {
  g <- merge(me[me$fill == b & me$model == md, ], j, by.x = "market", by.y = "city")
  t <- cor.test(g$sa_share, g$late_windows, method = "spearman", exact = FALSE)
  cat(sprintf("%s, hidden %d, the same %d cities: 2000-03 white-powder share against late-window effects, rho %.2f, p %.3f\n", md, b, nrow(g), t$estimate, t$p.value)) }
