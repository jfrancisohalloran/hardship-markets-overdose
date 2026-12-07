# A second fit of the registered Massachusetts models, in R with fixest, from the town-year panel code/80 writes.
# It also recomputes the index's standardization and the period split from the raw columns, so a slip in either would show.
# Rscript code/80b_ma_towns_check.R data/strengthen/f_ma_panel.csv out_ref/strengthen/f_ma_check_fixest.csv
a <- commandArgs(TRUE); library(fixest); library(data.table); setFixest_notes(FALSE)
p <- fread(a[1], colClasses = list(character = c("cousub", "county")))
cat("town-years", nrow(p), "towns", uniqueN(p$key), "deaths", sum(p$n), "years", range(p$year), "\n")
tw <- unique(p[, .(key, distress_town)]); cat("index across towns: mean", round(mean(tw$distress_town), 6), "sd", round(sd(tw$distress_town), 6), "\n")
p[, late2 := as.numeric(year >= 2017)]; stopifnot(all(p$late2 == p$late))
m1 <- fepois(n ~ distress_town | county^year, p, offset = ~log(pop), cluster = ~key)
m2 <- fepois(n ~ distress_town + distress_town:late2 | county^year, p, offset = ~log(pop), cluster = ~key)
m3 <- fepois(n ~ i(year, distress_town) | county^year, p, offset = ~log(pop), cluster = ~key)
b <- coef(m3); V <- vcov(m3); yrs <- as.integer(sub("year::([0-9]+):distress_town", "\\1", names(b)))
L <- ifelse(yrs >= 2019, 1 / 3, 0) - ifelse(yrs <= 2016, 1 / sum(yrs <= 2016), 0)
r <- rbind(data.table(what = "P1 level", b = coef(m1)[["distress_town"]], se = se(m1)[["distress_town"]]),
           data.table(what = "P2 change", b = coef(m2)[["distress_town:late2"]], se = se(m2)[["distress_town:late2"]]),
           data.table(what = "P3 path", b = sum(L * b), se = sqrt(as.numeric(t(L) %*% V %*% L))),
           data.table(what = paste("year", yrs), b = b, se = se(m3)))
r[, `:=`(lo = b - 1.96 * se, hi = b + 1.96 * se)]; fwrite(r, a[2]); print(r[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 4) else v)])
