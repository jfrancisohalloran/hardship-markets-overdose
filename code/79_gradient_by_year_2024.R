# The within-state economic distress gradient of synthetic-opioid deaths year by year, 2010-2024.
# Every state had been reached by mid-2021, so years after 2020 add nothing to the arrival contrast; what they can show is whether the
# gradient among US counties rose after 2018, as it did among Connecticut's towns. Deaths for 2010-2020 are the paper's county panel
# (WONDER D77); 2018-2024 come from the county-by-year file already among the sources, wonder_county_year (WONDER D176, final through 2024,
# the same cause codes: underlying X40-X44, X60-X64, X85, Y10-Y14 with multiple cause T40.4). The two overlap in 2018-2020, which is
# reported as a check. Hidden counts of 1-9 are set to 1, 5 and 9. Models: Poisson, log population offset, state-by-year effects, the
# distress index by year; then with the paper's controls by year. Errors clustered by state. Outputs are coefficients only.
# Connecticut's counties have no population in the file from 2022 and drop for 2022-2024.
# Rscript code/79_gradient_by_year_2024.R data/strengthen $R/wonder_county_year/20261109/wonder_county_year_t404.tsv out_ref/strengthen/e_gradient_by_year.csv
a <- commandArgs(TRUE); library(fixest); library(data.table); setFixest_notes(FALSE)
p <- fread(file.path(a[1], "panel_years.csv"), colClasses = list(character = "fips"))[, .(fips, year = t, n = as.numeric(n), hidden, py, src = "D77")]
co <- fread(file.path(a[1], "counties.csv"), colClasses = list(character = c("fips", "st")))
w <- fread(a[2], sep = "\t", quote = "\"", fill = TRUE, colClasses = "character")
setnames(w, c("notes", "county", "fips", "yl", "yc", "deaths", "pop", "cr", "lo", "hi")[seq_along(names(w))])
w <- w[grepl("^[0-9]{5}$", fips) & grepl("^20(1[89]|2[0-4])$", yc)]
w[, `:=`(year = as.integer(yc), hidden = as.integer(deaths == "Suppressed"), n = suppressWarnings(as.numeric(deaths)), py = suppressWarnings(as.numeric(pop)), src = "D176")]
w <- w[fips %in% co$fips, .(fips, year, n, hidden, py, src)]
cat("D176 county-years", nrow(w), "without population", w[is.na(py), .N], "hidden share", round(w[, mean(hidden)], 3), "\n")
# overlap check, 2018-2020: counties where both files show a count
o <- merge(p[year >= 2018 & hidden == 0], w[hidden == 0 & year <= 2020], by = c("fips", "year"))
cat("overlap 2018-2020: county-years with a count in both", nrow(o), "; equal", o[, sum(n.x == n.y)], "; correlation", round(o[, cor(n.x, n.y)], 4),
    "; hidden in one only", merge(p[year >= 2018], w[year <= 2020], by = c("fips", "year"))[, sum(hidden.x != hidden.y)], "\n")
out <- list()
run <- function(d, lab) for (b in c(1, 5, 9)) { x <- merge(d[!is.na(py) & py > 0], co, by = "fips"); x[, y := fifelse(hidden == 1, b, n)]
  for (ctl in c("none", "controls")) {
    f <- if (ctl == "none") y ~ i(year, distress) | st^year else y ~ i(year, distress) + i(year, age65) + i(year, nhw) + i(year, lpop) + i(year, lpop2) + i(year, rx) | st^year + urbrur^year
    m <- fepois(f, x, offset = ~log(py), cluster = ~st); ct <- as.data.table(coeftable(m), keep.rownames = "term")[grepl(":distress$", term)]
    out[[length(out) + 1]] <<- data.table(source = lab, fill = b, model = ctl, year = as.integer(sub("year::([0-9]+):distress", "\\1", ct$term)), b = ct$Estimate, se = ct$`Std. Error`, n = nobs(m)) } }
run(p, "D77, 2010-2020"); run(w, "D176, 2018-2024")
# the change from 2018-2020 to 2021-2024 in the D176 file, as one coefficient
for (b in c(1, 5, 9)) { x <- merge(w[!is.na(py) & py > 0], co, by = "fips"); x[, `:=`(y = fifelse(hidden == 1, b, n), late = as.numeric(year >= 2021))]
  for (ctl in c("none", "controls")) {
    f <- if (ctl == "none") y ~ distress + distress:late | st^year else y ~ distress + distress:late + i(year, age65) + i(year, nhw) + i(year, lpop) + i(year, lpop2) + i(year, rx) | st^year + urbrur^year
    m <- fepois(f, x, offset = ~log(py), cluster = ~st)
    out[[length(out) + 1]] <- data.table(source = "D176, change 2021-2024 against 2018-2020", fill = b, model = ctl, year = NA_integer_, b = coef(m)[["distress:late"]], se = se(m)[["distress:late"]], n = nobs(m)) } }
r <- rbindlist(out); fwrite(r, a[3]); print(r[is.na(year)])
print(dcast(r, source + model + year ~ fill, value.var = "b")[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)], nrows = 200)
