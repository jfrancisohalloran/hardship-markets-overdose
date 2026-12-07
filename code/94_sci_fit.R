# code/38's base cross-classified
# model of the seven windows, with the drug-market level replaced by regions drawn from social connectedness (code/93), exactly as
# code/38's placebo() replaces it with a random map. The model, its random effects and the variance components are code/38's own:
# this script reads code/38, drops its last two lines (the task dispatch) and runs the rest, so nothing is retyped.
# Rscript 94_sci_fit.R <data dir of code/38> <sci_regions.csv> <out dir> <map: sci10, sci22 or sci50> <hidden value: 1, 5 or 9> <38_multilevel_us.R>
src <- readLines(commandArgs(TRUE)[6])
drop <- grepl("^p <- strsplit\\(task", src) | grepl("^if \\(p\\[1\\] == \"placebo\"\\)", src)
stopifnot(sum(drop) == 2)
eval(parse(text = src[!drop]))   # code/38 reads its own a[1] (data dir) and a[3] (out dir) from this script's arguments
a <- commandArgs(TRUE); map <- a[4]; b <- as.integer(a[5])
sr <- read.csv(a[2], colClasses = c(fips = "character"))
sr$fips <- formatC(as.integer(sr$fips), width = 5, flag = "0")
stopifnot(all(nchar(cc$fips) == 5), all(cc$fips %in% sr$fips))
cc <- merge(cc, sr[, c("fips", map)], by = "fips")
d <- load_panel("windows")
d$y <- ifelse(d$hidden == 1, b, d$n); d$market <- factor(d[[map]])
cat("counties", length(unique(d$fips)), "; regions", nlevels(d$market), "; rows", nrow(d), "\n")
m <- fit1("tf", d)
dir.create(a[3], showWarnings = FALSE, recursive = TRUE)
saveRDS(comps(m, d)$v, file.path(a[3], sprintf("sci_%s_%d.rds", map, b)))
print(round(comps(m, d)$v, 5))
