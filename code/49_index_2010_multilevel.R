# With hardship measured in 2008-2012 rather than 2000, does it remove more of the lasting differences between places,
# or any of the change after arrival? Runs code/38 unchanged except for the specs: the windows panel fits the controls model, the 2000 index and the 2010
# index; the years panel fits the post-arrival controls model and post-arrival hardship, each once with the 2000 index and once with the 2010 index
# (the 2010 index replaces the 2000 one in both its main effect and its post-arrival term). 
# Rscript code/49_index_2010_multilevel.R <data dir> <panel:cell> <out dir> <index_2010 csv> <38_multilevel_us.R>
# Rscript code/49_index_2010_multilevel.R <data dir> summary <out dir>          writes index_2010_multilevel.csv from the saved fits
a <- commandArgs(TRUE)
if (a[2] == "summary") {
  lp <- c("st", "market", "fips"); rows <- list()
  for (f in list.files(a[3], "^fit_(windows|years)_.*\\.rds$", full.names = TRUE)) {
    r <- readRDS(f); pc <- strsplit(sub("^fit_(.*)\\.rds$", "\\1", basename(f)), "_")[[1]]
    rem <- function(from, to, keys) 100 * (1 - sum(r[[to]]$v[keys]) / sum(r[[from]]$v[keys]))
    coef <- function(sp, k) c(b = unname(r[[sp]]$b[k]), se = unname(r[[sp]]$se[k]))
    if (pc[1] == "windows") for (ix in c("2000", "2010")) { sp <- if (ix == "2000") "distress" else "distress10"; k <- if (ix == "2000") "distress" else "distress10"
      rows[[length(rows) + 1]] <- data.frame(panel = "windows", cell = pc[2], index = ix, part = "lasting differences between places", removed = rem("ctl", sp, lp), b = coef(sp, k)[["b"]], se = coef(sp, k)[["se"]]) }
    if (pc[1] == "years") for (ix in c("2000", "2010")) { fr <- if (ix == "2000") "post_ctl" else "post_ctl10"; to <- if (ix == "2000") "post_distress" else "post_distress10"
      k <- grep(if (ix == "2000") "^(post:distress|distress:post)$" else "^(post:distress10|distress10:post)$", names(r[[to]]$b), value = TRUE)
      for (pt in list(c("state by year", "st:tf"), c("market by year", "market:tf"), c("county by year", "fips:tf")))
        rows[[length(rows) + 1]] <- data.frame(panel = "years", cell = pc[2], index = ix, part = paste(pt[1], "after arrival"), removed = rem(fr, to, pt[2]), b = coef(to, k)[["b"]], se = coef(to, k)[["se"]]) }
  }
  s <- do.call(rbind, rows); s[, c("removed", "b", "se")] <- round(s[, c("removed", "b", "se")], 4)
  write.csv(s, file.path(a[3], "index_2010_multilevel.csv"), row.names = FALSE); print(s, row.names = FALSE); quit(save = "no")
}
src <- readLines(a[5]); n <- length(src)
# code/38 ends with its two-line task dispatch; everything before it reads the counties and defines the specs and the fitting functions
stopifnot(grepl("^p <- strsplit\\(task", src[n - 1]), grepl("^if \\(p\\[1\\] == \"placebo\"\\)", src[n]))
eval(parse(text = src[1:(n - 2)]))
ix <- read.csv(a[4], colClasses = c(fips = "character"))
cc$distress10 <- ix$index_2010[match(cc$fips, ix$fips)]
stopifnot(!anyNA(cc$distress10))
cat("distress in counties.csv: mean", round(mean(cc$distress), 3), "sd", round(sd(cc$distress), 3), "; r with the 2010 index", round(cor(cc$distress, cc$distress10), 3), "\n")
cc$distress10 <- (cc$distress10 - mean(cc$distress10)) / sd(cc$distress10)
w <- SPECS$windows; y <- SPECS$years
SPECS$windows <- list(ctl = w$ctl, distress = w$distress, distress10 = sub("\\+ distress$", "+ distress10", w$distress))
SPECS$years <- list(post_ctl = y$post_ctl, post_distress = y$post_distress, post_ctl10 = gsub("distress", "distress10", y$post_ctl), post_distress10 = gsub("distress", "distress10", y$post_distress))
stopifnot(grepl("distress10$", SPECS$windows$distress10), !grepl("distress\\b(?!10)", SPECS$years$post_distress10, perl = TRUE))
print(SPECS)
p <- strsplit(a[2], ":")[[1]]
run(p[1], p[2])
