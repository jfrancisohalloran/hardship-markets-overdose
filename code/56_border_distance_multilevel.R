# Does distance from the Mexican border explain the lasting differences between places? 
# The 22 DEA heroin-market regions explained as much as random regions, and Cunningham et al. 2010 show heroin purity falling and then
# rising with distance from the border, so supply looks like a gradient from entry points. This runs code/38's windows panel with the
# controls, then the controls plus log road travel time to the nearest Mexican-border port and its square (the companion county study's tt_poe_log), and
# reports how much of the lasting place variance, and of its state, market and county parts, the two terms remove.
# Rscript 56_border_distance_multilevel.R <data dir> <windows:cell> <out dir> <border csv: fips, tt_poe_log> <38_multilevel_us.R>
# Rscript 56_border_distance_multilevel.R <data dir> summary <out dir>
a <- commandArgs(TRUE)
if (a[2] == "summary") {
  rows <- list()
  for (f in list.files(a[3], "^fit_windows_.*\\.rds$", full.names = TRUE)) {
    r <- readRDS(f); cell <- sub("^fit_windows_(.*)\\.rds$", "\\1", basename(f))
    rem <- function(to, keys) 100 * (1 - sum(r[[to]]$v[keys]) / sum(r$ctl$v[keys]))
    for (sp in c("border", "distress", "border_distress")) for (pt in list(c("lasting place", "st,market,fips"), c("state", "st"), c("market", "market"), c("county", "fips")))
      rows[[length(rows) + 1]] <- data.frame(cell, spec = sp, part = pt[1], removed = rem(sp, strsplit(pt[2], ",")[[1]]))
    for (sp in c("border", "border_distress")) for (k in intersect(c("border", "border2", "distress"), names(r[[sp]]$b)))
      rows[[length(rows) + 1]] <- data.frame(cell, spec = sp, part = paste("coefficient", k), removed = NA, b = r[[sp]]$b[[k]], se = r[[sp]]$se[[k]])
  }
  s <- do.call(plyr_free_rbind <- function(l) { n <- unique(unlist(lapply(l, names))); do.call(rbind, lapply(l, function(x) { x[setdiff(n, names(x))] <- NA; x[n] })) }, list(rows))
  write.csv(s, file.path(a[3], "border_distance_multilevel.csv"), row.names = FALSE); print(s, row.names = FALSE); quit(save = "no")
}
src <- readLines(a[5]); n <- length(src)
stopifnot(grepl("^p <- strsplit\\(task", src[n - 1]), grepl("^if \\(p\\[1\\] == \"placebo\"\\)", src[n]))
eval(parse(text = src[1:(n - 2)]))
bd <- read.csv(a[4], colClasses = c(fips = "character")); bd$fips <- formatC(as.integer(bd$fips), width = 5, flag = "0")
x <- bd$tt_poe_log[match(cc$fips, bd$fips)]; stopifnot(!anyNA(x))
cc$border <- (x - mean(x)) / sd(x); cc$border2 <- cc$border^2
cat("border travel time: r with distress", round(cor(cc$border, cc$distress), 3), "; with interstate", round(cor(cc$border, cc$interstate), 3), "\n")
w <- SPECS$windows
SPECS$windows <- list(ctl = w$ctl, border = paste(w$ctl, "border + border2", sep = " + "), distress = w$distress, border_distress = paste(w$distress, "border + border2", sep = " + "))
print(SPECS$windows)
p <- strsplit(a[2], ":")[[1]]
run(p[1], p[2])
