# The no-effect simulation for the multilevel models of change after arrival, without and with
# calendar slopes (Table S8's multilevel rows), so each design is judged against its own fill artifact under the rule shared with the companion county study
# ("beyond the fill" = outside the 5th to 95th percentile of the no-effect worlds in the same design). code/55 simulated only the county
# design, and the verifier found that its artifact has not been shown to carry over to these models. 
# As code/49 does, this reads code/38 up to its task dispatch (data, fitting and imputation functions) and leaves code/38 unchanged.
# The null: code/38's post_ctl model (the controls after arrival, nothing for distress or connectivity after arrival), fitted to the
# half-year years panel with hidden cells at 3; deaths are drawn from its fitted means, counts of 1-9 are hidden and filled with 1, 5 or 9
# (and, with "imputed", imputed as code/38 does), and post_both and cal_both are refitted.
# Rscript code/66_ml_noeffect_sim.R <half-year data dir> <first world> <last world> <out dir> <38_multilevel_us.R> [imputed]
a <- commandArgs(TRUE); dir_h <- a[1]; w1 <- as.integer(a[2]); w2 <- as.integer(a[3]); out_dir <- a[4]
fills <- c(1, 5, 9, if (length(a) > 5 && a[6] == "imputed") "imputed")   # set before code/38 is read, since it reassigns a
src <- readLines(a[5]); n <- length(src)
stopifnot(grepl("^p <- strsplit\\(task", src[n - 1]), grepl("^if \\(p\\[1\\] == \"placebo\"\\)", src[n]))
args_38 <- c(dir_h, "years:3", out_dir); commandArgs <- function(trailingOnly = TRUE) args_38   # code/38 reads its three arguments at the top
eval(parse(text = src[1:(n - 2)])); rm(commandArgs)
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
d0 <- load_panel("years"); d0$EARLY <- (d0$early_z1 + d0$early_z9) / 2; d0$y <- ifelse(d0$hidden == 1, 3, d0$n)
m0 <- fit1(SPECS$years$post_ctl, d0); mu <- predict(m0, type = "response")
cat("null fitted: mean", round(mean(mu), 3), "\n"); rows <- list()
pick <- function(b, pat) { k <- grep(pat, names(b)); if (length(k) == 1) unname(b[k]) else NA_real_ }
for (w in w1:w2) { set.seed(20261119 + w); d <- d0; d$ys <- rpois(nrow(d), mu); hid <- d$ys >= 1 & d$ys <= 9; d$hidden <- as.integer(hid)
  for (b in fills) { d$y <- if (b == "imputed") ifelse(hid, 5, d$ys) else ifelse(hid, as.numeric(b), d$ys)
    for (sp in c("post_both", "cal_both")) { t0 <- Sys.time(); fx <- SPECS$years[[sp]]
      m <- tryCatch(fit1(fx, d), error = function(e) NULL); if (is.null(m)) next; cf <- fixef(m)
      if (b == "imputed") { dd <- d; mm <- m; for (it in 1:3) { dd <- impute(mm, dd, runif); mm <- fit1(fx, dd) }; cf <- fixef(mm) }
      rows[[length(rows) + 1]] <- data.frame(world = w, fill = b, spec = sp, hardship = pick(cf, "^(post:distress|distress:post)$"),
        interstate = pick(cf, "^(post:interstate|interstate:post)$"), mail = pick(cf, "^(post:mail_near|mail_near:post)$"))
      cat("world", w, "fill", b, sp, "minutes", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n"); flush.console() } }
  write.csv(do.call(rbind, rows), file.path(out_dir, sprintf("ml_noeffect_%03d_%03d.csv", w1, w2)), row.names = FALSE) }
