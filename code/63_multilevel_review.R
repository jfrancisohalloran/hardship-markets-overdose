# New specifications for the cross-classified models of code/38, which runs unchanged.
# As code/49 does, this reads code/38, keeps everything before its two-line task dispatch (the data, the fitting and imputation functions),
# and replaces SPECS, so the record script stays as it is. 
#   order    the lasting-differences models with every subset of four blocks, demography (age 65+, white share, log population and its
#            square, urban class), prescribing, economic distress and connectivity: 16 fits per cell, from which code/64 computes hardship's
#            share entered first, entered last and averaged over orders (Shapley).
#   calendar the change-after-arrival models with calendar slopes, so Table 4 and Table S5 can be shown with and without them:
#            cal_ctl (calendar slopes plus the controls after arrival), then cal_distress, cal_connect and cal_both, each against cal_ctl.
#            cal_both is the same formula as code/38's, so it reproduces Table S8's calendar-slope rows.
#   division the window and year models with a Census-division intercept, and by window or year, beside state and drug market.
# Rscript code/63_multilevel_review.R <data dir> <set>:<panel>:<cell> <out dir> <38_multilevel_us.R>
#   set is order, calendar or division; panel is windows or years; cell is 1, 5, 9 or imputed, as in code/38.
a <- commandArgs(TRUE)
src <- readLines(a[4]); n <- length(src)
stopifnot(grepl("^p <- strsplit\\(task", src[n - 1]), grepl("^if \\(p\\[1\\] == \"placebo\"\\)", src[n]))
eval(parse(text = src[1:(n - 2)]))

# Census divisions by state FIPS (Census Bureau regions and divisions)
DIV <- c(`9` = 1, `23` = 1, `25` = 1, `33` = 1, `44` = 1, `50` = 1, `34` = 2, `36` = 2, `42` = 2, `17` = 3, `18` = 3, `26` = 3, `39` = 3, `55` = 3,
         `19` = 4, `20` = 4, `27` = 4, `29` = 4, `31` = 4, `38` = 4, `46` = 4, `10` = 5, `11` = 5, `12` = 5, `13` = 5, `24` = 5, `37` = 5, `45` = 5,
         `51` = 5, `54` = 5, `1` = 6, `21` = 6, `28` = 6, `47` = 6, `5` = 7, `22` = 7, `40` = 7, `48` = 7, `4` = 8, `8` = 8, `16` = 8, `30` = 8,
         `32` = 8, `35` = 8, `49` = 8, `56` = 8, `6` = 9, `41` = 9, `53` = 9)
cc$division <- unname(DIV[as.character(as.integer(substr(cc$fips, 1, 2)))])
stopifnot(!anyNA(cc$division))

# comps() as in code/38, plus the division terms when a model has them (their variance is part of the lasting or place-by-time share)
comps <- function(m, d) { v <- as.data.frame(VarCorr(m)); s <- setNames(v$vcov, v$grp); b <- fixef(m); tb <- c(0, b[grepl("^tf[0-9]+$", names(b))]); X <- getME(m, "X")
  keep <- !grepl("^tf[0-9]+$|^\\(Intercept\\)$", colnames(X)); fp <- if (any(keep)) drop(X[, keep, drop = FALSE] %*% b[keep]) else rep(0, nrow(X))
  L <- c("st", "market", "fips", "st:tf", "market:tf", "fips:tf", "division", "division:tf"); vv <- s[L]; vv[is.na(vv)] <- 0; names(vv) <- L
  list(v = c(time = var(tb), vv, fixed_other = var(fp)), b = b, se = sqrt(diag(as.matrix(vcov(m))))) }

demog <- "age65 + nhw + lpop + lpop2 + urbrur"; blocks <- list(D = demog, P = "rx", H = "distress", C = conn)
order_specs <- list()
for (k in 0:15) { use <- names(blocks)[bitwAnd(k, c(1, 2, 4, 8)) > 0]
  order_specs[[paste0("o_", if (length(use)) paste(use, collapse = "") else "none")]] <- paste(c("tf", unlist(blocks[use])), collapse = " + ") }
y <- SPECS$years
cal_t <- "tf:(age65 + nhw + lpop + rx + distress + interstate + mail_near)"
cal_specs <- list(post_ctl = y$post_ctl,
  cal_ctl = paste("tf", ctl, "distress", conn, "EARLY", cal_t, "post", "post:(age65 + nhw + lpop + rx)", sep = " + "),
  cal_distress = paste("tf", ctl, "distress", conn, "EARLY", cal_t, "post", "post:(age65 + nhw + lpop + rx)", "post:distress", sep = " + "),
  cal_connect = paste("tf", ctl, "distress", conn, "EARLY", cal_t, "post", "post:(age65 + nhw + lpop + rx)", "post:(interstate + mail_near)", sep = " + "),
  cal_both = y$cal_both)
stopifnot(identical(cal_specs$cal_both, paste("tf", ctl, "distress", conn, "EARLY", cal_t, "post", "post:(age65 + nhw + lpop + rx)", "post:distress", "post:(interstate + mail_near)", sep = " + ")))
dv <- "(1 | division) + (1 | division:tf)"
div_specs <- list(windows = list(base_div = paste("tf", dv, sep = " + "), ctl_div = paste(SPECS$windows$ctl, dv, sep = " + ")),
                  years = list(post_ctl_div = paste(y$post_ctl, dv, sep = " + ")))

p <- strsplit(a[2], ":")[[1]]; set <- p[1]; panel <- p[2]; cell <- p[3]
SPECS[[panel]] <- switch(set, order = { stopifnot(panel == "windows"); order_specs }, calendar = { stopifnot(panel == "years"); cal_specs },
                         division = div_specs[[panel]], stop("set must be order, calendar or division"))
print(SPECS[[panel]])
out0 <- out; out <- file.path(out0, set); dir.create(out, showWarnings = FALSE, recursive = TRUE)
run(panel, cell)
