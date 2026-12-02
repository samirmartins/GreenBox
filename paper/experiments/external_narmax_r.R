# R narmax library (Ayala, Gritti & Coelho, SoftwareX 2020) on the six benchmarks.
# FROLS term selection with its default stopping rule (rho = 0.01), same NARX structure (degree, ny, nu)
# and max-abs scaling as GreenBox, free-run simulation (K = 0) on the validation record.
#
#   Rscript paper/experiments/external_narmax_r.R          (from the repository root)
# Results: paper/results/windows/external_narmax_r.json

suppressMessages(library(narmax))
cfg <- jsonlite::fromJSON("paper/experiments/external_config.json")
out <- list()
for (k in names(cfg)) {
  c <- cfg[[k]]
  T <- read.csv(file.path("examples", c$file))
  if (c$mode == "split") {
    n <- c$n_train; ue <- T[1:n, 1]; ye <- T[1:n, 2]; uv <- T[(n + 1):nrow(T), 1]; yv <- T[(n + 1):nrow(T), 2]
  } else {
    ue <- na.omit(T$uEst); ye <- na.omit(T$yEst); uv <- na.omit(T$uVal); yv <- na.omit(T$yVal)
  }
  su <- max(abs(ue)); sy <- max(abs(ye))
  ue <- as.numeric(ue / su); ye <- as.numeric(ye / sy); uv <- as.numeric(uv / su); yv <- as.numeric(yv / sy)
  res <- tryCatch({
    t0 <- Sys.time()
    m <- narx(c$ny, c$nu, c$degree)
    m <- estimate(m, ye, ue)
    secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    p <- invisible(capture.output(pr <- predict(m, yv, uv, K = 0)))
    d <- pr$dfpred
    yt <- d$y; ys <- d$yh
    dir.create("paper/results/windows/external_sim", showWarnings = FALSE, recursive = TRUE)
    write.csv(data.frame(y = ys * sy), file.path("paper/results/windows/external_sim", paste0(k, "_R_narmax.csv")), row.names = FALSE)
    ok <- all(is.finite(ys)) && max(abs(ys)) < 1e6 * max(abs(yt))
    r2 <- if (ok) 1 - sum((yt - ys)^2) / sum((yt - mean(yt))^2) else NA
    list(terms = length(m$terms), val_r2 = r2, val_rmse_phys = if (ok) sqrt(mean((yt - ys)^2)) * sy else NA,
         diverged = !ok, seconds = secs)
  }, error = function(e) list(error = conditionMessage(e)))
  out[[k]] <- res
  cat(sprintf("%-20s %s\n", k, if (!is.null(res$error)) paste("error:", res$error) else
    sprintf("%d terms, R2 %s", res$terms, if (res$diverged) "diverged" else sprintf("%.4f", res$val_r2))))
}
writeLines(jsonlite::toJSON(out, auto_unbox = TRUE, pretty = TRUE, na = "null"), "paper/results/windows/external_narmax_r.json")
