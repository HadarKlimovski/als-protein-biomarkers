# find this folder: Rscript (--file), RStudio "Source" (source() keeps the path), RStudio editor, else the working directory
source(file.path((function() { a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); if (length(f)) return(dirname(normalizePath(f[1]))); for (i in rev(seq_len(sys.nframe()))) { o <- sys.frame(i)$ofile; if (!is.null(o)) return(dirname(normalizePath(o))) }; if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) { p <- rstudioapi::getSourceEditorContext()$path; if (nzchar(p)) return(dirname(normalizePath(p))) }; getwd() })(), "R", "common.R"))
# 00_check_environment.R
# ======================
# I check that this machine can run the pipeline before any data are touched. I read no data and fit no model.
#   - the R version
#   - every package the numbered scripts use: installed or not, its version, the version I tested with, and the
#     install.packages() command for anything missing
#   - whether Arial is available to the figure devices (common.R falls back to "sans" otherwise), whether ragg and
#     which PDF device save_plot() will use
#   - how many cores --jobs can use, and whether the output folder is writable
# survival is sourced by R/common.R before I start; it ships with every R installation as a recommended package.
#
# Usage
#   Rscript 00_check_environment.R [--outdir results] [--cohort oxford]
#
# Output
#   results/<cohort>/00_environment/00_environment.txt   the same report as on screen (no data, nothing private)
# Exit status 1 if a required package is missing or does not load, 0 otherwise.

args <- parse_args(STD_ARGS)

# package, tested version, what needs it
PKGS <- list(
  c("survival", "3.8.6", "Cox models, Kaplan-Meier (all scripts)"),
  c("flexsurv", "2.3.2", "parametric survival models"),
  c("rstpm2", "1.7.1", "flexible parametric (Royston-Parmar) models"),
  c("mice", "3.19.0", "multiple imputation (03)"),
  c("lme4", "2.0.1", "mixed models (09 longitudinal)"),
  c("lmerTest", "3.2.1", "p-values for mixed models (09)"),
  c("nlme", "3.1.169", "mixed models with correlation structures (09)"),
  c("timeROC", "0.4.1", "time-dependent AUC"),
  c("jsonlite", "2.0.0", "machine-readable summaries"),
  c("future", "1.70.0", "parallel back end (--jobs)"),
  c("future.apply", "1.20.2", "parallel loops (--jobs)"),
  c("data.table", "1.18.4", "reading the cohort file (loader)"),
  c("ggplot2", "4.0.3", "figures"),
  c("patchwork", "1.3.2", "multi-panel figures"),
  c("ggrepel", "0.9.6", "non-overlapping labels (selection-rules figure)"),
  c("rms", "8.1.1", "splines, calibration"),
  c("car", "3.1.5", "variance inflation, tests"),
  c("zip", "2.3.3", "zipping the results folder"),
  c("broom", "1.0.13", "tidy model output"),
  c("scales", "1.4.0", "axis formatting"),
  c("matrixStats", "1.5.0", "fast row/column summaries"),
  c("survminer", "0.5.2", "survival helpers (cut points)"),
  c("ragg", "1.5.2", "PNG device that embeds Arial"),
  c("systemfonts", "1.3.2", "finding Arial"))
R_TESTED <- "4.5.2"

say("Environment check, ", format(Sys.time(), "%Y-%m-%d %H:%M"))
say("R ", as.character(getRversion()), " (tested with R ", R_TESTED, ") on ", R.version$platform)
if (getRversion() < "4.1.0") say("  [ERROR] R 4.1 or newer is needed")
say("")
say(sprintf("  %-8s %-14s %-12s %-10s %s", "status", "package", "installed", "tested", "needed for"))
missing <- character()
for (p in PKGS) {
  name <- p[1]
  st <- tryCatch({
    ok <- suppressPackageStartupMessages(requireNamespace(name, quietly = TRUE))
    if (ok) list(ok = TRUE, v = as.character(utils::packageVersion(name)), msg = "") else
      list(ok = FALSE, v = "-", msg = "not installed")
  }, error = function(e) list(ok = FALSE, v = "-", msg = paste("does not load:", conditionMessage(e))))
  if (!st$ok) {
    missing <- c(missing, name)
    say(sprintf("  %-8s %-14s %-12s %-10s %s  (%s)", "[ERROR]", name, st$v, p[2], p[3], st$msg))
  } else {
    old <- utils::compareVersion(st$v, p[2]) < 0
    say(sprintf("  %-8s %-14s %-12s %-10s %s%s", if (old) "[WARN]" else "[ok]", name, st$v, p[2], p[3],
                if (old) "  older than tested: may work, not tried" else ""))
  }
}

say("")
say("Fonts and graphics devices")
arial <- tryCatch({
  m <- systemfonts::match_fonts("Arial")
  if (nrow(m) && grepl("arial", basename(m$path[1]), ignore.case = TRUE)) paste("found:", m$path[1]) else
    paste("NOT found: systemfonts would substitute", basename(m$path[1]))
}, error = function(e) paste("cannot check (systemfonts:", conditionMessage(e), ")"))
say("  Arial ", arial)
say("  figure font used by theme_paper(): ", FONT, if (FONT != "Arial") "  -> figures will use the default sans font; install Arial to match the paper" else "")
# I draw a word in the figure font on the PNG device and report what happened; the PDF device is the one
# .pdf_device() in R/common.R finds working (cairo, then quartz on macOS, then base pdf with Helvetica).
try_device <- function(open) {
  f <- tempfile()
  msg <- tryCatch(withCallingHandlers({
    open(f)
    graphics::plot.new(); graphics::text(0.5, 0.5, "Arial test", family = FONT)
    grDevices::dev.off()
    if (file.exists(f) && file.size(f) > 0) "works" else "opened but wrote no file"
  }, warning = function(w) invokeRestart("muffleWarning")),
  error = function(e) { while (grDevices::dev.cur() > 1) grDevices::dev.off(); paste("FAILS:", conditionMessage(e)) })
  unlink(f)
  msg
}
say("  ragg PNG device: ", if (requireNamespace("ragg", quietly = TRUE)) try_device(function(f) ragg::agg_png(f, 300, 300)) else
  "not installed (base png device; Arial may not embed)")
pd <- .pdf_device()
say("  PDF device used by save_plot(): ", switch(pd$name,
    cairo = "cairo_pdf (Arial embedded)",
    quartz = "quartz pdf (macOS; cairo does not load here)",
    pdf_sans = "base pdf with Helvetica (cairo and quartz do not work here; Helvetica has Arial's metrics)",
    none = "NONE works: figures are written as PNG only"))
say("")
say("Machine")
cores <- tryCatch(parallel::detectCores(), error = function(e) NA)
say("  cores: ", cores, "; --jobs default ", STD_ARGS$jobs, if (!is.na(cores) && cores < STD_ARGS$jobs) "  -> use --jobs with a smaller value" else "")
od <- out_dir(args, "00_environment")
w <- file.access(od, 2) == 0
say("  output folder ", normalizePath(od), if (w) " is writable" else " is NOT writable")

say("")
if (length(missing)) {
  say(length(missing), " required package(s) missing or broken. To install them:")
  say("  install.packages(c(", paste0('"', missing, '"', collapse = ", "), "))")
} else say("All required packages load.")
write_log(file.path(od, "00_environment.txt"))
end_script(if (length(missing) || !w) 1 else 0)
