args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript dec4_cross_validation.R <mc_csv_path> <output_dir>")
}

mc_csv <- args[1]
out_dir <- args[2]
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

path_df <- read.csv(mc_csv)
n_paths <- nrow(path_df)

t_res <- t.test(path_df$hyean_outperf_pctp, mu = 0)
mean_outperf <- mean(path_df$hyean_outperf_pctp)
t_stat <- unname(t_res$statistic)
p_val <- t_res$p.value

fit <- lm(
  hyean_outperf_pctp ~ double_macro_shock + ueda_fx_shock + thin_liq_whipsaw + tax_sell_pressure,
  data = path_df
)

summary_file <- file.path(out_dir, "dec4_r_summary.txt")
sink(summary_file)
cat("=== R Cross-Validation: Dec 4th Week Double Macro, Thin Liquidity & Year-End Flows ===\n")
cat(sprintf(
  "Paths: %d | Mean Hyean Outperformance: %+.4f%%p | t-stat: %.4f | p-value: %.3e\n\n",
  n_paths, mean_outperf, t_stat, p_val
))
print(summary(fit))
sink()

cat(sprintf("[R OK] Saved %s (Mean Outperf: %+.4f%%p)\n", summary_file, mean_outperf))
