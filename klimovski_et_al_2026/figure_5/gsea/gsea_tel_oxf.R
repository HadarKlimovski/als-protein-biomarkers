library(data.table)
library(fgsea)

sets <- gmtPathways("data/genesets_reactome_gobp.gmt")
inputs <- c(TEL = "data/TEL_full_proteome_wide_M0_M1.csv",
            OXF = "data/OXF_full_proteome_wide_U_M0.csv")
dir.create("results", showWarnings = FALSE)

for (cohort in names(inputs)) {
  cox <- fread(inputs[[cohort]])[model == "M0"]
  z <- with(cox, setNames(beta / se, protein))
  z <- sort(z[is.finite(z)], decreasing = TRUE)
  set.seed(1)
  res <- fgsea(sets, z, minSize = 10, maxSize = 500, nPermSimple = 5000)
  res[, leadingEdge := vapply(leadingEdge, paste, "", collapse = ";")]
  fwrite(res, sprintf("results/gsea_%s_full_M0.csv", cohort))
}
