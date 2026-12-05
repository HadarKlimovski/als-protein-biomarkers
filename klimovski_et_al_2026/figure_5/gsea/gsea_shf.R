library(data.table)
library(survival)
library(fgsea)

clin <- fread("data/AMBRoSIA_prot_data_with_clin.csv", encoding = "UTF-8")
endpoint <- fread("data/ambrosia_survival_endpoint.tsv")
clin[, ID := as.character(ID)]
d <- merge(clin, endpoint, by = "ID")[Diagnosis == "MND" & `MND Variant` == "ALS"]
d[, sex := fifelse(Gender == "Male", 1, fifelse(Gender == "Female", 0, NA_real_))]

prot <- names(d)[which(names(d) == "ABCF3"):ncol(d)]
prot <- setdiff(prot[vapply(d[, ..prot], is.numeric, TRUE)], c("time_months", "event"))

cox_z <- function(p) {
  x <- na.omit(d[, c("time_months", "event", "Age", "sex", p), with = FALSE])
  if (nrow(x) < 20) return(NA_real_)
  setnames(x, p, "protein")
  fit <- tryCatch(coxph(Surv(time_months, event) ~ protein + Age + sex, data = x),
                  error = function(e) NULL)
  if (is.null(fit)) NA_real_ else summary(fit)$coefficients["protein", "z"]
}

z <- setNames(vapply(prot, cox_z, 0), prot)
z <- sort(z[is.finite(z)], decreasing = TRUE)

sets <- gmtPathways("data/genesets_reactome_gobp.gmt")
set.seed(1)
res <- fgsea(sets, z, minSize = 10, maxSize = 500, nPermSimple = 5000)
res[, leadingEdge := vapply(leadingEdge, paste, "", collapse = ";")]
dir.create("results", showWarnings = FALSE)
fwrite(res[order(padj)], "results/gsea_SHF_survival_M1.csv")
