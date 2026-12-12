# GOCSMA: Genomic Optimum Contribution Selection and Mate Allocation

This repository contains Julia scripts for genomic optimum contribution selection (GOCS) and mate allocation (MA) using `JuMP`, together with an AI-REML GBLUP solver.

## Citation

Please see the paper:  
Waldmann, P. (2025). *Genomic Optimum Contribution Selection and Mate Allocation Using JuMP*. Bioinformatics Advances: https://doi.org/10.1093/bioadv/vbaf259

## Data & Dependencies

* **Data:** Genomic markers (SNPs coded `0`, `1`, `2`) are available in `QTLMAS2010gen.zip`, and the true breeding values and sex indicators are in `tbv.txt`.
* **Required Julia packages:** `DelimitedFiles`, `Statistics`, `Printf`, `LinearAlgebra`, `JuMP`, `COSMO`, `SCIP`, `Plots` (and `Missings` for `GBLUPAIREML.jl`).

---

## Scripts

### `GOCSMAQTLMAS.jl` (Original)
The original script from Waldmann (2025) performing two-stage genomic optimum contribution selection (Stage 1, solved with `COSMO`) and binary/integer mate allocation (Stage 2, solved with `SCIP`) on the QTLMAS2010 dataset.

### `GOCSMAQTLMAS_v2.jl` (Updated)
An updated version of the GOCSMA pipeline that controls realized parental group coancestry ($\frac{1}{2}w^\top G w$) in the final mating plan and reports it alongside genetic gain and average mate relationship ($\theta_f$):

* **Stage 1 contribution caps:** Adds per-dam (`kappad`) and optional per-sire (`kappas_max`) mating limits directly to Stage 1 continuous OCS.
* **Configurable Stage 2 (`stage2_mode`):**
  * `:fixed_counts` *(default, recommended)* — Rounds Stage 1 continuous contributions to integer mating counts (largest-remainder) and locks them as exact equality constraints in Stage 2, minimizing unweighted pair coancestry. Solves in $\le 1\text{ s}$ and preserves Stage 1's genetic gain and group-coancestry budget.
  * `:scip_miqp` *(alternative)* — Keeps Stage 2 free to choose parent mating counts under the original contribution-weighted objective while enforcing the exact quadratic group-coancestry constraint ($\frac{1}{2}w^\top G w \le \theta$) directly in `SCIP`.
* **Post-allocation check:** Recomputes and prints the realized group coancestry $\frac{1}{2}w^\top G w$ of both the binary and integer mating plans.

### `GBLUPAIREML.jl`
Performs GBLUP using the Average Information Restricted Maximum Likelihood (AI-REML) algorithm, with support for missing phenotypes (`NA`), multiple random effects, and an optional G×E Random Regression Model (RRM).

* **Inputs:** A phenotype file (single column or specified `pheno_col`), a marker file with SNPs coded `0`, `1`, or `2` without missing data, an optional fixed-effects/covariate file (defaults to an intercept-only model when set to `nothing`), and an optional random-effects file.
* **Outputs:** Exports GEBVs (`GEBV_output.csv`), variance components (`var_comps.csv`), the VanRaden genomic relationship matrix (`G_matrix.csv`), and standardized or dynamic PEV matrices. When `tbv_file` is provided, it also writes a drop-in GOCSMA-formatted file (e.g., `QTLMAS2010_GEBV_for_GOCSMA.txt`) with estimated GEBVs placed directly into column 5.
* Configure input/output file names and model options in the execution block at the bottom of the script.
