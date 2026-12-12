# ==============================================================================
# GBLUP AI-REML SOLVER (With GxE Random Regression & GOCSMA Export)
# ==============================================================================
# True O(m * n^2) AI-REML with backtracking line search, Levenberg-Marquardt
# damping, rank-revealing fixed-effect design matrix construction, and exact
# post-convergence BLUP / dynamic PEV calculation.
# Standard-library only (Julia 1.7+).

using DelimitedFiles, Statistics, LinearAlgebra, Printf, Missings

# ------------------------------------------------------------------------------
# Internal Numerical Helpers
# ------------------------------------------------------------------------------

function _symmetrize!(A::Matrix{Float64})
    n = size(A, 1)
    @inbounds for j in 1:n
        for i in 1:(j - 1)
            avg = 0.5 * (A[i, j] + A[j, i])
            A[i, j] = avg
            A[j, i] = avg
        end
    end
    return A
end

# Zero-dependency erfc approximation (Abramowitz & Stegun 7.1.26, max err 1.5e-7)
function _erfc_as7126(x::Float64)
    x < 0.0 && return 2.0 - _erfc_as7126(-x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
           t * (-1.453152027 + t * 1.061405429))))
    return poly * exp(-x * x)
end

# Survival function for 0.5 * chi2(1) + 0.5 * chi2(2) (Stram & Lee, 1994)
function _lrt_mixture_pval(lrt::Float64)
    lrt <= 0.0 && return 1.0
    p_chi1 = _erfc_as7126(sqrt(lrt / 2.0))
    p_chi2 = exp(-lrt / 2.0)
    return 0.5 * (p_chi1 + p_chi2)
end

function _project_vc(sigma::Vector{Float64}, run_rrm::Bool; eps::Float64 = 1e-8)
    s = copy(sigma)
    if run_rrm
        v_int, v_slp, v_cov = s[1], s[2], s[3]
        if v_int <= eps || v_slp <= eps || (v_int * v_slp - v_cov * v_cov) <= eps
            S_mat = Symmetric([v_int v_cov; v_cov v_slp])
            vals, vecs = eigen(S_mat)
            vals_bent = max.(vals, 1e-6)
            S_bent = vecs * Diagonal(vals_bent) * vecs'
            s[1] = S_bent[1, 1]
            s[2] = S_bent[2, 2]
            s[3] = S_bent[1, 2]
        end
        @inbounds for i in 4:length(s)
            s[i] = max(s[i], eps)
        end
    else
        @inbounds for i in eachindex(s)
            s[i] = max(s[i], eps)
        end
    end
    return s
end

function _build_design_matrix(
    X_raw::AbstractMatrix,
    observed_idx::BitVector;
    categorical_cols = nothing
)
    n_obs = size(X_raw, 1)
    cols = Vector{Vector{Float64}}()
    push!(cols, ones(Float64, n_obs))

    # Skip column 1 if it is already an intercept
    start_col = 1
    if size(X_raw, 2) > 0
        has_intercept = try
            all(x -> Float64(x) == 1.0, @view X_raw[:, 1])
        catch
            false
        end
        if has_intercept
            start_col = 2
        end
    end

    for col_idx in start_col:size(X_raw, 2)
        current_col = @view X_raw[:, col_idx]
        is_cat = isnothing(categorical_cols) ? true : (col_idx in categorical_cols)

        if !is_cat
            vals = Float64.(current_col)
            lo, hi = extrema(vals[observed_idx])
            if hi > lo
                push!(cols, vals)
            end
            continue
        end

        unique_levels = try
            sort(unique(current_col))
        catch
            sort(unique(current_col); by = string)
        end
        n_levels = length(unique_levels)

        if n_levels <= 1
            continue # Constant column duplicates the intercept
        elseif n_levels == 2
            baseline = (0.0 in unique_levels) ? 1.0 : unique_levels[1]
            push!(cols, Float64.(current_col .== baseline))
        else
            for i in 2:n_levels
                push!(cols, Float64.(current_col .== unique_levels[i]))
            end
        end
    end

    X_full = reduce(hcat, cols)

    # Guarantee full column rank on observed rows via pivoted QR
    X_obs_raw = X_full[observed_idx, :]
    F_qr = qr(X_obs_raw, ColumnNorm())
    diag_r = abs.(diag(F_qr.R))
    r_max = isempty(diag_r) ? 1.0 : diag_r[1]
    tol_qr = max(size(X_obs_raw)...) * eps(Float64) * r_max
    rank_x = count(>(tol_qr), diag_r)
    keep_cols = sort(F_qr.p[1:rank_x])

    return X_full[:, keep_cols]
end

function _eval_reml_state!(
    V_buf::Matrix{Float64},
    sigma::Vector{Float64},
    y_obs::Vector{Float64},
    X_obs::Matrix{Float64},
    K_obs::Vector{Matrix{Float64}}
)
    n = length(y_obs)
    fill!(V_buf, 0.0)
    @inbounds for k in eachindex(K_obs)
        s = sigma[k]
        K = K_obs[k]
        @. V_buf += s * K
    end
    s_e = sigma[end]
    @inbounds for i in 1:n
        V_buf[i, i] += s_e
    end

    F = cholesky!(Symmetric(V_buf); check = false)
    !issuccess(F) && return nothing
    logdet_V = logdet(F)

    V_inv = inv(F) # Uses LAPACK dpotri internally
    Vinv_X = V_inv * X_obs
    Xt_Vinv_X = X_obs' * Vinv_X

    F_X = cholesky!(Symmetric(Xt_Vinv_X); check = false)
    !issuccess(F_X) && return nothing
    logdet_X = logdet(F_X)

    # P = V^-1 - W W^T where W = V^-1 X U^-1
    W = Vinv_X / F_X.U
    P = V_inv - W * W'
    _symmetrize!(P)

    Py = P * y_obs
    logL = -0.5 * (logdet_V + logdet_X + dot(y_obs, Py))
    return (logL = logL, P = P, Py = Py)
end

# ------------------------------------------------------------------------------
# Main AI-REML GBLUP Solver
# ------------------------------------------------------------------------------

"""
    run_gblup(; pheno_file, pheno_col, geno_file, cov_file, rand_file,
                tbv_file, gocsma_outfile, gocsma_bv_col, ...)

Runs a true AI-REML GBLUP analysis. Handles missing phenotypes, multiple random
effects, optional GxE Random Regression Model (Alpha/Beta), and direct export
in GOCSMA's `tbv.txt` format when `tbv_file` is provided.
"""
function run_gblup(;
    pheno_file            = "wheat_pheno.csv",
    pheno_col             = 1,
    geno_file             = "wheat_geno.csv",
    cov_file              = nothing,
    rand_file             = nothing,
    tbv_file              = nothing,
    gocsma_outfile        = "QTLMAS2010_GEBV_for_GOCSMA.txt",
    gocsma_bv_col         = 5,
    save_pev              = true,
    pev_outfile           = "PEV_matrix.csv",
    save_G                = true,
    G_outfile             = "G_matrix.csv",
    run_rrm               = false,
    env_cov_idx           = 1,
    export_dynamic_pev    = false,
    is_clonal             = false,
    categorical_cols      = nothing,
    max_iter              = 100,
    convergence_threshold = 1e-6,
    verbose               = true
)
    ## 1. File I/O
    verbose && println("Loading data files...")
    pheno_raw = readdlm(pheno_file, ',')
    y_raw = (ndims(pheno_raw) == 1 || size(pheno_raw, 2) == 1) ? vec(pheno_raw) : vec(pheno_raw[:, pheno_col])
    M = Float64.(readdlm(geno_file, ','))
    n_obs = length(y_raw)

    if !isnothing(cov_file) && isfile(cov_file)
        X_raw = readdlm(cov_file, ',')
    else
        verbose && println("No covariate file provided; using intercept-only fixed effects.")
        X_raw = ones(Float64, n_obs, 1)
    end

    R_data = nothing
    if !isnothing(rand_file) && isfile(rand_file)
        R_cand = readdlm(rand_file, ',')
        if size(R_cand, 2) == 1 && all(x -> x isa Real && iszero(x), R_cand)
            verbose && println("Random effects file found, but no effects detected.")
        else
            R_data = R_cand
            verbose && println("Random effects file found and loaded.")
        end
    end
    verbose && println("...Done loading data.\n")

    ## 2. Data Preprocessing
    verbose && println("Setting up model matrices...")
    y = Vector{Union{Float64, Missing}}(undef, n_obs)
    for i in eachindex(y_raw)
        val = y_raw[i]
        if val isa Real
            y[i] = isnan(val) ? missing : Float64(val)
        elseif val isa AbstractString
            clean_val = uppercase(strip(val))
            y[i] = (clean_val in ("", "NA", "NAN", "NONE")) ? missing : parse(Float64, clean_val)
        else
            y[i] = missing
        end
    end

    observed_idx = .!ismissing.(y)
    n_obs_filt = count(observed_idx)
    n_obs_filt == 0 && error("No non-missing phenotype observations found.")
    y_obs = Float64.(collect(skipmissing(y)))

    # -------------------------------------------------------------------
    # AUTOMATIC ENVIRONMENTAL INDEX CALCULATION (BEFORE INTERCEPT EDIT)
    # -------------------------------------------------------------------
    E_vec = zeros(Float64, n_obs)
    if run_rrm
        verbose && println("--> RRM Enabled: Calculating environmental indices from column $env_cov_idx...")
        env_col = @view X_raw[:, env_cov_idx]
        unique_envs = unique(env_col)
        grand_mean = mean(y_obs)

        for env in unique_envs
            mask = env_col .== env
            env_phenos = collect(skipmissing(y[mask]))
            env_mean = isempty(env_phenos) ? grand_mean : mean(env_phenos)
            E_vec[mask] .= env_mean
        end

        E_vec .-= mean(E_vec)
        e_std = std(E_vec)
        if e_std > 0.0
            E_vec ./= e_std
        end

        env_map = Matrix{Any}(undef, length(unique_envs), 2)
        for (k, env) in enumerate(unique_envs)
            idx = findfirst(==(env), env_col)
            env_map[k, 1] = env
            env_map[k, 2] = E_vec[idx]
        end
        writedlm("Environment_Mapping.csv", env_map, ',')
        verbose && println("    Saved physical-to-standardized environment map to: Environment_Mapping.csv")
    end

    # --- FAST O(n * p) Z_0 CONSTRUCTION (Preserves first-appearance order) ---
    if is_clonal
        verbose && println("-> Clonal mode enabled: Extracting unique biological genotypes...")
        clone_map = Dict{Vector{Float64}, Int}()
        clone_idx = Vector{Int}(undef, n_obs)
        unique_rows = Int[]

        for i in 1:n_obs
            row = M[i, :]
            idx = get(clone_map, row, 0)
            if idx == 0
                idx = length(unique_rows) + 1
                clone_map[row] = idx
                push!(unique_rows, i)
            end
            clone_idx[i] = idx
        end

        M_unique = M[unique_rows, :]
        n_clones = size(M_unique, 1)
        verbose && println("    Detected $n_clones unique genotypes across $n_obs total observations.")

        Z0 = zeros(Float64, n_obs, n_clones)
        @inbounds for i in 1:n_obs
            Z0[i, clone_idx[i]] = 1.0
        end
    else
        verbose && println("-> Standard mode enabled: Assuming 1-to-1 phenotype-to-genotype mapping.")
        M_unique = M
        n_clones = n_obs
        Z0 = Matrix{Float64}(I, n_obs, n_obs)
    end

    # 1. Build VanRaden G Matrix (n_clones x n_clones)
    p = sum(M_unique, dims = 1) ./ (2.0 * n_clones)
    W_geno = M_unique .- (2.0 .* p)
    sum_2pq = 2.0 * sum(p .* (1.0 .- p))
    G = (W_geno * W_geno') ./ sum_2pq
    _symmetrize!(G)

    # 2. Build observed-only incidence matrices and kinship kernels
    Z0_obs = Z0[observed_idx, :]
    Z1_obs = Z0_obs .* E_vec[observed_idx]

    GZ0_T = G * Z0_obs'
    K_matrices_obs = Matrix{Float64}[]
    if run_rrm
        GZ1_T = G * Z1_obs'
        K_int = Z0_obs * GZ0_T
        K_slp = Z1_obs * GZ1_T
        cross = Z0_obs * GZ1_T
        K_cov = cross .+ cross'
        _symmetrize!(K_int)
        _symmetrize!(K_slp)
        _symmetrize!(K_cov)
        push!(K_matrices_obs, K_int, K_slp, K_cov)
    else
        K_int = Z0_obs * GZ0_T
        _symmetrize!(K_int)
        push!(K_matrices_obs, K_int)
    end

    # 3. Full-rank Fixed Effects Design Matrix
    X_full = _build_design_matrix(X_raw, observed_idx; categorical_cols = categorical_cols)
    X_obs = X_full[observed_idx, :]

    # 4. Additional Random Effects (observed subset)
    if !isnothing(R_data)
        for i in 1:size(R_data, 2)
            rand_levels = @view R_data[observed_idx, i]
            unique_levels = unique(rand_levels)
            Z_rand = zeros(Float64, n_obs_filt, length(unique_levels))
            for (j, lv) in enumerate(unique_levels)
                Z_rand[rand_levels .== lv, j] .= 1.0
            end
            K_r = Z_rand * Z_rand'
            _symmetrize!(K_r)
            push!(K_matrices_obs, K_r)
        end
        n_extra_rand = length(K_matrices_obs) - (run_rrm ? 3 : 1)
        verbose && println("Found $n_extra_rand additional random effects.")
    end

    ## 3. True AI-REML Algorithm
    m_k = length(K_matrices_obs)
    num_vc = m_k + 1
    var_y = var(y_obs)

    # Scaled, strictly SPD initialization
    σ_sq_vec = Vector{Float64}(undef, num_vc)
    if run_rrm
        σ_sq_vec[1] = 0.35 * var_y
        σ_sq_vec[2] = 0.10 * var_y
        σ_sq_vec[3] = 0.0
        n_extra = m_k - 3
        if n_extra > 0
            σ_sq_vec[4:m_k] .= (0.10 / n_extra) * var_y
        end
        σ_sq_vec[end] = 0.45 * var_y
    else
        σ_sq_vec[1:m_k] .= (0.45 / m_k) * var_y
        σ_sq_vec[end] = 0.55 * var_y
    end
    σ_sq_vec = _project_vc(σ_sq_vec, run_rrm)

    # Preallocate iteration buffers
    V_buf = Matrix{Float64}(undef, n_obs_filt, n_obs_filt)
    Q = Matrix{Float64}(undef, n_obs_filt, num_vc)
    PQ = Matrix{Float64}(undef, n_obs_filt, num_vc)
    grad = Vector{Float64}(undef, num_vc)
    AI = Matrix{Float64}(undef, num_vc, num_vc)

    state = _eval_reml_state!(V_buf, σ_sq_vec, y_obs, X_obs, K_matrices_obs)
    isnothing(state) && error("Initial variance-covariance matrix V is not positive definite.")
    log_likelihood = state.logL
    P_final = state.P
    Py_final = state.Py

    if verbose
        println("\nStarting true AI-REML algorithm ($n_obs_filt observations, $num_vc VCs)...")
        if run_rrm
            extra_hdr = join(["   σ²_r$i   |" for i in 1:(num_vc - 4)])
            header = "Iter |    σ²_Int  |    σ²_Slp  |    σ²_Cov  |" * extra_hdr * "   σ²_e     | Log-Likelihood | Rel. Step"
        else
            extra_hdr = join(["   σ²_r$i   |" for i in 1:(m_k - 1)])
            header = "Iter |    σ²_G    |" * extra_hdr * "   σ²_e     | Log-Likelihood | Rel. Step"
        end
        println(header, "\n", "-"^length(header))
    end

    for iter in 1:max_iter
        # O(m * n^2) gradients and working variates Q
        for i in 1:m_k
            qi = @view Q[:, i]
            mul!(qi, K_matrices_obs[i], Py_final)
            grad[i] = -0.5 * dot(P_final, K_matrices_obs[i]) + 0.5 * dot(Py_final, qi)
        end
        Q[:, end] .= Py_final
        grad[end] = -0.5 * tr(P_final) + 0.5 * dot(Py_final, Py_final)

        # O(m * n^2) Average Information matrix: 0.5 * Q' * P * Q
        mul!(PQ, P_final, Q)
        mul!(AI, Q', PQ)
        AI .*= 0.5
        _symmetrize!(AI)

        # Levenberg-Marquardt damped solve
        delta = zeros(Float64, num_vc)
        solved = false
        damp = 0.0
        for _ in 1:8
            AI_reg = (damp == 0.0) ? copy(AI) : (AI + damp * I)
            F_ai = cholesky!(Symmetric(AI_reg); check = false)
            if issuccess(F_ai)
                delta = F_ai \ grad
                solved = true
                break
            end
            damp = (damp == 0.0) ? 1e-6 : damp * 10.0
        end
        if !solved
            delta = pinv(AI) * grad
        end

        # Backtracking line search guarantees SPD V and monotonic REML logL
        step = 1.0
        next_state = nothing
        cand_σ = σ_sq_vec
        for _ in 1:15
            cand_σ = _project_vc(σ_sq_vec .+ step .* delta, run_rrm)
            trial = _eval_reml_state!(V_buf, cand_σ, y_obs, X_obs, K_matrices_obs)
            if !isnothing(trial) && trial.logL >= log_likelihood - 1e-9
                next_state = trial
                break
            end
            step *= 0.5
        end

        # Tiny gradient ascent fallback if AI step is blocked on a boundary
        if isnothing(next_state)
            g_norm = norm(grad) + 1e-12
            cand_σ = _project_vc(σ_sq_vec .+ (1e-3 / g_norm) .* grad, run_rrm)
            next_state = _eval_reml_state!(V_buf, cand_σ, y_obs, X_obs, K_matrices_obs)
            isnothing(next_state) && break
        end

        rel_change = norm(cand_σ .- σ_sq_vec) / (norm(σ_sq_vec) + 1e-12)
        d_logL = abs(next_state.logL - log_likelihood)

        σ_sq_vec = cand_σ
        log_likelihood = next_state.logL
        P_final = next_state.P
        Py_final = next_state.Py

        if verbose
            @printf("%4d | ", iter)
            for val in σ_sq_vec
                @printf("%10.4f | ", val)
            end
            @printf("%14.4f | %10.2e\n", log_likelihood, rel_change)
        end

        if rel_change < convergence_threshold && d_logL < convergence_threshold
            verbose && println("\nAlgorithm converged.")
            break
        end
    end

    ## 4. Final Predictions and Exact PEVs at Converged σ_sq_vec
    PEV_alpha, PEV_beta, PEV_cov = nothing, nothing, nothing
    PEV_std_alpha, PEV_std = nothing, nothing

    if run_rrm
        Cov_alpha_T = σ_sq_vec[1] .* GZ0_T .+ σ_sq_vec[3] .* GZ1_T
        Cov_beta_T  = σ_sq_vec[3] .* GZ0_T .+ σ_sq_vec[2] .* GZ1_T

        g_hat_alpha = Cov_alpha_T * Py_final
        g_hat_beta  = Cov_beta_T  * Py_final

        PEV_alpha = σ_sq_vec[1] .* G .- Cov_alpha_T * P_final * Cov_alpha_T'
        _symmetrize!(PEV_alpha)
        PEV_std_alpha = PEV_alpha ./ σ_sq_vec[1]

        if export_dynamic_pev
            PEV_beta = σ_sq_vec[2] .* G .- Cov_beta_T * P_final * Cov_beta_T'
            _symmetrize!(PEV_beta)
            PEV_cov = σ_sq_vec[3] .* G .- Cov_alpha_T * P_final * Cov_beta_T'
        end
    else
        Cov_G_T = σ_sq_vec[1] .* GZ0_T
        g_hat_all = Cov_G_T * Py_final
        PEV_all = σ_sq_vec[1] .* G .- Cov_G_T * P_final * Cov_G_T'
        _symmetrize!(PEV_all)
        PEV_std = PEV_all ./ σ_sq_vec[1]
    end

    ## 5. Model Fit Criteria
    marginal_aic = -2.0 * log_likelihood + 2.0 * num_vc
    if verbose
        println("\nModel Fit Criteria:")
        println("--------------------")
        @printf("Restricted Log-Likelihood: %14.4f\n", log_likelihood)
        @printf("Variance Parameters (k):   %14d\n", num_vc)
        @printf("Marginal AIC:              %14.4f\n", marginal_aic)
        if !run_rrm
            h2 = σ_sq_vec[1] / sum(σ_sq_vec)
            @printf("Estimated Heritability h²: %14.4f\n", h2)
        end
    end

    ## 6. Export Results
    verbose && println("\nSaving Output Files...")
    if run_rrm
        writedlm("GEBV_Alpha_Beta_output.csv", hcat(g_hat_alpha, g_hat_beta), ',')
        verbose && println("-> GEBV (Alpha & Beta) saved to: GEBV_Alpha_Beta_output.csv")
    else
        writedlm("GEBV_output.csv", g_hat_all, ',')
        verbose && println("-> GEBV saved to: GEBV_output.csv")

        # Export drop-in file for GOCSMAQTLMAS_v2.jl (replaces column 5 of tbv.txt with GEBVs)
        if !isnothing(tbv_file) && isfile(tbv_file)
            tbv_mat = readdlm(tbv_file, ',')
            if size(tbv_mat, 1) != length(g_hat_all)
                error("Row mismatch: tbv_file has $(size(tbv_mat, 1)) rows, GEBV has $(length(g_hat_all)).")
            end
            tbv_out = Matrix{Any}(tbv_mat)
            tbv_out[:, gocsma_bv_col] .= g_hat_all
            writedlm(gocsma_outfile, tbv_out, ',')
            verbose && println("-> GOCSMA-ready file (GEBVs in col $gocsma_bv_col) saved to: $gocsma_outfile")
        end
    end

    if save_pev
        if run_rrm && export_dynamic_pev
            writedlm("PEV_Alpha.csv", PEV_alpha, ',')
            writedlm("PEV_Beta.csv", PEV_beta, ',')
            writedlm("PEV_Cov.csv", PEV_cov, ',')
            verbose && println("-> Exported 3 RAW dynamic PEV matrices (Alpha, Beta, Cov) for RABOCS Master Pipeline.")
        else
            writedlm(pev_outfile, run_rrm ? PEV_std_alpha : PEV_std, ',')
            verbose && println("-> STANDARDIZED PEV matrix successfully saved to: $pev_outfile")
        end

        writedlm("var_comps.csv", σ_sq_vec, ',')
        verbose && println("-> Variance components saved to: var_comps.csv")
    end

    if save_G
        writedlm(G_outfile, G, ',')
        verbose && println("-> G matrix successfully saved to: $G_outfile")
    end

    verbose && println("Analysis Complete!")

    if run_rrm
        if export_dynamic_pev
            return g_hat_alpha, g_hat_beta, (PEV_alpha, PEV_beta, PEV_cov), σ_sq_vec, log_likelihood, num_vc
        else
            return g_hat_alpha, g_hat_beta, PEV_std_alpha, σ_sq_vec, log_likelihood, num_vc
        end
    else
        return g_hat_all, PEV_std, σ_sq_vec, log_likelihood, num_vc
    end
end

# ==============================================================================
# STATISTICAL MODEL COMPARISON WRAPPER (Boundary-Corrected LRT & Marginal AIC)
# ==============================================================================
function compare_gxe_models(;
    pheno_file       = "wheat_pheno.csv",
    geno_file        = "wheat_geno.csv",
    cov_file         = "wheat_env_cov.csv",
    rand_file        = nothing,
    env_cov_idx      = 1,
    is_clonal        = true,
    categorical_cols = nothing
)
    println("\n==================================================")
    println(" 1. FITTING NULL MODEL (Baseline GBLUP No GxE)")
    println("==================================================")
    _, _, _, logL_null, k_null = run_gblup(
        pheno_file = pheno_file, geno_file = geno_file, cov_file = cov_file,
        rand_file = rand_file, run_rrm = false, save_pev = false, save_G = false,
        is_clonal = is_clonal, categorical_cols = categorical_cols
    )

    println("\n==================================================")
    println(" 2. FITTING FULL MODEL (RRM with Alpha/Beta)")
    println("==================================================")
    _, _, _, _, logL_full, k_full = run_gblup(
        pheno_file = pheno_file, geno_file = geno_file, cov_file = cov_file,
        rand_file = rand_file, run_rrm = true, env_cov_idx = env_cov_idx,
        save_pev = false, save_G = false, export_dynamic_pev = false,
        is_clonal = is_clonal, categorical_cols = categorical_cols
    )

    println("\n==================================================")
    println(" MODEL COMPARISON SUMMARY (LRT & Marginal AIC)")
    println("==================================================")

    aic_null = -2.0 * logL_null + 2.0 * k_null
    aic_full = -2.0 * logL_full + 2.0 * k_full
    lrt_stat = max(0.0, 2.0 * (logL_full - logL_null))
    df = k_full - k_null

    p_mix = _lrt_mixture_pval(lrt_stat)
    p_chi2 = exp(-lrt_stat / 2.0)

    @printf("Null Model (No GxE): LogL = %10.4f | AIC = %10.4f (k=%d)\n", logL_null, aic_null, k_null)
    @printf("Full RRM (With GxE): LogL = %10.4f | AIC = %10.4f (k=%d)\n", logL_full, aic_full, k_full)
    println("--------------------------------------------------")
    @printf("Likelihood Ratio Test (χ²):        %10.4f (Δk = %d)\n", lrt_stat, df)
    @printf("p-value (0.5*χ²_1 + 0.5*χ²_2):     %10.4e\n", p_mix)
    @printf("p-value (conservative χ²_2):       %10.4e\n", p_chi2)

    if p_mix < 0.001
        println("Significance: p < 0.001 ***")
        println("\nConclusion: Full RRM provides a decisively superior fit (significant GxE).")
    elseif p_mix < 0.01
        println("Significance: p < 0.01 **")
        println("\nConclusion: Full RRM provides a strongly superior fit (significant GxE).")
    elseif p_mix < 0.05
        println("Significance: p < 0.05 *")
        println("\nConclusion: Full RRM provides a significantly better fit.")
    else
        println("Significance: Not Significant")
        println("\nConclusion: Null Model is sufficient; GxE terms do not significantly improve fit.")
    end
    println("==================================================\n")

    return (lrt = lrt_stat, p_mixture = p_mix, p_chi2_2 = p_chi2, aic_null = aic_null, aic_full = aic_full)
end

# ==============================================================================
# EXECUTION COMMANDS
# ==============================================================================

# 1. QTLMAS2010 -> GOCSMA Pipeline Prep
#    Adjust `pheno_file` and `pheno_col` to match your QTLMAS2010 phenotype file.
g_hat, pev_std, var_comps, logL, k = run_gblup(
    pheno_file     = "C://Users//patwa//Documents//tbv.txt", # or your QTLMAS phenotype file
    pheno_col      = 5,                                      # column of phenotypes (e.g., 3/4/5)
    geno_file      = "C://Users//patwa//Documents//QTLMAS2010gen.txt",
    cov_file       = nothing,                                # intercept-only
    tbv_file       = "C://Users//patwa//Documents//tbv.txt",
    gocsma_outfile = "C://Users//patwa//Documents//QTLMAS2010_GEBV_for_GOCSMA.txt",
    gocsma_bv_col  = 5,
    save_pev       = true,
    save_G         = true,
    G_outfile      = "C://Users//patwa//Documents//G_QTLMAS2010.csv",
    run_rrm        = false,
    is_clonal      = false
)
