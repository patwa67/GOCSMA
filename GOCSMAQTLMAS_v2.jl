###################################################################################
# Read QTLMAS2010 data including genomic markers, breeding values and sex indicator
###################################################################################

using DelimitedFiles, Statistics, Printf, JuMP, LinearAlgebra, COSMO, SCIP, Plots

# --- Configuration ---
theta        = 0.01           # Coancestry/inbreeding constraint (0.01 in published example; 0.001 in script)
N_mat        = 150            # Target total number of matings
kappad       = 3              # Max number of matings per female
kappas       = 0              # Min number of matings per male
kappas_max   = N_mat          # Max number of matings per male (set < N_mat to cap sires)
rho          = 0.0001         # OC selection threshold, data dependent
stage2_mode  = :fixed_counts  # Choose :fixed_counts (recommended) or :scip_miqp (alternative)
scip_timelim = 300.0          # Time limit in seconds for SCIP (mainly relevant for :scip_miqp)

#tbvdata = readdlm("C://Users//patwa//Documents//tbv.txt", ',')
tbvdata = readdlm("C://Users//patwa//Julia//tbv.txt", ',')
gender  = tbvdata[:, 2]
s       = gender .== 1        # Male/Sire indicator variable
d       = gender .== 0        # Female/Dam indicator variable
uhat    = tbvdata[:, 5]       # Use simulated true breeding values as BVs (uhat)
X       = readdlm("C://Users//patwa//Julia//QTLMAS2010gen.txt", ',') # Markers (0,1,2)

n = size(X, 1)                # Number of individuals

#######################################
# Calculate G-matrix following VanRaden1
#######################################

l = size(X, 2)
N = X .- 1
p = sum(X; dims=1) ./ (n * 2)
Z = N .- 2 * (p .- 0.5)
G = (Z * Z') ./ (2 * sum(p .* (1 .- p)))

###############################################
# Perform genomic optimum contribution selection
###############################################

mG = JuMP.Model(COSMO.Optimizer)
@variable(mG, c[1:n] >= 0)                                     # Optimum contribution variable
@objective(mG, Max, dot(uhat, c))                              # Maximize genetic merit
@constraint(mG, sum(d[i] * c[i] for i in 1:n) == 0.5)          # Sum constraint on females/dams
@constraint(mG, sum(s[i] * c[i] for i in 1:n) == 0.5)          # Sum constraint on males/sires
@constraint(mG, 0.5 * (c' * G * c) <= theta)                   # Group coancestry constraint

# 1. Cap dam (and optional sire) contributions in Stage 1 to match Stage 2 mating limits
@constraint(mG, [i in findall(d)], c[i] <= kappad / (2 * N_mat))
if kappas_max < N_mat
    @constraint(mG, [i in findall(s)], c[i] <= kappas_max / (2 * N_mat))
end

# Run Stage 1
JuMP.optimize!(mG)
contrG = JuMP.value.(c)

# Set small values of OC to zero and extract selected individuals
selcontrind = contrG .> rho
cosel       = contrG[selcontrind]
uhatsel     = uhat[selcontrind]
indseq      = 1:n
selind      = indseq[selcontrind]
nsel        = length(selind)
damselindG  = selind[d[selind] .== 1]   # Selected females/dams
sireselindG = selind[s[selind] .== 1]   # Selected males/sires
nd          = length(damselindG)        # Number of selected females/dams
ns          = length(sireselindG)       # Number of selected males/sires

# Plot the OC values against the BVs with separate labels
scatter(uhat, contrG, label="No OC")
xlabel!("BV")
ylabel!("OC")
scatter!(uhat[damselindG], contrG[damselindG], label="Dam OC")
scatter!(uhat[sireselindG], contrG[sireselindG], label="Sire OC")
savefig("C://Users//patwa//Julia//Fig1B.pdf")

##########################################################################################
# Helper functions: Largest-remainder rounding & realized group coancestry check
##########################################################################################

# 2. Round Stage 1 continuous contributions to integer mating counts summing to N_mat
function round_counts(c_sex::AbstractVector{<:Real}, N_mat::Int, cap::Int)
    c_norm  = 0.5 .* c_sex ./ sum(c_sex)
    raw     = min.(2 * N_mat .* c_norm, cap)
    counts  = floor.(Int, raw)
    rem     = raw .- counts
    deficit = N_mat - sum(counts)
    for idx in sortperm(rem, rev=true)
        deficit == 0 && break
        if counts[idx] < cap
            counts[idx] += 1
            deficit -= 1
        end
    end
    return counts
end

# 4. Compute realized group coancestry 0.5 * w' * G * w from a final mating matrix
function realized_group_coancestry(G, damselindG, sireselindG, nmatdam, nmatsire)
    total_matings = sum(nmatdam)
    w = zeros(size(G, 1))
    w[damselindG]  .= nmatdam ./ (2 * total_matings)
    w[sireselindG] .= nmatsire ./ (2 * total_matings)
    return 0.5 * (w' * G * w)
end

# Extract reduced G matrices for selected individuals
H = G[damselindG, sireselindG]
sel_ordered = vcat(damselindG, sireselindG)
G_sel = G[sel_ordered, sel_ordered]

c_s = contrG[sireselindG]
c_d = contrG[damselindG]

# Compute target integer counts (used in :fixed_counts mode)
nd_target = round_counts(c_d, N_mat, kappad)
ns_target = round_counts(c_s, N_mat, kappas_max)

##########################################################################################
# Stage 2 builder supporting both :fixed_counts and :scip_miqp
##########################################################################################

function solve_stage2(mode::Symbol, max_per_pair::Int, H, G_sel, c_d, c_s,
                      nd_target, ns_target, N_mat, kappad, kappas, kappas_max,
                      theta, timelim)
    nd, ns = size(H)
    m = Model(SCIP.Optimizer)
    set_time_limit_sec(m, timelim)

    if max_per_pair == 1
        @variable(m, M[1:nd, 1:ns], Bin)
    else
        @variable(m, 0 <= M[1:nd, 1:ns] <= max_per_pair, Int)
    end

    if mode == :fixed_counts
        # 3. Lock row and column sums to Stage 1 rounded counts; minimize pair coancestry
        @constraint(m, fem_mate[i in 1:nd], sum(M[i, j] for j in 1:ns) == nd_target[i])
        @constraint(m, male_mate[j in 1:ns], sum(M[i, j] for i in 1:nd) == ns_target[j])
        @objective(m, Min, sum(H[i, j] * M[i, j] for i in 1:nd, j in 1:ns))

    elseif mode == :scip_miqp
        # Stop once within 0.1% of optimality (optional, avoids burning time on the last 0.07%)
        set_optimizer_attribute(m, "limits/gap", 0.001)
        # Alternative: let SCIP choose parent counts under exact group-coancestry constraint
        @constraint(m, sum(M[i, j] for i in 1:nd, j in 1:ns) == N_mat)
        @constraint(m, fem_mate[i in 1:nd], sum(M[i, j] for j in 1:ns) <= kappad)
        @constraint(m, male_mate_min[j in 1:ns], sum(M[i, j] for i in 1:nd) >= kappas)
        @constraint(m, male_mate_max[j in 1:ns], sum(M[i, j] for i in 1:nd) <= kappas_max)

        # Auxiliary contribution vector w_sel = [w_d; w_s] linked to mating counts
        @variable(m, w_sel[1:(nd + ns)] >= 0)
        @constraint(m, [i in 1:nd], w_sel[i] == sum(M[i, j] for j in 1:ns) / (2 * N_mat))
        @constraint(m, [j in 1:ns], w_sel[nd + j] == sum(M[i, j] for i in 1:nd) / (2 * N_mat))

        # Exact group coancestry constraint in Stage 2
        @constraint(m, 0.5 * (w_sel' * G_sel * w_sel) <= theta)

        # Original GOCSMA contribution-weighted pair coancestry objective
        @objective(m, Min, c_d' * (H .* M) * c_s)
    else
        error("Unknown stage2_mode: $mode. Use :fixed_counts or :scip_miqp.")
    end

    optimize!(m)
        if primal_status(m) != MOI.FEASIBLE_POINT
            error("Stage 2 ($mode) found no feasible solution. Status: $(termination_status(m))")
        end
        println("Stage 2 ($mode, max_per_pair=$max_per_pair) status: ", termination_status(m),
            ", objective: ", objective_value(m))
    return round.(Int, value.(M))
end

##########################################################################################
# Binary Matings (max 1 mating per pair)
##########################################################################################

matselB   = solve_stage2(stage2_mode, 1, H, G_sel, c_d, c_s,
                         nd_target, ns_target, N_mat, kappad, kappas, kappas_max,
                         theta, scip_timelim)
nmatdamB  = vec(sum(matselB, dims=2))
nmatsireB = vec(sum(matselB, dims=1))

siremanzeroB    = nmatsireB[nmatsireB .== 0]
siremaebvzeroB  = uhat[sireselindG][nmatsireB .== 0]
siremaindB      = sireselindG[nmatsireB .> 0]
siremanB        = nmatsireB[nmatsireB .> 0]
siremaebvB      = uhat[sireselindG][nmatsireB .> 0]
MAindnozeroB    = findall(!iszero, matselB)

open("C://Users//patwa//Julia//QTLMAS2010MA1B.txt", "w") do io
    @printf(io, "%s\t%s\t%s\n", "Dam", "Sire", "Nmat")
    for idx in MAindnozeroB
        @printf(io, "%d\t%d\t%d\n", damselindG[idx[1]], sireselindG[idx[2]], matselB[idx])
    end
end

scatter(siremaebvzeroB, siremanzeroB, label="Sire zero matings")
xlabel!("BV")
ylabel!("Number of matings")
scatter!(uhat[damselindG], nmatdamB, label="Dam matings")
scatter!(siremaebvB, siremanB, label="Sire matings")
savefig("C://Users//patwa//Julia//Fig2B.pdf")

total_matings_B      = sum(matselB)
avg_coancestry_B     = sum(matselB .* H) / total_matings_B
realized_theta_B     = realized_group_coancestry(G, damselindG, sireselindG, nmatdamB, nmatsireB)
mean_uhat_population = mean(uhat)
mean_uhat_parents_B  = (sum(uhat[damselindG] .* nmatdamB) + sum(uhat[sireselindG] .* nmatsireB)) / (2 * total_matings_B)
genetic_gain_B       = mean_uhat_parents_B - mean_uhat_population

println("Binary Matings ($stage2_mode):")
println("  Future genetic gain:        ", genetic_gain_B)
println("  Avg mate relationship (θ_f):", avg_coancestry_B)
println("  Realized group coancestry:  ", realized_theta_B, " (budget θ = ", theta, ")")

##########################################################################################
# Integer Matings (max 3 matings per pair)
##########################################################################################

matselI   = solve_stage2(stage2_mode, 3, H, G_sel, c_d, c_s,
                         nd_target, ns_target, N_mat, kappad, kappas, kappas_max,
                         theta, scip_timelim)
nmatdamI  = vec(sum(matselI, dims=2))
nmatsireI = vec(sum(matselI, dims=1))

siremanzeroI   = nmatsireI[nmatsireI .== 0]
siremaebvzeroI = uhat[sireselindG][nmatsireI .== 0]
siremaindI     = sireselindG[nmatsireI .> 0]
siremanI       = nmatsireI[nmatsireI .> 0]
siremaebvI     = uhat[sireselindG][nmatsireI .> 0]
MAindnozeroI   = findall(!iszero, matselI)

open("C://Users//patwa//Julia//QTLMAS2010MA1I.txt", "w") do io
    @printf(io, "%s\t%s\t%s\n", "Dam", "Sire", "Nmat")
    for idx in MAindnozeroI
        @printf(io, "%d\t%d\t%d\n", damselindG[idx[1]], sireselindG[idx[2]], matselI[idx])
    end
end

scatter(siremaebvzeroI, siremanzeroI, label="Sire zero matings")
xlabel!("BV")
ylabel!("Number of matings")
scatter!(uhat[damselindG], nmatdamI, label="Dam matings")
scatter!(siremaebvI, siremanI, label="Sire matings")
savefig("C://Users//patwa//Julia//Fig3B.pdf")

total_matings_I     = sum(matselI)
avg_coancestry_I    = sum(matselI .* H) / total_matings_I
realized_theta_I    = realized_group_coancestry(G, damselindG, sireselindG, nmatdamI, nmatsireI)
mean_uhat_parents_I = (sum(uhat[damselindG] .* nmatdamI) + sum(uhat[sireselindG] .* nmatsireI)) / (2 * total_matings_I)
genetic_gain_I      = mean_uhat_parents_I - mean_uhat_population

println("Integer Matings ($stage2_mode):")
println("  Future genetic gain:        ", genetic_gain_I)
println("  Avg mate relationship (θ_f):", avg_coancestry_I)
println("  Realized group coancestry:  ", realized_theta_I, " (budget θ = ", theta, ")")

##################################################################################################
# Comparison with random mating among OC-selected individuals and truncation selection
##################################################################################################

n_sim = 100

println("\nSimulating random matings among OC selected individuals...")
random_coancestry = zeros(n_sim)
random_parent_ebv = zeros(n_sim)

for sim in 1:n_sim
    dam_mating_count = zeros(Int, nd)
    sim_uhat_parents = zeros(2 * total_matings_B)
    sim_coancestry   = zeros(total_matings_B)

    mating_count = 0
    while mating_count < total_matings_B
        chosen_dam_idx = rand(1:nd)
        if dam_mating_count[chosen_dam_idx] < kappad
            chosen_sire_idx = rand(1:ns)
            sim_uhat_parents[2 * mating_count + 1] = uhat[damselindG[chosen_dam_idx]]
            sim_uhat_parents[2 * mating_count + 2] = uhat[sireselindG[chosen_sire_idx]]
            sim_coancestry[mating_count + 1]       = H[chosen_dam_idx, chosen_sire_idx]
            dam_mating_count[chosen_dam_idx]      += 1
            mating_count                          += 1
        end
    end

    random_coancestry[sim] = mean(sim_coancestry)
    random_parent_ebv[sim] = mean(sim_uhat_parents)
end

println("Random Mating (OC): Avg Coancestry = ", mean(random_coancestry))
println("Random Mating (OC): Genetic Gain   = ", mean(random_parent_ebv) - mean_uhat_population)

# Top-ranked individuals
sires_sorted_indices = sortperm(uhat[s], rev=true)
dams_sorted_indices  = sortperm(uhat[d], rev=true)
top_sires_indices    = findall(s)[sires_sorted_indices[1:ns]]
top_dams_indices     = findall(d)[dams_sorted_indices[1:nd]]
uhat_top_sires       = uhat[top_sires_indices]
uhat_top_dams        = uhat[top_dams_indices]
H_top                = G[top_dams_indices, top_sires_indices]

println("\nSimulating random matings for top-ranked individuals...")
random_coancestry_top = zeros(n_sim)
random_parent_ebv_top = zeros(n_sim)

for sim in 1:n_sim
    dam_mating_count = zeros(Int, nd)
    sim_uhat_parents = zeros(2 * total_matings_B)
    sim_coancestry   = zeros(total_matings_B)

    mating_count = 0
    while mating_count < total_matings_B
        chosen_dam_idx = rand(1:nd)
        if dam_mating_count[chosen_dam_idx] < kappad
            chosen_sire_idx = rand(1:ns)
            sim_uhat_parents[2 * mating_count + 1] = uhat_top_dams[chosen_dam_idx]
            sim_uhat_parents[2 * mating_count + 2] = uhat_top_sires[chosen_sire_idx]
            sim_coancestry[mating_count + 1]       = H_top[chosen_dam_idx, chosen_sire_idx]
            dam_mating_count[chosen_dam_idx]      += 1
            mating_count                          += 1
        end
    end

    random_coancestry_top[sim] = mean(sim_coancestry)
    random_parent_ebv_top[sim] = mean(sim_uhat_parents)
end

println("Top-Ranked Mating: Avg Coancestry = ", mean(random_coancestry_top))
println("Top-Ranked Mating: Genetic Gain   = ", mean(random_parent_ebv_top) - mean_uhat_population)