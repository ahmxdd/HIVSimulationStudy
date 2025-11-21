using CSV, DataFrames
using DifferentialEquations
using Plots
using Random
using Distributions
using StatsBase

using Turing
using Turing: @addlogprob!
using LinearAlgebra
using Statistics
using OrdinaryDiffEq
using StatsPlots
using Serialization
Random.seed!(19)

df_VL = CSV.read("viral_load.csv", DataFrame)
times = Float64.(df_VL.Time)
df_CD4 = CSV.read("cd4_counts.csv", DataFrame)
@assert all(Float64.(df_CD4.Time) .== times) "time vectors don't match ..."

data_mat_log_uncensored = Matrix(select(df_VL, Not(:Time)))'

df_VL_censored = copy(df_VL)
# if less than detection limit, censor Viral Load 
for col in names(df_VL_censored)[2:end]
    df_VL_censored[!, col] = ifelse.(df_VL_censored[!, col] .< log10(50.0),
        missing,
        df_VL_censored[!, col])
end

data_mat_log_censored = Matrix(select(df_VL_censored, Not(:Time)))'
data_mat_CD4 = Matrix(select(df_CD4, Not(:Time)))'

function f(du, u, p, t)
    T, L, I, V, E = u
    λ, d, ε, β, αL, a, dL, p_sym, δ, p_viral, c, λE, bE, KB, KD, dE, μ, m = p
    du[1] = λ - (d * T) - ((1 - ε) * β * V * T)
    du[2] = (αL * (1 - ε) * β * V * T) + ((p_sym - a - dL) * L)
    du[3] = ((1 - αL) * (1 - ε) * β * V * T) - (δ * I) + (a * L) - (m * E * I)
    du[4] = (p_viral * I) - (c * V)
    du[5] = λE + (bE * (I / (KB + I)) * E) - (dE * (I / (KD + I)) * E) - (μ * E)
end
p_baseline = [
    10.0^4, # λ: Target cell production rate
    0.01, # d: Target cell death rate
    0, # ε: Drug effectiveness
    (1.5 * (10^-8)), # β: Infection rate
    10.0^-6, # αL: Fraction of infections that result in latency
    0.001, # a: Latent cell activation rate
    0.004, # dL: Latent cell death rate
    0.0045, # p_sym: Latent cell proliferation rate
    1.0, # δ: Death rate of productively infected cells
    2000.0, # p: Viral production rate
    23.0, # c: Viral clearance rate
    1.0, # λE: Effector cell production rate
    1.0, # bE: Effector cell proliferation rate
    0.1, # KB: Half-max saturation constant for proliferation
    5.0, # KD: Half-max saturation constant for exhaustion
    2.0, # dE: Maximum exhaustion rate of effector cells
    2.0, # μ: Effector cell death rate
    0.42 # m: Effector cell killing rate
]
# matches the patient data time
tspan = (times[1], times[end])

# CRITICAL: Set initial conditions for a patient at the MOMENT OF TREATMENT CESSATION
T0 = p_baseline[1] / p_baseline[2] # Target cells at healthy equilibrium, lambda / d, 1000000
L0 = 10.0                 
I0 = 0.50                        
V0 = 40.0                        
E0 = p_baseline[12] / p_baseline[17] # Effector cells at healthy equilibrium (λE / μ)
u0_baseline = [T0, L0, I0, V0, E0]

initial_prob = ODEProblem(f, u0_baseline, tspan, p_baseline)

const LOD_LOG10 = log10(50.0)
@model function fit_HIV_unified(data_log_V, data_CD4, times, prob, prior_spec::Symbol)
    # --- Priors based on specification ---
    if prior_spec == :MAP_normal
        σᵥ ~ Truncated(Normal(0, 1), 0, Inf)
        σₜ ~ Truncated(Normal(0, 500), 0, Inf)
        log10_β ~ Normal(-8.0, 1.5)
        β = 10^log10_β
        # m ~ Truncated(Normal(0.4, 0.2), 0.01, 2.0)
        m ~ Truncated(Normal(0.4, 0.2), 0.01, 5.0) # Increased upper limit per feedback
    elseif prior_spec == :MAP_lognormal
        σᵥ ~ Truncated(Normal(0, 1), 0, Inf)
        σₜ ~ Truncated(Normal(0, 500), 0, Inf)
        β ~ LogNormal(-18.4, 3.0)
        m ~ LogNormal(-0.9, 1.0)
    elseif prior_spec == :MAP_uniform_log
        σᵥ ~ Truncated(Normal(0, 1), 0, Inf)
        σₜ ~ Truncated(Normal(0, 500), 0, Inf)
        # log_β ~ Uniform(-27.6, -9.2)
        log_β ~ Uniform(-30.0, -9.0) # Widened range per feedback
        β = exp(log_β)
        # log_m ~ Uniform(-4.6, 1.6)
        log_m ~ Uniform(-4.6, 3.0) # Increased upper limit per feedback
        m = exp(log_m)
    elseif prior_spec == :MAP_mixed
        σᵥ ~ Truncated(Normal(0, 1), 0, Inf)
        σₜ ~ Truncated(Normal(0, 500), 0, Inf)
        β ~ Truncated(Normal(1e-8, 1e-6), 0, Inf)
        # m ~ Uniform(0.01, 5.0)
        m ~ Uniform(0.01, 10.0) # Increased upper limit per feedback
    elseif prior_spec == :MLE_normal
        σᵥ ~ Uniform(1e-3, 100.0)
        σₜ ~ Uniform(1e-3, 5000.0)
        log10_β ~ Normal(-8.0, 10.0)
        β = 10^log10_β
        m ~ Truncated(Normal(0.5, 5.0), 0.0, Inf)
    elseif prior_spec == :MLE_lognormal
        # σᵥ ~ Uniform(1e-3, 100.0)
        σᵥ ~ Uniform(1e-3, 500.0) # Increased noise upper limit per feedback
        σₜ ~ Uniform(1e-3, 5000.0)
        β ~ LogNormal(-18.4, 10.0)
        m ~ LogNormal(-0.9, 5.0)
    elseif prior_spec == :MLE_uniform_log
        σᵥ ~ Uniform(1e-3, 100.0)
        σₜ ~ Uniform(1e-3, 5000.0)
        log_β ~ Uniform(-27.6, -9.2)
        β = exp(log_β)
        log_m ~ Uniform(-4.6, 1.6)
        m = exp(log_m)
    elseif prior_spec == :MLE_mixed
        # σᵥ ~ Uniform(1e-3, 100.0)
        σᵥ ~ Uniform(1e-3, 500.0) # Increased noise upper limit per feedback
        # σₜ ~ Uniform(1e-3, 5000.0)
        σₜ ~ Uniform(1e-3, 10000.0) # Increased noise upper limit per feedback
        β ~ Truncated(Normal(1e-8, 1e-4), 0, Inf)
        # m ~ Uniform(0.0, 20.0)
        m ~ Uniform(0.0, 50.0) # Increased upper limit per feedback
    end
    
    p_i = similar(prob.p, typeof(β)); p_i .= prob.p; p_i[4] = β; p_i[18] = m
    new_prob = remake(prob, p=p_i)
    #sol = solve(new_prob, Tsit5(), saveat=times, save_everystep=false, reltol=1e-2, abstol=1e-2, verbose=false)
    sol = try solve(new_prob, Rodas5P(autodiff=false), saveat=times, save_everystep=false, reltol=1e-3, abstol=1e-3, verbose=false) catch e; @addlogprob! -Inf; return; end
    if sol.retcode != :Success; @addlogprob! -Inf; return; end

    # --- Likelihood Calculation ---
    # Test Part 1:
    model_V = clamp.(sol[4, :], 1e-16, Inf); model_logV = log10.(model_V); model_T = sol[1, :]
    for j in 1:length(times)
        observed_data = filter(!ismissing, data_log_V[:, j])
        if !isempty(observed_data)
            @addlogprob! sum(logpdf.(Normal(model_logV[j], σᵥ), observed_data))
        end
        num_censored = size(data_log_V, 1) - length(observed_data)
        if num_censored > 0
            @addlogprob! num_censored * logcdf(Normal(model_logV[j], σᵥ), LOD_LOG10)
        end
    end
    for j in 1:length(times)
        observed_cd4 = data_CD4[:, j]
        @addlogprob! sum(logpdf.(Normal(model_T[j], σₜ), observed_cd4))
    end
    # Tests Part 2:
    # model_V = clamp.(sol[4, :], 1e-16, Inf); model_logV = log10.(model_V); model_T = sol[1, :]
    # # This loop replaces your entire likelihood section for viral load
    # for j in 1:length(times)
    #     # This ONE line handles both observed and missing (censored) data!
    #     # Turing will use logpdf for observed data and
    #     # sample the 'missing' values automatically.
    #     data_log_V[:, j] .~ Normal(model_logV[j], σᵥ)
    # end
    # # The CD4 data likelihood can also be simplified
    # for j in 1:length(times)
    #     data_CD4[:, j] .~ Normal(model_T[j], σₜ)
    # end
end

runs_to_execute = [
    (:MAP_normal, data_mat_log_censored, "run_01_MAP_normal_censored"),
    (:MAP_normal, data_mat_log_uncensored, "run_02_MAP_normal_no_censoring"),
    (:MAP_lognormal, data_mat_log_censored, "run_03_MAP_lognormal_censored"),
    (:MAP_lognormal, data_mat_log_uncensored, "run_04_MAP_lognormal_no_censoring"),
    (:MAP_uniform_log, data_mat_log_censored, "run_05_MAP_uniform_log_censored"),
    (:MAP_uniform_log, data_mat_log_uncensored, "run_06_MAP_uniform_log_no_censoring"),
    (:MAP_mixed, data_mat_log_censored, "run_07_MAP_mixed_censored"),
    (:MAP_mixed, data_mat_log_uncensored, "run_08_MAP_mixed_no_censoring"),
    (:MLE_normal, data_mat_log_censored, "run_09_MLE_normal_censored"),
    (:MLE_normal, data_mat_log_uncensored, "run_10_MLE_normal_no_censoring"),
    (:MLE_lognormal, data_mat_log_censored, "run_11_MLE_lognormal_censored"),
    (:MLE_lognormal, data_mat_log_uncensored, "run_12_MLE_lognormal_no_censoring"),
    (:MLE_uniform_log, data_mat_log_censored, "run_13_MLE_uniform_log_censored"),
    (:MLE_uniform_log, data_mat_log_uncensored, "run_14_MLE_uniform_log_no_censoring"),
    (:MLE_mixed, data_mat_log_censored, "run_15_MLE_mixed_censored"),
    (:MLE_mixed, data_mat_log_uncensored, "run_16_MLE_mixed_no_censoring"),
]

for (prior_spec, dataset, out_dir) in runs_to_execute
    println("\n" * "="^60, "\n--- Starting Run: $out_dir ---", "\n" * "="^60)
    mkpath(out_dir)

    model_instance = fit_HIV_unified(dataset, data_mat_CD4, times, initial_prob, prior_spec)
    chain = sample(model_instance, NUTS(0.8), MCMCThreads(), 3000, 4; progress=true)

    println("Saving results to '$out_dir'...")
    serialize(joinpath(out_dir, "chain.jls"), chain)
    open(joinpath(out_dir, "summary_stats.txt"), "w") do f
        show(f, MIME"text/plain"(), describe(chain)[1]); println(f, "\n\n"); show(f, MIME"text/plain"(), describe(chain)[2])
    end

    params = names(chain, :parameters)
    n_params = length(params)

    println("Generating corrected composite marginal plot...")
    marginal_plots = []
    for param in params
        p_trace = traceplot(chain, vars=(param,), title=string(param), titlefontsize=10, legend=false, xticks=[], yticks=[])
        p_density = density(chain, vars=(param,), legend=false, xticks=[], yticks=[])
        push!(marginal_plots, p_trace, p_density)
    end
    l = @layout grid(n_params, 2)
    p_marginal_corrected = plot(marginal_plots..., layout=l, size=(1200, 250 * n_params), left_margin=5Plots.mm)
    savefig(p_marginal_corrected, joinpath(out_dir, "marginal_posteriors_corrected.svg"))

    println("Generating corrected composite corner plot...")
    corner_plots = Array{Any}(undef, n_params, n_params)
    for i in 1:n_params, j in 1:n_params
        if i == j
            corner_plots[i, j] = density(chain, vars=(params[i],), legend=false, xticks=[], yticks=[], title=string(params[i]), titlefontsize=10)
        elseif i > j
            corner_plots[i, j] = scatter(chain[params[j]], chain[params[i]], markerstrokewidth=0, alpha=0.1, legend=false, xticks=[], yticks=[])
        else
            corner_plots[i, j] = plot(framestyle=:none)
        end
    end
    p_corner_corrected = plot(corner_plots..., layout=(n_params, n_params), size=(300 * n_params, 300 * n_params))
    savefig(p_corner_corrected, joinpath(out_dir, "joint_posterior_corner_corrected.svg"))
    
    println("Generating individual joint posterior plots...")
    joint_dir = joinpath(out_dir, "joint_posterior_plots")
    mkpath(joint_dir)
    for i in 1:n_params, j in (i + 1):n_params
        param1, param2 = params[i], params[j]
        p_density2d = plot(chain[param1], chain[param2], seriestype=:density,
            xlabel=string(param1), ylabel=string(param2), title="Joint Density: $(param1) vs $(param2)", size=(600, 600))
        savefig(p_density2d, joinpath(joint_dir, "density2d_$(param1)_vs_$(param2).svg"))
        p_scatter = scatter(chain[param1], chain[param2],
            xlabel=string(param1), ylabel=string(param2), title="Joint Scatter: $(param1) vs $(param2)",
            alpha=0.1, legend=false, markerstrokewidth=0, size=(600, 600))
        savefig(p_scatter, joinpath(joint_dir, "scatter_$(param1)_vs_$(param2).svg"))
    end

    println("--- Run '$out_dir' complete. ---")
end

println("\nAll 16 analyses have finished successfully with corrected plot outputs.")