using DifferentialEquations
using Plots; 
using Plots.PlotMeasures
using Random
using Distributions, StatsBase
using CSV
using DataFrames
using Statistics
using BenchmarkTools
using Plots
using Printf

Random.seed!(19)

function f(du,u,p,t)
    T, L, I, V, E = u
    λ, d, ε, β, αL, a, dL, p_sym, δ, p, c, λE, bE, KB, KD, dE, μ, m = p

    du[1] = λ - (d*T) - ((1-ε)*β*V*T) # dT/dt
    du[2] = (αL*(1-ε)*β*V*T) + ((p_sym - a - dL) * L) # dL/dt
    du[3] = ((1-αL)*(1-ε)*β*V*T) - (δ*I) + (a*L) - (m*E*I) # dI/dt
    du[4] = (p*I) - (c*V) # dV/dt
    du[5] = λE + (bE*(I/(KB+I))*E) - (dE*(I/(KD+I))*E) - (μ*E) # dE/dt
end

# my convention: NEVER edit p. only perform computation on copies of it
p = [
    10.0^4,   # λ: Target cell production rate
    0.01,    # d: Target cell death rate
    0.9,     # ε: Drug effectiveness
    (1.5 * (10^-8)),  # β: Infection rate
    10.0^-6,    # αL: Fraction of infections that result in latency
    0.001,   # a: Latent cell activation rate
    0.004,   # dL: Latent cell death rate
    0.0045,   # p_sym: Latent cell proliferation rate
    1.0,     # δ: Death rate of productively infected cells
    2000.0,  # p: Viral production rate
    23.0,    # c: Viral clearance rate
    1.0,     # λE: Effector cell production rate
    1.0,     # bE: Effector cell proliferation rate
    0.1,     # KB: Half-max saturation constant for proliferation
    5.0,     # KD: Half-max saturation constant for exhaustion
    2.0,     # dE: Maximum exhaustion rate of effector cells
    2.0,     # μ: Effector cell death rate
    0.42     # m: Effector cell killing rate
]

function find_L0(target_L0)
    for L_init in 0.01:0.1:1000.0  
        u0 = [100, L_init, 0, 10, 0.5]
        tspan = (-1109.6, 0)
        prob = ODEProblem(f, u0, tspan, p)
        sol = solve(prob, Tsit5(), reltol=1e-6, abstol=1e-6)
        
        L_at_t0 = sol(0.0)[2] 
        if abs(L_at_t0 - target_L0) < 0.1 
            return L_init
        end
    end
    println("No suitable L(-1109.6) found.")
    return nothing
end


L0_for_1 = find_L0(1)
L0_for_100 = find_L0(100)


function condition(u, t, integrator)
    t ≥ 0  
end

function affect!(integrator)
    if integrator.p[3] > 0
        integrator.p[3] = 0.0 
    end
end


callback_ART_off = DiscreteCallback(condition, affect!)

tspan = (-1109.6, 608)

u_1A = [100, L0_for_100, 0, 10, (p[12]/p[17])]
p_1A = copy(p)

prob_1A = ODEProblem(f, u_1A, tspan, p_1A)
sol_1A = solve(prob_1A, Tsit5(), reltol=1e-6, abstol=1e-6, callback=callback_ART_off)


max_time = maximum(sol_1A.t) / 30.4

p1A = plot(sol_1A.t ./ 30.4, log10.(sol_1A[4, :]), 
         label="Viral Load (Interruption)", xlabel="Months post-treat. interruption",
         ylabel="log10(HIV RNA/mL)", xlims=(-36.5, max_time), ylims=(0, 6))

hline!(p1A, [log10(50)], linestyle=:dash, label="Detection Threshold") 

savefig(p1A, "figure_1A.svg")

time_months = sol_1A.t ./ 30.4

p1 = plot(time_months, log10.(sol_1A[1, :]), label="Target Cells", 
    xlabel="Months before treat. cessation", ylabel="log10(Target cells / mL)", 
    xlims=(-36.5, 0), title="(e)")

p2 = plot(time_months, [log10.(sol_1A[2, :]), log10.(sol_1A[3, :])], 
    label=["Latent" "Productive"], xlabel="Months before treat. cessation", 
    ylabel="log10(Infected cells / mL)", xlims=(-36.5, 0), title="(f)")
hline!(p2, [log10(100)], linestyle=:dash, label="L₀", color=:black)

p3 = plot(time_months, log10.(sol_1A[4, :]), label="Viral Load", 
    xlabel="Months before treat. cessation", ylabel="log10(Viral load / mL)", 
    xlims=(-36.5, 0), title="(g)")
hline!(p3, [log10(50)], linestyle=:dash, label="Detection Threshold", color=:black)

p4 = plot(time_months, sol_1A[5, :], label="Effector Cells", 
    xlabel="Months before treat. cessation", ylabel="Effector cells", 
    xlims=(-36.5, 0), title="(h)")

savefig(p1, "figure_2e.svg")
savefig(p2, "figure_2f.svg")
savefig(p3, "figure_2g.svg")
savefig(p4, "figure_2h.svg")

u_1B = [100, L0_for_1, 0, 10, (p[12]/p[17])]
p_1B = copy(p)

prob_1B = ODEProblem(f, u_1B, tspan, p_1B)
sol_1B = solve(prob_1B, Tsit5(), reltol=1e-6, abstol=1e-6, callback=callback_ART_off)
max_time = maximum(sol_1B.t) / 30.4  

p1B = plot(sol_1B.t ./ 30.4, log10.(sol_1B[4, :]), 
     label="Viral Load (Interruption)", xlabel="Months post-treat. interruption",
     ylabel="log10(HIV RNA/mL)", xlims=(-36.5, max_time), ylims=(0, 6))
hline!(p1B, [log10(50)], linestyle=:dash, label="Detection Threshold")

savefig(p1B, "figure_1B.svg")

time_months_B = sol_1B.t ./ 30.4



p1_B = plot(time_months_B, log10.(sol_1B[1, :]), label="Target Cells", 
    xlabel="Months before treat. cessation", ylabel="log10(Target cells / mL)", 
    xlims=(-36.5, 0), title="(a)")

p2_B = plot(time_months_B, [log10.(sol_1B[2, :]), log10.(sol_1B[3, :])], 
    label=["Latent" "Productive"], xlabel="Months before treat. cessation", 
    ylabel="log10(Infected cells / mL)", xlims=(-36.5, 0), title="(b)")

hline!(p2_B, [log10(1)], linestyle=:dash, label="L₀", color=:black) 

p3_B = plot(time_months_B, log10.(sol_1B[4, :]), label="Viral Load", 
    xlabel="Months before treat. cessation", ylabel="log10(Viral load / mL)", 
    xlims=(-36.5, 0), title="(c)")

hline!(p3_B, [log10(50)], linestyle=:dash, label="Detection Threshold", color=:black)

p4_B = plot(time_months_B, sol_1B[5, :], label="Effector Cells", 
    xlabel="Months before treat. cessation", ylabel="Effector cells", 
    xlims=(-36.5, 0), title="(d)")

savefig(p1_B, "figure_2a.svg")
savefig(p2_B, "figure_2b.svg")
savefig(p3_B, "figure_2c.svg")
savefig(p4_B, "figure_2d.svg")

using Distributions, Plots, StatsBase

Ls_Archin = [369, 4890, 110, 261, 1243, 295, 1250, 352, 2300, 3680, 
             1200, 11340, 305, 17950, 20, 255, 123, 107, 983, 858, 
             923, 5124, 2935, 439, 10294, 751, 21] ./ 1000

Xdata = sort(Ls_Archin)
Ydata = range(1, stop=length(Ls_Archin)) ./ length(Ls_Archin)

lognorm_fit = fit(LogNormal, Ls_Archin)
mu, sigma = lognorm_fit.μ, lognorm_fit.σ

Xfit = range(0, stop=ceil(maximum(Ls_Archin)), step=0.1)
Yfit = cdf.(lognorm_fit, Xfit)

savefig(plot([Xdata, Xfit], [Ydata, Yfit], 
            label=["Data (Archin et al. 2012)" "Lognormal fit"], 
            marker=[:o :none], 
            linestyle=[:solid :dash],
            color=[:auto :red],
            lw=3,
            xlabel="Latently infected cells\n(per 10^6 CD4+ resting cells)", 
            ylabel="Cumulative Probability", 
            title="Lognormal Fit to Latent Cell Data"),
        "lognormal_fit_to_latent.svg")

beta_dists = Dict(
    0.25 => Beta(1.77, 5.29),
    0.30 => Beta(5.32, 12.41),
    0.35 => Beta(23.88, 44.34)
)

x = range(0, stop=1, length=1000)

savefig(plot(x, [pdf.(beta_dists[0.25], x), pdf.(beta_dists[0.30], x), pdf.(beta_dists[0.35], x)],
            label=["Mean = 0.25" "Mean = 0.30" "Mean = 0.35"],
            linestyle=[:dash :dash :solid],
            lw=2,
            xlabel="CTL Strength (m)",
            ylabel="Probability Density",
            title="Beta Distributions for CTL Strength (m)"),
        "beta_distributions.svg")

function vct(num_patients, beta_dists, lognorm_fit, p, f, callback_ART_off)
    

    L0_samples = rand(lognorm_fit, num_patients)

    rebound_times_by_group = Dict()
    
    function run_patient_simulation(L0, m_value)
        p_patient = copy(p)
        p_patient[18] = m_value 
        u0_patient = [100, L0, 0, 10, p_patient[12] / p_patient[17]]
        prob_patient = ODEProblem(f, u0_patient, (-1109.6, 608), p_patient)
        sol_patient = solve(prob_patient, Tsit5(), reltol=1e-6, abstol=1e-6, callback=callback_ART_off)
        

        rebound_idx = findfirst(v -> v > 50, sol_patient[4, :])
        detection_time = if rebound_idx !== nothing
            sol_patient.t[rebound_idx] / 30.4 
        else
            Inf 
        end
        return detection_time
    end
    

    for (mean_val, dist) in beta_dists

        m_samples = rand(dist, num_patients)
        

        patients = zip(L0_samples, m_samples)
        

        rebound_times = [run_patient_simulation(L0, m) for (L0, m) in patients]
        rebound_times_by_group[mean_val] = rebound_times
    end


    time_grid = range(0, stop=60, length=100)
    pcl_curves = [] 
    
    sorted_means = sort(collect(keys(beta_dists)))

    for mean_val in sorted_means
        rebound_times = rebound_times_by_group[mean_val]
        
        counts = [sum(rebound_times .<= t) for t in time_grid]
        
        f_t = (counts ./ num_patients) .* 100
        push!(pcl_curves, f_t)
    end
    

    pcl_at_60 = [curve[end] for curve in pcl_curves]
    
    pcl = pcl_curves
    
    return pcl_at_60, pcl
end

function repeat_vct(num_repeats, num_patients, beta_dists, lognorm_fit, p, f, callback_ART_off)
    
    pcl_at_60_all = Vector{Vector{Float64}}(undef, num_repeats)


    Threads.@threads for i in 1:num_repeats
        pcl_at_60, _ = vct(num_patients, beta_dists, lognorm_fit, p, f, callback_ART_off)
        pcl_at_60_all[i] = pcl_at_60
    end

    sorted_means = sort(collect(keys(beta_dists)))
    
    col_names = [Symbol("pcl_$(k)") for k in sorted_means]

    results_matrix = hcat(pcl_at_60_all...) 
    

    pcl_table = DataFrame(results_matrix', col_names)
    pcl_table.repeat = 1:num_repeats
    
    return pcl_table
end

# seventyPatientsEnd, seventyPatients = vct(70, beta_dists, lognorm_fit, p, f, callback_ART_off)

# df = CSV.read("/Users/ahmadali/Downloads/SaezCirionFig7_DataThief.txt", DataFrame, header=false)
# csv_x = df[:, 1]
# csv_y = df[:, 2]

time_grid = range(0, stop=60, length=100)

savefig(plot([time_grid, time_grid, time_grid, csv_x], 
             [seventyPatients[1], seventyPatients[2], seventyPatients[3], csv_y],
             label=["Mean m=0.25" "Mean m=0.3" "Mean m=0.35" "Saez-Cirion data"],
             linestyle=[:dash :dash :dash :solid],
             color=[:orange :green :red :blue],
             linewidth=2,
             xlabel="Time (months)",
             ylabel="Probability of Control Loss (%)",
             title="Probability of Viral Rebound Over Time (Fig 3A)"),
        "fig3A_viral_rebound_figure.svg")

function plot_pcl_at_60(
    num_patients_list, 
    beta_dists, 
    lognorm_fit, p, f, callback_ART_off;
    num_repeats=30 
)

    mean_vals = []
    std_vals = []
    
    for n in num_patients_list
        results = Vector{Vector{Float64}}(undef, num_repeats)
        Threads.@threads for i in 1:num_repeats
            results[i] = vct(n, beta_dists, lognorm_fit, p, f, callback_ART_off)[1]
        end
        
        result_matrix = hcat(results...)
        push!(mean_vals, mean.(eachcol(result_matrix)))
        push!(std_vals, std.(eachcol(result_matrix)))
    end

    mean_matrix = hcat(mean_vals...)
    std_matrix = hcat(std_vals...)
    ci_matrix = 1.96 .* (std_matrix ./ sqrt(num_repeats))
    

    sorted_means = sort(collect(keys(beta_dists)))
    styles = [:solid, :dash, :dashdot]
    colors = [:orange, :blue, :red]
    markers = [:o, :s, :d]
    

    function create_plot(ylims_tuple)
        p = plot(
            xlabel="Number of Patients", 
            ylabel="Percent Control Loss (%)",
            title="Percent Control at 60 Months",
            ylims=ylims_tuple,
            legend=:bottomright
        )
        for (i, mean_val) in enumerate(sorted_means)
            plot!(p, num_patients_list, mean_matrix[i, :],
                ribbon=std_matrix[i, :],
                fillalpha=0.2,
                label="Mean m=$(mean_val)",
                linestyle=styles[i],
                linewidth=4,
                color=colors[i],
                marker=markers[i],
                markersize=5
            )
        end
        return p
    end

    p1_zoomed = create_plot((70, 100))
    p2_full_range = create_plot((0, 100))

    stats_df = DataFrame(num_patients = num_patients_list)
    for (i, mean_val) in enumerate(sorted_means)
        stats_df[!, "mean_pcl_$(mean_val)"] = mean_matrix[i, :]
        stats_df[!, "std_pcl_$(mean_val)"] = std_matrix[i, :]
        stats_df[!, "ci95_pcl_$(mean_val)"] = ci_matrix[i, :]
    end
    
    return stats_df, p1_zoomed, p2_full_range
end


using DataFrames, Plots, StatsBase

function plot_convergence(
    repeat_counts::Vector{<:Integer},
    num_patients::Integer,
    beta_dists, lognorm_fit,
    p, f, callback_ART_off
)

    sorted_means = sort(collect(keys(beta_dists)))
    
    schema = [:repeat => Int]
    for mean_val in sorted_means
        push!(schema, Symbol("mean_pcl_$(mean_val)") => Float64)
        push!(schema, Symbol("std_pcl_$(mean_val)") => Float64)
    end
    
    summary_results = DataFrame([col => T[] for (col, T) in schema])

    for r in repeat_counts
        pcl_table = repeat_vct(r, num_patients, beta_dists, lognorm_fit, p, f, callback_ART_off)
        
        summary_row = Dict{Symbol, Any}(:repeat => r)
        for mean_val in sorted_means
            col_name = Symbol("pcl_$(mean_val)")
            summary_row[Symbol("mean_pcl_$(mean_val)")] = mean(pcl_table[!, col_name])
            summary_row[Symbol("std_pcl_$(mean_val)")] = std(pcl_table[!, col_name])
        end
        push!(summary_results, summary_row)
    end

    for mean_val in sorted_means
        std_col = Symbol("std_pcl_$(mean_val)")
        se_col = Symbol("se_pcl_$(mean_val)")
        ci_col = Symbol("ci95_pcl_$(mean_val)")
        
        summary_results[!, se_col] = summary_results[!, std_col] ./ sqrt.(summary_results.repeat)
        summary_results[!, ci_col] = 1.96 .* summary_results[!, se_col]
    end

    styles = [:solid, :dash, :dot, :dashdot]
    colors = [:orange, :blue, :red, :purple]
    markers = [:o, :s, :d, :star5]

    function create_plot(ylims_tuple)
        p_ = plot(
            xlabel="Repeat Count",
            ylabel="Mean Control Loss (%)",
            title="Convergence of Control Loss with Repetitions \n($num_patients Virtual Patients)",
            ylims=ylims_tuple,
            legend=:outertopright
        )
        
        for (i, mean_val) in enumerate(sorted_means)
            mean_col = Symbol("mean_pcl_$(mean_val)")
            std_col = Symbol("std_pcl_$(mean_val)")
            
            plot!(p_, summary_results.repeat, summary_results[!, mean_col],
                ribbon=summary_results[!, std_col],
                fillalpha=0.2,
                label="Mean m=$(mean_val)",
                linestyle=styles[i],
                linewidth=4,
                color=colors[i],
                marker=markers[i],
                markersize=5
            )
        end
        return p_
    end

    p1_zoomed = create_plot((70, 100))
    p2_full_range = create_plot((0, 100))

    return summary_results, p1_zoomed, p2_full_range
end

function heatmap_vp_reps(
    vp_range::AbstractVector{<:Integer},
    rep_range::AbstractVector{<:Integer},
    beta_dists, lognorm_fit,
    p, f, callback_ART_off
)
    function pivot_data_for_heatmap(df, x_col, y_col, z_col, x_range, y_range)
        lookup = Dict((row[x_col], row[y_col]) => row[z_col] for row in eachrow(df))
        matrix = Array{Float64}(undef, length(y_range), length(x_range))
        for (j, y_val) in enumerate(y_range), (i, x_val) in enumerate(x_range)
            matrix[j, i] = lookup[(x_val, y_val)]
        end
        return matrix
    end

    m_value_to_run = 0.25
    param_grid = [(vp, rep) for vp in vp_range, rep in rep_range]
    results_list = Vector{Any}(undef, length(param_grid))

    for i in eachindex(param_grid)
        vp, rep = param_grid[i]
        println("Running simulation for VP=$vp, Reps=$rep...")
        
        t0 = time()
        pcl_table = repeat_vct(rep, vp, beta_dists, lognorm_fit, p, f, callback_ART_off)
        t1 = time()

        col_name = Symbol("pcl_$(m_value_to_run)")
        row = Dict(
            :VP_count => vp, :rep_count => rep, :comp_time => t1 - t0,
            Symbol("mean_pcl_$(m_value_to_run)") => mean(pcl_table[!, col_name]),
            Symbol("std_pcl_$(m_value_to_run)") => std(pcl_table[!, col_name])
        )
        results_list[i] = row
    end

    results = DataFrame(results_list)
    comp_times = select(results, [:VP_count, :rep_count, :comp_time])

    mean_col = Symbol("mean_pcl_$(m_value_to_run)")
    std_col = Symbol("std_pcl_$(m_value_to_run)")

    mean_mat = pivot_data_for_heatmap(results, :VP_count, :rep_count, mean_col, vp_range, rep_range)
    std_mat = pivot_data_for_heatmap(results, :VP_count, :rep_count, std_col, vp_range, rep_range)

    p_annotated_heatmap = heatmap(vp_range, rep_range, std_mat,
        xlabel="VP Count", ylabel="Repeat Count",
        title="PCL (m=$(m_value_to_run)): Mean (Text) vs. SD (Color)",
        color=:viridis, colorbar_title="Standard Deviation (%)"
    )

    (nrows, ncols) = size(mean_mat)
    annotations = [
        (vp_range[j], rep_range[i], text(Printf.@sprintf("%.1f", mean_mat[i, j]), 10, :white))
        for i in 1:nrows for j in 1:ncols
    ]
    annotate!(p_annotated_heatmap, annotations)

    time_mat = pivot_data_for_heatmap(results, :VP_count, :rep_count, :comp_time, vp_range, rep_range)
    p_time_heatmap = heatmap(vp_range, rep_range, time_mat,
        xlabel="VP Count", ylabel="Repeat Count", title="Computation Time",
        color=:plasma, colorbar_title="Seconds"
    )
    p_time_lines = plot(
        xlabel="Repeat Count", ylabel="Time (s)",
        title="Computation Time vs Repetitions", legend=:topleft
    )
    for vp in vp_range
        df = filter(row -> row.VP_count == vp, comp_times)
        sort!(df, :rep_count)
        plot!(p_time_lines, df.rep_count, df.comp_time,
            label="VP = $vp", marker=:o, linewidth=2
        )
    end
    
    return results, comp_times, p_annotated_heatmap, p_time_heatmap, p_time_lines
end

# start : stop : step
vp_range  = 100:100:500
rep_range = 25:50:200

results, comp_times, p_annotated_heatmap, p_time_heatmap, p_time_lines =
  heatmap_vp_reps(
    vp_range, rep_range,
    beta_dists, lognorm_fit,
    p, f, callback_ART_off
  )

savefig(p_annotated_heatmap, "heatmap_pcl_mean_vs_sd.svg") 
savefig(p_time_heatmap, "heatmap_computation_time.svg")
savefig(p_time_lines, "line_plot_computation_time_vs_reps.svg")


# summary_100, p1_100, p2_100 = plot_convergence(
#     [50, 150, 300, 500], 100,
#     beta_dists, lognorm_fit, p, f, callback_ART_off;
# )

# savefig(p1_100, "convergence_100vp_zoomed.svg")
# savefig(p2_100, "convergence_100vp_full_range.svg")


# summary_500, p1_500, p2_500 = plot_convergence(
#     [25, 75, 125, 150], 500,
#     beta_dists, lognorm_fit, p, f, callback_ART_off;
# )

# savefig(p1_500, "convergence_500vp_zoomed.svg")
# savefig(p2_500, "convergence_500vp_full_range.svg")

# summary_df, p_pcl60_zoomed, p_pcl60_full = plot_pcl_at_60(
#     [100, 300, 500, 750, 1000],
#     beta_dists, lognorm_fit, p, f, callback_ART_off
# )
# savefig(p_pcl60_zoomed, "pcl_at_60_months_zoomed.svg")
# savefig(p_pcl60_full, "pcl_at_60_months_full_range.svg")