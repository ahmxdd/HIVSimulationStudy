# a_new_plotting_script.jl

# --- REQUIRED PACKAGES ---
using Turing
using StatsPlots
using Serialization
using Statistics

# ============================================================================
# --- CONFIGURATION (EDIT ALL YOUR PATHS HERE) ---
# ============================================================================

# 1. Select the run folder you want to analyze
run_directory = "run_14_MLE_uniform_log_no_censoring"

# 2. Define where ALL output plots and files should be saved
#    (This script will create the folder if it doesn't exist)
output_directory = "/Users/ahmadali/Downloads/HIV_project/run_14_MLE_uniform_log_no_censoring/final_plots"

# ============================================================================
# --- END OF CONFIGURATION ---
# ============================================================================

# --- Create Output Directory ---
mkpath(output_directory)

# --- 1. Load Chain ---
chain_filepath = joinpath(run_directory, "chain.jls")
if !isfile(chain_filepath)
    error("The file '$chain_filepath' was not found. Please check the directory name.")
end

println("Loading chain from disk...")
chain = deserialize(chain_filepath)
println("Chain loaded successfully.")
available_keys = keys(chain)

# Initialize variables to hold the parameter names
local param1_name
local param2_name

# Dynamically find the name for the first parameter
if :log_β in available_keys
    param1_name = :log_β
elseif :β in available_keys
    param1_name = :β
elseif :log10_β in available_keys
    param1_name = :log10_β
else
    # If neither is found, stop the script with a clear error
    error("Required parameter not found. Expected :log_β or :β but available keys are: ", available_keys)
end

# Dynamically find the name for the second parameter
if :log_m in available_keys
    param2_name = :log_m
elseif :m in available_keys
    param2_name = :m
else
    # If neither is found, stop the script with a clear error
    error("Required parameter not found. Expected :log_m or :m, but available keys are: ", available_keys)
end
param3_name = :σᵥ  # Noise for Viral Load
param4_name = :σₜ  # Noise for CD4 T-cells

# Get the combined samples from all chains for plotting
samples1 = chain[param1_name]
samples2 = chain[param2_name]
samples3 = chain[param3_name]
samples4 = chain[param4_name]

p_scatter_noise = scatter(
    samples3,
    samples4,
    xlabel=string(param3_name),
    ylabel=string(param4_name),
    title="Joint Scatter: Noise Variables",
    alpha=0.1,
    markerstrokewidth=0,
    legend=false,
    size=(600, 600)
)

# --- 3. Calculate Point Estimates ---
estimate1 = mean(samples1)
estimate2 = mean(samples2)
estimate3 = mean(samples3)
estimate4 = mean(samples4)

# --- 4. Save Point Estimates to Text File ---
output_estimates_file = joinpath(output_directory, "point_estimates.txt")
open(output_estimates_file, "w") do f
    println(f, "--- Point Estimates (Posterior Mean) ---")
    println(f, "Run Directory: $(run_directory)")
    println(f, "------------------------------------------")
    println(f, "$(param1_name): $(estimate1)")
    println(f, "$(param2_name): $(estimate2)")
    println(f, "$(param3_name) (Noise for log10(Viral Load)): $(estimate3)")
    println(f, "$(param4_name) (Noise for CD4 T-cells): $(estimate4)")
end
println("Point estimates saved to '$(output_estimates_file)'.")

# --- 5. Create Plots ---
println("Generating plots...")

# --- Marginal Posterior Plots (One combined density curve per parameter) ---
chain_labels = ["Chain 1" "Chain 2" "Chain 3" "Chain 4"]
mean_label = "Posterior Mean (All Chains)"

label_noise_v = "Noise for log10(Viral Load) (σᵥ)"
label_noise_t = "Noise for CD4 T-cells (σₜ)"

p_marginal1 = density(
    chain, vars=(param1_name,),
    xlabel=string(param1_name), ylabel="Density", title="Marginal Posterior: $(param1_name)",
    legend=:topright, label=chain_labels, size=(700, 500)
)
vline!([estimate1], label=mean_label, color=:red, linestyle=:dash)

p_marginal2 = density(
    chain, vars=(param2_name,),
    xlabel=string(param2_name), ylabel="Density", title="Marginal Posterior: $(param2_name)",
    legend=:topright, label=chain_labels, size=(700, 500)
)
vline!([estimate2], label=mean_label, color=:red, linestyle=:dash)


p_marginal1 = density(
    samples1,
    xlabel=string(param1_name),
    ylabel="Density",
    title="Marginal Posterior: $(param1_name)",
    legend=:topright,
    label="Posterior Density",
    size=(700, 500)
)
vline!([estimate1], label="Mean Estimate", color=:red, linestyle=:dash)

p_marginal2 = density(
    samples2,
    xlabel=string(param2_name),
    ylabel="Density",
    title="Marginal Posterior: $(param2_name)",
    legend=:topright,
    label="Posterior Density",
    size=(700, 500)
)
vline!([estimate2], label="Mean Estimate", color=:red, linestyle=:dash)


# --- Joint Posterior Plots ---

p_density2d = plot(
    samples1,
    samples2,
    seriestype=:density,
    xlabel=string(param1_name),
    ylabel=string(param2_name),
    title="Joint Density: $(param1_name) vs $(param2_name)",
    size=(600, 600)
)

p_scatter = scatter(
    samples1,
    samples2,
    xlabel=string(param1_name),
    ylabel=string(param2_name),
    title="Joint Scatter: $(param1_name) vs $(param2_name)",
    alpha=0.1,
    markerstrokewidth=0,
    legend=false,
    size=(600, 600)
)

# --- 6. Save All 4 Plots ---
output_marginal1_path = joinpath(output_directory, "custom_marginal_$(param1_name).svg")
output_marginal2_path = joinpath(output_directory, "custom_marginal_$(param2_name).svg")
output_density2d_path = joinpath(output_directory, "custom_joint_density_plot.svg")
output_scatter_path = joinpath(output_directory, "custom_joint_scatter_plot.svg")
output_scatter_noise_path = joinpath(output_directory, "custom_joint_scatter_noise.svg")
savefig(p_scatter_noise, output_scatter_noise_path)
savefig(p_marginal1, output_marginal1_path)
savefig(p_marginal2, output_marginal2_path)
savefig(p_density2d, output_density2d_path)
savefig(p_scatter, output_scatter_path)

println("All 4 plots saved successfully to '$(output_directory)'.")