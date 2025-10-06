using Statistics
using CairoMakie

correlations = Dict()
for col in names(data)
    if eltype(data[!, col]) <: Number && col != "SalePrice"
        correlations[col] = cor(data[!, col], data.SalePrice)
    end
end

# View features with high correlation to SalePrice
high_corr = filter(x -> abs(x[2]) > 0.6, collect(correlations))
feature_names = [x[1] for x in high_corr]
corr_values = [x[2] for x in high_corr]

# Creating a bar plot for feature correlations
f = Figure()
ax = Axis(f[1,1], xlabel="Features", ylabel="Correlation with SalePrice", title="Feature Correlations",xticks=(1:length(feature_names), feature_names), xticklabelrotation=π/4)
barplot!(ax, 1:length(feature_names), corr_values, color = :skyblue)
f

# Based on the analysis, selecting 1stFlrSF, GrLivArea, GarageCars, TotalBathrooms, Age as features
threshold = 0.6
high_corr_features = [k for (k,v) in correlations if abs(v) > threshold]
selected_features = vcat(high_corr_features, ["SalePrice"])
push!(selected_features)
unique(selected_features)  # Ensure no duplicates

selected_data = data[:,selected_features[1:end-1]]

# Ensure SalePrice is the last column