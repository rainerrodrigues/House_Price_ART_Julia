using EvoTrees
using DataFrames
include("feature_engineering.jl")

# Prepare data
x = Matrix(data[:, selected_features[1:end-1]])
y = Vector(data[:, :SalePrice])

using MLDataUtils
train_idx, test_idx = splitobs(eachindex(y), at = 0.8)
x_gb = convert(Matrix{Float32}, x)
y_gb = convert(Vector{Float32}, y)

x_train, X_test = x_gb[train_idx, :], x_gb[test_idx, :]
y_train, y_test = y_gb[train_idx], y_gb[test_idx]

# Create EvoTreeRegressor model
model = EvoTreeRegressor(
    loss = :mse,
    nrounds = 100,
    max_depth = 6,
    eta = 0.1,
    min_weight = 1.0,
    rowsample = 0.8,
    colsample = 0.8
)

# Train the model
m = EvoTrees.fit_evotree(model; x_train, y_train)

# Predict
preds = m(x_train)
size(y_test)
#y_pred = predict(model, X_test)
rmse = sqrt(mean((preds .- y_test).^2))
println("Gradient Boosting Test RMSE: ", rmse)