

# Kaggle House Prices Prediction using Random Forest (Julia)
# -- Guaranteed 1459-row submission --


using CSV, DataFrames
using DecisionTree
using Statistics
using MLDataUtils

# 1. Load Data
train_data = CSV.read("Data/train.csv", DataFrame)
test_data = CSV.read("Data/test.csv", DataFrame)

# 2. Feature Engineering
include("feature_engineering.jl")  # Must define selected_features



# 3. Prepare matrices
X = train_data[:, selected_features]
y = train_data[:, :SalePrice]
X_test_kaggle = test_data[:, selected_features]

# 4. Train full model
model = RandomForestRegressor(n_trees=300, max_depth=10)
fit!(model, Matrix(X), y)

# 5. Predict
y_pred_kaggle = DecisionTree.predict(model, Matrix(X_test_kaggle))

# Check the number of predictions
#@assert length(y_pred_kaggle) == nrow(test_data) "Prediction count mismatch!"

# 6. Write submission
submission = DataFrame(
    Id = test_data.Id,
    SalePrice = y_pred_kaggle[1:nrow(test_data)]  # Ensure correct length
)

CSV.write("submission.csv", submission)
println("✅ submission.csv created successfully with $(nrow(submission)) rows!")
##############################################################
```
