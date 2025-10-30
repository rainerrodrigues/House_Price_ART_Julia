using DecisionTree
using DataFrames
include("feature_engineering.jl")  # Ensure this file sets selected_features

selected_data 
#selected_features = data[:,[:1stFlrSF, :GrLivArea, :GarageCars, :TotalBathrooms, :Age, :SalePrice]]


x = selected_data[:,selected_features[1:end-1]]  # All selected features generated from feature_engineering.jl
y = data[:,:SalePrice]  # Target column

using MLDataUtils

# Splitting the data into training and testing sets (80% train, 20% test)
train_idx, test_idx = splitobs(eachindex(y), at = 0.8)
x_train, X_test = Matrix(x[train_idx, :]), Matrix(x[test_idx, :])
y_train, y_test = y[train_idx], y[test_idx]


# Training Random Forest regressor model
model = RandomForestRegressor(n_trees=100, max_depth=10)
fit!(model, x_train, y_train)

# Predicting on the test set
y_pred = DecisionTree.predict(model, X_test)


# Evaluate 
using Statistics
rmse = sqrt(mean((y_pred - y_test).^2))
println("Root Mean Squared Error (RMSE) on test set: $rmse")

# 6. Retrain on full dataset (for Kaggle submission) 
X = data[:, selected_features]
println("Retraining on full dataset...")
 model_full = RandomForestRegressor(n_trees=200, max_depth=10) 
 fit!(model_full, Matrix(x), y) 
 # ------------------------------------------------------------ 
 # 7. Predict on Kaggle test set 
 # ------------------------------------------------------------ 
 X_test_kaggle = Matrix(data[:, selected_features]) 
 y_pred_kaggle = DecisionTree.predict(model_full, X_test_kaggle) 
 # ------------------------------------------------------------ 
 # 8. Create Kaggle submission file 
 # ------------------------------------------------------------ 
 submission = DataFrame( Id = data.Id, SalePrice = y_pred_kaggle ) 
 CSV.write("submission.csv", submission) 
 println("\n✅ Submission file 'submission.csv' created successfully!") 