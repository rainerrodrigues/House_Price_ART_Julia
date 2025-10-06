using CSV
using DataFrames


# Load the raw data
data = CSV.read("Data/train.csv",DataFrame)
data
describe(data)

ismissing(data)

data = unique(data)

