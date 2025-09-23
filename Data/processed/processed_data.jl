using CSV
using DataFrames

# Load the raw data
data = CSV.read("Data/train.csv",DataFrame)
data
describe(data)

ismissing(data)

data = unique(data)

#Removing irrelevant columns to simplify the dataset
# Id
select!(data,Not([:Street]))

names(data)