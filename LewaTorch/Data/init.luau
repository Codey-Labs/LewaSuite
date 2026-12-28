--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Data.init  (aggregate)
--
-- Row-addressed datasets, seeded splitting, epoch batching, and
-- deterministic synthetic factories for training loops.
--////////////////////////////////////////////////////////////////////

local TensorDataset = require(script.Parent.TensorDataset)
local Subset = require(script.Parent.Subset)
local DataLoader = require(script.Parent.DataLoader)
local Synthetic = require(script.Parent.Synthetic)
local ExtraData = require(script.Parent.Extra)

local Data = {
    TensorDataset = TensorDataset,
    Subset = Subset,
    DataLoader = DataLoader,
    Synthetic = Synthetic,
}

for name, v in pairs(ExtraData) do
    if Data[name] == nil then
        Data[name] = v
    end
end

return Data
