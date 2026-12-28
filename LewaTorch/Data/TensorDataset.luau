--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Data.TensorDataset
--
-- Row-addressed dataset over an inputs tensor plus optional targets.
-- Batches address rows by Lua position arrays (never reads tensor
-- values back, so integer index dtypes stay painless) and assemble
-- via index_select.
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type DataBatch = Types.DataBatch
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)

local TensorDataset = {}
TensorDataset.__index = TensorDataset

export type TensorDataset = typeof(setmetatable({} :: {
    _inputs: Tensor,
    _targets: Tensor?,
}, TensorDataset))

function TensorDataset.new(inputs: Tensor, targets: Tensor?): TensorDataset
    assert(inputs.ndim >= 1, "TensorDataset needs inputs with ndim >= 1")
    if targets ~= nil then
        assert(targets.shape[1] == inputs.shape[1], "TensorDataset targets must match inputs rows")
    end
    local self: TensorDataset = setmetatable({
        _inputs = inputs,
        _targets = targets,
    }, TensorDataset) :: TensorDataset
    return self
end

function TensorDataset:len(): number
    return self._inputs.shape[1]
end

local function rowsToIndex(pos: {number}): Tensor
    local idx = TensorMod.new({#pos}, {dtype = Types.Enums.DType.Int64})
    for i = 1, #pos do idx:set_({i}, pos[i]) end
    return idx
end

function TensorDataset:batchRows(pos: {number}): DataBatch
    assert(#pos >= 1, "TensorDataset:batchRows needs at least one row")
    local n = self:len()
    for i = 1, #pos do
        assert(pos[i] >= 1 and pos[i] <= n, "TensorDataset row out of range")
    end
    local idx = rowsToIndex(pos)
    local y: Tensor? = nil
    if self._targets ~= nil then
        y = (self._targets :: Tensor):index_select(1, idx)
    end
    return {inputs = self._inputs:index_select(1, idx), targets = y}
end

return TensorDataset
