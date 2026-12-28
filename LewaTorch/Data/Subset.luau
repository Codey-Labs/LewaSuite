--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Data.Subset
--
-- View over a dataset restricted to a Lua position array, plus
-- Subset.Split for seeded train/val/test partitioning.
-- The wrapped dataset exposes len() and batchRows(pos).
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type DataBatch = Types.DataBatch
type Dataset = Types.Dataset
local RNG = require(script.Parent.Parent.Random.RNG)

local Subset = {}
Subset.__index = Subset

export type Subset = typeof(setmetatable({} :: {
    _dataset: Dataset,
    _indices: {number},
}, Subset))

function Subset.new(dataset: Dataset, indices: {number}): Subset
    assert(dataset ~= nil and type(dataset.len) == "function", "Subset needs a dataset with len")
    assert(type(dataset.batchRows) == "function", "Subset needs a dataset with batchRows")
    local n = dataset:len()
    for i = 1, #indices do
        assert(indices[i] >= 1 and indices[i] <= n, "Subset index out of range")
    end
    local self: Subset = setmetatable({
        _dataset = dataset,
        _indices = table.clone(indices),
    }, Subset) :: Subset
    return self
end

function Subset:len(): number
    return #self._indices
end

function Subset:batchRows(pos: {number}): DataBatch
    assert(#pos >= 1, "Subset:batchRows needs at least one row")
    local mapped: {number} = {}
    for i = 1, #pos do
        assert(pos[i] >= 1 and pos[i] <= #self._indices, "Subset row out of range")
        mapped[i] = self._indices[pos[i]]
    end
    return self._dataset:batchRows(mapped)
end

function Subset.Split(dataset: Dataset, fracs: {number}, seed: number?): {Subset}
    assert(#fracs >= 1, "Subset.Split needs at least one fraction")
    local total = 0
    for i = 1, #fracs do
        assert(fracs[i] > 0, "Subset.Split fractions must be positive")
        total += fracs[i]
    end
    local n = dataset:len()
    assert(n >= #fracs, "Subset.Split needs at least one row per split")
    local order = RNG.new(seed or 0):randperm(n)
    local out: {Subset} = {}
    local used = 0
    for i = 1, #fracs do
        local count = math.floor(fracs[i] / total * n)
        if i == #fracs then count = n - used end
        assert(count >= 1, "Subset.Split fraction too small for dataset")
        local idx: {number} = {}
        for k = 1, count do idx[k] = order[used + k] end
        used += count
        table.insert(out, Subset.new(dataset, idx))
    end
    return out
end

return Subset
