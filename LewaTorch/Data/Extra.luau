--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Data.Extra  torch.utils.data-compatible helpers
--
-- Merged into LewaTorch.Data by Data/init.luau. Datasets use the
-- existing len() / batchRows(pos) convention; samplers expose len() and
-- iter() closures.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type DataSample = Types.RuntimeValue
export type BatchResult = { inputs: DataSample, targets: DataSample? }
export type DatasetLike = {
    len: (self: DatasetLike) -> number,
    batchRows: (self: DatasetLike, positions: { number }) -> BatchResult,
}
export type SamplerSource = number | DatasetLike
export type SamplerLike = {
    len: (self: SamplerLike) -> number,
    iter: (self: SamplerLike) -> () -> number?,
}
export type SamplerOptions = number | { seed: number? }
export type SamplerWeights = Tensor | { number }
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
local C = require(script.Parent.Parent.ExtraCommon)
local RNG = require(script.Parent.Parent.Random.RNG)
local Subset = require(script.Parent.Subset)

local M = {}

--////////////////////////////////////////////////////////////////////
-- random_split / ConcatDataset / IterableDataset
--////////////////////////////////////////////////////////////////////

function M.random_split(dataset: DatasetLike, lengths: { number }, seed: number?): { DatasetLike }
    assert(dataset ~= nil and type(dataset.len) == "function", "random_split needs a dataset with len")
    assert(type(lengths) == "table" and #lengths >= 1, "random_split lengths must be a non-empty table")
    local n = dataset:len()
    local counts = {}
    local total = 0
    local fractional = false
    for i = 1, #lengths do
        local v = lengths[i]
        assert(type(v) == "number" and v >= 0, "random_split lengths must be non-negative numbers")
        if v ~= math.floor(v) then fractional = true end
        counts[i] = v
        total += v
    end
    if fractional or (total <= 1 + 1e-12 and n > 1 and total ~= n) then
        assert(math.abs(total - 1) <= 1e-6, "fractional random_split lengths must sum to 1")
        local used = 0
        for i = 1, #counts do
            if i == #counts then
                counts[i] = n - used
            else
                counts[i] = math.floor(counts[i] * n + 0.5)
                used += counts[i]
            end
        end
    else
        for i = 1, #counts do counts[i] = math.floor(counts[i]) end
        assert(total == n, string.format("random_split lengths sum to %d, dataset has %d", total, n))
    end
    local order = RNG.new(seed or math.random(0, 2147483647)):randperm(n)
    local out = {}
    local offset = 0
    for i = 1, #counts do
        local idx = {}
        for k = 1, counts[i] do
            idx[k] = order[offset + k]
        end
        offset += counts[i]
        out[i] = Subset.new(dataset, idx)
    end
    return out
end

local ConcatDataset = {}
ConcatDataset.__index = ConcatDataset
function ConcatDataset.new(datasets: { DatasetLike })
    assert(type(datasets) == "table" and #datasets >= 1, "ConcatDataset needs at least one dataset")
    local lengths = {}
    local cumulative = { 0 }
    for i = 1, #datasets do
        local ds = datasets[i]
        assert(ds ~= nil and type(ds.len) == "function" and type(ds.batchRows) == "function",
            "ConcatDataset entries need len and batchRows")
        lengths[i] = ds:len()
        cumulative[i + 1] = cumulative[i] + lengths[i]
    end
    return setmetatable({ _datasets = datasets, _cumulative = cumulative, _lengths = lengths }, ConcatDataset)
end
function ConcatDataset:len(): number
    local c = self._cumulative
    return c[#c]
end
function ConcatDataset:batchRows(pos: {number}): BatchResult
    assert(#pos >= 1, "ConcatDataset:batchRows needs at least one row")
    local total = self:len()
    local groups = {}
    local order = {}
    for i = 1, #pos do
        local p = pos[i]
        assert(p >= 1 and p <= total, "ConcatDataset row out of range")
        local dsIdx = 1
        local cum = self._cumulative
        for j = 1, #self._datasets do
            if p > cum[j] and p <= cum[j + 1] then dsIdx = j; break end
        end
        local localPos = p - cum[dsIdx]
        if groups[dsIdx] == nil then
            groups[dsIdx] = {}
            order[#order + 1] = dsIdx
        end
        table.insert(groups[dsIdx], localPos)
    end
    local parts = {}
    for _, dsIdx in ipairs(order) do
        parts[#parts + 1] = self._datasets[dsIdx]:batchRows(groups[dsIdx])
    end
    local first = parts[1]
    local inputs = { first.inputs }
    local targets = {}
    local hasTargets = first.targets ~= nil
    for i = 2, #parts do
        inputs[#inputs + 1] = parts[i].inputs
        if parts[i].targets ~= nil then
            targets[#targets + 1] = parts[i].targets
        elseif hasTargets then
            error("ConcatDataset: mixed batches with and without targets")
        end
    end
    local allInputs = first.inputs
    if #inputs > 1 then
        local rest = {}
        for i = 2, #inputs do rest[#rest + 1] = inputs[i] end
        allInputs = first.inputs:cat(rest, 1)
    end
    local allTargets = nil
    if hasTargets and first.targets ~= nil then
        allTargets = first.targets
        if #targets > 0 then
            local trest = {}
            for i = 2, #parts do trest[#trest + 1] = parts[i].targets end
            allTargets = first.targets:cat(trest, 1)
        end
    end
    return { inputs = allInputs, targets = allTargets }
end
M.ConcatDataset = ConcatDataset

local IterableDataset = {}
IterableDataset.__index = IterableDataset
function IterableDataset.new(iterFn: () -> (() -> DataSample?), length: number?)
    if type(iterFn) ~= "function" then
        error("IterableDataset.new expects an iterator factory function")
    end
    assert(length == nil or (type(length) == "number" and length >= 0), "IterableDataset length must be >= 0")
    return setmetatable({ _iterFn = iterFn, _length = length }, IterableDataset)
end
function IterableDataset:iter()
    return self._iterFn()
end
function IterableDataset:len(): number
    assert(self._length ~= nil, "IterableDataset has no length; pass one to IterableDataset.new")
    return self._length
end
function IterableDataset:rows(): { DataSample }
    local out = {}
    for sample in self:iter() do out[#out + 1] = sample end
    return out
end
M.IterableDataset = IterableDataset

--////////////////////////////////////////////////////////////////////
-- Samplers
--////////////////////////////////////////////////////////////////////

local function dataLen(source: SamplerSource): number
    if type(source) == "number" then return source end
    assert(source ~= nil and type(source.len) == "function", "sampler needs a dataset with len or a number")
    return source:len()
end

local Sampler = {}
Sampler.__index = Sampler
function Sampler.new(data_source: SamplerSource)
    return setmetatable({ data_source = data_source }, Sampler)
end
function Sampler:len(): number return dataLen(self.data_source) end
function Sampler:iter()
    error("Sampler:iter must be implemented by a subclass")
end
M.Sampler = Sampler

local SequentialSampler = {}
SequentialSampler.__index = SequentialSampler
setmetatable(SequentialSampler, { __index = Sampler })
function SequentialSampler.new(data_source: SamplerSource)
    return setmetatable({ data_source = data_source }, SequentialSampler)
end
function SequentialSampler:len(): number return dataLen(self.data_source) end
function SequentialSampler:iter()
    local n = self:len()
    local i = 0
    return function()
        i += 1
        if i <= n then return i end
        return nil
    end
end
function SequentialSampler:indices()
    local out = {}
    for i = 1, self:len() do out[i] = i end
    return out
end
M.SequentialSampler = SequentialSampler

local RandomSampler = {}
RandomSampler.__index = RandomSampler
setmetatable(RandomSampler, { __index = Sampler })
function RandomSampler.new(data_source: SamplerSource, replacement: boolean?, num_samples: number?, seed: number?)
    local n = dataLen(data_source)
    if replacement ~= nil then
        assert(type(replacement) == "boolean", "RandomSampler replacement must be a boolean, got " .. type(replacement))
    end
    if seed ~= nil then
        assert(type(seed) == "number" and seed == seed and seed ~= math.huge and seed ~= -math.huge,
            "RandomSampler seed must be a finite number, got " .. tostring(seed))
    end
    local rep = replacement == true
    local num = if num_samples == nil then n else num_samples
    assert(type(num) == "number" and num == num and num == math.floor(num) and num >= 0,
        "RandomSampler num_samples must be a non-negative integer, got " .. tostring(num_samples))
    if not rep then assert(num <= n, "RandomSampler: num_samples cannot exceed dataset size without replacement") end
    return setmetatable({
        data_source = data_source,
        replacement = rep,
        num_samples = num,
        seed = seed or 0,
    }, RandomSampler)
end
function RandomSampler:len(): number return self.num_samples end
function RandomSampler:iter()
    local n = dataLen(self.data_source)
    local num = self.num_samples
    if not self.replacement then
        local order = RNG.new(self.seed):randperm(n)
        local i = 0
        return function()
            i += 1
            if i <= num then return order[i] end
            return nil
        end
    end
    local rng = RNG.new(self.seed)
    local i = 0
    return function()
        i += 1
        if i <= num then return rng:randint(1, n) end
        return nil
    end
end
function RandomSampler:indices()
    local out = {}
    for v in self:iter() do out[#out + 1] = v end
    return out
end
M.RandomSampler = RandomSampler

local BatchSampler = {}
BatchSampler.__index = BatchSampler
function BatchSampler.new(sampler: SamplerLike, batch_size: number, drop_last: boolean?)
    assert(sampler ~= nil and type(sampler.iter) == "function", "BatchSampler needs a sampler with iter")
    assert(type(batch_size) == "number" and batch_size == batch_size and batch_size >= 1 and batch_size % 1 == 0,
        "BatchSampler batch_size must be a positive integer, got " .. tostring(batch_size))
    if drop_last ~= nil then
        assert(type(drop_last) == "boolean", "BatchSampler drop_last must be a boolean, got " .. type(drop_last))
    end
    return setmetatable({
        sampler = sampler,
        batch_size = batch_size,
        drop_last = drop_last == true,
    }, BatchSampler)
end
function BatchSampler:len(): number
    local n = self.sampler:len()
    if self.drop_last then return n // self.batch_size end
    return (n + self.batch_size - 1) // self.batch_size
end
function BatchSampler:iter()
    local src = self.sampler:iter()
    local bs = self.batch_size
    local drop = self.drop_last
    local done = false
    return function()
        if done then return nil end
        local batch = {}
        while #batch < bs do
            local v = src()
            if v == nil then
                done = true
                break
            end
            batch[#batch + 1] = v
        end
        if #batch == 0 then return nil end
        if #batch < bs and drop then return nil end
        return batch
    end
end
M.BatchSampler = BatchSampler

--////////////////////////////////////////////////////////////////////
-- default_collate
--////////////////////////////////////////////////////////////////////

local function collateList(items: { DataSample }): DataSample
    local n = #items
    if n == 0 then return {} end
    local first = items[1]
    if C.isTensor(first) then
        local shape = { n }
        for d = 1, #first.shape do shape[#shape + 1] = first.shape[d] end
        local vals = {}
        for i = 1, n do
            local t = C.check(items[i], "default_collate")
            assert(t.dtype == first.dtype, "default_collate: mixed dtypes " .. tostring(first.dtype) .. " and " .. tostring(t.dtype) .. "; cast inputs to one dtype first")
            assert(t.numel == first.numel, "default_collate: tensor sizes differ")
            local fv = C.flatTable(t)
            for k = 1, #fv do vals[#vals + 1] = fv[k] end
        end
        return C.fromFlat(shape, vals, first.dtype)
    elseif type(first) == "number" then
        local vals = table.create(n)
        for i = 1, n do vals[i] = items[i] end
        return C.fromFlat({ n }, vals, C.Enums.DType.Float32)
    elseif type(first) == "boolean" then
        local vals = table.create(n)
        for i = 1, n do vals[i] = if items[i] then 1 else 0 end
        return C.fromFlat({ n }, vals, C.Enums.DType.Bool)
    elseif type(first) == "string" then
        return table.clone(items)
    elseif type(first) == "table" then
        -- Determine whether the sample tables are pure arrays or keyed records.
        local keys = {}
        local seen = {}
        local arrayLike = true
        for i = 1, n do
            local item = items[i]
            assert(type(item) == "table", "default_collate: mixed sample types")
            for k in pairs(item) do
                if not seen[k] then seen[k] = true; keys[#keys + 1] = k end
                if type(k) ~= "number" or k % 1 ~= 0 then arrayLike = false end
            end
        end
        if arrayLike then
            local maxKey = 0
            for _, k in ipairs(keys) do if k < 1 then arrayLike = false; break end; maxKey = math.max(maxKey, k) end
            if arrayLike and maxKey ~= #keys then arrayLike = false end
        end
        if arrayLike then
            table.sort(keys)
            local out = {}
            for _, k in ipairs(keys) do
                local col = {}
                for i = 1, n do
                    local v = items[i][k]
                    if v == nil then
                        error("default_collate: sample " .. i .. " is missing index/key " .. tostring(k) .. " (ragged sample tables are not supported)", 2)
                    end
                    col[i] = v
                end
                out[k] = collateList(col)
            end
            return out
        end
        local out = {}
        for _, k in ipairs(keys) do
            local col = {}
            for i = 1, n do
                local v = items[i][k]
                if v == nil then
                    error("default_collate: sample " .. i .. " is missing key '" .. tostring(k) .. "' (ragged sample tables are not supported)", 2)
                end
                col[i] = v
            end
            out[k] = collateList(col)
        end
        return out
    end
    return table.clone(items)
end

function M.default_collate(batch: { DataSample }): DataSample
    assert(type(batch) == "table" and #batch > 0, "default_collate needs a non-empty table of samples")
    return collateList(batch)
end

--////////////////////////////////////////////////////////////////////
-- Dataset base, SubsetRandomSampler, WeightedRandomSampler
--////////////////////////////////////////////////////////////////////

local Dataset = {}
Dataset.__index = Dataset
function Dataset.new()
    return setmetatable({}, Dataset)
end
setmetatable(Dataset, { __call = function() return Dataset.new() end })
function Dataset:len(): number
    error("Dataset:len must be implemented by a subclass", 2)
end
function Dataset:getitem(_index: number): DataSample
    error("Dataset:getitem must be implemented by a subclass", 2)
end
function Dataset:batchRows(pos: {number}): BatchResult
    assert(type(pos) == "table" and #pos >= 1, "Dataset:batchRows needs a non-empty table of indices")
    local samples = table.create(#pos)
    for i = 1, #pos do
        samples[i] = self:getitem(pos[i])
    end
    local first = samples[1]
    if first == nil then
        error("Dataset:getitem returned nil", 2)
    end
    if type(first) == "table" and not C.isTensor(first) then
        local inputsKey = if first.inputs ~= nil then "inputs" elseif first.input ~= nil then "input" else nil
        if inputsKey ~= nil then
            local targetsKey = if first.targets ~= nil then "targets" elseif first.target ~= nil then "target" else nil
            local inputCol = table.create(#samples)
            local targetCol = if targetsKey ~= nil then table.create(#samples) else nil
            for i = 1, #samples do
                local s = samples[i]
                assert(type(s) == "table", "Dataset:batchRows: sample types differ")
                inputCol[i] = s[inputsKey]
                assert(inputCol[i] ~= nil, "Dataset:batchRows: sample has no '" .. inputsKey .. "' field")
                if targetCol ~= nil then targetCol[i] = s[targetsKey] end
            end
            return {
                inputs = M.default_collate(inputCol),
                targets = if targetCol ~= nil then M.default_collate(targetCol) else nil,
            }
        end
    end
    return { inputs = M.default_collate(samples), targets = nil }
end
M.Dataset = Dataset

local SubsetRandomSampler = {}
SubsetRandomSampler.__index = SubsetRandomSampler
function SubsetRandomSampler.new(indices: {number}, opts: SamplerOptions?)
    assert(type(indices) == "table" and #indices >= 1, "SubsetRandomSampler needs a non-empty table of indices")
    local copy = table.create(#indices)
    for i = 1, #indices do
        local v = indices[i]
        assert(type(v) == "number" and v >= 1 and v % 1 == 0,
            "SubsetRandomSampler indices must be positive whole numbers")
        copy[i] = v
    end
    local seed = 0
    if type(opts) == "number" then
        seed = opts
    elseif type(opts) == "table" then
        seed = opts.seed or 0
    elseif opts ~= nil then
        error("SubsetRandomSampler opts must be a seed number or a table with .seed")
    end
    return setmetatable({ indices = copy, seed = seed }, SubsetRandomSampler)
end
setmetatable(SubsetRandomSampler, { __call = function(_, indices, opts) return SubsetRandomSampler.new(indices, opts) end })
function SubsetRandomSampler:len(): number
    return #self.indices
end
function SubsetRandomSampler:iter()
    local n = #self.indices
    local order = RNG.new(self.seed):randperm(n)
    local i = 0
    return function()
        i += 1
        if i <= n then return self.indices[order[i]] end
        return nil
    end
end
function SubsetRandomSampler:indices(): {number}
    local out = {}
    for v in self:iter() do out[#out + 1] = v end
    return out
end
M.SubsetRandomSampler = SubsetRandomSampler

local WeightedRandomSampler = {}
WeightedRandomSampler.__index = WeightedRandomSampler
local function readWeights(weights: SamplerWeights): ({number}, number)
    local w = {}
    local total = 0
    if C.isTensor(weights) then
        local flat = C.flatTable(weights)
        for i = 1, #flat do w[i] = flat[i] end
    elseif type(weights) == "table" then
        for i = 1, #weights do
            assert(type(weights[i]) == "number", "WeightedRandomSampler weights must be numbers")
            w[i] = weights[i]
        end
    else
        error("WeightedRandomSampler weights must be a Tensor or a table of numbers")
    end
    assert(#w >= 1, "WeightedRandomSampler needs at least one weight")
    for i = 1, #w do
        local v = w[i]
        assert(v == v and v >= 0 and v ~= math.huge, "WeightedRandomSampler weights must be finite and >= 0")
        total += v
    end
    assert(total > 0, "WeightedRandomSampler weight sum must be > 0")
    return w, total
end
function WeightedRandomSampler.new(weights: SamplerWeights, num_samples: number, replacement: boolean?, seed: number?)
    local w, _ = readWeights(weights)
    if replacement ~= nil then
        assert(type(replacement) == "boolean", "WeightedRandomSampler replacement must be a boolean, got " .. type(replacement))
    end
    if seed ~= nil then
        assert(type(seed) == "number" and seed == seed and seed ~= math.huge and seed ~= -math.huge,
            "WeightedRandomSampler seed must be a finite number, got " .. tostring(seed))
    end
    local rep = replacement == true
    assert(type(num_samples) == "number" and num_samples >= 1 and num_samples % 1 == 0,
        "WeightedRandomSampler num_samples must be a positive integer")
    if not rep then
        local positive = 0
        for i = 1, #w do if w[i] > 0 then positive += 1 end end
        assert(num_samples <= positive,
            "WeightedRandomSampler num_samples cannot exceed the number of positive weights without replacement")
    end
    return setmetatable({
        weights = w,
        num_samples = num_samples,
        replacement = rep,
        seed = seed or 0,
    }, WeightedRandomSampler)
end
setmetatable(WeightedRandomSampler, { __call = function(_, weights, numSamples, replacement, seed)
    return WeightedRandomSampler.new(weights, numSamples, replacement, seed)
end })
function WeightedRandomSampler:len(): number
    return self.num_samples
end
function WeightedRandomSampler:iter()
    local num = self.num_samples
    local rng = RNG.new(self.seed)
    local i = 0
    if self.replacement then
        local w = self.weights
        local total = 0
        for k = 1, #w do total += w[k] end
        return function()
            i += 1
            if i > num then return nil end
            local u = rng:uniform() * total
            local acc = 0
            for k = 1, #w do
                acc += w[k]
                if u < acc then return k end
            end
            -- float tail: return the last positive-weight index
            for k = #w, 1, -1 do if w[k] > 0 then return k end end
            return 1
        end
    end
    local w = table.clone(self.weights)
    local total = 0
    for k = 1, #w do total += w[k] end
    return function()
        i += 1
        if i > num then return nil end
        local u = rng:uniform() * total
        local acc = 0
        local chosen = nil
        for k = 1, #w do
            if w[k] > 0 then
                acc += w[k]
                if u < acc then chosen = k; break end
            end
        end
        if chosen == nil then
            for k = #w, 1, -1 do if w[k] > 0 then chosen = k; break end end
        end
        total -= w[chosen]
        w[chosen] = 0
        return chosen
    end
end
function WeightedRandomSampler:indices(): {number}
    local out = {}
    for v in self:iter() do out[#out + 1] = v end
    return out
end
M.WeightedRandomSampler = WeightedRandomSampler

return M
