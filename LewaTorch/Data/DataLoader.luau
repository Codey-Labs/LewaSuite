--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Data.DataLoader
--
-- Epoch batching over a dataset with len/batchRows. Each batches() call starts a new epoch:
-- reshuffled when shuffle is on (seed + epoch, so epochs differ but
-- reruns reproduce), and returns a closure yielding one DataBatch per
-- call, nil at the end.
--
-- Task 800: opts also takes collate_fn (called with each DataBatch after
-- dataset:batchRows), batch_sampler (an object with iter() yielding
-- batches of row indices; replaces shuffle/drop_last/batch_size),
-- num_workers (only 0: Luau has no worker processes) and pin_memory
-- (stored as a flag; all tensors are resident in one memory space).
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type DataBatch = Types.DataBatch
type Dataset = Types.Dataset
type BatchSampler = Types.BatchSampler
type DataLoaderOptions = Types.DataLoaderOptions
local RNG = require(script.Parent.Parent.Random.RNG)

local DataLoader = {}
DataLoader.__index = DataLoader

export type DataLoader = typeof(setmetatable({} :: {
    _dataset: Dataset,
    _batch_size: number,
    _shuffle: boolean,
    _drop_last: boolean,
    _seed: number,
    _epoch: number,
    _collate_fn: ((DataBatch) -> DataBatch)?,
    _batch_sampler: BatchSampler?,
    _pin_memory: boolean,
}, DataLoader))

function DataLoader.new(
    dataset: Dataset,
    batch_size: number?,
    opts: DataLoaderOptions?
): DataLoader
    assert(dataset ~= nil and type(dataset.len) == "function", "DataLoader needs a dataset with len")
    assert(type(dataset.batchRows) == "function", "DataLoader needs a dataset with batchRows")
    local o: DataLoaderOptions = opts or {}
    local batchSampler: BatchSampler? = o.batch_sampler
    if batchSampler ~= nil then
        assert(type(batchSampler) == "table" and type(batchSampler.iter) == "function",
            "DataLoader batch_sampler must be an object with iter() and len()")
        if type(batchSampler.len) == "function" then
            local _ = batchSampler:len()
        end
    end
    local numWorkers = o.num_workers
    if numWorkers ~= nil then
        assert(type(numWorkers) == "number" and numWorkers == 0,
            "DataLoader num_workers > 0 is not supported in Luau; use 0")
    end
    if o.collate_fn ~= nil then
        assert(type(o.collate_fn) == "function", "DataLoader collate_fn must be a function, got " .. type(o.collate_fn))
    end
    if o.pin_memory ~= nil then
        assert(type(o.pin_memory) == "boolean", "DataLoader pin_memory must be a boolean, got " .. type(o.pin_memory))
    end
    if batchSampler == nil then
        assert(type(batch_size) == "number" and batch_size >= 1 and batch_size % 1 == 0,
            "DataLoader batch_size must be a positive integer")
    end
    local shuffle = o.shuffle
    if shuffle == nil then shuffle = true end
    local dropLast = o.drop_last
    if dropLast == nil then dropLast = false end
    local self: DataLoader = setmetatable({
        _dataset = dataset,
        _batch_size = if batch_size ~= nil then (batch_size :: number) else 0,
        _shuffle = shuffle,
        _drop_last = dropLast,
        _seed = o.seed or 0,
        _epoch = 0,
        _collate_fn = o.collate_fn,
        _batch_sampler = batchSampler,
        _pin_memory = o.pin_memory == true,
    }, DataLoader) :: DataLoader
    return self
end

function DataLoader:collate(batch: DataBatch): DataBatch
    local fn = self._collate_fn
    if fn ~= nil then
        return fn(batch)
    end
    return batch
end

function DataLoader:num_batches(): number
    local sampler = self._batch_sampler
    if sampler ~= nil then
        if type(sampler.len) == "function" then
            return sampler:len()
        end
        return -1
    end
    local n = self._dataset:len()
    if n == 0 then return 0 end
    local bs = self._batch_size
    local full = math.floor(n / bs)
    if n % bs == 0 then return full end
    if self._drop_last then return full end
    return full + 1
end

function DataLoader:batches(): () -> DataBatch?
    local ds: Dataset = self._dataset
    local sampler = self._batch_sampler
    if sampler ~= nil then
        local src = sampler:iter()
        return function(): DataBatch?
            local chunk = src()
            if chunk == nil then return nil end
            assert(type(chunk) == "table" and #chunk >= 1, "DataLoader batch_sampler yielded an empty or non-table batch")
            return self:collate(ds:batchRows(chunk :: {number}))
        end
    end
    local n: number = ds:len()
    local bs = self._batch_size
    self._epoch += 1
    local order: {number} = {}
    for i = 1, n do order[i] = i end
    if self._shuffle and n > 1 then
        order = RNG.new(self._seed + self._epoch):randperm(n)
    end
    local pos = 0
    return function(): DataBatch?
        if pos >= n then return nil end
        local take = math.min(bs, n - pos)
        if take < bs and self._drop_last then
            pos = n
            return nil
        end
        local chunk: {number} = {}
        for i = 1, take do chunk[i] = order[pos + i] end
        pos += take
        return self:collate(ds:batchRows(chunk))
    end
end

return DataLoader
