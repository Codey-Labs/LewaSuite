--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Parallel.DataParallel  row-partitioned mm/addmm with worker-side weights
--
-- Design: each worker owns whole output rows. A (and bias) rows are sliced
-- per worker (small messages); B (usually weights) is cached in worker VMs
-- by (storage-uuid, handle-version, layout), so repeat calls ship kilobytes
-- instead of hundreds of megabytes. Cache keys are versioned on every
-- mutation through any alias (StorageHandle._hver), so training can never
-- read stale weights: a mutated tensor simply misses and reships.
--
-- Engages only for big 2D dense-linears on yieldable threads outside graph
-- capture. Every failure mode (pool, message, worker error, cache-miss
-- after retry) falls back to the ordinary Route path with identical values.
-- Autograd edges are wired through Router.WireOutput (single source).
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Transport = require(script.Parent.Transport)
local Partition = require(script.Parent.Partition)
local WorkerPool = require(script.Parent.WorkerPool)
local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
type TensorPrivate = Types.TensorPrivate

local DataParallel = {}

DataParallel.MAC_THRESHOLD = 20000000
-- Cluster memory guard: each worker transiently holds ~3x B (decoded copy
-- + flat tables). Cap engaged workers so the cluster stays bounded;
-- a single effective worker means in-thread wins -> fall back.
DataParallel.WORKER_BYTES_BUDGET = 400000000

local sent: {[number]: number} = {}
local sentPoolN = -1
local statEngaged = 0
local statFallback = 0
-- Task 804: weight-cache accounting at the DataParallel layer.
-- cacheHits: engaged calls served by the worker cache (no full B payload, no retry).
-- cacheMisses: engaged calls whose first attempt came back cache-miss and forced a reship retry.
-- reshipped: engaged calls that shipped the full B payload (first use, mutated weight or retry).
local statCacheHits = 0
local statCacheMisses = 0
local statReshipped = 0

export type CacheAccounting = { cacheHits: number, cacheMisses: number, reshipped: number }
export type WeightShipPlan = { ship: boolean, reason: string }

-- Task 804: one rule for "does this call ship B". `cachedHver` is the weight version
-- DataParallel last sent to the current pool for this storage; nil means first use.
function DataParallel.WeightShipPlan(cachedHver: number?, hver: number): WeightShipPlan
    if cachedHver == nil then return { ship = true, reason = "first-use" } end
    if cachedHver ~= hver then return { ship = true, reason = "mutated" } end
    return { ship = false, reason = "hit" }
end

-- Task 804: pure transition for one engaged call, so the suite can pin the counter rules
-- without Actors. Returns a fresh table; `prev` is not changed.
function DataParallel.NextCacheAccounting(prev: CacheAccounting, shippedB: boolean, missRetry: boolean): CacheAccounting
    return {
        cacheHits = prev.cacheHits + (if not shippedB and not missRetry then 1 else 0),
        cacheMisses = prev.cacheMisses + (if missRetry then 1 else 0),
        reshipped = prev.reshipped + (if shippedB then 1 else 0),
    }
end

function DataParallel.Stats()
return {engaged = statEngaged, fallback = statFallback, cacheHits = statCacheHits, cacheMisses = statCacheMisses, reshipped = statReshipped}
end

function DataParallel.Flush()
    sent = {}
    sentPoolN = -1
end

local function workersOf(ctx: Types.ExecutionContext): number
    local p = ctx.Parallel
    if p ~= nil and p.Workers ~= nil then return p.Workers end
    return 0
end

local function isCapturing(): boolean
    return rawget(_G, "__LewaTorchCaptureBuilder") ~= nil
end

function DataParallel.EffectiveWorkers(tensors: {Types.Tensor}): number?
local best: number? = nil
for _, t in ipairs(tensors) do
local o = (t :: TensorPrivate)._configOverride
local w = if o ~= nil and o.Parallel ~= nil then o.Parallel.Workers else nil
if w ~= nil then
if w == 0 then return 0 end
if best == nil or (w :: number) > (best :: number) then best = w end
end
end
return best
end
function DataParallel.ShouldUse(opName: string, m1: Types.Tensor, m2: Types.Tensor, ctx: Types.ExecutionContext): boolean
    if opName ~= "matmul" and opName ~= "addmm" then return false end
    if workersOf(ctx) <= 0 then return false end
    if not coroutine.isyieldable() then return false end
    if isCapturing() then return false end
    if m1.ndim ~= 2 or m2.ndim ~= 2 then return false end
    local M, K, N = m1.shape[1], m1.shape[2], m2.shape[2]
    if M == nil or K == nil or N == nil then return false end
    if m2.shape[1] ~= K then return false end
    if M * K * N < DataParallel.MAC_THRESHOLD then return false end
    return true
end

function DataParallel.Execute(opName: string, selfT: Types.Tensor?, m1: Types.Tensor, m2: Types.Tensor, ctx: Types.ExecutionContext): Types.Tensor
    local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
    local Route = require(script.Parent.Parent.Core.Tensor.Op.Route)
    local Router = require(script.Parent.Parent.Execution.Router)
    local OperationMod = require(script.Parent.Parent.Execution.Operation)
    local inputs: Types.OperationInputs = if opName == "matmul" then {m1, m2} else {selfT :: Types.Tensor, m1, m2}
    local function fallback(): Types.Tensor
        -- Task 802: Stats().fallback was never incremented, so every fallback
        -- path read as if no DataParallel attempt had fallen back.
        statFallback += 1
        if opName == "matmul" then
            return Route.Execute("matmul", {m1, m2}, ctx)
        else
            return Route.Execute("addmm", {selfT :: Types.Tensor, m1, m2}, ctx)
        end
    end
    assert(m1.shape[2] == m2.shape[1], "DataParallel inner dimension mismatch")
    if opName == "addmm" then
        local st = (selfT :: Types.Tensor).shape
        assert(st[1] == m1.shape[1] and st[2] == m2.shape[2], "DataParallel addmm input shape mismatch")
    end
    local M = m1.shape[1]
    local N = m2.shape[2]
    local workers = workersOf(ctx)
    if workers <= 0 then return fallback() end
    local bBytes = m2.numel * DTypeDescriptor.ByteSize(m2.dtype)
    local effWorkers = math.min(workers, math.max(1, math.floor(DataParallel.WORKER_BYTES_BUDGET / math.max(bBytes, 1))))
    if effWorkers <= 1 then return fallback() end
    workers = effWorkers
    local okPool = WorkerPool.Ensure(workers)
    if not okPool then return fallback() end
    local st = WorkerPool.Stats()
    if st.workers ~= sentPoolN then sent = {} sentPoolN = st.workers end
    local def = OperationMod.Get(opName)
    local outDtype = if def ~= nil then def.inferDType(inputs) else m1.dtype
    local out = Tensor.new({M, N}, {dtype = outDtype})
    local bid = Transport.CacheIdentity(m2)
    local bkey = Transport.CacheKey(bid)
    local ranges = Partition.ByWorkers(M, workers)
    local alpha = ctx.alpha
    local beta = ctx.beta
    local plan = DataParallel.WeightShipPlan(sent[bid.uuid], bid.hver)
    local function buildTasks(withPayload: boolean): ({Types.ActorTask}, {number})
        local tasks: {Types.ActorTask} = {}
        local rows: {number} = {}
        local idx = 0
        local bFull: Types.TensorPayload? = nil
        if withPayload or plan.ship then
            bFull = Transport.EncodeTensor(m2)
        end
        for _, r in ipairs(ranges) do
            local r1, r2 = r[1], r[2]
            if r2 > r1 then
                idx += 1
                local aSlice = m1:narrow(1, r1 + 1, r2 - r1)
                local t: Types.ActorTask = {
                    id = idx,
                    kind = if opName == "matmul" then "cached-mm" else "cached-addmm",
                    aPayload = Transport.EncodeTensor(aSlice),
                    bRef = {key = bkey, uuid = bid.uuid, hver = bid.hver},
                    outShape = {r2 - r1, N},
                    outDtypeName = tostring(outDtype),
                    params = {},
                }
                if bFull ~= nil then t.bPayload = bFull end
                if opName == "addmm" then
                    t.params = {alpha = alpha :: number, beta = beta :: number}
                    local sSlice = (selfT :: Types.Tensor):narrow(1, r1 + 1, r2 - r1)
                    t.sPayload = Transport.EncodeTensor(sSlice)
                end
                table.insert(tasks, t)
                table.insert(rows, r1)
            end
        end
        return tasks, rows
    end
    local function runAll(tasks: {Types.ActorTask}, rows: {number}): (boolean, string?)
        local okS, results = pcall(function() return WorkerPool.Submit(tasks) end)
        if not okS then return false, "submit" end
        local miss = false
        for _, r in ipairs(results) do
            if not r.ok then
                if string.find(tostring(r.payload), "cache-miss", 1, true) ~= nil then
                    miss = true
                else
                    return false, tostring(r.payload)
                end
            end
        end
        if miss then return false, "cache-miss" end
        for i, r in ipairs(results) do
            Transport.WriteRange(out, rows[i] * N, r.payload)
        end
        return true, nil
    end
    local tasks, rows = buildTasks(false)
    if #tasks == 0 then return fallback() end
    local shippedB = plan.ship
    local missRetry = false
    local okRun, why = runAll(tasks, rows)
    if not okRun then
        if why == "cache-miss" then
            sent[bid.uuid] = nil
            missRetry = true
            local tasks2, rows2 = buildTasks(true)
            local okRun2, why2 = runAll(tasks2, rows2)
            if not okRun2 then
                DataParallel.Flush()
                return fallback()
            end
            shippedB = true
        else
            DataParallel.Flush()
            return fallback()
        end
    end
    sent[bid.uuid] = bid.hver
    local acc = DataParallel.NextCacheAccounting(
        { cacheHits = statCacheHits, cacheMisses = statCacheMisses, reshipped = statReshipped }, shippedB, missRetry)
    statCacheHits, statCacheMisses, statReshipped = acc.cacheHits, acc.cacheMisses, acc.reshipped
    local allCompiled = true
    for _, inp in ipairs(inputs) do
        if typeof(inp) == "table" and (inp :: TensorPrivate).shape ~= nil and (inp :: TensorPrivate)._compiled ~= true then
            allCompiled = false
            break
        end
    end
    if allCompiled then (out :: TensorPrivate)._compiled = true end
    statEngaged += 1
    -- Propagate Parallel policy (Router parity: explicit downstream wins).
    do
    local best: number? = nil
    local veto = false
    for _, inp in ipairs(inputs) do
    if typeof(inp) == "table" then
    local o = (inp :: TensorPrivate)._configOverride
    local w = if o ~= nil and o.Parallel ~= nil then o.Parallel.Workers else nil
    if w ~= nil then
    if w == 0 then veto = true break end
    if best == nil then best = w else if (w :: number) > (best :: number) then best = w end end
    end
    end
    end
    if veto or best ~= nil then
    if veto then (out :: TensorPrivate)._configOverride = {Parallel = {Workers = 0}}
    else (out :: TensorPrivate)._configOverride = {Parallel = {Workers = best}} end
    end
    end
    Router.WireOutput(out, opName, inputs, ctx)
    return out
end

return DataParallel
