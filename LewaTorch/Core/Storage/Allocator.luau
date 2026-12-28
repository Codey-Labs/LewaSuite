--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Storage.Allocator  with chunk size predictor
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type Storage = Types.Storage

local ChunkedStorage = require(script.Parent.ChunkedStorage)
local SingleChunk = require(script.Parent.SingleChunk)

local Allocator = {}

-- Task 679: a scoped lifetime for pooled storage. `withPool(fn)` tracks every tensor
-- constructed while `fn` runs. On exit (including an error) it destroys every tracked
-- tensor that was not kept by `scope:keep(tensor)`, returned from `fn`, or still attached
-- as `.grad` of a tensor created outside the scope. Destroying the last handle releases
-- large storage into the existing pool; nested scopes transfer surviving tracked tensors
-- to the parent scope.
export type PoolScope = {
    keep: (self: PoolScope, tensor: Types.Tensor) -> Types.Tensor,
}
type TensorPrivate = Types.TensorPrivate
type ViewTensor = Types.Tensor & { _viewBase: Types.Tensor? }
type ScopeRecord = {
    tensors: { Types.Tensor },
    inScope: { [Types.Tensor]: boolean },
    kept: { [Types.Tensor]: boolean },
}
local scopeStack: { ScopeRecord } = {}
local liveTensorMaps = setmetatable({}, { __mode = "v" }) :: { { [Types.Tensor]: number } }
Allocator._scopeActive = false

function Allocator.RegisterLiveTensorMap(map: { [Types.Tensor]: number }): ()
    liveTensorMaps[#liveTensorMaps + 1] = map
end

function Allocator.TrackTensor(tensor: Types.Tensor): ()
    local n = #scopeStack
    if n == 0 then return end
    local rec = scopeStack[n]
    local tensors = rec.tensors
    tensors[#tensors + 1] = tensor
    rec.inScope[tensor] = true
end

local function markKept(rec: ScopeRecord, tensor: Types.Tensor): ()
    local cur: Types.Tensor? = tensor
    local steps = 0
    while cur ~= nil and steps < 64 do
        if rec.inScope[cur] then rec.kept[cur] = true end
        local vb = (cur :: ViewTensor)._viewBase
        if vb == nil or vb == cur then break end
        cur = vb
        steps += 1
    end
end

local function keepReturned(value: Types.RuntimeValue?, rec: ScopeRecord, depth: number, seen: { [number]: Types.RuntimeValue }): ()
    if value == nil or depth > 4 then return end
    if typeof(value) ~= "table" then return end
    local asTensor = value :: Types.Tensor
    if rec.inScope[asTensor] then
        markKept(rec, asTensor)
        return
    end
    local raw = value :: { [Types.RuntimeValue]: Types.RuntimeValue }
    if rawget(raw, "_storageHandle") ~= nil then return end
    for i = 1, #seen do
        if rawequal(seen[i], value) then return end
    end
    seen[#seen + 1] = value :: Types.RuntimeValue
    for _, item in pairs(raw) do
        keepReturned(item, rec, depth + 1, seen)
    end
end

local function keepExternalGrads(rec: ScopeRecord): ()
    for i = 1, #liveTensorMaps do
        local live = liveTensorMaps[i]
        for owner in pairs(live) do
            local g = (owner :: TensorPrivate).grad
            if g ~= nil and rec.inScope[g] == true and rec.inScope[owner] ~= true then
                markKept(rec, g)
            end
        end
    end
end

local function finishScope(rec: ScopeRecord, parent: ScopeRecord?): string?
    local firstErr: string? = nil
    local tensors = rec.tensors
    for i = #tensors, 1, -1 do
        local t = tensors[i]
        if not rec.kept[t] then
            local tp = t :: TensorPrivate
            if not tp._destroyed then
                local ok, err = pcall(function() t:destroy() end)
                if not ok and firstErr == nil then firstErr = tostring(err) end
            end
        end
    end
    if parent ~= nil then
        for i = 1, #tensors do
            local t = tensors[i]
            if not (t :: TensorPrivate)._destroyed then
                local pts = parent.tensors
                pts[#pts + 1] = t
                parent.inScope[t] = true
            end
        end
    end
    return firstErr
end

function Allocator.withPool<T...>(fn: (scope: PoolScope) -> T...): T...
    local rec: ScopeRecord = { tensors = {}, inScope = {}, kept = {} }
    local scope: PoolScope = {
        keep = function(_self: PoolScope, tensor: Types.Tensor): Types.Tensor
            if rec.inScope[tensor] then markKept(rec, tensor) end
            return tensor
        end,
    }
    scopeStack[#scopeStack + 1] = rec
    Allocator._scopeActive = true
    local results = table.pack(pcall(fn, scope))
    local n = #scopeStack
    if n > 0 and scopeStack[n] == rec then
        table.remove(scopeStack)
    end
    Allocator._scopeActive = #scopeStack > 0
    local parent: ScopeRecord? = if #scopeStack > 0 then scopeStack[#scopeStack] else nil
    if results[1] then
        local seen: { [number]: Types.RuntimeValue } = {}
        for i = 2, results.n do
            keepReturned(results[i] :: Types.RuntimeValue?, rec, 0, seen)
        end
    end
    keepExternalGrads(rec)
    local cleanupErr = finishScope(rec, parent)
    table.clear(rec.tensors)
    table.clear(rec.inScope)
    table.clear(rec.kept)
    if not results[1] then
        error(results[2], 0)
    end
    if cleanupErr ~= nil then error(cleanupErr, 0) end
    return table.unpack(results, 2, results.n)
end

-- Task 174di: a free list for large buffers returned when a storage handle's last reference
-- is released. Roblox refuses collectgarbage("collect"), so repeated Net backwards otherwise
-- allocate a fresh ~190 MB gradient buffer every step and climb until not enough memory.
-- Reuse returns the same storage zero-filled.
-- Task 174ed: the 174di cutoff was 1 MB, so the per-step 1.28 MB / 0.8 MB / 0.64 MB / 0.128 MB
-- temporaries skipped the pool and were allocated fresh every step. 64 KB pools them too.
local POOL_MIN_BYTES = 65536
local POOL_MAX_BYTES = 640 * 1048576
local POOL_MAX_PER_KEY = 2
local pool: { [string]: { Types.Storage } } = {}
local pooledBytes = 0

local function poolKey(totalBytes: number, chunkSize: number): string
    return tostring(totalBytes) .. ":" .. tostring(chunkSize)
end

local function zeroStorage(storage: Types.Storage)
    local n = storage:GetChunkCount()
    for i = 1, n do
        local ch = storage:GetChunk(i)
        if ch.byteSize > 0 then
            buffer.fill(ch.buffer, 0, 0, ch.byteSize)
        end
    end
end

-- Default chunk size strategy: predictor cheap/fast/inexpensive
-- Heuristic: aim for few chunks but not huge allocation, balance overhead vs locality
-- - small tensors (<64KB): single chunk
-- - medium (64KB..1MB): 64KB chunks
-- - large (>1MB): 256KB chunks
-- Always multiple of 8, clamped [ 8, 1MB ]

local DEFAULT_CHUNK_SIZE = 65536 -- 64KB per spec default ideal

function Allocator.PredictChunkSize(totalBytes: number, hint: number?): number
    if hint and hint > 0 then
        assert(hint % 8 == 0, "ChunkSize hint must be multiple of 8")
        return hint
    end
    if totalBytes == 0 then
        return DEFAULT_CHUNK_SIZE
    elseif totalBytes <= 65536 then
        -- fit in one chunk, but round up to multiple of 8 and at least totalBytes rounded
        -- For very small, use 4KB or exact?
        -- Use next power of two-ish multiple of 8
        local size = 4096
        while size < totalBytes do size *= 2 end
        if size % 8 ~= 0 then size = math.ceil(size/8)*8 end
        return math.min(size, DEFAULT_CHUNK_SIZE)
    elseif totalBytes <= 1024*1024 then
        return DEFAULT_CHUNK_SIZE
    else
        return 262144 -- 256KB for large
    end
end

function Allocator.Allocate(totalBytes: number, chunkSizeHint: number?): Types.Storage
    local cs = Allocator.PredictChunkSize(totalBytes, chunkSizeHint)
    if totalBytes >= POOL_MIN_BYTES then
        local list = pool[poolKey(totalBytes, cs)]
        if list and #list > 0 then
            local storage = table.remove(list)
            pooledBytes -= totalBytes
            zeroStorage(storage)
            return storage
        end
    end
    if totalBytes > 0 and cs >= totalBytes then
        return SingleChunk.new(totalBytes) :: Types.Storage
    end
    return ChunkedStorage.new(totalBytes, cs)
end

function Allocator.Release(storage: Types.Storage?)
    if storage == nil then return end
    local totalBytes = storage:GetByteSize()
    if totalBytes < POOL_MIN_BYTES or pooledBytes + totalBytes > POOL_MAX_BYTES then return end
    local cs = storage:GetChunkSize()
    local key = poolKey(totalBytes, cs)
    local list = pool[key]
    if not list then
        list = {}
        pool[key] = list
    end
    if #list >= POOL_MAX_PER_KEY then return end
    table.insert(list, storage)
    pooledBytes += totalBytes
end

function Allocator.PoolStats(): { bytes: number, entries: number }
    local entries = 0
    for _, list in pairs(pool) do entries += #list end
    return { bytes = pooledBytes, entries = entries }
end

function Allocator.DefaultChunkSize(): number
    return DEFAULT_CHUNK_SIZE
end

return Allocator
