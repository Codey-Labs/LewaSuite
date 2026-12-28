--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- LewaTorch  init  (public API)  Version 6.0.0
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Types)
local Enums = Types.Enums
local Tensor = require(script.Parent.Core.Tensor.Tensor)
local ExtraCommon = require(script.Parent.ExtraCommon)
local ShapeMod = require(script.Parent.Core.Tensor.Shape)
local Config = require(script.Parent.Core.Config.Config)
local Codec = require(script.Parent.Core.DType.Codec)
local DTypeDescriptor = require(script.Parent.Core.DType.Descriptor)
local Flux = require(script.Parent.Flux)
local Promise = require(script.Parent.Flux.Promise)
local RNG = require(script.Parent.Core.RNG)

-- Operation + kernel registration (direct: missing modules must fail loudly).
require(script.Parent.Ops.Arithmetic)
require(script.Parent.Ops.Comparison)
require(script.Parent.Ops.Reduction)
require(script.Parent.Ops.Logical)
require(script.Parent.Ops.LinearAlgebra)
require(script.Parent.Ops.Shape)
require(script.Parent.Ops.Indexing)
require(script.Parent.Ops.Convolution)
require(script.Parent.Ops.Pooling)
require(script.Parent.Ops.Math)
require(script.Parent.Ops.HigherOrder)
require(script.Parent.Kernels.Elementwise)
require(script.Parent.Kernels.Copy)
require(script.Parent.Kernels.Reduction)
require(script.Parent.Kernels.LinearAlgebra)
require(script.Parent.Kernels.Convolution)
require(script.Parent.Kernels.Pooling)
require(script.Parent.Kernels.Indexing)
require(script.Parent.Kernels.Shape)
require(script.Parent.Ops.Loss)
require(script.Parent.Kernels.Loss)
local CustomKernels = require(script.Parent.Kernels.Custom)

-- Wire Tensor -> Execution through the Route contract (AGENTS.md rule 7/55):
-- no module under Core.Tensor requires Execution; entry points are injected.
local RouterForRoute = require(script.Parent.Execution.Router)
local OutputPlannerForRoute = require(script.Parent.Execution.OutputPlanner)
local RouteBridge = require(script.Parent.Core.Tensor.Op.Route)
RouteBridge.SetExecutor(RouterForRoute.Execute, RouterForRoute.ExecuteWithOutputs, OutputPlannerForRoute.Plan, RouterForRoute.ExecuteMulti)
local TransportForActors = require(script.Parent.Parallel.Transport)
TransportForActors.SetTensorModule(Tensor)
local CompiledMod = require(script.Parent.Graph.Compiled)
local InteropMod = require(script.Parent.Flow.Interop)
local FlowTensorMod = require(script.Parent.Flow.FlowTensor)

local LewaTorch = {}

type Tensor = Types.Tensor
type DType = Types.DType
type RuntimeValue = Types.RuntimeValue

LewaTorch.Version = "6.0.0" -- v6
LewaTorch.Types = Types
-- Task 174fo: slice sentinel at the root level: t[{LewaTorch.All, stop, step}].
LewaTorch.All = Types.All


-- Config
function LewaTorch.SetConfig(cfg: Types.GlobalConfig)
    Config.SetGlobal(cfg)
end

function LewaTorch.GetConfig()
    return Config.GetGlobal()
end

-- Task 174gi: each constructor parameter has one job. `new`/`tensor` are
-- (data, shape?, requires_grad?, dtype?); each factory keeps its required arguments and ends with
-- requires_grad?, dtype?. `requires_grad` accepts a boolean or nil. `dtype` accepts an
-- Enums.DType value or a dtype name/alias in the dtype slot (task 174ad); a dtype in the
-- requires_grad slot still raises.
local function checkRequiresGrad(v: RuntimeValue, fnName: string, position: number): boolean?
    if v == nil then return nil end
    if type(v) ~= "boolean" then
        error(string.format("%s: requires_grad (argument %d) must be true or false, got %s", fnName, position, type(v)), 3)
    end
    return v
end

local function checkDType(v: RuntimeValue, fnName: string, position: number): DType?
    if v == nil then return nil end
    if type(v) == "string" then
        local found = DTypeDescriptor.FromName(v)
        if found == nil then
            error(string.format("%s: unknown dtype '%s'; known names are %s",
                fnName, v, table.concat(DTypeDescriptor.NameList(), ", ")), 3)
        end
        return found
    end
    if not DTypeDescriptor.Exists(v) then
        error(string.format("%s: dtype (argument %d) must be an Enums.DType value or a dtype name, got %s", fnName, position, type(v)), 3)
    end
    return v :: DType
end

-- Tensor constructors
function LewaTorch.new(data: number | {number}, shape: {number}?, requires_grad: boolean?, dtype: DType?): Tensor
    if type(data) == "table" and Tensor.is_tensor(data) then
        error("LewaTorch.new: data must be a number or a table of numbers, not a Tensor; use tensor:clone() to copy a tensor", 2)
    end
    local rg = checkRequiresGrad(requires_grad, "new", 3)
    local dt = checkDType(dtype, "new", 4)
    local opts = if dt ~= nil then { dtype = dt } else nil
    -- data can be number (scalar), table (flat or nested)
    if type(data) == "number" then
        local t = Tensor.new(shape or {1}, opts)
        t:fill_(data)
        if rg ~= nil then t:requires_grad_(rg) end
        return t
    elseif type(data) == "table" then
        -- infer shape if not provided
        local function inferShape(tbl)
            local s = {}
            local cur = tbl
            while type(cur)=="table" do
                table.insert(s, #cur)
                if #cur==0 then break end
                cur = cur[1]
            end
            return s
        end
        local function checkRectangular(tbl, depth)
            local n = #tbl
            if n == 0 then return end
            local firstKind = type(tbl[1])
            local width = if firstKind == "table" then #tbl[1] else nil
            for i = 1, n do
                local v = tbl[i]
                if type(v) ~= firstKind then
                    error("LewaTorch.new: ragged nested table: entry " .. i .. " is " .. type(v) .. ", expected " .. firstKind, 2)
                end
                if firstKind == "table" then
                    if #v ~= width then
                        error("LewaTorch.new: ragged nested table: row " .. i .. " has " .. #v .. " entries, expected " .. width .. " (at depth " .. depth .. ")", 2)
                    end
                end
            end
            if firstKind == "table" then
                for i = 1, n do checkRectangular(tbl[i], depth + 1) end
            end
        end
        if shape == nil then checkRectangular(data, 1) end
        local shp = shape or inferShape(data)
        local t = Tensor.new(shp, opts)

        -- flatten data
        local function flatten(tbl, out)
            for _,v in ipairs(tbl) do
                if type(v)=="table" then flatten(v, out) else table.insert(out, v) end
            end
        end
        local flat = {}
        flatten(data, flat)
        local capacity = 1
        for d = 1, #shp do capacity *= shp[d] end
        if #flat > capacity then
            error("LewaTorch.new: " .. #flat .. " values do not fit shape [" .. table.concat(shp, "x") .. "] of " .. capacity, 2)
        end
        for i, v in ipairs(flat) do
            if type(v) ~= "number" and type(v) ~= "boolean" then
                error("LewaTorch.new: data entry " .. i .. " must be a number or boolean, got " .. type(v), 2)
            end
        end
        local nd = #shp
        local strides = table.create(nd)
        strides[nd] = 1
        for k = nd - 1, 1, -1 do strides[k] = strides[k + 1] * shp[k + 1] end
        for i, v in ipairs(flat) do
            local rem = i - 1
            local indices = table.create(nd)
            for d = 1, nd do
                local coord = math.floor(rem / strides[d])
                rem -= coord * strides[d]
                indices[d] = coord + 1
            end
            t:set_(indices, v)
        end
        if rg ~= nil then t:requires_grad_(rg) end
        return t
    else
        error("LewaTorch.new unsupported data type")
    end
end

LewaTorch.tensor = LewaTorch.new

function LewaTorch.is_tensor(v: Tensor | number | string | boolean | {number}): boolean
    return Tensor.is_tensor(v)
end

-- zeros(shape, requires_grad?, dtype?)
function LewaTorch.zeros(shape: {number}, requires_grad: boolean?, dtype: DType?): Tensor
    local rg = checkRequiresGrad(requires_grad, "zeros", 2)
    local dt = checkDType(dtype, "zeros", 3)
    local t = Tensor.new(shape, if dt ~= nil then { dtype = dt } else nil)
    t:zero_()
    if rg ~= nil then t:requires_grad_(rg) end
    return t
end

-- ones(shape, requires_grad?, dtype?)
function LewaTorch.ones(shape: {number}, requires_grad: boolean?, dtype: DType?): Tensor
    local rg = checkRequiresGrad(requires_grad, "ones", 2)
    local dt = checkDType(dtype, "ones", 3)
    local t = Tensor.new(shape, if dt ~= nil then { dtype = dt } else nil)
    t:fill_(1)
    if rg ~= nil then t:requires_grad_(rg) end
    return t
end

-- full(shape, value, requires_grad?, dtype?)
function LewaTorch.full(shape: {number}, value: number, requires_grad: boolean?, dtype: DType?): Tensor
    if type(value) ~= "number" then
        error("full: value (argument 2) must be a number, got " .. type(value), 2)
    end
    local rg = checkRequiresGrad(requires_grad, "full", 3)
    local dt = checkDType(dtype, "full", 4)
    local t = Tensor.new(shape, if dt ~= nil then { dtype = dt } else nil)
    t:fill_(value)
    if rg ~= nil then t:requires_grad_(rg) end
    return t
end

-- Bulk writers: fresh tensors fill linearly across chunk cursors with zero
-- per-element allocation (GetSpans allocates tables per call -- fatal at
-- millions of elements). Same Codec path as set_: bit-identical bytes.
-- Yields periodically on yieldable threads so huge inits never trip the
-- script-execution watchdog (metamethods/non-yieldable stay wait-free).
-- Mirrored from live LewaTorch (which owns this logic); see LewaTorch.init.
local YIELD_EVERY = 1048576
local BULK_BLOCK_BYTES = 32768

-- Task 568: reuse one randn scratch block per coroutine (weak keys) instead of
-- allocating a fresh block on every call. A block can only be in use by the
-- coroutine that owns it; it grows up to the 32 KB cap when a larger randn runs.
type RandnBlockKey = thread | string
local randnBlockCache: { [RandnBlockKey]: buffer } = setmetatable({}, { __mode = "k" })
local function cachedRandnBlock(needed: number): buffer
    local key: RandnBlockKey = coroutine.running() or "main"
    local block = randnBlockCache[key]
    if block == nil or buffer.len(block) < needed then
        block = buffer.create(needed)
        randnBlockCache[key] = block
    end
    return block
end

-- Task 50: stage values in a fixed block and move it with one buffer.copy per
-- chunk. The old writer copied a single element (4 bytes) at a time and called
-- task.wait() every YIELD_EVERY elements, so a 16 M fill yielded ~16 000 times
-- (minutes). Yields are now time-based and only happen between blocks.
local function bulkWriter(t: Tensor): (number) -> ()
    local n = t.numel
    if n == 0 then
        return function(v: number) end
    end
    local handle: Types.StorageHandle = t._storageHandle
    local storage: Types.Storage = handle.storage
    local dtype = t.dtype
    local byteSize = t:elementSize()
    if rawget(_G, "__lewaTorchBulkLegacy") == true then
        -- A/B only: the pre-task-50 writer (one element per copy, yield per YIELD_EVERY).
        local scratch = buffer.create(byteSize)
        local ci0 = 1
        local ck0 = storage:GetChunk(1)
        local buf0, size0, pos0 = ck0.buffer, ck0.byteSize, 0
        local since0 = 0
        return function(v: number)
            Codec.Write(dtype, scratch, 0, v)
            local remaining = byteSize
            local srcOff = 0
            while remaining > 0 do
                if pos0 >= size0 then
                    ci0 += 1
                    ck0 = storage:GetChunk(ci0)
                    buf0, size0, pos0 = ck0.buffer, ck0.byteSize, 0
                end
                local take = math.min(remaining, size0 - pos0)
                buffer.copy(buf0, pos0, scratch, srcOff, take)
                pos0 += take
                srcOff += take
                remaining -= take
            end
            since0 += 1
            if since0 >= YIELD_EVERY then
                since0 = 0
                if coroutine.isyieldable() then task.wait() end
            end
        end
    end

    local blockBytes = math.min(n * byteSize, BULK_BLOCK_BYTES)
    local block = buffer.create(blockBytes)
    local staged = 0
    local ci = 1
    local ck = storage:GetChunk(1)
    local cbuf, csize, cpos = ck.buffer, ck.byteSize, 0
    local lastYield = os.clock()
    local function flush()
        local srcOff = 0
        local bytes = staged * byteSize
        staged = 0
        while bytes > 0 do
            if cpos >= csize then
                ci += 1
                ck = storage:GetChunk(ci)
                cbuf, csize, cpos = ck.buffer, ck.byteSize, 0
            end
            local take = math.min(bytes, csize - cpos)
            buffer.copy(cbuf, cpos, block, srcOff, take)
            cpos += take
            srcOff += take
            bytes -= take
        end
        local now = os.clock()
        if now - lastYield >= 0.008 then
            lastYield = now
            if coroutine.isyieldable() then
                task.wait()
                lastYield = os.clock()
            end
        end
    end
    return function(v: number)
        Codec.Write(dtype, block, staged * byteSize, v)
        staged += 1
        if staged * byteSize >= blockBytes then
            flush()
        end
    end
end
-- Task 135: the native filler is optional - the per-element writer stays as the fallback for non-f32 dtypes.
type NativeRandomFill = (buffer, number, number, number) -> ()
type NativeRandomModule = { fillNormal: NativeRandomFill, seed: ((number) -> ())? }
local nativeRandomFillCache: NativeRandomModule? = nil
local function nativeRandomFill(): NativeRandomFill?
    if nativeRandomFillCache == nil then
        local folder = script.Parent:FindFirstChild('Utils')
        local mod = folder and folder:FindFirstChild('NativeRandom')
        if mod ~= nil then
            local okR, loaded = pcall(require, mod)
            if okR and loaded then
                nativeRandomFillCache = loaded :: NativeRandomModule
            end
        end
    end
    local cache = nativeRandomFillCache
    if cache == nil then return nil end
    return cache.fillNormal
end

-- Shared block writer (ExtraCommon): one buffer.copy per chunk, yields by elapsed time.
local bulkBlockPusher = ExtraCommon.blockPusher
local nextRandomState = ExtraCommon.nextRandomState
local fillRandomBlock = ExtraCommon.fillRandomBlock

-- rand(shape, min?, max?, requires_grad?, dtype?)
function LewaTorch.rand(shape: {number}, min: number?, max: number?, requires_grad: boolean?, dtype: DType?): Tensor
    if min ~= nil and type(min) ~= "number" then error("rand: min (argument 2) must be a number, got " .. type(min), 2) end
    if max ~= nil and type(max) ~= "number" then error("rand: max (argument 3) must be a number, got " .. type(max), 2) end
    local rg = checkRequiresGrad(requires_grad, "rand", 4)
    local dt = checkDType(dtype, "rand", 5)
    local lo: number = min or 0
    local hi: number = max or 1
    if lo ~= lo or lo == math.huge or lo == -math.huge then error("rand: min must be a finite number, got " .. tostring(lo), 2) end
    if hi ~= hi or hi == math.huge or hi == -math.huge then error("rand: max must be a finite number, got " .. tostring(hi), 2) end
    if hi <= lo then error("rand: max (" .. tostring(hi) .. ") must be greater than min (" .. tostring(lo) .. ")", 2) end
    local t = Tensor.new(shape, if dt ~= nil then { dtype = dt } else nil)
    local n = t.numel
    if n > 0 then
        local state = math.random(1, 2147483646)
        local dtypeName = tostring(t.dtype)
        if dtypeName == 'LewaTorch.DType.Float32' then
            local perBlock = BULK_BLOCK_BYTES // 4
            local block = buffer.create(math.min(n, perBlock) * 4)
            local push = bulkBlockPusher(t)
            local done = 0
            while done < n do
                local count = math.min(perBlock, n - done)
                state = fillRandomBlock(block, count, "f32", lo, hi, state)
                push(block, count * 4)
                done += count
            end
        elseif dtypeName == 'LewaTorch.DType.Float64' then
            local perBlock = BULK_BLOCK_BYTES // 8
            local block = buffer.create(math.min(n, perBlock) * 8)
            local push = bulkBlockPusher(t)
            local done = 0
            while done < n do
                local count = math.min(perBlock, n - done)
                state = fillRandomBlock(block, count, "f64", lo, hi, state)
                push(block, count * 8)
                done += count
            end
        else
            -- Generic dtype (e.g. int64): one staged bulk pass, no per-element tensor call.
            local write = bulkWriter(t)
            local span = hi - lo
            for _ = 1, n do
                state = nextRandomState(state)
                local u = (state % 16777216) / 16777216
                write(lo + u * span)
            end
        end
    end
    if rg ~= nil then t:requires_grad_(rg) end
    return t
end

-- randint(low, high, shape, requires_grad?, dtype?)
function LewaTorch.randint(low: number, high: number, shape: {number}, requires_grad: boolean?, dtype: DType?): Tensor
    assert(type(low) == "number" and type(high) == "number" and low == low and high == high and low ~= math.huge and low ~= -math.huge and high ~= math.huge and high ~= -math.huge,
        "randint needs finite numeric bounds")
    assert(high > low, "randint needs high > low (got low=" .. tostring(low) .. ", high=" .. tostring(high) .. ")")
    local rg = checkRequiresGrad(requires_grad, "randint", 4)
    local dt = checkDType(dtype, "randint", 5)
    local t = Tensor.new(shape, if dt ~= nil then { dtype = dt } else nil)
    ExtraCommon.fillRandintTensor(t, low, high)
    if rg ~= nil then t:requires_grad_(rg) end
    return t
end

-- randn(shape, mean?, std?, requires_grad?, dtype?)
function LewaTorch.randn(shape: {number}, mean: number?, std: number?, requires_grad: boolean?, dtype: DType?): Tensor
    if mean ~= nil and type(mean) ~= "number" then error("randn: mean (argument 2) must be a number, got " .. type(mean), 2) end
    if std ~= nil and type(std) ~= "number" then error("randn: std (argument 3) must be a number, got " .. type(std), 2) end
    local rg = checkRequiresGrad(requires_grad, "randn", 4)
    local dt = checkDType(dtype, "randn", 5)
    if dt ~= nil and not DTypeDescriptor.IsFloating(dt) then
        error(string.format("randn: dtype (argument 5) must be a floating point dtype, got %s", DTypeDescriptor.Label(dt)), 2)
    end
    local m: number = mean or 0
    local s: number = std or 1
    if m ~= m or m == math.huge or m == -math.huge then error("randn: mean must be a finite number, got " .. tostring(m), 2) end
    if s ~= s or s == math.huge or s == -math.huge or s < 0 then error("randn: std must be a finite non-negative number, got " .. tostring(s), 2) end
    local t = Tensor.new(shape, if dt ~= nil then { dtype = dt } else nil)
    local nativeFill = nativeRandomFill()
    if nativeFill ~= nil and t.numel > 0 and tostring(t.dtype) == 'LewaTorch.DType.Float32' then
        -- One seed draw from math.random keeps LewaTorch.seed() authoritative for randn even though the filler is native.
        local nativeCache = nativeRandomFillCache
        local seedFn = if nativeCache ~= nil then nativeCache.seed else nil
        if seedFn ~= nil then
            seedFn(math.random(1, 2147483646))
        end
        local perBlock = BULK_BLOCK_BYTES // 4
        local block = cachedRandnBlock(math.min(t.numel, perBlock) * 4)
        local push = bulkBlockPusher(t)
        local done = 0
        while done < t.numel do
            local count = math.min(perBlock, t.numel - done)
            nativeFill(block, count, m, s)
            push(block, count * 4)
            done += count
        end
    else
        local write = bulkWriter(t)
    -- Box-Muller pairs: both outputs used (the old loop discarded z1).
    -- Identical distribution, half the transcendentals.
    local i, n = 0, t.numel
    while i < n do
        local u1 = math.random()
        local u2 = math.random()
        if u1 == 0 then u1 = 1e-7 end
        local r = math.sqrt(-2 * math.log(u1))
        local a = 2 * math.pi * u2
        write(m + s * r * math.cos(a))
        i += 1
        if i < n then
            write(m + s * r * math.sin(a))
            i += 1
        end
    end
    end
    if rg ~= nil then t:requires_grad_(rg) end
    return t
end

-- BEGIN FACTORY BULK
-- Task 174ce/174cf: arange, linspace and from_buffer stage values through bulkWriter
-- instead of one t:set_ call per element, so big fills do not make a coordinate table and
-- a tensor write per element. eye stays on the old zero_ + diagonal set_ loop (task 174ct).
-- arange(start, stop, step?, requires_grad?, dtype?)
function LewaTorch.arange(start: number, stop: number, step: number?, requires_grad: boolean?, dtype: DType?): Tensor
    if type(start) ~= "number" or start ~= start or start == math.huge or start == -math.huge then error("arange: start (argument 1) must be a finite number, got " .. tostring(start), 2) end
    if type(stop) ~= "number" or stop ~= stop or stop == math.huge or stop == -math.huge then error("arange: stop (argument 2) must be a finite number, got " .. tostring(stop), 2) end
    if step ~= nil and type(step) ~= "number" then error("arange: step (argument 3) must be a number, got " .. type(step), 2) end
    local rg = checkRequiresGrad(requires_grad, "arange", 4)
    local dt = checkDType(dtype, "arange", 5)
    local st = step or 1
    if st ~= st or st == math.huge or st == -math.huge then error("arange: step (argument 3) must be a finite number, got " .. tostring(st), 2) end
    if st == 0 then error("arange: step (argument 3) must be non-zero", 2) end
    local count = 0
    local cur = start
    if st > 0 then while cur < stop do count += 1; cur += st end
    else while cur > stop do count += 1; cur += st end
    end
    local t = Tensor.new({count}, if dt ~= nil then { dtype = dt } else nil)
    if count > 0 then
        local write = bulkWriter(t)
        cur = start
        if st > 0 then while cur < stop do write(cur); cur += st end
        else while cur > stop do write(cur); cur += st end
        end
    end
    if rg ~= nil then t:requires_grad_(rg) end
    return t
end

-- linspace(start, stop, steps, requires_grad?, dtype?)
function LewaTorch.linspace(start: number, stop: number, steps: number, requires_grad: boolean?, dtype: DType?): Tensor
    if type(start) ~= "number" or start ~= start or start == math.huge or start == -math.huge then error("linspace: start (argument 1) must be a finite number, got " .. tostring(start), 2) end
    if type(stop) ~= "number" or stop ~= stop or stop == math.huge or stop == -math.huge then error("linspace: stop (argument 2) must be a finite number, got " .. tostring(stop), 2) end
    if type(steps) ~= "number" or steps ~= steps or steps == math.huge or steps == -math.huge or steps ~= math.floor(steps) or steps < 0 then error("linspace: steps (argument 3) must be a non-negative integer, got " .. tostring(steps), 2) end
    local rg = checkRequiresGrad(requires_grad, "linspace", 4)
    local dt = checkDType(dtype, "linspace", 5)
    local t = Tensor.new({steps}, if dt ~= nil then { dtype = dt } else nil)
    if steps > 0 then
        local write = bulkWriter(t)
        if steps == 1 then write(start)
        else
            local step = (stop - start) / (steps - 1)
            for i = 1, steps do write(start + (i - 1) * step) end
        end
    end
    if rg ~= nil then t:requires_grad_(rg) end
    return t
end

-- eye(n, requires_grad?, dtype?)
function LewaTorch.eye(n: number, requires_grad: boolean?, dtype: DType?): Tensor
    -- Task 174ct: keep the old zero_ + diagonal set_ loop here. The staged writer lost about 4x
    -- on the 0/1 diagonal pattern at n=32 (282 us vs 71 us): zero_ is one memset and n set_
    -- calls beat n*n staged closure writes.
    local rg = checkRequiresGrad(requires_grad, "eye", 2)
    local dt = checkDType(dtype, "eye", 3)
    local t = Tensor.new({n,n}, if dt ~= nil then { dtype = dt } else nil)
    if n > 0 then
        t:zero_()
        for i = 1, n do t:set_({i, i}, 1) end
    end
    if rg ~= nil then t:requires_grad_(rg) end
    return t
end

-- from_buffer(buf, shape, requires_grad?, dtype?)
function LewaTorch.from_buffer(buf: buffer, shape: {number}, requires_grad: boolean?, dtype: DType?): Tensor
    -- The input is an F64 buffer in row-major order. The tensor is Float32 unless dtype is given,
    -- and its values go through the staged writer (same Codec path as set_), with no
    -- per-element coordinate/stride table. Caller must supply n*8 bytes.
    if typeof(buf) ~= "buffer" then
        error("from_buffer: argument 1 must be a buffer, got " .. typeof(buf), 2)
    end
    local rg = checkRequiresGrad(requires_grad, "from_buffer", 3)
    local dt = checkDType(dtype, "from_buffer", 4)
    local t = Tensor.new(shape, if dt ~= nil then { dtype = dt } else nil)
    local n = t.numel
    assert(buffer.len(buf) >= n * 8, "Buffer too small")
    if n > 0 then
        local write = bulkWriter(t)
        local off = 0
        for _ = 1, n do
            write(buffer.readf64(buf, off))
            off += 8
        end
    end
    if rg ~= nil then t:requires_grad_(rg) end
    return t
end
-- END FACTORY BULK

-- Static cat/stack
local function requireTensorList(tensors: {Tensor}, fnName: string)
    if type(tensors) ~= "table" then
        error(fnName .. ": expected a table of Tensors, got " .. type(tensors), 3)
    end
    if #tensors == 0 then
        error(fnName .. " needs tensors", 3)
    end
    for i, t in ipairs(tensors) do
        if type(t) ~= "table" or (t :: Tensor).shape == nil or (t :: Tensor).ndim == nil then
            error(fnName .. ": entry " .. i .. " must be a Tensor, got " .. type(t), 3)
        end
    end
end
function LewaTorch.cat(tensors: {Tensor}, dim: number): Tensor
    requireTensorList(tensors, "cat")
    return (tensors[1] :: Tensor):cat({table.unpack(tensors,2)}, dim)
end

function LewaTorch.stack(tensors: {Tensor}, dim: number): Tensor
    requireTensorList(tensors, "stack")
    return (tensors[1] :: Tensor):stack({table.unpack(tensors,2)}, dim)
end

-- Loss helpers. Built from tensor ops so autograd records them: the previous
-- versions summed via :to_table() and wrote the result with fill_, which threw
-- the graph away and left these losses non-differentiable.
function LewaTorch.mse_loss(pred: Tensor, target: Tensor): Tensor
    local diff = pred:sub(target)
    local sq = diff:mul(diff)
    return sq:sum():div(sq.numel)
end

function LewaTorch.l1_loss(pred: Tensor, target: Tensor): Tensor
    local diff = pred:sub(target):abs()
    return diff:sum():div(diff.numel)
end

function LewaTorch.binary_cross_entropy(pred: Tensor, target: Tensor): Tensor
    local eps = 1e-7
    local p = pred:clamp(eps, 1 - eps)
    local oneMinusT = target:mul(-1):add(1)
    local oneMinusP = p:mul(-1):add(1)
    local term = target:mul(p:log()):add(oneMinusT:mul(oneMinusP:log()))
    return term:mul(-1):sum():div(term.numel)
end


-- Task 154: einsum as sugar over existing ops (see NN.Einsum).
function LewaTorch.einsum(equation: string, ...: Tensor): Tensor
    local EinsumMod = require(script.Parent.NN.Einsum)
    return EinsumMod.einsum(equation, ...)
end

-- Compiled graphs: LewaTorch.Graph(fn) captures + compiles per input shapes,
-- caches by signature, replays (fused where possible). Callable directly.
function LewaTorch.Graph<T...>(fn: (T...) -> T...): Types.CompiledGraph
    if type(fn) ~= "function" then
        error("LewaTorch.Graph: argument 1 must be a function, got " .. type(fn), 2)
    end
    return CompiledMod.New(fn)
end

-- Static tensor-taking helpers accept FlowTensors (returning FlowTensor
-- nodes with grad); everything else passes through untouched.
for _, k in ipairs({"cat", "stack", "mse_loss", "l1_loss", "binary_cross_entropy"}) do
    InteropMod.WrapFunction(LewaTorch, k, FlowTensorMod)
end

-- Custom-element tensors: LewaTorch.Flow.New(...) / Get / Exists / List / Destroy.
LewaTorch.Flow = require(script.Parent.Flow.Flow)

-- Custom number-level kernels: forward returns one number table per output;
-- the registered call returns the matching tensors.
LewaTorch.RegisterKernel = CustomKernels.Register

-- Autograd global control (canonical state lives in Config; the field mirrors it
-- for external readers).
LewaTorch._gradEnabled = true
Config.SetGradEnabled(true)
function LewaTorch.no_grad()
    LewaTorch._gradEnabled = false
    Config.SetGradEnabled(false)
end
function LewaTorch.enable_grad()
    LewaTorch._gradEnabled = true
    Config.SetGradEnabled(true)
end
function LewaTorch.set_grad_enabled(flag: boolean)
    LewaTorch._gradEnabled = flag
    Config.SetGradEnabled(flag)
end
function LewaTorch.is_grad_enabled(): boolean
    return Config.IsGradEnabled()
end

-- Scoped grad control: with_no_grad runs fn with autograd recording off
-- (inference, post-processing); with_grad forces it on. Nestable: the
-- previous flag is always restored, even when fn errors. Returns fn's
-- results.
function LewaTorch.with_no_grad<T...>(fn: () -> T...): T...
    local packed = table.pack(pcall(Config.DoWithGrad, false, fn))
    LewaTorch._gradEnabled = Config.IsGradEnabled()
    if not packed[1] then error(packed[2], 0) end
    return table.unpack(packed, 2, packed.n)
end
function LewaTorch.with_grad<T...>(fn: () -> T...): T...
    local packed = table.pack(pcall(Config.DoWithGrad, true, fn))
    LewaTorch._gradEnabled = Config.IsGradEnabled()
    if not packed[1] then error(packed[2], 0) end
    return table.unpack(packed, 2, packed.n)
end

-- Reproducibility (tasks 368, 386). Every weight initialiser in LewaTorch (Modules/Linear,
-- Modules/Embedding, Modules/Conv2d) and the stochastic ops in NN/Functional draw from
-- the process-wide math.random, so seeding here makes model CONSTRUCTION reproducible:
-- build the same model twice after LewaTorch.seed(n) and the logits come out bit-identical.
-- Call it before constructing anything. Task 382 adds per-constructor rng arguments for
-- independent streams; task 386 makes the last seed readable so a run can log it.
local lastSeed: number? = nil
function LewaTorch.setSeed(n: number)
    assert(
        type(n) == "number" and n == math.floor(n) and n >= 0 and n <= 2147483647,
        string.format("LewaTorch.setSeed n must be an integer in 0..2147483647, got %s", tostring(n))
    )
    math.randomseed(n)
    RNG.seed(n)
    lastSeed = n
end
function LewaTorch.getSeed(): number?
    return lastSeed
end
function LewaTorch.seed(n: number)
    LewaTorch.setSeed(n)
end

-- Model constructors + pretrained packs (required last: pulls Modules/NN/Core).
LewaTorch.Models = require(script.Parent.Models.init)

-- Datasets, splitting, batching, synthetic factories.
LewaTorch.Data = require(script.Parent.Data.init)

-- PyTorch-compatibility surface: root helpers + namespaces.
local Extra = require(script.Parent.Extra)
for name, fn in pairs(Extra.static) do
    if LewaTorch[name] == nil then
        LewaTorch[name] = fn
    end
end
LewaTorch.linalg = Extra.namespaces.linalg
LewaTorch.special = Extra.namespaces.special
LewaTorch.fft = Extra.namespaces.fft
LewaTorch.signal = Extra.namespaces.signal
LewaTorch.random = Extra.namespaces.random
LewaTorch.distributions = Extra.namespaces.distributions
LewaTorch.constraints = Extra.namespaces.constraints
LewaTorch.transforms = Extra.namespaces.transforms
LewaTorch.autograd = require(script.Parent.AutogradAPI)
LewaTorch.amp = require(script.Parent.Amp)
LewaTorch.func = require(script.Parent.Func)
LewaTorch.testing = require(script.Parent.Testing)
LewaTorch.Extra = Extra

-- Task 806: the module table is callable: LewaTorch(data, shape?, requires_grad?, dtype?)
-- is an alias for LewaTorch.new. The local result of setmetatable carries the callable type
-- so the public type keeps both the module fields and RootExtraAPI.
-- Keep the result in a named local: on Luau 0.751, intersecting a bare setmetatable(...)
-- expression loses key lookup on the module table.
local LewaTorchCallMeta = {
    __call = function(_self: typeof(LewaTorch), data: number | {number}, shape: {number}?, requires_grad: boolean?, dtype: DType?): Tensor
        return LewaTorch.new(data, shape, requires_grad, dtype)
    end,
}
local LewaTorchCallable = setmetatable(LewaTorch, LewaTorchCallMeta)
return (LewaTorchCallable :: typeof(LewaTorchCallable) & Types.RootExtraAPI)