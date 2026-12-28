--!optimize 2
--////////////////////////////////////////////////////////////////////
-- ExtraCommon  shared helpers for the PyTorch-compatibility surface
--
-- Used by Extra.luau, Special.luau, FFT.luau, Signal.luau, Linalg.luau,
-- NN/Init.luau and Modules/Extra.luau. Keeps dtype casting, tensor
-- construction, broadcasting and table conversion in one place.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Types)
local Tensor = require(script.Parent.Core.Tensor.Tensor)
local Enums = Types.Enums
local DTypeDescriptor = require(script.Parent.Core.DType.Descriptor)
local Codec = require(script.Parent.Core.DType.Codec)
local Promote = require(script.Parent.Core.DType.Promote)
local ConfigMod = require(script.Parent.Core.Config.Config)

type RuntimeList = { [number]: Types.RuntimeValue, real: Types.RuntimeValue?, imag: Types.RuntimeValue? }

local C = {}
C.Types = Types
C.Tensor = Tensor
C.Enums = Enums
C.Promote = Promote
C.Config = ConfigMod

-- True when v (a Tensor, a complex { real, imag } pair, or a list of them)
-- carries an autograd edge. Used by the extra namespaces to refuse a forward
-- call instead of silently returning a tensor detached from the graph.
function C.hasGrad(v: Types.RuntimeValue): boolean
    if C.isTensor(v) then return (v :: Types.Tensor).requires_grad == true end
    if type(v) == "table" then
        local list = v :: RuntimeList
        if list.real ~= nil and list.imag ~= nil then
            return C.hasGrad(list.real) or C.hasGrad(list.imag)
        end
        for i = 1, #list do
            if C.hasGrad(list[i]) then return true end
        end
    end
    return false
end

-- Throw a named refusal when a routine has no backward rule and an input needs grad.
function C.refuseGrad(name: string, ...: Types.RuntimeValue): ()
    if not ConfigMod.IsGradEnabled() then return end
    for i = 1, select("#", ...) do
        if C.hasGrad(select(i, ...)) then
            error(name .. ": backward is not implemented for requires_grad inputs; disable grad or use a supported op", 0)
        end
    end
end

-- Attach a custom autograd edge. bwd(self, grad) returns one gradient per parent.
function C.attachBackward(out: Types.Tensor, parents: {Types.Tensor}, op: string, bwd: (Types.Tensor, Types.Tensor) -> {Types.Tensor?}): Types.Tensor
    local priv = out :: Types.TensorPrivate
    priv.requires_grad = true
    priv._op = op
    priv._children = parents
    priv._backward = bwd
    return out
end

-- Wide integer values arrive as tables with .lo; ordinary values are numbers.
function C.num(v: Types.RuntimeValue): number
    if typeof(v) == "number" then return v end
    if typeof(v) == "table" then
        local t = v :: { lo: number?, hi: number? }
        if t.lo ~= nil then
            local lo = t.lo
            if t.hi ~= nil or lo < 0 then
                -- 128-bit / wide signed fallback: use the low 32 bits as a number.
                return if lo >= 2147483648 then lo - 4294967296 else lo
            end
            if lo >= 2147483648 then return lo - 4294967296 end
            return lo
        end
    end
    if typeof(v) == "boolean" then return if v then 1 else 0 end
    error("ExtraCommon: expected a number, got " .. typeof(v))
end

function C.resolveDType(dtype: Types.DTypeSpec?, name: string?): Types.DType?
    if dtype == nil then return nil end
    if type(dtype) == "string" then
        local d = DTypeDescriptor.FromName(dtype)
        assert(d ~= nil, string.format("%s: unknown dtype '%s'; known names are %s",
            name or "dtype", dtype, table.concat(DTypeDescriptor.NameList(), ", ")))
        return d
    end
    assert(DTypeDescriptor.Exists(dtype), (name or "dtype") .. ": expected an Enums.DType value or a dtype name")
    return dtype :: Types.DType
end

function C.check(v: Types.RuntimeValue, name: string): Types.Tensor
    assert(C.isTensor(v), name .. ": expected a Tensor")
    return v :: Types.Tensor
end

function C.isTensor(v: Types.RuntimeValue): boolean
    if typeof(v) ~= "table" then return false end
    local t = v :: Types.Tensor
    return t.shape ~= nil and t.numel ~= nil and type(t.get) == "function"
end

function C.newTensor(shape: {number}, dtype: Types.DTypeSpec?): Types.Tensor
    if dtype == nil then return Tensor.new(shape) end
    return Tensor.new(shape, { dtype = C.resolveDType(dtype) })
end

function C.scalar(value: number, dtype: Types.DTypeSpec?): Types.Tensor
    local t = C.newTensor({}, dtype)
    t:fill_(value)
    return t
end

function C.cast(t: Types.Tensor, dtype: Types.DTypeSpec?): Types.Tensor
    if dtype == nil then return t end
    local d = C.resolveDType(dtype)
    if t.dtype == d then return t end
    return t:to(d)
end

function C.stridesOf(shape: {number}): {number}
    local st = table.create(#shape)
    local acc = 1
    for d = #shape, 1, -1 do
        st[d] = acc
        acc *= shape[d]
    end
    return st
end

function C.prod(shape: {number}, from: number?, to: number?): number
    local a = from or 1
    local b = to or #shape
    local n = 1
    for i = a, b do n *= shape[i] end
    return n
end

-- 0-based flat index -> 1-based coordinate table
function C.coordOf(flat: number, shape: {number}, strides: {number}?): {number}
    local st = strides or C.stridesOf(shape)
    local coords = table.create(#shape)
    local rem = flat
    for d = 1, #shape do
        local c = rem // st[d]
        rem -= c * st[d]
        coords[d] = c + 1
    end
    return coords
end

-- 1-based coordinate table -> 0-based flat index
function C.flatOf(coords: {number}, strides: {number}): number
    local f = 0
    for d = 1, #coords do
        f += (coords[d] - 1) * strides[d]
    end
    return f
end

-- Read a tensor as a flat table in logical (row-major) order.
function C.flatTable(t: Types.Tensor): {number}
    C.check(t, "flatTable")
    if t.numel == 0 then return {} end
    if t.ndim == 0 then return { C.num(t:item()) } end
    local c = t
    if not t:is_contiguous() then c = t:contiguous() end
    local raw = c:to_table()
    local out = table.create(#raw)
    for i = 1, #raw do out[i] = C.num(raw[i]) end
    return out
end

-- Create a tensor of dtype (default Float32) from flat row-major values.
function C.fromFlat(shape: {number}, values: {number}, dtype: Types.DTypeSpec?): Types.Tensor
    local t = C.newTensor(shape, dtype)
    local n = t.numel
    if #shape == 0 then
        t:fill_(if #values > 0 then values[1] else 0)
        return t
    end
    local st = C.stridesOf(shape)
    for i = 1, n do
        t:set_(C.coordOf(i - 1, shape, st), if i <= #values then values[i] else 0)
    end
    return t
end

function C.cloneLike(t: Types.Tensor, shape: {number}?, dtype: Types.DTypeSpec?): Types.Tensor
    return C.newTensor(shape or t.shape, dtype or t.dtype)
end

-- Tensor from any supported data shape (Tensor, number, nested or flat table).
function C.toTensor(data: Types.RuntimeValue, shape: {number}?, dtype: Types.DTypeSpec?): Types.Tensor
    if C.isTensor(data) then
        local t = C.cast(data, dtype)
        if shape ~= nil and #shape ~= #t.shape then
            -- explicit shape acts like reshape when sizes match
            local n = C.prod(shape)
            assert(n == t.numel, "toTensor: shape numel mismatch")
            t = t:reshape(shape)
        end
        return t
    end
    if type(data) == "number" then
        local t = C.newTensor(shape or {}, dtype)
        t:fill_(data)
        return t
    end
    assert(type(data) == "table", "toTensor: expected Tensor, number or table")
    local flat: {number} = {}
    local function flatten(v: {Types.RuntimeValue})
        for _, x in ipairs(v) do
            if type(x) == "table" then flatten(x :: {Types.RuntimeValue}) else flat[#flat + 1] = x :: number end
        end
    end
    flatten(data :: {Types.RuntimeValue})
    local shp = shape
    if shp == nil then
        shp = {}
        local cur: Types.RuntimeValue = data
        while type(cur) == "table" do
            local list = cur :: {Types.RuntimeValue}
            shp[#shp + 1] = #list
            if #list == 0 then break end
            cur = list[1]
        end
    end
    return C.fromFlat(shp, flat, dtype)
end

function C.broadcastShape(a: {number}, b: {number}): {number}
    local nd = math.max(#a, #b)
    local out = table.create(nd)
    local oa, ob = nd - #a, nd - #b
    for i = 1, nd do
        local da = if i <= oa then 1 else a[i - oa]
        local db = if i <= ob then 1 else b[i - ob]
        assert(da == db or da == 1 or db == 1,
            string.format("shapes [%s] and [%s] cannot broadcast", table.concat(a, ","), table.concat(b, ",")))
        out[i] = math.max(da, db)
    end
    return out
end

function C.expandTo(t: Types.Tensor, shape: {number}): Types.Tensor
    if #t.shape == #shape then
        local same = true
        for i = 1, #shape do if t.shape[i] ~= shape[i] then same = false; break end end
        if same then return t end
    end
    return t:expand(shape)
end

function C.unary(t: Types.Tensor, fn: (number) -> number, dfn: ((number) -> number)?): Types.Tensor
    C.check(t, "unary")
    return t:map(fn, dfn)
end

local function promote2(a: Types.Tensor, b: Types.Tensor): (Types.Tensor, Types.Tensor)
    if a.dtype == b.dtype then return a, b end
    local d = Promote.Promote(a.dtype, b.dtype)
    return C.cast(a, d), C.cast(b, d)
end

-- Elementwise binary with right-aligned broadcasting. Uses map2 on expanded
-- views (map2 has a finite-difference backward edge).
function C.binary(a: Types.Tensor, b: Types.TensorOrNumber, fn: (number, number) -> number): Types.Tensor
    C.check(a, "binary")
    if type(b) == "number" then
        local scalar = b
        return a:map(function(v: number): number return fn(v, scalar) end)
    end
    local bt = b :: Types.Tensor
    C.check(bt, "binary")
    local pa, pb = promote2(a, bt)
    local shape = C.broadcastShape(pa.shape, pb.shape)
    local ea, eb = C.expandTo(pa, shape), C.expandTo(pb, shape)
    return ea:map2(eb, fn)
end

-- Apply fn(x, scalar) where scalar is a number; single-property version of binary.
function C.unaryScalar(t: Types.Tensor, s: number, fn: (number, number) -> number): Types.Tensor
    C.check(t, "unaryScalar")
    return t:map(function(v: number): number return fn(v, s) end)
end

-- Normalize dim arguments. Returns a 1-based dim in 1..ndim, negative dims allowed.
function C.dim(dim: number, ndim: number, name: string): number
    local d = dim
    if d < 0 then d += ndim end
    assert(d >= 1 and d <= ndim and d % 1 == 0,
        string.format("%s: dim %s out of range for ndim %d", name, tostring(dim), ndim))
    return d
end

-- Accept nil, a single dim, or a list of dims; returns sorted unique 1-based dims.
function C.dimList(dim: Types.DimArg?, ndim: number, name: string): {number}
    local raw: {number} = {}
    if dim == nil then
        for d = 1, ndim do raw[d] = d end
    elseif type(dim) == "number" then
        raw[1] = C.dim(dim, ndim, name)
    elseif type(dim) == "table" then
        local dims = dim :: {number}
        for i = 1, #dims do raw[i] = C.dim(dims[i], ndim, name) end
        assert(#raw > 0, name .. ": empty dim list")
    else
        error(name .. ": dim must be a number or a table of numbers")
    end
    local seen = {}
    local out = {}
    for i = 1, #raw do
        if not seen[raw[i]] then seen[raw[i]] = true; out[#out + 1] = raw[i] end
    end
    table.sort(out)
    return out
end

function C.deleteDims(shape: {number}, dims: {number}): {number}
    local drop = {}
    for _, d in ipairs(dims) do drop[d] = true end
    local out = {}
    for i = 1, #shape do if not drop[i] then out[#out + 1] = shape[i] end end
    return out
end

-- true when value is in list (small linear helper)
function C.contains(list: {Types.RuntimeValue}, v: Types.RuntimeValue): boolean
    for i = 1, #list do if list[i] == v then return true end end
    return false
end

-- Convert a number/int tensor table into a Lua array of numbers.
function C.values(t: Types.Tensor): {number}
    return C.flatTable(t)
end

-- Task 565: shared random block writer. One seeded xorshift32 stream fills scratch
-- blocks and blockPusher copies whole blocks into storage chunks with buffer.copy
-- (yielding by elapsed time between blocks). Used by init rand/randint/randn and
-- Extra random.randint/randint_like.
local RANDOM_BLOCK_BYTES = 32768

function C.nextRandomState(state: number): number
    if state == 0 then state = 1 end
    state = bit32.bxor(state, bit32.lshift(state, 13))
    state = bit32.bxor(state, bit32.rshift(state, 17))
    state = bit32.bxor(state, bit32.lshift(state, 5))
    return state
end

-- mode: "f32"/"f64" uniform floats; "int" writes integer f32 blocks for
-- randint(f32); "int64" writes two u32 words per element; "intf64" writes
-- integer-valued f64 blocks.
function C.fillRandomBlock(block: buffer, count: number, mode: string, lo: number, hi: number, state: number): number
    local off = 0
    local span = hi - lo
    if mode == "f32" then
        for _ = 1, count do
            state = bit32.bxor(state, bit32.lshift(state, 13))
            state = bit32.bxor(state, bit32.rshift(state, 17))
            state = bit32.bxor(state, bit32.lshift(state, 5))
            local u = (state % 16777216) / 16777216
            buffer.writef32(block, off, lo + u * span)
            off += 4
        end
    elseif mode == "f64" then
        for _ = 1, count do
            state = bit32.bxor(state, bit32.lshift(state, 13))
            state = bit32.bxor(state, bit32.rshift(state, 17))
            state = bit32.bxor(state, bit32.lshift(state, 5))
            local a = state % 2097152
            state = bit32.bxor(state, bit32.lshift(state, 13))
            state = bit32.bxor(state, bit32.rshift(state, 17))
            state = bit32.bxor(state, bit32.lshift(state, 5))
            local u = (a * 4294967296 + state) / 9007199254740992
            buffer.writef64(block, off, lo + u * span)
            off += 8
        end
    elseif mode == "int" then
        for _ = 1, count do
            state = bit32.bxor(state, bit32.lshift(state, 13))
            state = bit32.bxor(state, bit32.rshift(state, 17))
            state = bit32.bxor(state, bit32.lshift(state, 5))
            buffer.writef32(block, off, lo + (state % span))
            off += 4
        end
    elseif mode == "int64" then
        for _ = 1, count do
            state = bit32.bxor(state, bit32.lshift(state, 13))
            state = bit32.bxor(state, bit32.rshift(state, 17))
            state = bit32.bxor(state, bit32.lshift(state, 5))
            local v = lo + (state % span)
            buffer.writeu32(block, off, bit32.band(v, 0xFFFFFFFF))
            buffer.writeu32(block, off + 4, bit32.band(math.floor(v / 4294967296), 0xFFFFFFFF))
            off += 8
        end
    elseif mode == "intf64" then
        for _ = 1, count do
            state = bit32.bxor(state, bit32.lshift(state, 13))
            state = bit32.bxor(state, bit32.rshift(state, 17))
            state = bit32.bxor(state, bit32.lshift(state, 5))
            buffer.writef64(block, off, lo + (state % span))
            off += 8
        end
    else
        error("fillRandomBlock: unknown mode " .. tostring(mode))
    end
    return state
end

function C.blockPusher(t: Types.Tensor): (buffer, number) -> ()
    local handle = t._storageHandle
    local storage = handle.storage
    local ci = 1
    local ck = storage:GetChunk(ci)
    local buf, size, pos = ck.buffer, ck.byteSize, 0
    local lastYield = os.clock()
    return function(src: buffer, byteLen: number)
        local remaining = byteLen
        local srcOff = 0
        while remaining > 0 do
            if pos >= size then
                ci += 1
                ck = storage:GetChunk(ci)
                buf, size, pos = ck.buffer, ck.byteSize, 0
            end
            local take = math.min(remaining, size - pos)
            buffer.copy(buf, pos, src, srcOff, take)
            pos += take
            srcOff += take
            remaining -= take
        end
        if os.clock() - lastYield > 0.02 then
            lastYield = os.clock()
            if coroutine.isyieldable() then task.wait() end
        end
    end
end

function C.fillRandintTensor(t: Types.Tensor, low: number, high: number): ()
    assert(type(low) == "number" and type(high) == "number" and high > low,
        "randint needs numeric bounds with high > low")
    assert(low == math.floor(low) and high == math.floor(high),
        "randint needs integer bounds with high > low")
    local n = t.numel
    if n == 0 then return end
    local state = math.random(1, 2147483646)
    local dt = t.dtype
    local push = C.blockPusher(t)
    local D = Enums.DType
    if dt == D.Int64 then
        local perBlock = RANDOM_BLOCK_BYTES // 8
        local block = buffer.create(math.min(n, perBlock) * 8)
        local done = 0
        while done < n do
            local count = math.min(perBlock, n - done)
            state = C.fillRandomBlock(block, count, "int64", low, high, state)
            push(block, count * 8)
            done += count
        end
    elseif dt == D.Float32 or dt == D.Float64 then
        local byteSize = if dt == D.Float32 then 4 else 8
        local mode = if dt == D.Float32 then "int" else "intf64"
        local perBlock = RANDOM_BLOCK_BYTES // byteSize
        local block = buffer.create(math.min(n, perBlock) * byteSize)
        local done = 0
        while done < n do
            local count = math.min(perBlock, n - done)
            state = C.fillRandomBlock(block, count, mode, low, high, state)
            push(block, count * byteSize)
            done += count
        end
    else
        local byteSize = DTypeDescriptor.ByteSize(dt)
        local perBlock = math.max(1, RANDOM_BLOCK_BYTES // byteSize)
        local block = buffer.create(math.min(n, perBlock) * byteSize)
        local span = high - low
        local done = 0
        while done < n do
            local count = math.min(perBlock, n - done)
            local off = 0
            for _ = 1, count do
                state = C.nextRandomState(state)
                Codec.Write(dt, block, off, low + (state % span))
                off += byteSize
            end
            push(block, count * byteSize)
            done += count
        end
    end
end

return C
