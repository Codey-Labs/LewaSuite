--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.Init  torch.nn.init-compatible parameter initializers
--
-- All functions write into the given Tensor in place (under disabled grad)
-- and return the same Tensor, like PyTorch.
--////////////////////////////////////////////////////////////////////
local C = require(script.Parent.Parent.ExtraCommon)
local Linalg = require(script.Parent.Parent.Linalg)
local Types = C.Types
type Tensor = Types.Tensor
export type Rng = () -> number

local Init = {}
local ConfigMod = C.Config
local Enums = C.Enums
local D = Enums.DType

local function writeElem(t: Tensor, coords: {number}, value: number)
    ConfigMod.DoWithGrad(false, function()
        t:set_(coords, value)
    end)
end

local function fillTensor(t: Tensor, fn: (number, {number}) -> number): Tensor
    C.check(t, "nn.init")
    local shape = t.shape
    local st = C.stridesOf(shape)
    ConfigMod.DoWithGrad(false, function()
        for i = 1, t.numel do
            local coords = C.coordOf(i - 1, shape, st)
            t:set_(coords, fn(i, coords))
        end
    end)
    return t
end

-- Task 174fx: constant initialisers go through the shared Tensor fill_/zero_ path
-- instead of walking every coordinate with set_ (same Codec bytes for every dtype).
local function fillNoGrad(t: Tensor, name: string, fn: () -> ()): Tensor
    C.check(t, name)
    ConfigMod.DoWithGrad(false, fn)
    return t
end

local function fillConstant(t: Tensor, value: number): Tensor
    return fillNoGrad(t, "nn.init", function() t:fill_(value) end)
end

local function fillZero(t: Tensor, name: string?): Tensor
    return fillNoGrad(t, name or "nn.init", function() t:zero_() end)
end

local function clampIntRange(a: number?, b: number?, name: string): (number, number)
    local lo = if a == nil then 0 else a
    local hi = if b == nil then 1 else b
    assert(lo <= hi, name .. ": a must be <= b")
    return lo, hi
end

-- Task 382: every stochastic initialiser takes an optional trailing rng (a function
-- returning a number in [0,1)); nil keeps the process-wide math.random stream.
local function randSource(rng: Rng?, name: string): Rng
    if rng == nil then
        return math.random
    end
    if type(rng) ~= "function" then
        error(name .. ": rng must be a function returning a number in [0,1), got " .. type(rng), 2)
    end
    return rng
end

local function normalPair(rand: Rng): (number, number)
    local u1 = math.max(rand(), 1e-12)
    local u2 = rand()
    local r = math.sqrt(-2 * math.log(u1))
    local th = 2 * math.pi * u2
    return r * math.cos(th), r * math.sin(th)
end

local function fillNormal(t: Tensor, mean: number, std: number, rand: Rng): Tensor
    local count = t.numel
    local vals = table.create(count)
    local i = 1
    while i <= count do
        local z1, z2 = normalPair(rand)
        vals[i] = mean + std * z1
        if i + 1 <= count then vals[i + 1] = mean + std * z2 end
        i += 2
    end
    local shape = t.shape
    local st = C.stridesOf(shape)
    ConfigMod.DoWithGrad(false, function()
        for idx = 1, count do t:set_(C.coordOf(idx - 1, shape, st), vals[idx]) end
    end)
    return t
end

local function fans(t: Tensor): (number, number)
    C.check(t, "nn.init")
    local nd = t.ndim
    if nd < 2 then
        return t.numel, t.numel
    end
    local receptive = 1
    for d = 3, nd do receptive *= t.shape[d] end
    local fanIn = t.shape[2] * receptive
    local fanOut = t.shape[1] * receptive
    return fanIn, fanOut
end

function Init.calculate_gain(nonlinearity: string, param: number?): number
    local name = string.lower(nonlinearity)
    if name == "linear" or name == "conv1d" or name == "conv2d" or name == "conv3d"
        or name == "conv_transpose1d" or name == "conv_transpose2d" or name == "conv_transpose3d"
        or name == "sigmoid" or name == "identity" then
        return 1
    elseif name == "tanh" then
        return 5 / 3
    elseif name == "relu" then
        return math.sqrt(2)
    elseif name == "leaky_relu" then
        local slope = if type(param) == "number" then param else 0.01
        return math.sqrt(2 / (1 + slope * slope))
    elseif name == "selu" then
        return 3 / 4
    end
    error("calculate_gain: unsupported nonlinearity '" .. tostring(nonlinearity) .. "'")
end

function Init.uniform_(tensor: Tensor, a: number?, b: number?, rng: (() -> number)?)
    local lo, hi = clampIntRange(a, b, "uniform_")
    local rand = randSource(rng, "uniform_")
    return fillTensor(tensor, function() return lo + (hi - lo) * rand() end)
end

function Init.normal_(tensor: Tensor, mean: number?, std: number?, rng: (() -> number)?)
    local m, s = mean or 0, std or 1
    return fillNormal(tensor, m, s, randSource(rng, "normal_"))
end

function Init.constant_(tensor: Tensor, val: number)
    return fillConstant(tensor, val)
end

function Init.ones_(tensor: Tensor)
    return fillConstant(tensor, 1)
end

function Init.zeros_(tensor: Tensor)
    return fillZero(tensor)
end

function Init.eye_(tensor: Tensor)
    C.check(tensor, "eye_")
    assert(tensor.ndim == 2, "eye_: expected a 2-D tensor")
    local rows, cols = tensor.shape[1], tensor.shape[2]
    fillZero(tensor, "eye_")
    fillNoGrad(tensor, "eye_", function()
        for i = 1, math.min(rows, cols) do
            tensor:set_({ i, i }, 1)
        end
    end)
    return tensor
end

function Init.dirac_(tensor: Tensor, groups: number?)
    C.check(tensor, "dirac_")
    assert(tensor.ndim >= 3, "dirac_: expected at least 3-D tensor")
    local g = groups or 1
    fillZero(tensor, "dirac_")
    local outCh = tensor.shape[1]
    local inCh = tensor.shape[2]
    assert(outCh % g == 0 and inCh % g == 0, "dirac_: channels must be divisible by groups")
    local outPer = outCh // g
    local inPer = inCh // g
    local mins = math.min(outPer, inPer)
    local spatial = {}
    for d = 3, tensor.ndim do spatial[#spatial + 1] = tensor.shape[d] // 2 + 1 end
    fillNoGrad(tensor, "dirac_", function()
        for gi = 0, g - 1 do
            for j = 0, mins - 1 do
                local coords = { gi * outPer + j + 1, gi * inPer + j + 1 }
                for d = 1, #spatial do coords[#coords + 1] = spatial[d] end
                tensor:set_(coords, 1)
            end
        end
    end)
    return tensor
end

function Init.xavier_uniform_(tensor: Tensor, gain: number?, rng: (() -> number)?)
    local g = gain or 1
    local fi, fo = fans(tensor)
    local std = g * math.sqrt(2 / (fi + fo))
    local bound = math.sqrt(3) * std
    return Init.uniform_(tensor, -bound, bound, rng)
end

function Init.xavier_normal_(tensor: Tensor, gain: number?, rng: (() -> number)?)
    local g = gain or 1
    local fi, fo = fans(tensor)
    local std = g * math.sqrt(2 / (fi + fo))
    return Init.normal_(tensor, 0, std, rng)
end

function Init.kaiming_uniform_(tensor: Tensor, a: number?, mode: string?, nonlinearity: string?, rng: (() -> number)?)
    local modeName = mode or "fan_in"
    local nonlin = nonlinearity or "leaky_relu"
    local gain = Init.calculate_gain(nonlin, a or 0)
    local fi, fo = fans(tensor)
    local fan = if modeName == "fan_out" then fo else fi
    local std = gain / math.sqrt(math.max(fan, 1))
    local bound = math.sqrt(3) * std
    return Init.uniform_(tensor, -bound, bound, rng)
end

function Init.kaiming_normal_(tensor: Tensor, a: number?, mode: string?, nonlinearity: string?, rng: (() -> number)?)
    local modeName = mode or "fan_in"
    local nonlin = nonlinearity or "leaky_relu"
    local gain = Init.calculate_gain(nonlin, a or 0)
    local fi, fo = fans(tensor)
    local fan = if modeName == "fan_out" then fo else fi
    local std = gain / math.sqrt(math.max(fan, 1))
    return Init.normal_(tensor, 0, std, rng)
end

function Init.orthogonal_(tensor: Tensor, gain: number?, rng: (() -> number)?)
    C.check(tensor, "orthogonal_")
    assert(tensor.ndim >= 2, "orthogonal_: expected at least 2-D tensor")
    local rand = randSource(rng, "orthogonal_")
    local g = gain or 1
    local cols = tensor.shape[tensor.ndim]
    local rows = tensor.numel // cols
    local count = rows * cols
    local vals = table.create(count)
    local i = 1
    while i <= count do
        local z1, z2 = normalPair(rand)
        vals[i] = z1
        if i + 1 <= count then vals[i + 1] = z2 end
        i += 2
    end
    local A = C.fromFlat({ rows, cols }, vals, D.Float64)
    local Q
    if rows >= cols then
        local q = Linalg.qr(A, "reduced")
        Q = C.fromFlat({ rows, cols }, C.flatTable(q), D.Float64)
    else
        local qt = Linalg.qr(A:transpose(1, 2), "reduced")
        Q = C.fromFlat({ cols, rows }, C.flatTable(qt), D.Float64):transpose(1, 2)
    end
    local qv = C.flatTable(Q)
    ConfigMod.DoWithGrad(false, function()
        local st = C.stridesOf(tensor.shape)
        for idx = 1, tensor.numel do
            tensor:set_(C.coordOf(idx - 1, tensor.shape, st), qv[idx] * g)
        end
    end)
    return tensor
end

function Init.sparse_(tensor: Tensor, sparsity: number, std: number?, mean: number?, rng: (() -> number)?)
    C.check(tensor, "sparse_")
    assert(sparsity >= 0 and sparsity <= 1, "sparse_: sparsity must be in [0, 1]")
    local rand = randSource(rng, "sparse_")
    local s = std or 0.01
    local m = mean or 0
    local n = tensor.numel
    local zeroCount = math.floor(sparsity * n + 0.5)
    local isZero = {}
    for i = 1, zeroCount do isZero[i] = false end
    -- partial Fisher-Yates to pick zeroCount distinct indices
    local idx = {}
    for i = 1, n do idx[i] = i end
    for i = 1, math.min(zeroCount, n) do
        -- Uniform integer in [i, n] from the same rng stream (task 382).
        local j = i + math.floor(rand() * (n - i + 1))
        if j > n then j = n end
        idx[i], idx[j] = idx[j], idx[i]
        isZero[idx[i]] = true
    end
    local shape = tensor.shape
    local st = C.stridesOf(shape)
    ConfigMod.DoWithGrad(false, function()
        for i = 1, n do
            local v = 0
            if not isZero[i] then
                local z1 = normalPair(rand)
                v = m + s * z1
            end
            tensor:set_(C.coordOf(i - 1, shape, st), v)
        end
    end)
    return tensor
end

function Init.trunc_normal_(tensor: Tensor, mean: number?, std: number?, a: number?, b: number?, rng: (() -> number)?)
    C.check(tensor, "trunc_normal_")
    local rand = randSource(rng, "trunc_normal_")
    local m, s = mean or 0, std or 1
    local lo, hi = a or -2, b or 2
    assert(lo <= hi, "trunc_normal_: a must be <= b")
    local n = tensor.numel
    local vals = table.create(n)
    local i = 1
    while i <= n do
        local z = m + s * normalPair(rand)
        if z >= lo and z <= hi then
            vals[i] = z
            i += 1
        end
    end
    local shape = tensor.shape
    local st = C.stridesOf(shape)
    ConfigMod.DoWithGrad(false, function()
        for idx = 1, n do tensor:set_(C.coordOf(idx - 1, shape, st), vals[idx]) end
    end)
    return tensor
end

return Init
