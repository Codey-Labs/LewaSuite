--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Extra  PyTorch-compatible static surface
--
-- Extra.static holds root-level functions (attached by init.luau only when
-- the name is still nil). Extra.namespaces holds namespace tables for
-- special, fft, linalg, signal and random.
--////////////////////////////////////////////////////////////////////
local C = require(script.Parent.ExtraCommon)
local RNG = require(script.Parent.Core.RNG)
local Special = require(script.Parent.Special)
local FFT = require(script.Parent.FFT)
local Signal = require(script.Parent.Signal)
local Linalg = require(script.Parent.Linalg)
local DTypeDescriptor = require(script.Parent.Core.DType.Descriptor)
local Serializer = require(script.Parent.Serialization.Serializer)

local Extra = {}
local static = {}
Extra.static = static
Extra.namespaces = {}
local Enums = C.Enums
local D = Enums.DType
local Types = C.Types
type Tensor = Types.Tensor
type DType = Types.DType
type DTypeSpec = Types.DTypeSpec
type DeviceSpec = Types.DeviceSpec
type TensorOptions = Types.TensorOptions
type FactoryOptions = DTypeSpec | DeviceSpec | TensorOptions
type FactoryArg = Types.FactoryArg
type TensorLike = Tensor | number
type MethodArg = Tensor | number | boolean
type ShapeArg = number | {number}
type DimArg = number | {number}
type TensorData = Types.TensorData
type ComplexTensor = Types.ComplexTensor
type SerializedValue = Types.SerializedValue
type FloatInfo = Types.FloatInfo
type IntInfo = Types.IntInfo
type PrintOptions = Types.PrintOptions
type UniqueOptions = Types.UniqueOptions

--////////////////////////////////////////////////////////////////////
-- small helpers
--////////////////////////////////////////////////////////////////////

local function shapeFrom(...): {number}
    local n = select("#", ...)
    assert(n >= 1, "shape is required")
    local first = select(1, ...)
    if type(first) == "table" then
        local out = {}
        for i = 1, #first do out[i] = first[i] end
        return out
    end
    local out = {}
    for i = 1, n do
        local v = select(i, ...)
        if type(v) == "number" then out[#out + 1] = v else break end
    end
    return out
end

local function parseShapeOpts(...: FactoryArg): ({number}, FactoryOptions?)
    local n = select("#", ...)
    if n == 0 then return {}, nil end
    local first = select(1, ...)
    if type(first) == "table" then
        local out = {}
        for i = 1, #first do out[i] = first[i] end
        return out, select(2, ...)
    end
    local out = {}
    local opt = nil
    for i = 1, n do
        local v = select(i, ...)
        if type(v) == "number" then out[#out + 1] = v
        elseif opt == nil then opt = v
        else break end
    end
    return out, opt
end

local function dtypeOfOpts(opts: FactoryOptions?): DType?
    if opts == nil then return nil end
    if type(opts) == "table" then
        if opts.dtype ~= nil then return C.resolveDType(opts.dtype, "dtype") end
        return nil
    end
    return C.resolveDType(opts, "dtype")
end

local function makeLike(input: Tensor, value: number | Tensor, opts: TensorOptions?): Tensor
    C.check(input, "like")
    local dt = dtypeOfOpts(opts) or input.dtype
    local out = C.newTensor(input.shape, dt)
    if type(value) == "number" then
        out:fill_(value)
    elseif C.isTensor(value) then
        local dst = C.stridesOf(input.shape)
        local shape = input.shape
        for i = 1, input.numel do
            out:set_(C.coordOf(i - 1, shape, dst), value:get(C.coordOf(i - 1, value.shape)))
        end
    end
    if type(opts) == "table" and opts.requires_grad == true then
        out.requires_grad = true
    end
    return out
end

local function wrapMethod(name: string)
    return function(input: Tensor, ...: MethodArg): Tensor
        C.check(input, name)
        return input[name](input, ...)
    end
end

local function unary(name: string, fn: (number) -> number, dfn: ((number) -> number)?)
    static[name] = function(input: Tensor): Tensor
        C.check(input, name)
        return C.unary(input, fn, dfn)
    end
end

local function binary(name: string, fn: (number, number) -> number)
    static[name] = function(a: TensorLike, b: TensorLike): Tensor
        return C.binary(a, b, fn)
    end
end

local function randomFloat(shape: {number}, dtype: DTypeSpec?): Tensor
    local t = C.newTensor(shape, dtype or D.Float32)
    for i = 1, t.numel do
        t:set_(C.coordOf(i - 1, shape, C.stridesOf(shape)), math.random())
    end
    return t
end

local function randomNormalTensor(shape: {number}, dtype: DTypeSpec?, mean: number?, std: number?): Tensor
    local m, s = mean or 0, std or 1
    local count = C.prod(shape)
    local vals = table.create(count)
    local n = count
    local i = 1
    while i <= n do
        local u1 = math.max(math.random(), 1e-12)
        local u2 = math.random()
        local r = math.sqrt(-2 * math.log(u1))
        local th = 2 * math.pi * u2
        vals[i] = m + s * r * math.cos(th)
        if i + 1 <= n then vals[i + 1] = m + s * r * math.sin(th) end
        i += 2
    end
    return C.fromFlat(shape, vals, dtype or D.Float32)
end

--////////////////////////////////////////////////////////////////////
-- creation
--////////////////////////////////////////////////////////////////////

function static.empty(...: FactoryArg): Tensor
    local shape, opts = parseShapeOpts(...)
    local t = C.newTensor(shape, dtypeOfOpts(opts) or D.Float32)
    t:zero_()
    return t
end

static.empty_like = function(input: Tensor, opts: TensorOptions?): Tensor return makeLike(input, 0, opts) end
static.zeros_like = static.empty_like
static.ones_like = function(input: Tensor, opts: TensorOptions?): Tensor return makeLike(input, 1, opts) end
static.full_like = function(input: Tensor, fill_value: number, opts: TensorOptions?): Tensor
    C.check(input, "full_like")
    local dt = dtypeOfOpts(opts) or input.dtype
    local out = C.newTensor(input.shape, dt)
    out:fill_(fill_value)
    return out
end

function static.empty_strided(shape: {number}, strides: {number}, opts: TensorOptions?): Tensor
    assert(type(shape) == "table", "empty_strided: shape must be a table")
    return static.empty(shape, opts)
end

function static.rand_like(input: Tensor, opts: TensorOptions?): Tensor
    C.check(input, "rand_like")
    local dt = dtypeOfOpts(opts) or input.dtype
    return randomFloat(input.shape, dt)
end

function static.randn_like(input: Tensor, opts: TensorOptions?): Tensor
    C.check(input, "randn_like")
    local dt = dtypeOfOpts(opts) or input.dtype
    return randomNormalTensor(input.shape, dt)
end

function static.randint_like(input: Tensor, low: number | TensorOptions?, high: number?, opts: TensorOptions?): Tensor
    C.check(input, "randint_like")
    local lo, hi = 0, 1
    if type(low) == "table" then opts = low
    elseif high == nil then hi = low or 1; lo = 0
    else lo, hi = low or 0, high end
    if type(high) == "table" and opts == nil then opts = high end
    local dt = dtypeOfOpts(opts) or input.dtype
    local out = C.newTensor(input.shape, dt)
    C.fillRandintTensor(out, lo, hi)
    return out
end

function static.logspace(start: number, stop: number, steps: number, base: number?, dtype: DTypeSpec?): Tensor
    local b = base or 10
    assert(steps >= 1, "logspace: steps must be >= 1")
    local vals = table.create(steps)
    if steps == 1 then vals[1] = b ^ start
    else
        for i = 0, steps - 1 do
            vals[i + 1] = b ^ (start + (stop - start) * i / (steps - 1))
        end
    end
    return C.fromFlat({ steps }, vals, C.resolveDType(dtype, "logspace") or D.Float32)
end

function static.range(start: number, endV: number?, step: number?, dtype: DTypeSpec?): Tensor
    local a, b, s = start, endV, step
    if b == nil then a, b, s = 0, start, 1 end
    s = s or 1
    assert(s ~= 0, "range: step must be non-zero")
    local vals = {}
    local v = a
    if s > 0 then while v < b - 1e-12 do vals[#vals + 1] = v; v += s end
    else while v > b + 1e-12 do vals[#vals + 1] = v; v += s end end
    return C.fromFlat({ #vals }, vals, C.resolveDType(dtype, "range") or D.Float32)
end

function static.as_tensor(data: TensorData, dtype: DTypeSpec?, device: DeviceSpec?): Tensor
    if C.isTensor(data) then
        local d = C.resolveDType(dtype, "as_tensor")
        return if d ~= nil and d ~= data.dtype then data:to(d) else data
    end
    return C.toTensor(data, nil, C.resolveDType(dtype, "as_tensor") or D.Float32)
end
static.asarray = static.as_tensor
static.from_numpy = static.as_tensor

function static.scalar_tensor(value: number | boolean | Tensor, opts: TensorOptions?): Tensor
    local v = if C.isTensor(value) then value:item() else C.num(value)
    return C.scalar(v, dtypeOfOpts(opts) or D.Float32)
end

function static.tensor(data: TensorData, opts: TensorOptions?): Tensor
    local dt = dtypeOfOpts(opts)
    if type(opts) == "table" and dt == nil and opts.dtype ~= nil then dt = C.resolveDType(opts.dtype, "tensor") end
    if C.isTensor(data) then
        local t = data:clone()
        if dt ~= nil and t.dtype ~= dt then t = t:to(dt) end
        return t
    end
    local t = C.toTensor(data, nil, dt or D.Float32)
    if type(opts) == "table" and opts.requires_grad == true then t.requires_grad = true end
    return t
end

--////////////////////////////////////////////////////////////////////
-- elementwise math (root wrappers + additions)
--////////////////////////////////////////////////////////////////////

static.abs = wrapMethod("abs")
static.neg = wrapMethod("neg")
static.sign = wrapMethod("sign")
static.sqrt = wrapMethod("sqrt")
static.reciprocal = wrapMethod("reciprocal")
static.square = wrapMethod("square")
static.exp = wrapMethod("exp")
static.log = wrapMethod("log")
static.log2 = wrapMethod("log2")
static.log10 = wrapMethod("log10")
static.log1p = wrapMethod("log1p")
static.sin = wrapMethod("sin")
static.cos = wrapMethod("cos")
static.tan = wrapMethod("tan")
static.tanh = wrapMethod("tanh")
static.floor = wrapMethod("floor")
static.ceil = wrapMethod("ceil")
static.round = wrapMethod("round")
static.frac = wrapMethod("frac")
static.sigmoid = wrapMethod("sigmoid")
static.relu = wrapMethod("relu")
static.softmax = wrapMethod("softmax")
static.log_softmax = wrapMethod("log_softmax")

unary("acos", function(x) return math.acos(x) end, function(x) return -1 / math.sqrt(1 - x * x) end)
unary("acosh", function(x) return math.log(x + math.sqrt(x * x - 1)) end, function(x) return 1 / math.sqrt(x * x - 1) end)
unary("asin", function(x) return math.asin(x) end, function(x) return 1 / math.sqrt(1 - x * x) end)
unary("asinh", function(x) return math.log(x + math.sqrt(x * x + 1)) end, function(x) return 1 / math.sqrt(x * x + 1) end)
unary("atan", function(x) return math.atan(x) end, function(x) return 1 / (1 + x * x) end)
unary("atanh", function(x) return 0.5 * math.log((1 + x) / (1 - x)) end, function(x) return 1 / (1 - x * x) end)
unary("cosh", function(x) return math.cosh(x) end, function(x) return math.sinh(x) end)
unary("sinh", function(x) return math.sinh(x) end, function(x) return math.cosh(x) end)
unary("exp2", function(x) return 2 ^ x end, function(x) return math.log(2) * 2 ^ x end)
unary("expm1", function(x) return math.exp(x) - 1 end, function(x) return math.exp(x) end)
unary("rsqrt", function(x) return 1 / math.sqrt(x) end, function(x) return -0.5 * x ^ (-1.5) end)
unary("trunc", function(x) return if x >= 0 then math.floor(x) else math.ceil(x) end, function(x) return if x > -1 and x < 1 then 1 else 0 end)

function static.pow(input: Tensor, exponent: TensorLike): Tensor
    C.check(input, "pow")
    if type(exponent) == "number" then return input:pow(exponent) end
    return C.binary(input, exponent, function(a, b) return a ^ b end)
end
binary("atan2", function(y, x) return math.atan2(y, x) end)
binary("hypot", function(a, b) return math.sqrt(a * a + b * b) end)
binary("logaddexp", function(a, b)
    local m = math.max(a, b)
    return m + math.log(1 + math.exp(-math.abs(a - b)))
end)
binary("logaddexp2", function(a, b)
    local m = math.max(a, b)
    return m + math.log(1 + 2 ^ (-math.abs(a - b))) / math.log(2)
end)
binary("maximum", function(a, b) return math.max(a, b) end)
binary("minimum", function(a, b) return math.min(a, b) end)
binary("fmax", function(a, b)
    if a ~= a then return b end
    if b ~= b then return a end
    return math.max(a, b)
end)
binary("fmin", function(a, b)
    if a ~= a then return b end
    if b ~= b then return a end
    return math.min(a, b)
end)
binary("fmod", function(a, b) return a - b * (if a / b >= 0 then math.floor(a / b) else math.ceil(a / b)) end)
binary("remainder", function(a, b) return a - b * math.floor(a / b) end)
binary("copysign", function(a, b) return if b < 0 or (b == 0 and 1 / b < 0) then -math.abs(a) else math.abs(a) end)
binary("nextafter", function(a, b)
    if a == b then return b end
    local eps = 2.220446049250313e-16 * math.max(math.abs(a), 1)
    return if a < b then a + eps else a - eps
end)
binary("logical_and", function(a, b) return if a ~= 0 and b ~= 0 then 1 else 0 end)
binary("logical_or", function(a, b) return if a ~= 0 or b ~= 0 then 1 else 0 end)
binary("logical_xor", function(a, b) return if (a ~= 0) ~= (b ~= 0) then 1 else 0 end)

static.logical_not = function(input: Tensor): Tensor
    C.check(input, "logical_not")
    return C.unary(input, function(x) return if x == 0 then 1 else 0 end)
end

local function toInt32(v: number): number
    v = math.floor(v) % 4294967296
    if v >= 2147483648 then v -= 4294967296 end
    return v
end
local function bitOp(a: number, b: number, kind: string): number
    a, b = toInt32(a), toInt32(b)
    local ua, ub = a % 4294967296, b % 4294967296
    local res = 0
    local bit = 1
    for _ = 1, 32 do
        local ba = ua % 2
        local bb = ub % 2
        local out
        if kind == "and" then out = if ba == 1 and bb == 1 then 1 else 0
        elseif kind == "or" then out = if ba == 1 or bb == 1 then 1 else 0
        else out = if ba ~= bb then 1 else 0 end
        res += out * bit
        bit *= 2
        ua = (ua - ba) // 2
        ub = (ub - bb) // 2
    end
    if res >= 2147483648 then res -= 4294967296 end
    return res
end
static.bitwise_and = function(a: TensorLike, b: TensorLike): Tensor return C.binary(a, b, function(x, y) return bitOp(x, y, "and") end) end
static.bitwise_or = function(a: TensorLike, b: TensorLike): Tensor return C.binary(a, b, function(x, y) return bitOp(x, y, "or") end) end
static.bitwise_xor = function(a: TensorLike, b: TensorLike): Tensor return C.binary(a, b, function(x, y) return bitOp(x, y, "xor") end) end
static.bitwise_left_shift = function(a: TensorLike, b: TensorLike): Tensor
    return C.binary(a, b, function(x, y) return math.floor(x) * (2 ^ math.floor(y)) end)
end
static.bitwise_right_shift = function(a: TensorLike, b: TensorLike): Tensor
    return C.binary(a, b, function(x, y) return math.floor(math.floor(x) / (2 ^ math.floor(y))) end)
end
static.bitwise_not = function(input: Tensor): Tensor
    C.check(input, "bitwise_not")
    return C.unary(input, function(x) return -1 - math.floor(x) end)
end

function static.clamp(input: Tensor, minV: TensorLike?, maxV: TensorLike?): Tensor
    C.check(input, "clamp")
    local lo = if minV == nil then -math.huge else minV
    local hi = if maxV == nil then math.huge else maxV
    if type(lo) == "number" and type(hi) == "number" then
        return C.unary(input, function(x)
            local v = if x < lo then lo else x
            return if v > hi then hi else v
        end)
    end
    local loT = if type(lo) == "number" then nil else lo
    local hiT = if type(hi) == "number" then nil else hi
    local out = input
    if loT ~= nil then out = C.binary(out, loT, function(a, b) return math.max(a, b) end)
    elseif type(lo) == "number" then out = C.unary(out, function(x) return math.max(x, lo) end) end
    if hiT ~= nil then out = C.binary(out, hiT, function(a, b) return math.min(a, b) end)
    elseif type(hi) == "number" then out = C.unary(out, function(x) return math.min(x, hi) end) end
    return out
end
static.clip = static.clamp
static.clamp_min = function(input: Tensor, minV: TensorLike): Tensor return static.clamp(input, minV, nil) end
static.clamp_max = function(input: Tensor, maxV: TensorLike): Tensor return static.clamp(input, nil, maxV) end

local function lerpImpl(start: Tensor, endV: Tensor | number, weight: Tensor | number): Tensor
    C.check(start, "lerp")
    if type(weight) == "number" then
        if C.isTensor(endV) then return start:add(endV:sub(start):mul(weight)) end
        return C.unary(start, function(a) return a + (endV - a) * weight end)
    end
    C.check(endV, "lerp")
    local d = endV:sub(start)
    return C.binary(start, C.binary(d, weight, function(a, b) return a * b end), function(a, b) return a + b end)
end
static.lerp = lerpImpl

static.softplus = function(input: Tensor, beta: number?, threshold: number?): Tensor
    local b = beta or 1
    local th = threshold or 20
    return C.unary(input, function(x)
        local bx = b * x
        if bx > th then return x end
        return math.log(1 + math.exp(bx)) / b
    end)
end

function static.add(input: Tensor, other: TensorLike, alpha: number?): Tensor
    C.check(input, "add")
    local o = if alpha ~= nil and alpha ~= 1 then (if C.isTensor(other) then other:mul(alpha) else other * alpha) else other
    return input:add(o)
end
function static.sub(input: Tensor, other: TensorLike, alpha: number?): Tensor
    C.check(input, "sub")
    local o = if alpha ~= nil and alpha ~= 1 then (if C.isTensor(other) then other:mul(alpha) else other * alpha) else other
    return input:sub(o)
end
function static.mul(input: Tensor, other: TensorLike): Tensor C.check(input, "mul"); return input:mul(other) end
function static.div(input: Tensor, other: TensorLike): Tensor C.check(input, "div"); return input:div(other) end
static.true_divide = static.div
binary("floor_divide", function(a, b) return math.floor(a / b) end)

function static.addcmul(input: Tensor, t1: Tensor, t2: Tensor, value: number?): Tensor
    local v = value or 1
    C.check(t1, "addcmul"); C.check(t2, "addcmul")
    return input:add(t1:mul(t2):mul(v))
end
function static.addcdiv(input: Tensor, t1: Tensor, t2: Tensor, value: number?): Tensor
    local v = value or 1
    C.check(t1, "addcdiv"); C.check(t2, "addcdiv")
    return input:add(t1:div(t2):mul(v))
end

function static.nan_to_num(input: Tensor, nan: number?, posinf: number?, neginf: number?): Tensor
    C.check(input, "nan_to_num")
    local info = static.finfo(input.dtype)
    local nv = nan or 0
    local pi = posinf or info.max
    local ni = neginf or info.min
    return C.unary(input, function(x)
        if x ~= x then return nv end
        if x == math.huge then return pi end
        if x == -math.huge then return ni end
        return x
    end)
end

static.isnan = wrapMethod("isnan")
static.isinf = wrapMethod("isinf")
static.isfinite = wrapMethod("isfinite")
static.signbit = function(input: Tensor): Tensor return C.unary(input, function(x) return if x < 0 or (x == 0 and 1 / x < 0) then 1 else 0 end) end

static.eq = wrapMethod("eq")
static.ne = wrapMethod("ne")
static.lt = wrapMethod("lt")
static.le = wrapMethod("le")
static.gt = wrapMethod("gt")
static.ge = wrapMethod("ge")

function static.maximum_tensor(a: Tensor, b: Tensor): Tensor return C.binary(a, b, function(x, y) return math.max(x, y) end) end

function static.where(condition: Tensor, input: TensorLike?, other: TensorLike?): Tensor
    C.check(condition, "where")
    if input == nil then
        -- Return 2-D Int64 coordinates of non-zero entries, one row per entry.
        assert(condition.ndim >= 1, "where: condition must have at least 1 dimension")
        local vals = C.flatTable(condition)
        local coords: {number} = {}
        local st = C.stridesOf(condition.shape)
        local nd = condition.ndim
        for i = 1, #vals do
            if vals[i] ~= 0 then
                local c = C.coordOf(i - 1, condition.shape, st)
                for d = 1, nd do coords[#coords + 1] = c[d] end
            end
        end
        local rows = #coords // nd
        return C.fromFlat({ rows, nd }, coords, D.Int64)
    end
    C.check(input, "where")
    if type(other) == "number" then
        local shape = C.broadcastShape(condition.shape, input.shape)
        local c = C.expandTo(condition, shape)
        local x = C.expandTo(input, shape)
        local out = C.newTensor(shape, input.dtype)
        local cv, xv = C.flatTable(c), C.flatTable(x)
        local res = table.create(#xv)
        for i = 1, #xv do res[i] = if cv[i] ~= 0 then xv[i] else other end
        return C.fromFlat(shape, res, input.dtype)
    end
    C.check(other, "where")
    -- condition ? input : other
    local inputs = C.binary(input, other, function(a, b) return a end)
    local shape = C.broadcastShape(condition.shape, inputs.shape)
    local cv = C.flatTable(C.expandTo(condition, shape))
    local xv = C.flatTable(C.expandTo(input, shape))
    local yv = C.flatTable(C.expandTo(other, shape))
    local res = table.create(#xv)
    for i = 1, #xv do res[i] = if cv[i] ~= 0 then xv[i] else yv[i] end
    local dt = C.Promote.Promote(input.dtype, other.dtype)
    return C.fromFlat(shape, res, dt)
end

function static.isclose(input: Tensor, other: Tensor, rtol: number?, atol: number?, equal_nan: boolean?): Tensor
    C.check(input, "isclose")
    local r = rtol or 1e-5
    local a = atol or 1e-8
    local x = input:isclose(other, r, a)
    if equal_nan == true then
        local bothNan = C.binary(input, other, function(p, q) return if p ~= p and q ~= q then 1 else 0 end)
        return C.binary(x, bothNan, function(v, n) return if v ~= 0 or n ~= 0 then 1 else 0 end)
    end
    return x
end
static.allclose = function(input: Tensor, other: Tensor, rtol: number?, atol: number?, equal_nan: boolean?): boolean
    C.check(input, "allclose")
    local r = rtol or 1e-5
    local a = atol or 1e-8
    if input.shape[1] ~= other.shape[1] or input.numel ~= other.numel then return false end
    if equal_nan ~= true then return input:allclose(other, r, a) end
    local xv, yv = C.flatTable(input), C.flatTable(other)
    for i = 1, #xv do
        local x, y = xv[i], yv[i]
        if x ~= x and y ~= y then
            -- equal
        elseif math.abs(x - y) > a + r * math.abs(y) then
            return false
        end
    end
    return true
end

function static.equal(a: Tensor, b: Tensor): boolean
    if not C.isTensor(a) or not C.isTensor(b) then return false end
    if a.ndim ~= b.ndim or a.numel ~= b.numel then return false end
    for d = 1, a.ndim do if a.shape[d] ~= b.shape[d] then return false end end
    local av, bv = C.flatTable(a), C.flatTable(b)
    for i = 1, #av do if av[i] ~= bv[i] then return false end end
    return true
end

--////////////////////////////////////////////////////////////////////
-- reductions
--////////////////////////////////////////////////////////////////////

function static.sum(input: Tensor, dim: number?, keepdim: boolean?, dtype: DTypeSpec?): Tensor
    C.check(input, "sum")
    local out = input:sum(dim, keepdim)
    local d = C.resolveDType(dtype, "sum")
    return if d ~= nil and out.dtype ~= d then out:to(d) else out
end
static.mean = function(input: Tensor, dim: number?, keepdim: boolean?, dtype: DTypeSpec?): Tensor
    C.check(input, "mean")
    local out = input:mean(dim, keepdim)
    local d = C.resolveDType(dtype, "mean")
    return if d ~= nil and out.dtype ~= d then out:to(d) else out
end
static.prod = function(input: Tensor, dim: number?, keepdim: boolean?, dtype: DTypeSpec?): Tensor
    C.check(input, "prod")
    local out = input:prod(dim, keepdim)
    local d = C.resolveDType(dtype, "prod")
    return if d ~= nil and out.dtype ~= d then out:to(d) else out
end
static.var = function(input: Tensor, dim: number?, unbiased: boolean?, keepdim: boolean?): Tensor
    C.check(input, "var")
    local u = if unbiased == nil then true else unbiased
    return input:var(dim, keepdim, u)
end
static.std = function(input: Tensor, dim: number?, unbiased: boolean?, keepdim: boolean?): Tensor
    C.check(input, "std")
    local u = if unbiased == nil then true else unbiased
    return input:std(dim, keepdim, u)
end
static.norm = function(input: Tensor, p: number | string?, dim: DimArg?, keepdim: boolean?): Tensor
    C.check(input, "norm")
    if type(p) == "string" then
        if p == "fro" then p = nil
        elseif p == "inf" then p = math.huge end
    end
    return input:norm(p, dim, keepdim)
end
static.logsumexp = wrapMethod("logsumexp")
static.cumsum = wrapMethod("cumsum")
static.cumprod = wrapMethod("cumprod")
static.argmax = wrapMethod("argmax")
static.argmin = wrapMethod("argmin")
static.all = wrapMethod("all")
static.any = wrapMethod("any")

local function minMaxRoot(input: Tensor, dim: number?, keepdim: boolean?, isMax: boolean): (Tensor, Tensor?)
    C.check(input, if isMax then "max" else "min")
    if dim == nil then return input[if isMax then "max" else "min"](input) end
    local a, b = input[if isMax then "max" else "min"](input, dim, keepdim)
    return a, b
end
static.max = function(input: Tensor, dim: number?, keepdim: boolean?): (Tensor, Tensor?) return minMaxRoot(input, dim, keepdim, true) end
static.min = function(input: Tensor, dim: number?, keepdim: boolean?): (Tensor, Tensor?) return minMaxRoot(input, dim, keepdim, false) end
local function multiDimReduce(input: Tensor, name: string, dim: DimArg?, keepdim: boolean?, isMax: boolean): Tensor
    C.check(input, name)
    if dim == nil then return input[if isMax then "max" else "min"](input) end
    if type(dim) ~= "table" then return input[if isMax then "max" else "min"](input, dim, keepdim) end
    local out = input
    local dims = {}
    for i = 1, #dim do dims[i] = C.dim(dim[i], input.ndim, name) end
    table.sort(dims)
    for i = #dims, 1, -1 do
        out = out[if isMax then "max" else "min"](out, dims[i], true)
    end
    if keepdim ~= true then
        for i = #dims, 1, -1 do out = out:squeeze(dims[i]) end
    end
    return out
end
static.amax = function(input: Tensor, dim: DimArg?, keepdim: boolean?): (Tensor, Tensor?) return multiDimReduce(input, "amax", dim, keepdim, true) end
static.amin = function(input: Tensor, dim: DimArg?, keepdim: boolean?): (Tensor, Tensor?) return multiDimReduce(input, "amin", dim, keepdim, false) end

function static.aminmax(input: Tensor, dim: number?, keepdim: boolean?): (Tensor, Tensor)
    C.check(input, "aminmax")
    local lo = input:min(dim, keepdim)
    local hi = input:max(dim, keepdim)
    return lo, hi
end

function static.count_nonzero(input: Tensor, dim: number?): Tensor
    C.check(input, "count_nonzero")
    local flags = C.unary(input, function(x) return if x ~= 0 then 1 else 0 end)
    if dim == nil then
        local vals = C.flatTable(flags)
        local c = 0
        for i = 1, #vals do c += vals[i] end
        return C.scalar(c, C.Enums.DType.Int64)
    end
    return flags:sum(dim):to(C.Enums.DType.Int64)
end

function static.nanmean(input: Tensor, dim: number?, keepdim: boolean?): Tensor
    C.check(input, "nanmean")
    local flags = C.unary(input, function(x) return if x == x then 1 else 0 end)
    local filled = C.unary(input, function(x) return if x == x then x else 0 end)
    local s = filled:sum(dim, keepdim)
    local c = flags:sum(dim, keepdim)
    return s:div(c)
end

function static.nansum(input: Tensor, dim: number?, keepdim: boolean?): Tensor
    C.check(input, "nansum")
    return C.unary(input, function(x) return if x == x then x else 0 end):sum(dim, keepdim)
end

function static.topk(input: Tensor, k: number, dim: number?, largest: boolean?, sorted: boolean?): (Tensor, Tensor)
    C.check(input, "topk")
    return input:topk(k, dim, largest, sorted)
end
function static.sort(input: Tensor, dim: number?, descending: boolean?): (Tensor, Tensor)
    C.check(input, "sort")
    return input:sort(dim, descending)
end
static.argsort = wrapMethod("argsort")
static.kthvalue = wrapMethod("kthvalue")
static.median = wrapMethod("median")

function static.quantile(input: Tensor, q: number | Tensor, dim: number?, keepdim: boolean?): Tensor
    C.check(input, "quantile")
    local qIsTensor = C.isTensor(q)
    local qIsNumber = not qIsTensor and type(q) == "number"
    local qv: {number}
    local qShape: {number} = {}
    if qIsTensor then
        qv = C.flatTable(q)
        qShape = table.clone(q.shape)
    elseif type(q) == "table" then
        local qt = C.toTensor(q)
        qv = C.flatTable(qt)
        qShape = table.clone(qt.shape)
    else
        qv = { C.num(q) }
    end
    assert(#qv >= 1, "quantile: q must be non-empty")
    for i = 1, #qv do
        assert(qv[i] >= 0 and qv[i] <= 1, "quantile: q values must be in [0, 1]")
    end
    local dtype = if input.dtype == D.Float64 then D.Float64 else D.Float32
    local function pickSorted(sorted: {number}, n: number, p: number): number
        assert(n > 0, "quantile: input must be non-empty")
        local pos = p * (n - 1) + 1
        local lo = math.clamp(math.floor(pos), 1, n)
        local hi = math.clamp(math.ceil(pos), 1, n)
        local f = pos - math.floor(pos)
        return sorted[lo] * (1 - f) + sorted[hi] * f
    end
    local keep = keepdim == true
    if dim == nil then
        local vals = C.flatTable(input)
        table.sort(vals)
        local res = table.create(#qv)
        for i = 1, #qv do res[i] = pickSorted(vals, #vals, qv[i]) end
        if qIsNumber then return C.scalar(res[1], dtype) end
        return C.fromFlat(qShape, res, dtype)
    end
    local dd = C.dim(dim, input.ndim, "quantile")
    local shape = input.shape
    local st = C.stridesOf(shape)
    local reducedShape: {number} = {}
    for d = 1, input.ndim do
        if d == dd then
            if keep then reducedShape[#reducedShape + 1] = 1 end
        else
            reducedShape[#reducedShape + 1] = shape[d]
        end
    end
    local sliceCount = 1
    for d = 1, input.ndim do if d ~= dd then sliceCount *= shape[d] end end
    local rSt = C.stridesOf(reducedShape)
    local valsIn = C.flatTable(input)
    local outVals: {number}
    if qIsNumber then
        outVals = table.create(sliceCount)
    else
        outVals = table.create(sliceCount * #qv)
    end
    for oi = 0, sliceCount - 1 do
        local rc = C.coordOf(oi, reducedShape, rSt)
        local coords = table.create(input.ndim)
        local ri = 1
        for d = 1, input.ndim do
            if d == dd then coords[d] = 1 else coords[d] = rc[ri]; ri += 1 end
        end
        local line = table.create(shape[dd])
        for k = 1, shape[dd] do
            coords[dd] = k
            line[k] = valsIn[C.flatOf(coords, st) + 1]
        end
        table.sort(line)
        if qIsNumber then
            outVals[oi + 1] = pickSorted(line, #line, qv[1])
        else
            for qi = 1, #qv do
                outVals[(qi - 1) * sliceCount + oi + 1] = pickSorted(line, #line, qv[qi])
            end
        end
    end
    if qIsNumber then
        if #reducedShape == 0 then return C.fromFlat({}, outVals, dtype) end
        return C.fromFlat(reducedShape, outVals, dtype)
    end
    local fullShape = table.clone(qShape)
    for i = 1, #reducedShape do fullShape[#fullShape + 1] = reducedShape[i] end
    if #fullShape == 0 then return C.fromFlat({}, outVals, dtype) end
    return C.fromFlat(fullShape, outVals, dtype)
end

--////////////////////////////////////////////////////////////////////
-- shape / indexing
--////////////////////////////////////////////////////////////////////

static.reshape = function(input: Tensor, ...: ShapeArg): Tensor
    C.check(input, "reshape")
    local shape = shapeFrom(...)
    return input:reshape(shape)
end
static.view = static.reshape
static.flatten = function(input: Tensor, startDim: number?, endDim: number?): Tensor
    C.check(input, "flatten")
    return input:flatten(startDim, endDim)
end
static.ravel = function(input: Tensor): Tensor C.check(input, "ravel"); return input:flatten() end
static.transpose = wrapMethod("transpose")
static.swapaxes = wrapMethod("transpose")
static.swapdims = wrapMethod("transpose")
static.squeeze = wrapMethod("squeeze")
static.unsqueeze = wrapMethod("unsqueeze")
static.narrow = wrapMethod("narrow")
static.select = wrapMethod("select")
static.chunk = wrapMethod("chunk")
static.flip = wrapMethod("flip")
static.t = function(input: Tensor): Tensor
    C.check(input, "t")
    if input.ndim == 1 then return input:clone() end
    return input:t()
end
static.permute = function(input: Tensor, ...: DimArg): Tensor
    C.check(input, "permute")
    local dims
    if select("#", ...) == 1 and type(select(1, ...)) == "table" then
        dims = {}
        local raw = select(1, ...)
        for i = 1, #raw do dims[i] = C.dim(raw[i], input.ndim, "permute") end
    else
        dims = {}
        for i = 1, select("#", ...) do dims[i] = C.dim(select(i, ...), input.ndim, "permute") end
    end
    return input:permute(dims)
end
static.split = function(input: Tensor, splitSize: number | {number}, dim: number?): {Tensor}
    C.check(input, "split")
    local d = dim or 1
    if type(splitSize) == "number" then return input:split(splitSize, d) end
    assert(type(splitSize) == "table", "split: split_size must be a number or table")
    local total = input.shape[C.dim(d, input.ndim, "split")]
    local sum = 0
    for i = 1, #splitSize do sum += splitSize[i] end
    assert(sum == total, "split: split sizes must sum to dimension size")
    local out = {}
    local start = 1
    for i = 1, #splitSize do
        out[i] = input:narrow(d, start, splitSize[i])
        start += splitSize[i]
    end
    return out
end
function static.tensor_split(input: Tensor, indicesOrSections: number | {number}, dim: number?): {Tensor}
    C.check(input, "tensor_split")
    local d = dim or 1
    local size = input.shape[C.dim(d, input.ndim, "tensor_split")]
    local cuts = {}
    if type(indicesOrSections) == "number" then
        local sec = indicesOrSections
        for i = 1, sec - 1 do cuts[#cuts + 1] = math.floor(size * i / sec) end
    else
        for i = 1, #indicesOrSections do
            local idx = indicesOrSections[i]
            cuts[#cuts + 1] = if idx < 0 then size + idx else idx
        end
    end
    local out = {}
    local prev = 0
    for i = 1, #cuts + 1 do
        local stop = if i <= #cuts then math.clamp(cuts[i], 0, size) else size
        local len = stop - prev
        if len > 0 then out[#out + 1] = input:narrow(d, prev + 1, len) end
        prev = math.max(prev, stop)
    end
    return out
end
static.hsplit = function(input: Tensor, sections: number | {number}): {Tensor} return static.tensor_split(input, sections, 1) end
static.vsplit = function(input: Tensor, sections: number | {number}): {Tensor} return static.tensor_split(input, sections, 2) end
static.dsplit = function(input: Tensor, sections: number | {number}): {Tensor} return static.tensor_split(input, sections, 3) end

static.unbind = function(input: Tensor, dim: number?): {Tensor}
    C.check(input, "unbind")
    local d = C.dim(dim or 1, input.ndim, "unbind")
    local n = input.shape[d]
    local out = table.create(n)
    for i = 1, n do out[i] = input:select(d, i) end
    return out
end

static.cat = function(tensors: {Tensor}, dim: number?): Tensor
    assert(type(tensors) == "table" and #tensors > 0, "cat: expected a non-empty table of Tensors")
    local first = tensors[1]
    C.check(first, "cat")
    local rest = {}
    for i = 2, #tensors do rest[#rest + 1] = tensors[i] end
    return first:cat(rest, dim or 1)
end
static.concat = static.cat
static.concatenate = static.cat

static.stack = function(tensors: {Tensor}, dim: number?): Tensor
    assert(type(tensors) == "table" and #tensors > 0, "stack: expected a non-empty table of Tensors")
    local first = tensors[1]
    C.check(first, "stack")
    local rest = {}
    for i = 2, #tensors do rest[#rest + 1] = tensors[i] end
    return first:stack(rest, dim or 1)
end

local function atLeast(t: Tensor, nd: number): Tensor
    C.check(t, "atleast")
    if t.ndim >= nd then return t end
    local shape = {}
    for _ = 1, nd - t.ndim do shape[#shape + 1] = 1 end
    for i = 1, t.ndim do shape[#shape + 1] = t.shape[i] end
    return t:reshape(shape)
end
static.atleast_1d = function(...: Tensor): Tensor | {Tensor}
    local n = select("#", ...)
    if n == 1 then return atLeast(select(1, ...), 1) end
    local out = {}
    for i = 1, n do out[i] = atLeast(select(i, ...), 1) end
    return table.unpack(out)
end
static.atleast_2d = function(...: Tensor): Tensor | {Tensor}
    local n = select("#", ...)
    if n == 1 then return atLeast(select(1, ...), 2) end
    local out = {}
    for i = 1, n do out[i] = atLeast(select(i, ...), 2) end
    return table.unpack(out)
end
static.atleast_3d = function(...: Tensor): Tensor | {Tensor}
    local n = select("#", ...)
    if n == 1 then return atLeast(select(1, ...), 3) end
    local out = {}
    for i = 1, n do out[i] = atLeast(select(i, ...), 3) end
    return table.unpack(out)
end

static.vstack = function(tensors: {Tensor}): Tensor
    local list = {}
    for i = 1, #tensors do list[i] = atLeast(tensors[i], 2) end
    return static.cat(list, 1)
end
static.row_stack = static.vstack
static.hstack = function(tensors: {Tensor}): Tensor
    local list = {}
    for i = 1, #tensors do list[i] = atLeast(tensors[i], 1) end
    if list[1].ndim == 1 then return static.cat(list, 1) end
    return static.cat(list, 2)
end
static.dstack = function(tensors: {Tensor}): Tensor
    local list = {}
    for i = 1, #tensors do list[i] = atLeast(tensors[i], 3) end
    return static.cat(list, 3)
end
static.column_stack = function(tensors: {Tensor}): Tensor
    local list = {}
    for i = 1, #tensors do
        local t = atLeast(tensors[i], 1)
        if t.ndim == 1 then t = t:reshape({ t.shape[1], 1 }) end
        list[i] = t
    end
    return static.cat(list, 2)
end

function static.tile(input: Tensor, dims: number | {number}): Tensor
    C.check(input, "tile")
    local reps = if type(dims) == "table" then dims else shapeFrom(dims)
    local nd = math.max(input.ndim, #reps)
    local r = table.create(nd, 1)
    for i = 1, #reps do r[nd - #reps + i] = reps[i] end
    local t2 = input
    if input.ndim < nd then
        local shp = table.create(nd, 1)
        for i = 1, input.ndim do shp[nd - input.ndim + i] = input.shape[i] end
        t2 = input:reshape(shp)
    end
    return t2:repeat_tensor(r)
end
static["repeat"] = static.tile
static.broadcast_to = function(input: Tensor, ...: ShapeArg): Tensor
    C.check(input, "broadcast_to")
    local shape = shapeFrom(...)
    return C.expandTo(input, shape)
end
static.expand_as = function(input: Tensor, other: Tensor): Tensor
    C.check(other, "expand_as")
    return C.expandTo(input, other.shape)
end

function static.roll(input: Tensor, shifts: number | {number}, dims: number | {number}?): Tensor
    C.check(input, "roll")
    local shape = input.shape
    local vals = C.flatTable(input)
    local outShape = table.clone(shape)
    local function rollFlat(arr: {number}, shp: {number}, shift: number, dim: number): {number}
        local size = shp[dim]
        local st = C.stridesOf(shp)
        local res = table.create(#arr)
        local inv = ((shift % size) + size) % size
        for i = 0, #arr - 1 do
            local c = C.coordOf(i, shp, st)
            local src = table.clone(c)
            src[dim] = ((c[dim] - 1 - inv) % size + size) % size + 1
            res[i + 1] = arr[C.flatOf(src, st) + 1]
        end
        return res
    end
    if dims == nil then
        local total = #vals
        local sh = if type(shifts) == "table" then shifts[1] else shifts
        local res = table.create(total)
        for i = 0, total - 1 do res[i + 1] = vals[((i - sh) % total + total) % total + 1] end
        return C.fromFlat(shape, res, input.dtype)
    end
    local ds = if type(dims) == "table" then dims else { dims }
    local ss = if type(shifts) == "table" then shifts else { shifts }
    local res = vals
    for i = 1, #ds do
        local d = C.dim(ds[i], input.ndim, "roll")
        local sh = if #ss == 1 then ss[1] else ss[i]
        res = rollFlat(res, outShape, sh, d)
    end
    return C.fromFlat(outShape, res, input.dtype)
end

function static.rot90(input: Tensor, k: number?, dims: number | {number}?): Tensor
    C.check(input, "rot90")
    local turns = ((k or 1) % 4 + 4) % 4
    if input.ndim ~= 2 then
        error("rot90: this build rotates 2-D tensors only")
    end
    local t = input
    for _ = 1, turns do
        t = t:transpose(1, 2):flip({ 1 })
    end
    return t
end

function static.diagonal(input: Tensor, offset: number?, dim1: number?, dim2: number?): Tensor
    C.check(input, "diagonal")
    if input.ndim == 2 then return input:diag(offset or 0) end
    if input.ndim == 1 then return input:diag(offset or 0) end
    error("diagonal: supports 1-D and 2-D in this build")
end

function static.diag_embed(input: Tensor, offset: number?): Tensor
    C.check(input, "diag_embed")
    local vals = C.flatTable(input)
    local n = #vals
    local off = offset or 0
    local m = n + math.abs(off)
    local out = table.create(m * m, 0)
    for i = 0, n - 1 do
        local r = i + (if off < 0 then -off else 0)
        local c = i + (if off > 0 then off else 0)
        out[r * m + c + 1] = vals[i + 1]
    end
    return C.fromFlat({ m, m }, out, input.dtype)
end

static.diag = function(input: Tensor, offset: number?): Tensor
    C.check(input, "diag")
    return input:diag(offset or 0)
end
static.tril = wrapMethod("tril")
static.triu = wrapMethod("triu")

function static.movedim(input: Tensor, source: number | {number}, destination: number | {number}): Tensor
    C.check(input, "movedim")
    local nd = input.ndim
    local srcs = if type(source) == "table" then source else { source }
    local dsts = if type(destination) == "table" then destination else { destination }
    assert(#srcs == #dsts, "movedim: source and destination lengths must match")
    local order = {}
    for i = 1, nd do order[i] = i end
    local moving = {}
    for i = 1, #srcs do
        local s = C.dim(srcs[i], nd, "movedim")
        local d = C.dim(dsts[i], nd, "movedim")
        moving[s] = d
    end
    local remaining = {}
    for i = 1, nd do if moving[i] == nil then remaining[#remaining + 1] = i end end
    local outOrder = {}
    for d = 1, nd do outOrder[d] = nil end
    for s, d in pairs(moving) do outOrder[d] = s end
    local ri = 1
    for d = 1, nd do
        if outOrder[d] == nil then
            outOrder[d] = remaining[ri]
            ri += 1
        end
    end
    return input:permute(outOrder)
end
static.moveaxis = static.movedim

static.contiguous = wrapMethod("contiguous")
static.clone = wrapMethod("clone")
static.detach = wrapMethod("detach")

--////////////////////////////////////////////////////////////////////
-- dtype / info / utilities
--////////////////////////////////////////////////////////////////////

function static.numel(input: Tensor): number
    C.check(input, "numel")
    return input.numel
end

function static.is_nonzero(input: Tensor): boolean
    C.check(input, "is_nonzero")
    assert(input.numel == 1, "is_nonzero: expected a single-element tensor")
    return input:item() ~= 0
end

local function toDTypeValue(v: Tensor | DTypeSpec | number, name: string): DType?
    if C.isTensor(v) then return v.dtype end
    if type(v) == "number" then return D.Float32 end
    return C.resolveDType(v, name)
end

function static.result_type(a: Tensor | DTypeSpec | number, b: Tensor | DTypeSpec | number): DType
    local da = toDTypeValue(a, "result_type")
    local db = toDTypeValue(b, "result_type")
    return C.Promote.Promote(da, db)
end
function static.promote_types(a: DTypeSpec, b: DTypeSpec): DType
    local da = C.resolveDType(a, "promote_types")
    local db = C.resolveDType(b, "promote_types")
    return C.Promote.Promote(da, db)
end
function static.can_cast(from: Tensor | DTypeSpec | number, to: Tensor | DTypeSpec | number, casting: string?): boolean
    local a = toDTypeValue(from, "can_cast")
    local b = toDTypeValue(to, "can_cast")
    if a == b then return true end
    local da, db = DTypeDescriptor.Get(a), DTypeDescriptor.Get(b)
    if db.isFloatingPoint then return true end
    if da.isFloatingPoint then return false end
    if db.isBoolean then return da.isBoolean end
    if da.isBoolean then return false end
    if da.isSigned == db.isSigned then return da.byteSize <= db.byteSize end
    return not da.isSigned and db.byteSize > da.byteSize
end
function static.is_floating_point(input: Tensor): boolean
    C.check(input, "is_floating_point")
    return DTypeDescriptor.Get(input.dtype).isFloatingPoint == true
end
function static.is_complex(input: Tensor): boolean
    C.check(input, "is_complex")
    return false
end
function static.is_signed(input: Tensor): boolean
    C.check(input, "is_signed")
    return DTypeDescriptor.Get(input.dtype).isSigned == true
end
static.is_conj = function(input: Tensor): boolean C.check(input, "is_conj"); return false end
static.is_neg = function(input: Tensor): boolean C.check(input, "is_neg"); return false end

local defaultDType = D.Float32
function static.get_default_dtype(): DType return defaultDType end
function static.set_default_dtype(dt: DTypeSpec): ()
    local d = C.resolveDType(dt, "set_default_dtype")
    assert(d ~= nil, "set_default_dtype: dtype required")
    defaultDType = d
end

function static.finfo(dt: DTypeSpec | Tensor): FloatInfo
    local d = CDTypeLookup(dt)
    local desc = DTypeDescriptor.Get(d)
    local bytes = desc.byteSize
    local name = string.lower(tostring(desc.name or ""))
    local eps, maxv, tiny
    if name == "float64" or bytes >= 8 then
        eps, maxv, tiny = 2.220446049250313e-16, 1.7976931348623157e308, 2.2250738585072014e-308
    elseif name == "bfloat16" then
        eps, maxv, tiny = 0.0078125, 3.3895313892515355e38, 1.1754943508222875e-38
    elseif name == "float16" then
        eps, maxv, tiny = 0.0009765625, 65504, 6.103515625e-5
    else
        eps, maxv, tiny = 1.1920928955078125e-7, 3.4028234663852886e38, 1.1754943508222875e-38
    end
    return {
        dtype = d, eps = eps, min = -maxv, max = maxv,
        tiny = tiny, smallest_normal = tiny, resolution = eps,
        bits = bytes * 8, epsneg = eps / 2, machep = -math.floor(math.log(eps, 2)),
    }
end
function CDTypeLookup(dt: DTypeSpec | Tensor?): DType return C.resolveDType(dt or D.Float32, "finfo") end

function static.iinfo(dt: DTypeSpec | Tensor): IntInfo
    local d = C.resolveDType(dt, "iinfo")
    assert(d ~= nil, "iinfo: dtype required")
    local desc = DTypeDescriptor.Get(d)
    local bits = desc.byteSize * 8
    local minV, maxV
    if desc.isBoolean then
        minV, maxV = 0, 1
    elseif desc.isSigned then
        minV = -(2 ^ (bits - 1))
        maxV = 2 ^ (bits - 1) - 1
    else
        minV = 0
        maxV = 2 ^ bits - 1
    end
    return { dtype = d, min = minV, max = maxV, bits = bits }
end

local printOptions = { precision = 4, threshold = 1000, edgeitems = 3, linewidth = 80 }
function static.set_printoptions(opts: PrintOptions?): ()
    for k, v in pairs(opts or {}) do printOptions[k] = v end
end
function static.get_printoptions() return table.clone(printOptions) end
static.get_num_threads = function() return 1 end
static.set_num_threads = function(n: number) assert(type(n) == "number" and n >= 1, "set_num_threads: n >= 1") end
static.get_num_interop_threads = function() return 1 end
static.set_num_interop_threads = function(n: number) assert(type(n) == "number" and n >= 1) end
static.set_flush_denormal = function(flag: boolean) return true end
static.get_flush_denormal = function() return false end
static.use_deterministic_algorithms = function(flag: boolean, warn_only: boolean?): () end
static.are_deterministic_algorithms_enabled = function() return false end

function static.inference_mode<T...>(fn: () -> T...): T...
    assert(type(fn) == "function", "inference_mode: expected a function")
    local packed = table.pack(pcall(C.Config.DoWithGrad, false, fn))
    if not packed[1] then error(packed[2], 0) end
    return table.unpack(packed, 2, packed.n)
end
static.is_inference_mode_enabled = function() return C.Config.IsGradEnabled() == false end

local lastSeed = 0
function static.manual_seed(n: number)
    assert(type(n) == "number" and n == math.floor(n) and n >= 0 and n <= 2147483647,
        "manual_seed: expected an integer in 0..2147483647")
    math.randomseed(n)
    RNG.seed(n)
    lastSeed = n
end
static.initial_seed = function() return lastSeed end

--////////////////////////////////////////////////////////////////////
-- save / load (portable text+binary buffer; optional in-memory path)
--////////////////////////////////////////////////////////////////////

local savedFiles = {}
local function encodeValue(v: SerializedValue): string
    local tv = type(v)
    if tv == "number" then
        if v ~= v then return "nN;" end
        if v == math.huge then return "nI;" end
        if v == -math.huge then return "n-;" end
        return "n" .. string.format("%.17g", v) .. ";"
    elseif tv == "boolean" then
        return if v then "b1;" else "b0;"
    elseif tv == "string" then
        return "s" .. #v .. ":" .. v
    elseif C.isTensor(v) then
        local raw = Serializer.Save(v)
        return "t" .. buffer.len(raw) .. ":" .. buffer.tostring(raw)
    elseif tv == "table" then
        local parts = {}
        local count = 0
        for k, val in pairs(v) do
            count += 1
            parts[#parts + 1] = encodeValue(k) .. encodeValue(val)
        end
        return "d" .. count .. ":" .. table.concat(parts)
    end
    error("save: unsupported value type " .. tv)
end

local function decodeValue(s: string, pos: {number}): SerializedValue
    local p = pos[1]
    local tag = string.sub(s, p, p)
    p += 1
    if tag == "n" then
        local semi = string.find(s, ";", p, true)
        local raw = string.sub(s, p, semi - 1)
        pos[1] = semi + 1
        if raw == "N" then return 0 / 0 end
        if raw == "I" then return math.huge end
        if raw == "-" then return -math.huge end
        return tonumber(raw)
    elseif tag == "b" then
        local c = string.sub(s, p, p)
        pos[1] = p + 2
        return c == "1"
    elseif tag == "s" then
        local colon = string.find(s, ":", p, true)
        local len = tonumber(string.sub(s, p, colon - 1))
        local val = string.sub(s, colon + 1, colon + len)
        pos[1] = colon + len + 1
        return val
    elseif tag == "t" then
        local colon = string.find(s, ":", p, true)
        local len = tonumber(string.sub(s, p, colon - 1))
        local raw = buffer.fromstring(string.sub(s, colon + 1, colon + len))
        pos[1] = colon + len + 1
        return Serializer.Load(raw)
    elseif tag == "d" then
        local colon = string.find(s, ":", p, true)
        local count = tonumber(string.sub(s, p, colon - 1))
        pos[1] = colon + 1
        local out = {}
        for _ = 1, count do
            local k = decodeValue(s, pos)
            local v = decodeValue(s, pos)
            out[k] = v
        end
        return out
    end
    error("load: corrupt data at position " .. tostring(p))
end

function static.save(obj: SerializedValue, path: string?): buffer?
    local encoded = "LTS1" .. encodeValue(obj)
    local buf = buffer.fromstring(encoded)
    if type(path) == "string" then
        savedFiles[path] = buf
        return nil
    end
    return buf
end

function static.load(src: string | buffer): SerializedValue
    local buf = src
    if type(src) == "string" then
        buf = savedFiles[src]
        assert(buf ~= nil, "load: no saved data for path '" .. src .. "'")
    end
    assert(typeof(buf) == "buffer", "load: expected a buffer or a saved path")
    local s = buffer.tostring(buf)
    assert(string.sub(s, 1, 4) == "LTS1", "load: bad magic")
    local pos = { 5 }
    return decodeValue(s, pos)
end

--////////////////////////////////////////////////////////////////////
-- random namespace
--////////////////////////////////////////////////////////////////////

local Random = {}
function Random.manual_seed(n: number)
    assert(type(n) == "number" and n == math.floor(n) and n >= 0 and n <= 2147483647,
        "manual_seed: expected an integer in 0..2147483647")
    math.randomseed(n)
    RNG.seed(n)
    lastSeed = n
end
Random.seed = function()
    local s = math.random(0, 2147483647)
    math.randomseed(s)
    RNG.seed(s)
    lastSeed = s
    return s
end
Random.get_rng_state = function() return lastSeed end
Random.set_rng_state = function(v: number): ()
    if type(v) == "number" then
        math.randomseed(v)
        lastSeed = v
    end
end
Random.initial_seed = function() return lastSeed end

local function parseDTypeArg(v: DTypeSpec?): DType?
    if v == nil then return nil end
    if type(v) == "string" or DTypeDescriptor.Exists(v) then return C.resolveDType(v, "dtype") end
    return nil
end

function Random.rand(...)
    local shape, opts = parseShapeOpts(...)
    return randomFloat(shape, dtypeOfOpts(opts) or D.Float32)
end

function Random.randn(...)
    local shape, opts = parseShapeOpts(...)
    return randomNormalTensor(shape, dtypeOfOpts(opts) or D.Float32)
end

function Random.randint(...)
    local a = table.pack(...)
    local low, high, shapeArgs
    if type(a[1]) == "table" and a.n == 1 then
        error("randint: high is required")
    elseif type(a[2]) == "table" or type(a[2]) == "string" then
        low = 0; high = a[1]; shapeArgs = { table.unpack(a, 2, a.n) }
    elseif type(a[2]) == "number" and (type(a[3]) == "table" or type(a[3]) == "number" or type(a[3]) == "string") then
        low = a[1]; high = a[2]; shapeArgs = { table.unpack(a, 3, a.n) }
    elseif type(a[2]) == "number" and a.n == 2 then
        low = a[1]; high = a[2]; shapeArgs = {}
    else
        low = 0; high = a[1]; shapeArgs = { table.unpack(a, 2, a.n) }
    end
    local shape, opts = parseShapeOpts(table.unpack(shapeArgs, 1, #shapeArgs))
    assert(high ~= nil, "randint: high is required")
    local dt = dtypeOfOpts(opts) or D.Int64
    local out = C.newTensor(shape, dt)
    C.fillRandintTensor(out, low, high)
    return out
end

Random.rand_like = static.rand_like
Random.randn_like = static.randn_like
Random.randint_like = static.randint_like

function Random.randperm(n: number, dtype: DTypeSpec?): Tensor
    assert(n >= 0 and n == math.floor(n), "randperm: n must be a non-negative integer")
    local vals = table.create(n)
    for i = 1, n do vals[i] = i end
    for i = n, 2, -1 do
        local j = math.random(1, i)
        vals[i], vals[j] = vals[j], vals[i]
    end
    return C.fromFlat({ n }, vals, C.resolveDType(dtype, "randperm") or D.Int64)
end

function Random.bernoulli(inputOrP: Tensor | number, pOrShape: number | TensorOptions | Shape?, shapeArg: Shape | TensorOptions | number?, dtypeArg: DTypeSpec?): Tensor
    if C.isTensor(inputOrP) then
        local probs
        if type(pOrShape) == "number" then
            probs = table.create(inputOrP.numel, pOrShape)
        else
            probs = C.flatTable(inputOrP)
        end
        local count = inputOrP.numel
        local vals = table.create(count)
        for i = 1, count do vals[i] = if math.random() < probs[i] then 1 else 0 end
        local dt = C.resolveDType(dtypeArg, "bernoulli") or inputOrP.dtype
        return C.fromFlat(inputOrP.shape, vals, dt)
    end
    local p = if type(inputOrP) == "number" then inputOrP else 0.5
    local shape, opts
    if type(pOrShape) == "table" then
        shape, opts = parseShapeOpts(pOrShape, shapeArg, dtypeArg)
    elseif type(pOrShape) == "number" then
        shape, opts = parseShapeOpts(pOrShape, shapeArg, dtypeArg)
    elseif type(inputOrP) == "table" then
        shape, opts = parseShapeOpts(inputOrP, pOrShape, shapeArg)
    else
        shape, opts = {}, nil
    end
    local count = C.prod(shape)
    local vals = table.create(count)
    for i = 1, count do vals[i] = if math.random() < p then 1 else 0 end
    return C.fromFlat(shape, vals, dtypeOfOpts(opts) or D.Float32)
end

function Random.multinomial(input: Tensor, num_samples: number, replacement: boolean?, generator: (() -> number)?): Tensor
    C.check(input, "multinomial")
    local rep = replacement == true
    local function sampleRow(vals: {number}): {number}
        local weights = table.clone(vals)
        for i = 1, #weights do if weights[i] < 0 then weights[i] = 0 end end
        if not rep then
            assert(num_samples <= #weights, "multinomial: cannot sample more than categories without replacement")
        end
        local out = table.create(num_samples)
        for s = 1, num_samples do
            local total = 0
            for i = 1, #weights do total += weights[i] end
            assert(total > 0, "multinomial: weights must have a positive sum")
            local r = math.random() * total
            local acc, chosen = 0, #weights
            for i = 1, #weights do
                acc += weights[i]
                if r < acc then chosen = i; break end
            end
            out[s] = chosen - 1
            if not rep then weights[chosen] = 0 end
        end
        return out
    end
    if input.ndim == 1 then
        local vals = C.flatTable(input)
        return C.fromFlat({ num_samples }, sampleRow(vals), D.Int64)
    elseif input.ndim == 2 then
        local rows, m = to2DRows(input)
        local out = {}
        for i = 1, m do
            local r = sampleRow(rows[i])
            for j = 1, num_samples do out[#out + 1] = r[j] end
        end
        return C.fromFlat({ m, num_samples }, out, D.Int64)
    end
    error("multinomial: input must be 1-D or 2-D")
end

function Random.normal(mean: Tensor | number | Shape?, std: Tensor | number | Shape?, ...: number | Shape | TensorOptions): Tensor
    if C.isTensor(mean) then
        local shape = mean.shape
        local s = if C.isTensor(std) then std else nil
        local mvals = C.flatTable(mean)
        local svals = if s ~= nil then C.flatTable(s) else nil
        local count = mean.numel
        local out = table.create(count)
        local i = 1
        while i <= count do
            local u1 = math.max(math.random(), 1e-12)
            local u2 = math.random()
            local r = math.sqrt(-2 * math.log(u1))
            local z1, z2 = r * math.cos(2 * math.pi * u2), r * math.sin(2 * math.pi * u2)
            local s1 = if svals ~= nil then (if #svals == 1 then svals[1] else svals[i]) else 1
            out[i] = mvals[i] + s1 * z1
            if i + 1 <= count then
                local idx = i + 1
                local s2 = if svals ~= nil then (if #svals == 1 then svals[1] else svals[idx]) else 1
                out[idx] = mvals[idx] + s2 * z2
            end
            i += 2
        end
        return C.fromFlat(shape, out, mean.dtype)
    end
    if type(mean) == "table" then
        local shape, opts = parseShapeOpts(mean, std, ...)
        return randomNormalTensor(shape, dtypeOfOpts(opts) or D.Float32)
    end
    local m = if type(mean) == "number" then mean else 0
    local s = if type(std) == "number" then std else 1
    local rest = table.pack(...)
    local shape, opts
    if type(std) == "table" then
        shape, opts = parseShapeOpts(std, table.unpack(rest, 1, rest.n))
    else
        shape, opts = parseShapeOpts(table.unpack(rest, 1, rest.n))
    end
    return randomNormalTensor(shape, dtypeOfOpts(opts) or D.Float32, m, s)
end

local function noiseFromArgs(args: { [number]: FactoryArg, n: number }, fn: (number) -> number, defaultDTypeValue: DType): Tensor
    local n = args.n
    local first = args[1]
    if C.isTensor(first) then
        local count = first.numel
        local vals = table.create(count)
        for i = 1, count do vals[i] = fn(math.random()) end
        return C.fromFlat(first.shape, vals, first.dtype)
    end
    local shape, opts = parseShapeOpts(table.unpack(args, 1, n))
    local dt = dtypeOfOpts(opts) or defaultDTypeValue
    local count = C.prod(shape)
    local vals = table.create(count)
    for i = 1, count do vals[i] = fn(math.random()) end
    return C.fromFlat(shape, vals, dt)
end

function Random.uniform(...)
    local args = table.pack(...)
    if C.isTensor(args[1]) then
        local lo, hi = args[2] or 0, args[3] or 1
        local count = args[1].numel
        local vals = table.create(count)
        for i = 1, count do vals[i] = lo + (hi - lo) * math.random() end
        return C.fromFlat(args[1].shape, vals, args[1].dtype)
    end
    local lo, hi = 0, 1
    local shapeArgs
    if type(args[1]) == "number" and type(args[2]) == "number" then
        lo, hi = args[1], args[2]
        shapeArgs = { table.unpack(args, 3, args.n) }
    else
        shapeArgs = { table.unpack(args, 1, args.n) }
    end
    local shape, opts = parseShapeOpts(table.unpack(shapeArgs, 1, #shapeArgs))
    local count = C.prod(shape)
    local vals = table.create(count)
    for i = 1, count do vals[i] = lo + (hi - lo) * math.random() end
    return C.fromFlat(shape, vals, dtypeOfOpts(opts) or D.Float32)
end
function Random.exponential(...)
    local args = table.pack(...)
    local rate = 1
    local shapeArgs = args
    if C.isTensor(args[1]) then
        rate = args[2] or 1
        local count = args[1].numel
        local vals = table.create(count)
        for i = 1, count do vals[i] = -math.log(math.max(1 - math.random(), 1e-12)) / rate end
        return C.fromFlat(args[1].shape, vals, args[1].dtype)
    end
    if type(args[1]) == "number" and (type(args[2]) == "table" or type(args[2]) == "number" or args[2] == nil) then
        -- exponential(rate, shape...)
        rate = args[1]
        shapeArgs = { table.unpack(args, 2, args.n) }
    end
    local shape, opts = parseShapeOpts(table.unpack(shapeArgs, 1, #shapeArgs))
    local dt = dtypeOfOpts(opts) or D.Float32
    local count = C.prod(shape)
    local vals = table.create(count)
    for i = 1, count do vals[i] = -math.log(math.max(1 - math.random(), 1e-12)) / rate end
    return C.fromFlat(shape, vals, dt)
end
function Random.cauchy(...)
    local args = table.pack(...)
    local median, scale = 0, 1
    local shapeArgs = args
    if type(args[1]) == "number" and type(args[2]) == "number" then
        median, scale = args[1], args[2]
        shapeArgs = { table.unpack(args, 3, args.n) }
    end
    local shape, opts = parseShapeOpts(table.unpack(shapeArgs, 1, #shapeArgs))
    local dt = dtypeOfOpts(opts) or D.Float32
    local count = C.prod(shape)
    local vals = table.create(count)
    for i = 1, count do vals[i] = median + scale * math.tan(math.pi * (math.random() - 0.5)) end
    return C.fromFlat(shape, vals, dt)
end
function Random.geometric(...)
    local args = table.pack(...)
    local p = 0.5
    local shapeArgs = args
    if type(args[1]) == "number" and (type(args[2]) == "table" or type(args[2]) == "number" or args[2] == nil) then
        p = args[1]
        shapeArgs = { table.unpack(args, 2, args.n) }
    end
    local shape, opts = parseShapeOpts(table.unpack(shapeArgs, 1, #shapeArgs))
    local dt = dtypeOfOpts(opts) or D.Float32
    local count = C.prod(shape)
    local vals = table.create(count)
    local denom = math.log(1 - p)
    for i = 1, count do vals[i] = math.floor(math.log(math.max(1 - math.random(), 1e-12)) / denom) end
    return C.fromFlat(shape, vals, dt)
end
function Random.log_normal(...)
    local args = table.pack(...)
    local mean, std = 0, 1
    local shapeArgs = args
    if type(args[1]) == "number" and type(args[2]) == "number" then
        mean, std = args[1], args[2]
        shapeArgs = { table.unpack(args, 3, args.n) }
    end
    local shape, opts = parseShapeOpts(table.unpack(shapeArgs, 1, #shapeArgs))
    local dt = dtypeOfOpts(opts) or D.Float32
    local count = C.prod(shape)
    local vals = table.create(count)
    local i = 1
    while i <= count do
        local u1 = math.max(math.random(), 1e-12)
        local z1 = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * math.random())
        local z2 = math.sqrt(-2 * math.log(u1)) * math.sin(2 * math.pi * math.random())
        vals[i] = math.exp(mean + std * z1)
        if i + 1 <= count then vals[i + 1] = math.exp(mean + std * z2) end
        i += 2
    end
    return C.fromFlat(shape, vals, dt)
end
function Random.random_(input: Tensor, from: number?, to: number?): Tensor
    C.check(input, "random_")
    local lo = from or 0
    local hi = to or 100
    local desc = DTypeDescriptor.Get(input.dtype)
    local count = input.numel
    local vals = table.create(count)
    if desc.isFloatingPoint then
        for i = 1, count do vals[i] = lo + (hi - lo) * math.random() end
    else
        for i = 1, count do vals[i] = math.random(lo, hi - 1) end
    end
    return C.fromFlat(input.shape, vals, input.dtype)
end

-- Helper used by multinomial for 2-D inputs.
function to2DRows(input: Tensor): ({ {number} }, number, number)
    C.check(input, "to2DRows")
    assert(input.ndim == 2, "expected 2-D")
    local m, n = input.shape[1], input.shape[2]
    local vals = C.flatTable(input)
    local rows = {}
    for i = 1, m do
        local r = {}
        for j = 1, n do r[j] = vals[(i - 1) * n + j] end
        rows[i] = r
    end
    return rows, m, n
end

Extra.namespaces.random = Random

--////////////////////////////////////////////////////////////////////
-- root-level PyTorch wrappers (task 174gp)
--
-- PyTorch exposes the tensor methods and the NN functional layer a second
-- time at the torch root (torch.gather, torch.matmul, torch.conv2d, ...).
-- These wrappers give LewaTorch the same static names. They only forward:
-- the Tensor methods and NN.Functional stay the single implementations, so
-- dtype checks, error wording and autograd rules are identical.
--////////////////////////////////////////////////////////////////////

local function rootMethod(name: string)
    static[name] = function(input: Tensor, ...: MethodArg): Tensor
        C.check(input, name)
        -- Task 229: PyTorch's root bincount is (input, weights=None, minlength=0). The Tensor
        -- method is bincount(minlength?, weights?); map the PyTorch order onto it. A number in
        -- the second slot keeps the existing root bincount(input, minlength) shorthand.
        if name == "bincount" then
            local args = table.pack(...)
            if args.n >= 1 and C.isTensor(args[1]) then
                return input[name](input, args[2], args[1], table.unpack(args, 3, args.n))
            elseif args.n >= 2 and args[1] == nil then
                return input[name](input, args[2], nil, table.unpack(args, 3, args.n))
            end
        end
        return input[name](input, ...)
    end
end

for _, name in ipairs({
    "bincount", "bmm", "cdist", "gather", "index_add", "index_select", "masked_fill",
    "masked_select", "mv", "pdist", "repeat_interleave", "scatter_add",
}) do
    rootMethod(name)
end

local rootNN: { [string]: { [string]: (Tensor, ...MethodArg) -> Tensor } }? = nil
local function nnModules()
    if rootNN == nil then
        rootNN = {
            Functional = require(script.Parent.NN.Functional),
            Metrics = require(script.Parent.NN.Metrics),
        }
    end
    return rootNN
end

local function rootFunctional(name: string)
    static[name] = function(input: Tensor, ...: MethodArg): Tensor
        C.check(input, name)
        local fn = nnModules().Functional[name]
        assert(type(fn) == "function", name .. ": NN.Functional." .. name .. " is missing")
        return fn(input, ...)
    end
end

for _, name in ipairs({
    "adaptive_avg_pool1d", "adaptive_max_pool1d", "addmm", "alpha_dropout", "avg_pool1d",
    "bilinear", "binary_cross_entropy_with_logits", "celu",
    "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "cosine_embedding_loss", "cosine_similarity", "ctc_loss", "dot", "dropout", "embedding",
    "feature_alpha_dropout", "group_norm", "hinge_embedding_loss", "kl_div", "kron", "layer_norm",
    "margin_ranking_loss", "matmul", "max_pool1d", "max_pool2d", "max_pool3d", "mm", "outer",
    "pairwise_distance", "poisson_nll_loss", "prelu", "rms_norm", "rrelu", "selu",
    "triplet_margin_loss", "vdot",
}) do
    rootFunctional(name)
end

static.histogram = function(input: Tensor, ...: MethodArg): Tensor
    C.check(input, "histogram")
    return nnModules().Metrics.histogram(input, ...)
end

--////////////////////////////////////////////////////////////////////
-- namespace and root alias wiring
--////////////////////////////////////////////////////////////////////

Extra.namespaces.special = Special
Extra.namespaces.fft = FFT
Extra.namespaces.signal = Signal
Extra.namespaces.linalg = Linalg

-- Root aliases for special functions.
for _, name in ipairs({ "erf", "erfc", "erfinv", "lgamma", "gammaln", "digamma", "psi", "polygamma", "i0", "i1", "sinc", "logit", "expit", "xlogy", "xlog1py", "entr", "ndtr", "ndtri", "erfcx", "log_ndtr", "zeta" }) do
    if Special[name] ~= nil then static[name] = Special[name] end
end

-- Root aliases for FFT functions.
for _, name in ipairs({ "fft", "ifft", "fft2", "ifft2", "fftn", "ifftn", "rfft", "irfft", "rfft2", "irfft2", "rfftn", "irfftn", "hfft", "ihfft", "fftshift", "ifftshift", "fftfreq", "rfftfreq" }) do
    if FFT[name] ~= nil then static[name] = FFT[name] end
end

-- Root aliases for linalg functions.
for name, fn in pairs(Linalg) do
    if type(fn) == "function" then static[name] = fn end
end

-- Root aliases for signal functions.
for name, fn in pairs(Signal) do
    if type(fn) == "function" then static[name] = fn end
end

-- Root aliases for random namespace functions.
for _, name in ipairs({ "manual_seed", "initial_seed", "get_rng_state", "set_rng_state", "randperm", "bernoulli", "multinomial", "normal", "uniform", "exponential", "cauchy", "geometric", "log_normal", "random_" }) do
    if Random[name] ~= nil and static[name] == nil then static[name] = Random[name] end
end

-- Task 800: PyTorch root functions implemented in RootExtra (unique, nonzero,
-- searchsorted, diff, scatter, index_put, meshgrid, block_diag, complex helpers...).
local RootExtra = require(script.Parent.RootExtra)
for name, fn in pairs(RootExtra) do
    if static[name] == nil then static[name] = fn end
end

-- Task 800: distributions / constraints / transforms namespaces.
local Dist = require(script.Parent.Distributions)
Extra.namespaces.distributions = Dist.distributions
Extra.namespaces.constraints = Dist.constraints
Extra.namespaces.transforms = Dist.transforms

return Extra
