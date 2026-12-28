--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Distributions  torch.distributions-compatible probability distributions
--
-- Exposes M.distributions, M.constraints and M.transforms. Parameters may be
-- numbers or Tensors and broadcast against each other (right-aligned). Samples
-- prepend sample_shape dims to the batch shape. Sampling uses math.random, so
-- LewaTorch.setSeed makes draws reproducible.
--////////////////////////////////////////////////////////////////////
local C = require(script.Parent.ExtraCommon)
local Types = C.Types
type Tensor = Types.Tensor
type DType = Types.DType
type Param = Tensor | number | {number}
type DistributionParam = Tensor | number
type SampleShape = number | {number}
type TransformValue = Tensor | number | {number}
type Constraint = {
	event_dim: number,
	check: (self: Constraint, value: TransformValue) -> boolean,
}
type Transform = {
	forward: (self: Transform, x: TransformValue) -> TransformValue,
	inverse: (self: Transform, y: TransformValue) -> TransformValue,
	log_abs_det_jacobian: (self: Transform, x: TransformValue, y: TransformValue) -> TransformValue,
}

local Float32 = C.Enums.DType.Float32
local Float64 = C.Enums.DType.Float64
local Int64 = C.Enums.DType.Int64

local PI = math.pi
local LOG2PI = math.log(2 * PI)

--////////////////////////////////////////////////////////////////////
-- scalar math helpers
--////////////////////////////////////////////////////////////////////

local LANCZOS_C = {
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
}
local function lgammaScalar(x: number): number
    if x < 0.5 then
        local s = math.abs(math.sin(PI * x))
        assert(s > 0, "distribution: lgamma pole at " .. tostring(x))
        return math.log(PI / s) - lgammaScalar(1 - x)
    end
    local z = x - 1
    local a = LANCZOS_C[1]
    for i = 2, #LANCZOS_C do a += LANCZOS_C[i] / (z + i - 1) end
    local t = z + 7.5
    return 0.5 * math.log(2 * PI) + (z + 0.5) * math.log(t) - t + math.log(a)
end

local function digammaScalar(x: number): number
    if x <= 0 and x % 1 == 0 then error("distribution: digamma pole at " .. tostring(x)) end
    if x < 0 then return digammaScalar(1 - x) - PI / math.tan(PI * x) end
    local result = 0
    while x < 8 do
        result -= 1 / x
        x += 1
    end
    local inv = 1 / x
    local inv2 = inv * inv
    result += math.log(x) - 0.5 * inv - inv2 * (1 / 12 - inv2 * (1 / 120 - inv2 * (1 / 252 - inv2 / 240)))
    return result
end

local function erfScalar(x: number): number
    local sign = if x < 0 then -1 else 1
    local ax = math.abs(x)
    if ax >= 6 then return sign end
    local t = 1 / (1 + 0.3275911 * ax)
    local y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * math.exp(-ax * ax)
    return sign * y
end

local function sigmoidScalar(x: number): number
    if x >= 0 then
        local e = math.exp(-x)
        return 1 / (1 + e)
    end
    local e = math.exp(x)
    return e / (1 + e)
end

local function logBetaScalar(a: number, b: number): number
    return lgammaScalar(a) + lgammaScalar(b) - lgammaScalar(a + b)
end

-- Regularized lower incomplete gamma P(a, x).
local function gammaincScalar(a: number, x: number): number
    if x <= 0 then return 0 end
    if x < a + 1 then
        local ap = a
        local sum = 1 / a
        local del = sum
        for _ = 1, 500 do
            ap += 1
            del *= x / ap
            sum += del
            if math.abs(del) < math.abs(sum) * 1e-15 then break end
        end
        return sum * math.exp(-x + a * math.log(x) - lgammaScalar(a))
    end
    local tiny = 1e-300
    local b = x + 1 - a
    local c = 1 / tiny
    local d = 1 / b
    local h = d
    for i = 1, 500 do
        local an = -i * (i - a)
        b += 2
        d = an * d + b
        if math.abs(d) < tiny then d = tiny end
        c = b + an / c
        if math.abs(c) < tiny then c = tiny end
        d = 1 / d
        local del = d * c
        h *= del
        if math.abs(del - 1) < 1e-15 then break end
    end
    return 1 - math.exp(-x + a * math.log(x) - lgammaScalar(a)) * h
end

local function sampleUniformOpen(): number
    local u = math.random()
    while u <= 0 or u >= 1 do
        if u == 0 then u = 1e-12 else u = 1 - 1e-12 end
    end
    return u
end

local function sampleNormalScalar(): number
    local u1 = sampleUniformOpen()
    local u2 = math.random()
    return math.sqrt(-2 * math.log(u1)) * math.cos(2 * PI * u2)
end

-- Marsaglia-Tsang gamma sampler (shape > 0, unit rate).
local function sampleGammaScalar(shape: number): number
    if shape < 1 then
        local u = sampleUniformOpen()
        return sampleGammaScalar(shape + 1) * (u ^ (1 / shape))
    end
    local d = shape - 1 / 3
    local c = 1 / math.sqrt(9 * d)
    while true do
        local x, v
        repeat
            x = sampleNormalScalar()
            v = 1 + c * x
        until v > 0
        v = v * v * v
        local u = sampleUniformOpen()
        if u < 1 - 0.0331 * (x ^ 4) then return d * v end
        if math.log(u) < 0.5 * x * x + d * (1 - v + math.log(v)) then return d * v end
    end
end

local function samplePoissonScalar(rate: number): number
    if rate <= 0 then return 0 end
    if rate < 30 then
        local limit = math.exp(-rate)
        local k = 0
        local p = 1
        repeat
            k += 1
            p *= sampleUniformOpen()
        until p <= limit
        return k - 1
    end
    local v = math.floor(rate + math.sqrt(rate) * sampleNormalScalar() + 0.5)
    if v < 0 then v = 0 end
    return v
end

--////////////////////////////////////////////////////////////////////
-- tensor + broadcasting helpers
--////////////////////////////////////////////////////////////////////

local function validateParam(v: Param, name: string): ()
    if type(v) == "number" then
        assert(v == v, name .. " must not be NaN")
    else
        assert(C.isTensor(v), name .. " must be a number or Tensor")
    end
end

local function batchShapeOf(params: {Param}): {number}
    local shape: {number} = {}
    for i = 1, #params do
        validateParam(params[i], "distribution parameter")
        if C.isTensor(params[i]) then
            shape = C.broadcastShape(shape, params[i].shape)
        end
    end
    return shape
end

local function paramDType(params: {Param}): DType
    for i = 1, #params do
        local p = params[i]
        if C.isTensor(p) and p.dtype == Float64 then return Float64 end
    end
    return Float32
end

local function concatShape(a: {number}, b: {number}): {number}
    local out = table.create(#a + #b)
    for i = 1, #a do out[i] = a[i] end
    for i = 1, #b do out[#a + i] = b[i] end
    return out
end

local function normSampleShape(s: SampleShape?): {number}
    if s == nil then return {} end
    if type(s) == "number" then
        assert(s >= 0 and s % 1 == 0, "sample_shape must contain non-negative integers")
        return { s }
    end
    assert(type(s) == "table", "sample_shape must be a number or a table of numbers")
    local out = table.create(#s)
    for i = 1, #s do
        local v = s[i]
        assert(type(v) == "number" and v >= 0 and v % 1 == 0, "sample_shape must contain non-negative integers")
        out[i] = v
    end
    return out
end

-- Expand a number or Tensor to outShape; returns a flat row-major array.
local function broadcastTo(v: Param, outShape: {number}, outNumel: number): {number}
    if type(v) == "number" then return table.create(outNumel, v) end
    C.check(v, "distribution parameter")
    local shp = v.shape
    local vals = C.flatTable(v)
    local nd = #outShape
    if #shp == 0 then return table.create(outNumel, vals[1]) end
    assert(#shp <= nd, "distribution: shape [" .. table.concat(shp, ",") .. "] cannot broadcast to [" .. table.concat(outShape, ",") .. "]")
    local off = nd - #shp
    for d = 1, #shp do
        local od = outShape[off + d]
        assert(shp[d] == od or shp[d] == 1, "distribution: shape [" .. table.concat(shp, ",") .. "] cannot broadcast to [" .. table.concat(outShape, ",") .. "]")
    end
    if #shp == nd then
        local same = true
        for d = 1, nd do
            if shp[d] ~= outShape[d] then same = false; break end
        end
        if same then return vals end
    end
    local srcStrides = C.stridesOf(shp)
    local dstStrides = C.stridesOf(outShape)
    local out = table.create(outNumel)
    for i = 0, outNumel - 1 do
        local rem = i
        local flat = 0
        for d = 1, nd do
            local c = rem // dstStrides[d]
            rem -= c * dstStrides[d]
            local sd = d - off
            if sd >= 1 and shp[sd] ~= 1 then flat += c * srcStrides[sd] end
        end
        out[i + 1] = vals[flat + 1]
    end
    return out
end

-- Flat index into src (shape srcShape, strides srcStrides) for out flat index.
local function flatOfBroadcast(outFlat0: number, outShape: {number}, outStrides: {number}, srcShape: {number}, srcStrides: {number}): number
    if #srcShape == 0 then return 0 end
    local nd = #outShape
    local off = nd - #srcShape
    local rem = outFlat0
    local flat = 0
    for d = 1, nd do
        local c = rem // outStrides[d]
        rem -= c * outStrides[d]
        local sd = d - off
        if sd >= 1 and srcShape[sd] ~= 1 then flat += c * srcStrides[sd] end
    end
    return flat
end

-- Apply fn(param1, ...) over the broadcast shape of values.
local function applyValues(values: {Param}, fn: (...number) -> number): Tensor | number
    local shape: {number} = {}
    for i = 1, #values do
        validateParam(values[i], "distribution argument")
        if C.isTensor(values[i]) then shape = C.broadcastShape(shape, values[i].shape) end
    end
    local N = C.prod(shape)
    local arrs: {{number}} = {}
    for i = 1, #values do arrs[i] = broadcastTo(values[i], shape, N) end
    local out = table.create(N)
    for i = 1, N do
        local args = table.create(#values)
        for j = 1, #values do args[j] = arrs[j][i] end
        out[i] = fn(table.unpack(args))
    end
    return C.fromFlat(shape, out, paramDType(values))
end

local function elementwiseSample(params: {Param}, sampleShape: SampleShape?, draw: (...number) -> number, outDType: DType?): Tensor
    local bshape = batchShapeOf(params)
    local B = C.prod(bshape)
    local ss = normSampleShape(sampleShape)
    local S = C.prod(ss)
    local shape = concatShape(ss, bshape)
    local arrs: {{number}} = {}
    for i = 1, #params do arrs[i] = broadcastTo(params[i], bshape, B) end
    local out = table.create(S * B)
    local idx = 0
    for _ = 1, S do
        for b = 1, B do
            idx += 1
            local args = table.create(#params)
            for j = 1, #params do args[j] = arrs[j][b] end
            out[idx] = draw(table.unpack(args))
        end
    end
    return C.fromFlat(shape, out, outDType or paramDType(params))
end

local function checkPositive(v: Param, name: string): ()
    validateParam(v, name)
    if type(v) == "number" then
        assert(v > 0, name .. " must be > 0")
    else
        for _, x in ipairs(C.flatTable(v)) do assert(x > 0, name .. " must be > 0") end
    end
end

local function checkNonNegative(v: Param, name: string): ()
    validateParam(v, name)
    if type(v) == "number" then
        assert(v >= 0, name .. " must be >= 0")
    else
        for _, x in ipairs(C.flatTable(v)) do assert(x >= 0, name .. " must be >= 0") end
    end
end

local function checkUnitInterval(v: Param, name: string): ()
    validateParam(v, name)
    if type(v) == "number" then
        assert(v >= 0 and v <= 1, name .. " must be in [0, 1]")
    else
        for _, x in ipairs(C.flatTable(v)) do assert(x >= 0 and x <= 1, name .. " must be in [0, 1]") end
    end
end

local function checkIntegerCount(v: Param, name: string): ()
    validateParam(v, name)
    if type(v) == "number" then
        assert(v >= 0 and v % 1 == 0, name .. " must be a non-negative integer")
    else
        for _, x in ipairs(C.flatTable(v)) do assert(x >= 0 and x % 1 == 0, name .. " must be a non-negative integer") end
    end
end

local function asTensorParam(v: Param, name: string): Tensor | number
    if type(v) == "table" and not C.isTensor(v) then return C.toTensor(v, nil, Float32) end
    return v
end

--////////////////////////////////////////////////////////////////////
-- Distribution base
--////////////////////////////////////////////////////////////////////

local Distribution = {}
Distribution.__index = Distribution
Distribution.has_rsample = false

function Distribution:sample(sample_shape: SampleShape?): Tensor
    error(tostring(self._name or "Distribution") .. ".sample is not implemented", 2)
end
function Distribution:rsample(sample_shape: SampleShape?): Tensor
    if self.has_rsample ~= true then
        error(tostring(self._name or "Distribution") .. " does not implement rsample", 2)
    end
    return self:sample(sample_shape)
end
function Distribution:log_prob(value: Param): Tensor
    error(tostring(self._name or "Distribution") .. ".log_prob is not implemented", 2)
end
function Distribution:entropy()
    error(tostring(self._name or "Distribution") .. ".entropy is not implemented", 2)
end
function Distribution:cdf(value: Param): Tensor
    error(tostring(self._name or "Distribution") .. ".cdf is not implemented", 2)
end
function Distribution:mean()
    error(tostring(self._name or "Distribution") .. ".mean is not implemented", 2)
end
function Distribution:variance()
    error(tostring(self._name or "Distribution") .. ".variance is not implemented", 2)
end
function Distribution:stddev()
    local v = self:variance()
    C.check(v, "stddev")
    local vals = C.flatTable(v)
    for i = 1, #vals do vals[i] = math.sqrt(vals[i]) end
    return C.fromFlat(v.shape, vals, v.dtype)
end
function Distribution:batch_shape(): {number}
    return table.clone(self._batchShape or {})
end
function Distribution:event_shape(): {number}
    return table.clone(self._eventShape or {})
end

--////////////////////////////////////////////////////////////////////
-- Normal
--////////////////////////////////////////////////////////////////////

local Normal = {}
Normal.__index = Normal
Normal.has_rsample = true
setmetatable(Normal, { __index = Distribution, __call = function(_, ...) return Normal.new(...) end })

function Normal.new(loc: Param?, scale: Param?)
    loc = if loc == nil then 0 else loc
    scale = if scale == nil then 1 else scale
    validateParam(loc, "Normal loc")
    validateParam(scale, "Normal scale")
    checkPositive(scale, "Normal scale")
    return setmetatable({
        _name = "Normal", _loc = loc, _scale = scale,
        _batchShape = batchShapeOf({ loc, scale }), _eventShape = {},
    }, Normal)
end

function Normal:sample(sampleShape: SampleShape?): Tensor
    return elementwiseSample({ self._loc, self._scale }, sampleShape, function(loc: number, scale: number)
        return loc + scale * sampleNormalScalar()
    end)
end

function Normal:log_prob(value: Param): Tensor
    return applyValues({ self._loc, self._scale, value }, function(loc: number, scale: number, x: number)
        local z = (x - loc) / scale
        return -0.5 * z * z - math.log(scale) - 0.5 * LOG2PI
    end)
end

function Normal:cdf(value: Param): Tensor
    return applyValues({ self._loc, self._scale, value }, function(loc: number, scale: number, x: number)
        return 0.5 * (1 + erfScalar((x - loc) / (scale * math.sqrt(2))))
    end)
end

function Normal:entropy()
    return applyValues({ self._loc, self._scale }, function(_loc: number, scale: number)
        return 0.5 + 0.5 * LOG2PI + math.log(scale)
    end)
end

function Normal:mean()
    return applyValues({ self._loc, self._scale }, function(loc: number) return loc end)
end

function Normal:variance()
    return applyValues({ self._loc, self._scale }, function(_loc: number, scale: number) return scale * scale end)
end

--////////////////////////////////////////////////////////////////////
-- Uniform
--////////////////////////////////////////////////////////////////////

local Uniform = {}
Uniform.__index = Uniform
Uniform.has_rsample = true
setmetatable(Uniform, { __index = Distribution, __call = function(_, ...) return Uniform.new(...) end })

function Uniform.new(low: Param?, high: Param?)
    low = if low == nil then 0 else low
    high = if high == nil then 1 else high
    validateParam(low, "Uniform low")
    validateParam(high, "Uniform high")
    local bshape = batchShapeOf({ low, high })
    local N = C.prod(bshape)
    local lo = broadcastTo(low, bshape, N)
    local hi = broadcastTo(high, bshape, N)
    for i = 1, N do
        assert(lo[i] == lo[i] and hi[i] == hi[i] and lo[i] ~= math.huge and lo[i] ~= -math.huge and hi[i] ~= math.huge and hi[i] ~= -math.huge,
            "Uniform: low and high must be finite (got low=" .. tostring(lo[i]) .. ", high=" .. tostring(hi[i]) .. ")")
        assert(hi[i] > lo[i], "Uniform: high must be greater than low (got low=" .. tostring(lo[i]) .. ", high=" .. tostring(hi[i]) .. ")")
    end
    return setmetatable({
        _name = "Uniform", _low = low, _high = high,
        _batchShape = bshape, _eventShape = {},
    }, Uniform)
end

function Uniform:sample(sampleShape: SampleShape?): Tensor
    return elementwiseSample({ self._low, self._high }, sampleShape, function(lo: number, hi: number)
        return lo + (hi - lo) * math.random()
    end)
end

function Uniform:log_prob(value: Param): Tensor
    return applyValues({ self._low, self._high, value }, function(lo: number, hi: number, x: number)
        if x < lo or x > hi then return -math.huge end
        return -math.log(hi - lo)
    end)
end

function Uniform:cdf(value: Param): Tensor
    return applyValues({ self._low, self._high, value }, function(lo: number, hi: number, x: number)
        local t = (x - lo) / (hi - lo)
        if t < 0 then return 0 end
        if t > 1 then return 1 end
        return t
    end)
end

function Uniform:entropy()
    return applyValues({ self._low, self._high }, function(lo: number, hi: number)
        return math.log(hi - lo)
    end)
end

function Uniform:mean()
    return applyValues({ self._low, self._high }, function(lo: number, hi: number)
        return 0.5 * (lo + hi)
    end)
end

function Uniform:variance()
    return applyValues({ self._low, self._high }, function(lo: number, hi: number)
        local w = hi - lo
        return w * w / 12
    end)
end

--////////////////////////////////////////////////////////////////////
-- Bernoulli
--////////////////////////////////////////////////////////////////////

local Bernoulli = {}
Bernoulli.__index = Bernoulli
setmetatable(Bernoulli, { __index = Distribution, __call = function(_, ...) return Bernoulli.new(...) end })

function Bernoulli.new(probs: Param)
    local isLogits = false
    if type(probs) == "table" and not C.isTensor(probs) then
        if probs.probs ~= nil or probs.logits ~= nil then
            if probs.logits ~= nil and probs.probs == nil then
                probs = probs.logits
                isLogits = true
            else
                probs = probs.probs
            end
        end
    end
    if probs == nil then probs = 0.5 end
    validateParam(probs, "Bernoulli probs")
    local p
    if isLogits then
        if type(probs) == "number" then
            p = sigmoidScalar(probs)
        else
            C.check(probs, "Bernoulli logits")
            p = C.unary(probs, sigmoidScalar, function(x: number)
                local s = sigmoidScalar(x)
                return s * (1 - s)
            end)
        end
    else
        p = probs
        checkUnitInterval(p, "Bernoulli probs")
    end
    return setmetatable({
        _name = "Bernoulli", _probs = p,
        _batchShape = batchShapeOf({ p }), _eventShape = {},
    }, Bernoulli)
end

function Bernoulli:sample(sampleShape: SampleShape?): Tensor
    return elementwiseSample({ self._probs }, sampleShape, function(p: number)
        return if math.random() < p then 1 else 0
    end)
end

function Bernoulli:log_prob(value: Param): Tensor
    return applyValues({ self._probs, value }, function(p: number, x: number)
        local pc = math.clamp(p, 1e-7, 1 - 1e-7)
        return x * math.log(pc) + (1 - x) * math.log(1 - pc)
    end)
end

function Bernoulli:cdf(value: Param): Tensor
    return applyValues({ self._probs, value }, function(p: number, x: number)
        if x < 0 then return 0 end
        if x < 1 then return 1 - p end
        return 1
    end)
end

function Bernoulli:entropy()
    return applyValues({ self._probs }, function(p: number)
        if p <= 0 or p >= 1 then return 0 end
        return -(p * math.log(p) + (1 - p) * math.log(1 - p))
    end)
end

function Bernoulli:mean()
    return applyValues({ self._probs }, function(p: number) return p end)
end

function Bernoulli:variance()
    return applyValues({ self._probs }, function(p: number) return p * (1 - p) end)
end

--////////////////////////////////////////////////////////////////////
-- Categorical
--////////////////////////////////////////////////////////////////////

local function prepareCategorical(source: Param, isLogits: boolean, name: string)
    source = asTensorParam(source, name)
    assert(C.isTensor(source), name .. ": probs must be a Tensor or table")
    local shp = source.shape
    assert(#shp == 1 or #shp == 2, name .. ": probs must be 1-D [C] or 2-D [B, C]")
    local Cc = shp[#shp]
    assert(Cc >= 1, name .. ": need at least one category")
    local rows = if #shp == 2 then shp[1] else 1
    local src = C.flatTable(source)
    local probs = table.create(rows * Cc)
    local logProbs = table.create(rows * Cc)
    for b = 0, rows - 1 do
        local base = b * Cc
        if isLogits then
            local mx = -math.huge
            for c = 1, Cc do
                local v = src[base + c]
                if v > mx then mx = v end
            end
            local sum = 0
            for c = 1, Cc do
                local e = math.exp(src[base + c] - mx)
                probs[base + c] = e
                sum += e
            end
            local lse = mx + math.log(sum)
            for c = 1, Cc do
                probs[base + c] /= sum
                logProbs[base + c] = src[base + c] - lse
            end
        else
            local sum = 0
            for c = 1, Cc do
                local p = src[base + c]
                assert(p >= 0 and p == p and p ~= math.huge, name .. ": probs must be finite and non-negative")
                sum += p
            end
            assert(sum > 0, name .. ": probs must sum to a positive value")
            for c = 1, Cc do
                local p = src[base + c] / sum
                probs[base + c] = p
                logProbs[base + c] = math.log(math.max(p, 1e-30))
            end
        end
    end
    local dtype = if source.dtype == Float64 then Float64 else Float32
    return {
        shape = shp, categories = Cc, rows = rows, probs = probs, logProbs = logProbs,
        batchShape = if #shp == 2 then { shp[1] } else {},
        dtype = dtype,
        probsTensor = C.fromFlat(shp, probs, dtype),
        logProbsTensor = C.fromFlat(shp, logProbs, dtype),
    }
end

local Categorical = {}
Categorical.__index = Categorical
setmetatable(Categorical, { __index = Distribution, __call = function(_, ...) return Categorical.new(...) end })

function Categorical.new(probsOrLogits: Param, maybeLogits: boolean?)
    if maybeLogits ~= nil and type(maybeLogits) ~= "boolean" then
        error("Categorical: is_logits must be a boolean, got " .. typeof(maybeLogits), 2)
    end
    local source = probsOrLogits
    local isLogits = maybeLogits == true
    if type(source) == "table" and not C.isTensor(source) then
        if source.probs ~= nil or source.logits ~= nil then
            if source.logits ~= nil and source.probs == nil then
                source = source.logits
                isLogits = true
            else
                source = source.probs
            end
        end
    end
    local info = prepareCategorical(source, isLogits, "Categorical")
    return setmetatable({
        _name = "Categorical", _categories = info.categories, _rows = info.rows,
        _probsTensor = info.probsTensor, _logProbsTensor = info.logProbsTensor,
        _probs = info.probs, _batchShape = info.batchShape, _eventShape = {}, _dtype = info.dtype,
    }, Categorical)
end

function Categorical:sample(sampleShape: SampleShape?): Tensor
    local ss = normSampleShape(sampleShape)
    local S = C.prod(ss)
    local rows = self._rows
    local Cc = self._categories
    local probs = self._probs
    local shape = concatShape(ss, self._batchShape)
    local out = table.create(S * rows)
    local idx = 0
    for _ = 1, S do
        for b = 0, rows - 1 do
            local u = math.random()
            local acc = 0
            local chosen = Cc - 1
            local base = b * Cc
            for c = 1, Cc do
                acc += probs[base + c]
                if u < acc then
                    chosen = c - 1
                    break
                end
            end
            idx += 1
            out[idx] = chosen
        end
    end
    return C.fromFlat(shape, out, Int64)
end

function Categorical:log_prob(value: Param): Tensor
    local vvals, vshape
    if type(value) == "number" then
        vvals = { value }
        vshape = {}
    else
        C.check(value, "Categorical.log_prob")
        vvals = C.flatTable(value)
        vshape = value.shape
    end
    local bshape = self._batchShape
    local outShape = C.broadcastShape(vshape, bshape)
    local outStrides = C.stridesOf(outShape)
    local vStrides = C.stridesOf(vshape)
    local bStrides = C.stridesOf(bshape)
    local N = C.prod(outShape)
    local Cc = self._categories
    local logP = C.flatTable(self._logProbsTensor)
    local out = table.create(N)
    for i = 0, N - 1 do
        local cat = vvals[flatOfBroadcast(i, outShape, outStrides, vshape, vStrides) + 1]
        assert(cat == math.floor(cat) and cat >= 0 and cat < Cc,
            "Categorical.log_prob: invalid category index " .. tostring(cat))
        local row = flatOfBroadcast(i, outShape, outStrides, bshape, bStrides)
        out[i + 1] = logP[row * Cc + cat + 1]
    end
    return C.fromFlat(outShape, out, self._dtype)
end

function Categorical:entropy()
    local rows = self._rows
    local Cc = self._categories
    local probs = self._probs
    local logP = C.flatTable(self._logProbsTensor)
    local out = table.create(rows, 0)
    for b = 0, rows - 1 do
        local s = 0
        local base = b * Cc
        for c = 1, Cc do
            local p = probs[base + c]
            if p > 0 then s -= p * logP[base + c] end
        end
        out[b + 1] = s
    end
    return C.fromFlat(self._batchShape, out, self._dtype)
end

--////////////////////////////////////////////////////////////////////
-- Exponential
--////////////////////////////////////////////////////////////////////

local Exponential = {}
Exponential.__index = Exponential
Exponential.has_rsample = true
setmetatable(Exponential, { __index = Distribution, __call = function(_, ...) return Exponential.new(...) end })

function Exponential.new(rate: Param?)
    rate = if rate == nil then 1 else rate
    validateParam(rate, "Exponential rate")
    checkPositive(rate, "Exponential rate")
    return setmetatable({
        _name = "Exponential", _rate = rate,
        _batchShape = batchShapeOf({ rate }), _eventShape = {},
    }, Exponential)
end

function Exponential:sample(sampleShape: SampleShape?): Tensor
    return elementwiseSample({ self._rate }, sampleShape, function(rate: number)
        return -math.log(sampleUniformOpen()) / rate
    end)
end

function Exponential:log_prob(value: Param): Tensor
    return applyValues({ self._rate, value }, function(rate: number, x: number)
        if x < 0 then return -math.huge end
        return math.log(rate) - rate * x
    end)
end

function Exponential:cdf(value: Param): Tensor
    return applyValues({ self._rate, value }, function(rate: number, x: number)
        if x <= 0 then return 0 end
        return 1 - math.exp(-rate * x)
    end)
end

function Exponential:entropy()
    return applyValues({ self._rate }, function(rate: number)
        return 1 - math.log(rate)
    end)
end

function Exponential:mean()
    return applyValues({ self._rate }, function(rate: number) return 1 / rate end)
end

function Exponential:variance()
    return applyValues({ self._rate }, function(rate: number) return 1 / (rate * rate) end)
end

--////////////////////////////////////////////////////////////////////
-- Laplace
--////////////////////////////////////////////////////////////////////

local Laplace = {}
Laplace.__index = Laplace
Laplace.has_rsample = true
setmetatable(Laplace, { __index = Distribution, __call = function(_, ...) return Laplace.new(...) end })

function Laplace.new(loc: Param?, scale: Param?)
    loc = if loc == nil then 0 else loc
    scale = if scale == nil then 1 else scale
    validateParam(loc, "Laplace loc")
    validateParam(scale, "Laplace scale")
    checkPositive(scale, "Laplace scale")
    return setmetatable({
        _name = "Laplace", _loc = loc, _scale = scale,
        _batchShape = batchShapeOf({ loc, scale }), _eventShape = {},
    }, Laplace)
end

function Laplace:sample(sampleShape: SampleShape?): Tensor
    return elementwiseSample({ self._loc, self._scale }, sampleShape, function(loc: number, scale: number)
        local u = sampleUniformOpen()
        if u < 0.5 then return loc + scale * math.log(2 * u) end
        return loc - scale * math.log(2 * (1 - u))
    end)
end

function Laplace:log_prob(value: Param): Tensor
    return applyValues({ self._loc, self._scale, value }, function(loc: number, scale: number, x: number)
        return -math.log(2 * scale) - math.abs(x - loc) / scale
    end)
end

function Laplace:cdf(value: Param): Tensor
    return applyValues({ self._loc, self._scale, value }, function(loc: number, scale: number, x: number)
        local z = (x - loc) / scale
        if z < 0 then return 0.5 * math.exp(z) end
        return 1 - 0.5 * math.exp(-z)
    end)
end

function Laplace:entropy()
    return applyValues({ self._loc, self._scale }, function(_loc: number, scale: number)
        return 1 + math.log(2 * scale)
    end)
end

function Laplace:mean()
    return applyValues({ self._loc, self._scale }, function(loc: number) return loc end)
end

function Laplace:variance()
    return applyValues({ self._loc, self._scale }, function(_loc: number, scale: number)
        return 2 * scale * scale
    end)
end

--////////////////////////////////////////////////////////////////////
-- Cauchy
--////////////////////////////////////////////////////////////////////

local Cauchy = {}
Cauchy.__index = Cauchy
Cauchy.has_rsample = true
setmetatable(Cauchy, { __index = Distribution, __call = function(_, ...) return Cauchy.new(...) end })

function Cauchy.new(loc: Param?, scale: Param?)
    loc = if loc == nil then 0 else loc
    scale = if scale == nil then 1 else scale
    validateParam(loc, "Cauchy loc")
    validateParam(scale, "Cauchy scale")
    checkPositive(scale, "Cauchy scale")
    return setmetatable({
        _name = "Cauchy", _loc = loc, _scale = scale,
        _batchShape = batchShapeOf({ loc, scale }), _eventShape = {},
    }, Cauchy)
end

function Cauchy:sample(sampleShape: SampleShape?): Tensor
    return elementwiseSample({ self._loc, self._scale }, sampleShape, function(loc: number, scale: number)
        local u = sampleUniformOpen()
        return loc + scale * math.tan(PI * (u - 0.5))
    end)
end

function Cauchy:log_prob(value: Param): Tensor
    return applyValues({ self._loc, self._scale, value }, function(loc: number, scale: number, x: number)
        local z = (x - loc) / scale
        return -math.log(PI) - math.log(scale) - math.log(1 + z * z)
    end)
end

function Cauchy:cdf(value: Param): Tensor
    return applyValues({ self._loc, self._scale, value }, function(loc: number, scale: number, x: number)
        return 0.5 + math.atan((x - loc) / scale) / PI
    end)
end

function Cauchy:entropy()
    return applyValues({ self._loc, self._scale }, function(_loc: number, scale: number)
        return math.log(4 * PI * scale)
    end)
end

--////////////////////////////////////////////////////////////////////
-- Beta
--////////////////////////////////////////////////////////////////////

local Beta = {}
Beta.__index = Beta
Beta.has_rsample = true
setmetatable(Beta, { __index = Distribution, __call = function(_, ...) return Beta.new(...) end })

function Beta.new(concentration1: Param, concentration0: Param)
    validateParam(concentration1, "Beta concentration1")
    validateParam(concentration0, "Beta concentration0")
    checkPositive(concentration1, "Beta concentration1")
    checkPositive(concentration0, "Beta concentration0")
    return setmetatable({
        _name = "Beta", _c1 = concentration1, _c0 = concentration0,
        _batchShape = batchShapeOf({ concentration1, concentration0 }), _eventShape = {},
    }, Beta)
end

function Beta:sample(sampleShape: SampleShape?): Tensor
    return elementwiseSample({ self._c1, self._c0 }, sampleShape, function(a: number, b: number)
        local g1 = sampleGammaScalar(a)
        local g2 = sampleGammaScalar(b)
        local s = g1 + g2
        if s <= 0 then return 0.5 end
        return g1 / s
    end)
end

function Beta:log_prob(value: Param): Tensor
    return applyValues({ self._c1, self._c0, value }, function(a: number, b: number, x: number)
        if x < 0 or x > 1 then return -math.huge end
        local logB = logBetaScalar(a, b)
        if x == 0 then
            if a < 1 then return math.huge elseif a == 1 then return -logB else return -math.huge end
        end
        if x == 1 then
            if b < 1 then return math.huge elseif b == 1 then return -logB else return -math.huge end
        end
        return (a - 1) * math.log(x) + (b - 1) * math.log(1 - x) - logB
    end)
end

function Beta:entropy()
    return applyValues({ self._c1, self._c0 }, function(a: number, b: number)
        return logBetaScalar(a, b) - (a - 1) * digammaScalar(a) - (b - 1) * digammaScalar(b)
            + (a + b - 2) * digammaScalar(a + b)
    end)
end

function Beta:mean()
    return applyValues({ self._c1, self._c0 }, function(a: number, b: number)
        return a / (a + b)
    end)
end

function Beta:variance()
    return applyValues({ self._c1, self._c0 }, function(a: number, b: number)
        local s = a + b
        return a * b / (s * s * (s + 1))
    end)
end

--////////////////////////////////////////////////////////////////////
-- Gamma
--////////////////////////////////////////////////////////////////////

local Gamma = {}
Gamma.__index = Gamma
Gamma.has_rsample = true
setmetatable(Gamma, { __index = Distribution, __call = function(_, ...) return Gamma.new(...) end })

function Gamma.new(concentration: Param, rate: Param?)
    rate = if rate == nil then 1 else rate
    validateParam(concentration, "Gamma concentration")
    validateParam(rate, "Gamma rate")
    checkPositive(concentration, "Gamma concentration")
    checkPositive(rate, "Gamma rate")
    return setmetatable({
        _name = "Gamma", _concentration = concentration, _rate = rate,
        _batchShape = batchShapeOf({ concentration, rate }), _eventShape = {},
    }, Gamma)
end

function Gamma:sample(sampleShape: SampleShape?): Tensor
    return elementwiseSample({ self._concentration, self._rate }, sampleShape, function(shape: number, rate: number)
        return sampleGammaScalar(shape) / rate
    end)
end

function Gamma:log_prob(value: Param): Tensor
    return applyValues({ self._concentration, self._rate, value }, function(shape: number, rate: number, x: number)
        if x < 0 then return -math.huge end
        if x == 0 then
            if shape < 1 then return math.huge elseif shape == 1 then return math.log(rate) else return -math.huge end
        end
        return (shape - 1) * math.log(x) - rate * x - lgammaScalar(shape) - shape * math.log(rate)
    end)
end

function Gamma:cdf(value: Param): Tensor
    return applyValues({ self._concentration, self._rate, value }, function(shape: number, rate: number, x: number)
        if x <= 0 then return 0 end
        return gammaincScalar(shape, rate * x)
    end)
end

function Gamma:entropy()
    return applyValues({ self._concentration, self._rate }, function(shape: number, rate: number)
        return shape - math.log(rate) + lgammaScalar(shape) + (1 - shape) * digammaScalar(shape)
    end)
end

function Gamma:mean()
    return applyValues({ self._concentration, self._rate }, function(shape: number, rate: number)
        return shape / rate
    end)
end

function Gamma:variance()
    return applyValues({ self._concentration, self._rate }, function(shape: number, rate: number)
        return shape / (rate * rate)
    end)
end

--////////////////////////////////////////////////////////////////////
-- Chi2  (Gamma(df / 2, rate = 1 / 2))
--////////////////////////////////////////////////////////////////////

local Chi2 = {}
Chi2.__index = Chi2
Chi2.has_rsample = true
setmetatable(Chi2, { __index = Distribution, __call = function(_, ...) return Chi2.new(...) end })

function Chi2.new(df: Param)
    validateParam(df, "Chi2 df")
    checkPositive(df, "Chi2 df")
    local half
    if type(df) == "number" then
        half = df / 2
    else
        C.check(df, "Chi2 df")
        half = C.unary(df, function(x: number) return x / 2 end, function() return 0.5 end)
    end
    local g = Gamma.new(half, 0.5)
    return setmetatable({
        _name = "Chi2", _gamma = g, _df = df,
        _batchShape = g._batchShape, _eventShape = {},
    }, Chi2)
end

function Chi2:sample(sampleShape: SampleShape?): Tensor return self._gamma:sample(sampleShape) end
function Chi2:log_prob(value: Param): Tensor return self._gamma:log_prob(value) end
function Chi2:cdf(value: Param): Tensor return self._gamma:cdf(value) end
function Chi2:entropy() return self._gamma:entropy() end
function Chi2:mean() return self._gamma:mean() end
function Chi2:variance() return self._gamma:variance() end

--////////////////////////////////////////////////////////////////////
-- StudentT
--////////////////////////////////////////////////////////////////////

local StudentT = {}
StudentT.__index = StudentT
StudentT.has_rsample = true
setmetatable(StudentT, { __index = Distribution, __call = function(_, ...) return StudentT.new(...) end })

function StudentT.new(df: Param)
    validateParam(df, "StudentT df")
    checkPositive(df, "StudentT df")
    return setmetatable({
        _name = "StudentT", _df = df,
        _batchShape = batchShapeOf({ df }), _eventShape = {},
    }, StudentT)
end

function StudentT:sample(sampleShape: SampleShape?): Tensor
    return elementwiseSample({ self._df }, sampleShape, function(df: number)
        local z = sampleNormalScalar()
        local g = sampleGammaScalar(df / 2)
        local denom = math.sqrt(2 * g / df)
        if denom == 0 then return z * 1e30 end
        return z / denom
    end)
end

function StudentT:log_prob(value: Param): Tensor
    return applyValues({ self._df, value }, function(df: number, x: number)
        return lgammaScalar((df + 1) / 2) - lgammaScalar(df / 2) - 0.5 * math.log(df * PI)
            - ((df + 1) / 2) * math.log(1 + x * x / df)
    end)
end

function StudentT:entropy()
    return applyValues({ self._df }, function(df: number)
        return ((df + 1) / 2) * (digammaScalar((df + 1) / 2) - digammaScalar(df / 2))
            + 0.5 * math.log(df * PI) + lgammaScalar(df / 2) - lgammaScalar((df + 1) / 2)
    end)
end

function StudentT:mean()
    return applyValues({ self._df }, function(df: number)
        if df > 1 then return 0 end
        return 0 / 0
    end)
end

function StudentT:variance()
    return applyValues({ self._df }, function(df: number)
        if df > 2 then return df / (df - 2) end
        if df > 1 then return math.huge end
        return 0 / 0
    end)
end

--////////////////////////////////////////////////////////////////////
-- Poisson
--////////////////////////////////////////////////////////////////////

local Poisson = {}
Poisson.__index = Poisson
setmetatable(Poisson, { __index = Distribution, __call = function(_, ...) return Poisson.new(...) end })

function Poisson.new(rate: Param)
    validateParam(rate, "Poisson rate")
    checkNonNegative(rate, "Poisson rate")
    return setmetatable({
        _name = "Poisson", _rate = rate,
        _batchShape = batchShapeOf({ rate }), _eventShape = {},
    }, Poisson)
end

function Poisson:sample(sampleShape: SampleShape?): Tensor
    return elementwiseSample({ self._rate }, sampleShape, function(rate: number)
        return samplePoissonScalar(rate)
    end)
end

function Poisson:log_prob(value: Param): Tensor
    return applyValues({ self._rate, value }, function(rate: number, x: number)
        if x < 0 then return -math.huge end
        if rate == 0 then return if x == 0 then 0 else -math.huge end
        return x * math.log(rate) - rate - lgammaScalar(x + 1)
    end)
end

function Poisson:mean()
    return applyValues({ self._rate }, function(rate: number) return rate end)
end

function Poisson:variance()
    return applyValues({ self._rate }, function(rate: number) return rate end)
end

--////////////////////////////////////////////////////////////////////
-- Multinomial
--////////////////////////////////////////////////////////////////////

local Multinomial = {}
Multinomial.__index = Multinomial
setmetatable(Multinomial, { __index = Distribution, __call = function(_, ...) return Multinomial.new(...) end })

function Multinomial.new(total_count: Param, probsOrLogits: Param)
    local source = probsOrLogits
    local isLogits = false
    if type(total_count) == "table" and not C.isTensor(total_count) and total_count.total_count ~= nil then
        source = total_count.probs
        if source == nil then
            source = total_count.logits
            isLogits = true
        end
        total_count = total_count.total_count
    end
    if source == nil then error("Multinomial: probs or logits required") end
    if type(source) == "table" and not C.isTensor(source) and (source.probs ~= nil or source.logits ~= nil) then
        if source.probs ~= nil then
            source = source.probs
        else
            source = source.logits
            isLogits = true
        end
    end
    checkIntegerCount(total_count, "Multinomial total_count")
    local info = prepareCategorical(source, isLogits, "Multinomial")
    local tcShape = if C.isTensor(total_count) then total_count.shape else {}
    local outBatch = C.broadcastShape(info.batchShape, tcShape)
    local self = setmetatable({
        _name = "Multinomial", _totalCount = total_count, _categories = info.categories, _rows = info.rows,
        _probsTensor = info.probsTensor, _logProbsTensor = info.logProbsTensor, _probs = info.probs,
        _probBatch = info.batchShape, _batchShape = outBatch, _eventShape = { info.categories }, _dtype = info.dtype,
    }, Multinomial)
    -- Validate total_count broadcasts with the probability batch shape now.
    local N = C.prod(outBatch)
    broadcastTo(total_count, outBatch, N)
    return self
end

function Multinomial:sample(sampleShape: SampleShape?): Tensor
    local ss = normSampleShape(sampleShape)
    local S = C.prod(ss)
    local outBatch = self._batchShape
    local B = C.prod(outBatch)
    local Cc = self._categories
    local shape = concatShape(concatShape(ss, outBatch), { Cc })
    local counts = broadcastTo(self._totalCount, outBatch, B)
    local probBatch = self._probBatch
    local probStrides = C.stridesOf(probBatch)
    local outStrides = C.stridesOf(outBatch)
    local probs = self._probs
    local out = table.create(S * B * Cc, 0)
    local base = 0
    for _ = 1, S do
        for b = 0, B - 1 do
            local row = flatOfBroadcast(b, outBatch, outStrides, probBatch, probStrides)
            local n = math.floor(counts[b + 1] + 0.5)
            local pbase = row * Cc
            for _ = 1, n do
                local u = math.random()
                local acc = 0
                local chosen = Cc - 1
                for c = 1, Cc do
                    acc += probs[pbase + c]
                    if u < acc then
                        chosen = c - 1
                        break
                    end
                end
                out[base + chosen + 1] += 1
            end
            base += Cc
        end
    end
    return C.fromFlat(shape, out, self._dtype)
end

function Multinomial:log_prob(value: Param): Tensor
    C.check(value, "Multinomial.log_prob")
    local shp = value.shape
    assert(#shp >= 1 and shp[#shp] == self._categories,
        "Multinomial.log_prob: last dim must have " .. tostring(self._categories) .. " categories")
    local leading = table.create(#shp - 1)
    for i = 1, #shp - 1 do leading[i] = shp[i] end
    local tcShape = if C.isTensor(self._totalCount) then self._totalCount.shape else {}
    local outShape = C.broadcastShape(C.broadcastShape(leading, tcShape), self._probBatch)
    local N = C.prod(outShape)
    local vals = C.flatTable(value)
    local Cc = self._categories
    local logP = C.flatTable(self._logProbsTensor)
    local outStrides = C.stridesOf(outShape)
    local leadStrides = C.stridesOf(leading)
    local probBatch = self._probBatch
    local probStrides = C.stridesOf(probBatch)
    local nArr = broadcastTo(self._totalCount, outShape, N)
    local dtype = if self._dtype == Float64 or paramDType({ self._totalCount }) == Float64 then Float64 else Float32
    local out = table.create(N)
    for i = 0, N - 1 do
        local row = flatOfBroadcast(i, outShape, outStrides, probBatch, probStrides)
        local lead = flatOfBroadcast(i, outShape, outStrides, leading, leadStrides)
        local vbase = lead * Cc
        local pbase = row * Cc
        local sumx = 0
        local term = 0
        for c = 1, Cc do
            local x = vals[vbase + c]
            assert(x >= 0, "Multinomial.log_prob: counts must be non-negative")
            sumx += x
            term += x * logP[pbase + c] - lgammaScalar(x + 1)
        end
        local n = nArr[i + 1]
        assert(sumx <= n + 1e-4, "Multinomial.log_prob: counts sum exceeds total_count")
        out[i + 1] = lgammaScalar(n + 1) - lgammaScalar(n - sumx + 1) + term
    end
    return C.fromFlat(outShape, out, dtype)
end

local function multinomialMoment(self: Distribution, kind: string): Tensor | number
    local outBatch = self._batchShape
    local B = C.prod(outBatch)
    local Cc = self._categories
    local shape = concatShape(outBatch, { Cc })
    local counts = broadcastTo(self._totalCount, outBatch, B)
    local probBatch = self._probBatch
    local probStrides = C.stridesOf(probBatch)
    local outStrides = C.stridesOf(outBatch)
    local probs = self._probs
    local out = table.create(B * Cc)
    for b = 0, B - 1 do
        local row = flatOfBroadcast(b, outBatch, outStrides, probBatch, probStrides)
        local n = counts[b + 1]
        for c = 1, Cc do
            local p = probs[row * Cc + c]
            if kind == "mean" then
                out[b * Cc + c] = n * p
            else
                out[b * Cc + c] = n * p * (1 - p)
            end
        end
    end
    return C.fromFlat(shape, out, paramDType({ self._totalCount }))
end

function Multinomial:mean() return multinomialMoment(self, "mean") end
function Multinomial:variance() return multinomialMoment(self, "var") end

--////////////////////////////////////////////////////////////////////
-- MultivariateNormal
--////////////////////////////////////////////////////////////////////

local function choleskyLower(mat: {number}, n: number): {number}?
    local L = table.create(n * n, 0)
    for i = 0, n - 1 do
        for j = 0, i do
            local sum = mat[i * n + j + 1]
            for k = 0, j - 1 do
                sum -= L[i * n + k + 1] * L[j * n + k + 1]
            end
            if i == j then
                if not (sum > 0) then return nil end
                L[i * n + j + 1] = math.sqrt(sum)
            else
                L[i * n + j + 1] = sum / L[j * n + j + 1]
            end
        end
    end
    return L
end

local function solveLower(L: {number}, n: number, b: {number}): {number}
    local y = table.create(n)
    for i = 0, n - 1 do
        local sum = b[i + 1]
        for k = 0, i - 1 do sum -= L[i * n + k + 1] * y[k + 1] end
        y[i + 1] = sum / L[i * n + i + 1]
    end
    return y
end

local function invertMatrix(A: {number}, n: number): {number}?
    local aug = table.create(n * 2 * n, 0)
    for i = 0, n - 1 do
        for j = 0, n - 1 do
            aug[i * 2 * n + j + 1] = A[i * n + j + 1]
            aug[i * 2 * n + n + j + 1] = if i == j then 1 else 0
        end
    end
    for col = 0, n - 1 do
        local pivot = col
        local best = math.abs(aug[col * 2 * n + col + 1])
        for r = col + 1, n - 1 do
            local v = math.abs(aug[r * 2 * n + col + 1])
            if v > best then best = v; pivot = r end
        end
        if best < 1e-14 then return nil end
        if pivot ~= col then
            for j = 0, 2 * n - 1 do
                local a = col * 2 * n + j + 1
                local b = pivot * 2 * n + j + 1
                aug[a], aug[b] = aug[b], aug[a]
            end
        end
        local pv = aug[col * 2 * n + col + 1]
        for j = 0, 2 * n - 1 do aug[col * 2 * n + j + 1] /= pv end
        for r = 0, n - 1 do
            if r ~= col then
                local factor = aug[r * 2 * n + col + 1]
                if factor ~= 0 then
                    for j = 0, 2 * n - 1 do
                        aug[r * 2 * n + j + 1] -= factor * aug[col * 2 * n + j + 1]
                    end
                end
            end
        end
    end
    local inv = table.create(n * n)
    for i = 0, n - 1 do
        for j = 0, n - 1 do inv[i * n + j + 1] = aug[i * 2 * n + n + j + 1] end
    end
    return inv
end

local MultivariateNormal = {}
MultivariateNormal.__index = MultivariateNormal
MultivariateNormal.has_rsample = true
setmetatable(MultivariateNormal, { __index = Distribution, __call = function(_, ...) return MultivariateNormal.new(...) end })

function MultivariateNormal.new(loc: Param, a2: Param?, a3: Param?, a4: Param?)
    local cov, prec, tril = nil, nil, nil
    if type(a2) == "table" and not C.isTensor(a2) and a2.shape == nil then
        if a2.covariance_matrix ~= nil or a2.precision_matrix ~= nil or a2.scale_tril ~= nil then
            cov, prec, tril = a2.covariance_matrix, a2.precision_matrix, a2.scale_tril
        else
            cov = a2
        end
    else
        cov, prec, tril = a2, a3, a4
    end
    loc = asTensorParam(loc, "MultivariateNormal loc")
    assert(C.isTensor(loc), "MultivariateNormal: loc must be a 1-D Tensor or table")
    assert(#loc.shape == 1 and loc.shape[1] >= 1, "MultivariateNormal: loc must be 1-D")
    local D = loc.shape[1]
    local dtype = if loc.dtype == Float64 then Float64 else Float32
    local locFlat = C.flatTable(loc)
    local given = 0
    for _, v in ipairs({ cov, prec, tril }) do
        if v ~= nil then given += 1 end
    end
    assert(given <= 1, "MultivariateNormal: pass only one of covariance_matrix, precision_matrix, scale_tril")
    local Sigma
    if cov ~= nil then
        cov = asTensorParam(cov, "MultivariateNormal covariance_matrix")
        assert(C.isTensor(cov) and #cov.shape == 2 and cov.shape[1] == D and cov.shape[2] == D,
            "MultivariateNormal: covariance_matrix must be [D, D]")
        if cov.dtype == Float64 then dtype = Float64 end
        Sigma = C.flatTable(cov)
    elseif prec ~= nil then
        prec = asTensorParam(prec, "MultivariateNormal precision_matrix")
        assert(C.isTensor(prec) and #prec.shape == 2 and prec.shape[1] == D and prec.shape[2] == D,
            "MultivariateNormal: precision_matrix must be [D, D]")
        if prec.dtype == Float64 then dtype = Float64 end
        Sigma = invertMatrix(C.flatTable(prec), D)
        assert(Sigma ~= nil, "MultivariateNormal: precision_matrix is singular")
    elseif tril ~= nil then
        tril = asTensorParam(tril, "MultivariateNormal scale_tril")
        assert(C.isTensor(tril) and #tril.shape == 2 and tril.shape[1] == D and tril.shape[2] == D,
            "MultivariateNormal: scale_tril must be [D, D]")
        if tril.dtype == Float64 then dtype = Float64 end
        local t = C.flatTable(tril)
        for i = 1, D do
            for j = i + 1, D do
                assert(math.abs(t[(i - 1) * D + j]) <= 1e-6, "MultivariateNormal: scale_tril must be lower triangular")
            end
            assert(t[(i - 1) * D + i] > 0, "MultivariateNormal: scale_tril needs a positive diagonal")
        end
        Sigma = table.create(D * D, 0)
        for i = 0, D - 1 do
            for j = 0, D - 1 do
                local s = 0
                for k = 0, math.min(i, j) do
                    s += t[i * D + k + 1] * t[j * D + k + 1]
                end
                Sigma[i * D + j + 1] = s
            end
        end
    else
        Sigma = table.create(D * D, 0)
        for i = 0, D - 1 do Sigma[i * D + i + 1] = 1 end
    end
    for i = 0, D - 1 do
        for j = i + 1, D - 1 do
            local a = Sigma[i * D + j + 1]
            local b = Sigma[j * D + i + 1]
            assert(math.abs(a - b) <= 1e-4 * (1 + math.max(math.abs(a), math.abs(b))),
                "MultivariateNormal: covariance matrix must be symmetric")
        end
    end
    local L = choleskyLower(Sigma, D)
    assert(L ~= nil, "MultivariateNormal: covariance matrix is not positive definite")
    local logDetL = 0
    for i = 0, D - 1 do logDetL += math.log(L[i * D + i + 1]) end
    Sigma = Sigma :: {number}
    return setmetatable({
        _name = "MultivariateNormal", _D = D, _loc = loc, _locFlat = locFlat, _L = L :: {number},
        _logDetL = logDetL, _batchShape = {}, _eventShape = { D }, _dtype = dtype,
    }, MultivariateNormal)
end

function MultivariateNormal:sample(sampleShape: SampleShape?): Tensor
    local ss = normSampleShape(sampleShape)
    local S = C.prod(ss)
    local D = self._D
    local L = self._L
    local loc = self._locFlat
    local shape = concatShape(ss, { D })
    local out = table.create(S * D)
    local z = table.create(D)
    local base = 0
    for _ = 1, S do
        for i = 1, D do z[i] = sampleNormalScalar() end
        for i = 1, D do
            local v = loc[i]
            local row = (i - 1) * D
            for k = 1, i do v += L[row + k] * z[k] end
            out[base + i] = v
        end
        base += D
    end
    return C.fromFlat(shape, out, self._dtype)
end

function MultivariateNormal:log_prob(value: Param): Tensor
    C.check(value, "MultivariateNormal.log_prob")
    local D = self._D
    local shp = value.shape
    assert(#shp >= 1 and shp[#shp] == D, "MultivariateNormal.log_prob: last dim must be " .. D)
    local lead = table.create(#shp - 1)
    for i = 1, #shp - 1 do lead[i] = shp[i] end
    local M = C.prod(lead)
    local vals = C.flatTable(value)
    local loc = self._locFlat
    local L = self._L
    local out = table.create(M)
    local diff = table.create(D)
    for row = 0, M - 1 do
        local base = row * D
        for i = 1, D do diff[i] = vals[base + i] - loc[i] end
        local y = solveLower(L, D, diff)
        local quad = 0
        for i = 1, D do quad += y[i] * y[i] end
        out[row + 1] = -0.5 * (D * LOG2PI + 2 * self._logDetL + quad)
    end
    return C.fromFlat(lead, out, self._dtype)
end

function MultivariateNormal:entropy()
    local D = self._D
    return C.fromFlat({}, { 0.5 * D * (1 + LOG2PI) + self._logDetL }, self._dtype)
end

function MultivariateNormal:mean()
    return self._loc:clone()
end

function MultivariateNormal:variance()
    local D = self._D
    local L = self._L
    local out = table.create(D)
    for i = 0, D - 1 do
        local s = 0
        for k = 0, i do s += L[i * D + k + 1] * L[i * D + k + 1] end
        out[i + 1] = s
    end
    return C.fromFlat({ D }, out, self._dtype)
end

--////////////////////////////////////////////////////////////////////
-- Dirichlet
--////////////////////////////////////////////////////////////////////

local Dirichlet = {}
Dirichlet.__index = Dirichlet
Dirichlet.has_rsample = true
setmetatable(Dirichlet, { __index = Distribution, __call = function(_, ...) return Dirichlet.new(...) end })

function Dirichlet.new(concentration: Param)
    concentration = asTensorParam(concentration, "Dirichlet concentration")
    assert(C.isTensor(concentration), "Dirichlet: concentration must be a 1-D or 2-D Tensor or table")
    local shp = concentration.shape
    assert(#shp == 1 or #shp == 2, "Dirichlet: concentration must be 1-D [K] or 2-D [B, K]")
    validateParam(concentration, "Dirichlet concentration")
    checkPositive(concentration, "Dirichlet concentration")
    local K = shp[#shp]
    local lead = table.create(#shp - 1)
    for i = 1, #shp - 1 do lead[i] = shp[i] end
    local rows = C.prod(lead)
    local vals = C.flatTable(concentration)
    local a0 = table.create(rows, 0)
    for r = 0, rows - 1 do
        local s = 0
        for k = 1, K do s += vals[r * K + k] end
        a0[r + 1] = s
    end
    local dtype = if concentration.dtype == Float64 then Float64 else Float32
    return setmetatable({
        _name = "Dirichlet", _concentration = concentration, _conc = vals, _lead = lead,
        _K = K, _rows = rows, _a0 = a0, _batchShape = lead, _eventShape = { K }, _dtype = dtype,
    }, Dirichlet)
end

function Dirichlet:sample(sampleShape: SampleShape?): Tensor
    local ss = normSampleShape(sampleShape)
    local S = C.prod(ss)
    local K = self._K
    local rows = self._rows
    local conc = self._conc
    local shape = concatShape(concatShape(ss, self._lead), { K })
    local out = table.create(S * rows * K)
    local idx = 0
    local gs = table.create(K)
    for _ = 1, S do
        for r = 0, rows - 1 do
            local base = r * K
            local total = 0
            for k = 1, K do
                local g = sampleGammaScalar(conc[base + k])
                gs[k] = g
                total += g
            end
            for k = 1, K do
                idx += 1
                out[idx] = if total > 0 then gs[k] / total else 1 / K
            end
        end
    end
    return C.fromFlat(shape, out, self._dtype)
end

function Dirichlet:log_prob(value: Param): Tensor
    C.check(value, "Dirichlet.log_prob")
    local K = self._K
    local shp = value.shape
    assert(#shp >= 1 and shp[#shp] == K, "Dirichlet.log_prob: last dim must be " .. K)
    local valLead = table.create(#shp - 1)
    for i = 1, #shp - 1 do valLead[i] = shp[i] end
    local lead = self._lead
    local outShape = C.broadcastShape(valLead, lead)
    local N = C.prod(outShape)
    local outStrides = C.stridesOf(outShape)
    local valStrides = C.stridesOf(valLead)
    local leadStrides = C.stridesOf(lead)
    local vals = C.flatTable(value)
    local conc = self._conc
    local a0 = self._a0
    local out = table.create(N)
    for i = 0, N - 1 do
        local vRow = flatOfBroadcast(i, outShape, outStrides, valLead, valStrides)
        local cRow = flatOfBroadcast(i, outShape, outStrides, lead, leadStrides)
        local vbase = vRow * K
        local cbase = cRow * K
        local lp = lgammaScalar(a0[cRow + 1])
        for k = 1, K do
            local a = conc[cbase + k]
            local x = vals[vbase + k]
            if x < 0 then
                lp = -math.huge
                break
            elseif x == 0 then
                if a < 1 then lp = math.huge elseif a > 1 then lp = -math.huge end
                if lp == math.huge or lp == -math.huge then break end
            else
                lp += (a - 1) * math.log(x) - lgammaScalar(a)
            end
        end
        out[i + 1] = lp
    end
    return C.fromFlat(outShape, out, self._dtype)
end

function Dirichlet:entropy()
    local K = self._K
    local rows = self._rows
    local conc = self._conc
    local a0 = self._a0
    local out = table.create(rows)
    for r = 0, rows - 1 do
        local base = r * K
        local s = lgammaScalar(a0[r + 1]) + (a0[r + 1] - K) * digammaScalar(a0[r + 1])
        for k = 1, K do
            local a = conc[base + k]
            s -= lgammaScalar(a) + (a - 1) * digammaScalar(a)
        end
        out[r + 1] = s
    end
    return C.fromFlat(self._lead, out, self._dtype)
end

local function dirichletMoment(self: Distribution, kind: string): Tensor | number
    local K = self._K
    local rows = self._rows
    local conc = self._conc
    local a0 = self._a0
    local shape = concatShape(self._lead, { K })
    local out = table.create(rows * K)
    for r = 0, rows - 1 do
        local base = r * K
        local total = a0[r + 1]
        for k = 1, K do
            local a = conc[base + k]
            if kind == "mean" then
                out[base + k] = a / total
            else
                out[base + k] = a * (total - a) / (total * total * (total + 1))
            end
        end
    end
    return C.fromFlat(shape, out, self._dtype)
end

function Dirichlet:mean() return dirichletMoment(self, "mean") end
function Dirichlet:variance() return dirichletMoment(self, "var") end

--////////////////////////////////////////////////////////////////////
-- Independent
--////////////////////////////////////////////////////////////////////

local function sumLastDims(t: Tensor, r: number): Tensor
    C.check(t, "Independent reduction")
    if r <= 0 then return t end
    local shp = t.shape
    local nd = #shp
    assert(r <= nd, "Independent: cannot reduce more dimensions than the tensor has")
    local vals = C.flatTable(t)
    local outNd = nd - r
    local keep = 1
    for i = 1, outNd do keep *= shp[i] end
    local block = 1
    for i = outNd + 1, nd do block *= shp[i] end
    local outShape = table.create(outNd)
    for i = 1, outNd do outShape[i] = shp[i] end
    local out = table.create(keep)
    for i = 1, keep do
        local s = 0
        local base = (i - 1) * block
        for k = 1, block do s += vals[base + k] end
        out[i] = s
    end
    return C.fromFlat(outShape, out, t.dtype)
end

local Independent = {}
Independent.__index = Independent
setmetatable(Independent, { __index = Distribution, __call = function(_, ...) return Independent.new(...) end })

function Independent.new(base: Distribution, reinterpreted_batch_ndims: number)
    assert(type(base) == "table" and type(base.sample) == "function" and type(base.log_prob) == "function",
        "Independent: base must be a distribution")
    local r = if reinterpreted_batch_ndims == nil then 1 else reinterpreted_batch_ndims
    assert(type(r) == "number" and r >= 0 and r % 1 == 0,
        "Independent: reinterpreted_batch_ndims must be a non-negative integer")
    local b = if type(base.batch_shape) == "function" then base:batch_shape() else {}
    assert(r <= #b, "Independent: reinterpreted_batch_ndims exceeds the base batch dims")
    local newBatch = table.create(#b - r)
    for i = 1, #b - r do newBatch[i] = b[i] end
    local baseEvent = if type(base.event_shape) == "function" then base:event_shape() else {}
    local newEvent = table.create(#baseEvent + r)
    for i = 1, #baseEvent do newEvent[i] = baseEvent[i] end
    for i = 1, r do newEvent[#baseEvent + i] = b[#b - r + i] end
    return setmetatable({
        _name = "Independent", base_dist = base, reinterpreted_batch_ndims = r,
        has_rsample = base.has_rsample == true,
        _batchShape = newBatch, _eventShape = newEvent,
    }, Independent)
end

function Independent:sample(sampleShape: SampleShape?): Tensor
    return self.base_dist:sample(sampleShape)
end

function Independent:rsample(sampleShape: SampleShape?): Tensor
    if self.has_rsample then return self.base_dist:rsample(sampleShape) end
    return self.base_dist:sample(sampleShape)
end

function Independent:log_prob(value: Param): Tensor
    return sumLastDims(self.base_dist:log_prob(value), self.reinterpreted_batch_ndims)
end

function Independent:entropy()
    return sumLastDims(self.base_dist:entropy(), self.reinterpreted_batch_ndims)
end

function Independent:mean()
    return self.base_dist:mean()
end

function Independent:variance()
    return self.base_dist:variance()
end

function Independent:cdf(value: Param): Tensor
    return self.base_dist:cdf(value)
end

--////////////////////////////////////////////////////////////////////
-- constraints
--////////////////////////////////////////////////////////////////////

local constraints = {}

local function eachValue(value: Param, fn: (number) -> boolean): boolean
    if C.isTensor(value) then
        for _, x in ipairs(C.flatTable(value)) do
            if not fn(x) then return false end
        end
        return true
    elseif type(value) == "number" then
        return fn(value)
    elseif type(value) == "boolean" then
        return fn(if value then 1 else 0)
    elseif type(value) == "table" then
        local ok, t = pcall(C.toTensor, value, nil, Float32)
        if not ok or not C.isTensor(t) then return false end
        for _, x in ipairs(C.flatTable(t)) do
            if not fn(x) then return false end
        end
        return true
    end
    return false
end

local function makeConstraint(checkFn: (TransformValue) -> boolean, eventDim: number?): Constraint
    local c: Constraint = {
        event_dim = eventDim or 0,
        check = function(_self: Constraint, value: TransformValue): boolean return checkFn(value) end,
    }
    c.check = function(_self: Constraint, value: TransformValue): boolean
        return checkFn(value)
    end
    return c
end

local function toTensorLoose(v: TransformValue): Tensor
    if C.isTensor(v) then return v end
    if type(v) == "table" then return C.toTensor(v, nil, Float32) end
    return nil
end

local function compareBroadcast(a: TransformValue, b: TransformValue, fn: (number, number) -> boolean): boolean
    local ta, tb = toTensorLoose(a), toTensorLoose(b)
    if ta == nil and type(a) ~= "number" then return false end
    if tb == nil and type(b) ~= "number" then return false end
    if ta == nil and tb == nil then return fn(a, b) end
    local ashape = if C.isTensor(ta) then ta.shape else {}
    local bshape = if C.isTensor(tb) then tb.shape else {}
    local shape = C.broadcastShape(ashape, bshape)
    local N = C.prod(shape)
    local aa = broadcastTo(if ta ~= nil then ta else a, shape, N)
    local bb = broadcastTo(if tb ~= nil then tb else b, shape, N)
    for i = 1, N do
        if not fn(aa[i], bb[i]) then return false end
    end
    return true
end

constraints.boolean = makeConstraint(function(v: TransformValue)
    return eachValue(v, function(x) return x == 0 or x == 1 end)
end, 0)

constraints.real = makeConstraint(function(v: TransformValue)
    return eachValue(v, function(x) return x == x end)
end, 0)

constraints.positive = makeConstraint(function(v: TransformValue)
    return eachValue(v, function(x) return x > 0 end)
end, 0)

constraints.nonnegative = makeConstraint(function(v: TransformValue)
    return eachValue(v, function(x) return x >= 0 end)
end, 0)

constraints.unit_interval = makeConstraint(function(v: TransformValue)
    return eachValue(v, function(x) return x >= 0 and x <= 1 end)
end, 0)

constraints.simplex = makeConstraint(function(v: TransformValue)
    local t = toTensorLoose(v)
    if t == nil then return false end
    if #t.shape == 0 then
        local x = C.flatTable(t)[1]
        return x >= 0 and math.abs(x - 1) <= 1e-5
    end
    local shp = t.shape
    local rows = 1
    for i = 1, #shp - 1 do rows *= shp[i] end
    local K = shp[#shp]
    local vals = C.flatTable(t)
    for r = 0, rows - 1 do
        local s = 0
        for k = 1, K do
            local x = vals[r * K + k]
            if x < 0 then return false end
            s += x
        end
        if math.abs(s - 1) > 1e-4 then return false end
    end
    return true
end, 1)

constraints.symmetric = makeConstraint(function(v: TransformValue)
    local t = toTensorLoose(v)
    if t == nil then return false end
    if #t.shape ~= 2 or t.shape[1] ~= t.shape[2] then return false end
    local n = t.shape[1]
    local vals = C.flatTable(t)
    for i = 0, n - 1 do
        for j = i + 1, n - 1 do
            local a, b = vals[i * n + j + 1], vals[j * n + i + 1]
            if math.abs(a - b) > 1e-5 * (1 + math.max(math.abs(a), math.abs(b))) then return false end
        end
    end
    return true
end, 2)

constraints.lower_cholesky = makeConstraint(function(v: TransformValue)
    local t = toTensorLoose(v)
    if t == nil then return false end
    if #t.shape ~= 2 or t.shape[1] ~= t.shape[2] or t.shape[1] < 1 then return false end
    local n = t.shape[1]
    local vals = C.flatTable(t)
    for i = 0, n - 1 do
        if not (vals[i * n + i + 1] > 0) then return false end
        for j = i + 1, n - 1 do
            if math.abs(vals[i * n + j + 1]) > 1e-6 then return false end
        end
    end
    return true
end, 2)

function constraints.greater_than(lower: Param): Constraint
    validateParam(lower, "constraints.greater_than lower")
    if type(lower) == "number" then assert(lower == lower, "greater_than lower must not be NaN") end
    local c = makeConstraint(function(v: TransformValue)
        if type(v) ~= "number" and type(v) ~= "table" then return false end
        return compareBroadcast(v, lower, function(x, l) return x > l end)
    end, 0)
    c.lower_bound = lower
    return c
end

function constraints.interval(lower: Param, upper: Param): Constraint
    validateParam(lower, "constraints.interval lower")
    validateParam(upper, "constraints.interval upper")
    if type(lower) == "number" and type(upper) == "number" then
        assert(lower < upper, "constraints.interval: lower must be less than upper")
    end
    local c = makeConstraint(function(v: TransformValue)
        if type(v) ~= "number" and type(v) ~= "table" then return false end
        return compareBroadcast(v, lower, function(x, l) return x > l end)
            and compareBroadcast(v, upper, function(x, u) return x < u end)
    end, 0)
    c.lower_bound = lower
    c.upper_bound = upper
    return c
end

function constraints.independent(constraint: Constraint, reinterpreted_batch_ndims: number): Constraint
    assert(type(constraint) == "table" and type(constraint.check) == "function",
        "constraints.independent: expected a constraint")
    local r = if reinterpreted_batch_ndims == nil then 1 else reinterpreted_batch_ndims
    assert(type(r) == "number" and r >= 0 and r % 1 == 0,
        "constraints.independent: reinterpreted_batch_ndims must be a non-negative integer")
    local c = makeConstraint(function(v: TransformValue) return constraint:check(v) end, (constraint.event_dim or 0) + r)
    c.base_constraint = constraint
    return c
end

--////////////////////////////////////////////////////////////////////
-- transforms
--////////////////////////////////////////////////////////////////////

local transforms = {}

local function mapScalarOrTensor(v: TransformValue, fn: (number) -> number): TransformValue
    if type(v) == "number" then return fn(v) end
    C.check(v, "transform")
    local vals = C.flatTable(v)
    for i = 1, #vals do vals[i] = fn(vals[i]) end
    return C.fromFlat(v.shape, vals, v.dtype)
end

local function zipScalarOrTensor(values: {TransformValue}, fn: (...number) -> number): TransformValue
    local anyTensor = false
    local shape: {number} = {}
    local dt: DType = Float32
    for i = 1, #values do
        local v = values[i]
        if C.isTensor(v) then
            anyTensor = true
            shape = C.broadcastShape(shape, v.shape)
            if v.dtype == Float64 then dt = Float64 end
        else
            assert(type(v) == "number", "transform: expected a number or Tensor, got " .. type(v))
        end
    end
    if not anyTensor then return fn(table.unpack(values)) end
    local N = C.prod(shape)
    local arrs: {{number}} = {}
    for i = 1, #values do arrs[i] = broadcastTo(values[i], shape, N) end
    local out = table.create(N)
    for i = 1, N do
        local args = table.create(#values)
        for j = 1, #values do args[j] = arrs[j][i] end
        out[i] = fn(table.unpack(args))
    end
    return C.fromFlat(shape, out, dt)
end

local IdentityTransform = {}
IdentityTransform.__index = IdentityTransform
function IdentityTransform.new() return setmetatable({}, IdentityTransform) end
function IdentityTransform:forward(x: TransformValue): TransformValue return x end
function IdentityTransform:inverse(y: TransformValue): TransformValue return y end
function IdentityTransform:log_abs_det_jacobian(x: TransformValue, y: TransformValue): TransformValue
    return mapScalarOrTensor(x, function() return 0 end)
end
setmetatable(IdentityTransform, { __call = function(_, ...) return IdentityTransform.new(...) end })

local ExpTransform = {}
ExpTransform.__index = ExpTransform
function ExpTransform.new() return setmetatable({}, ExpTransform) end
function ExpTransform:forward(x: TransformValue): TransformValue
    return mapScalarOrTensor(x, function(v) return math.exp(v) end)
end
function ExpTransform:inverse(y: TransformValue): TransformValue
    return mapScalarOrTensor(y, function(v)
        assert(v > 0, "ExpTransform.inverse: value must be > 0")
        return math.log(v)
    end)
end
function ExpTransform:log_abs_det_jacobian(x: TransformValue, y: TransformValue): TransformValue
    return mapScalarOrTensor(y, function(v)
        if v <= 0 then return -math.huge end
        return math.log(v)
    end)
end
setmetatable(ExpTransform, { __call = function(_, ...) return ExpTransform.new(...) end })

local SigmoidTransform = {}
SigmoidTransform.__index = SigmoidTransform
function SigmoidTransform.new() return setmetatable({}, SigmoidTransform) end
function SigmoidTransform:forward(x: TransformValue): TransformValue
    return mapScalarOrTensor(x, sigmoidScalar)
end
function SigmoidTransform:inverse(y: TransformValue): TransformValue
    return mapScalarOrTensor(y, function(v)
        assert(v > 0 and v < 1, "SigmoidTransform.inverse: value must be in (0, 1)")
        return math.log(v / (1 - v))
    end)
end
function SigmoidTransform:log_abs_det_jacobian(x: TransformValue, y: TransformValue): TransformValue
    return mapScalarOrTensor(y, function(v)
        if v <= 0 or v >= 1 then return -math.huge end
        return math.log(v) + math.log(1 - v)
    end)
end
setmetatable(SigmoidTransform, { __call = function(_, ...) return SigmoidTransform.new(...) end })

local TanhTransform = {}
TanhTransform.__index = TanhTransform
function TanhTransform.new() return setmetatable({}, TanhTransform) end
function TanhTransform:forward(x: TransformValue): TransformValue
    return mapScalarOrTensor(x, function(v) return math.tanh(v) end)
end
function TanhTransform:inverse(y: TransformValue): TransformValue
    return mapScalarOrTensor(y, function(v)
        assert(v > -1 and v < 1, "TanhTransform.inverse: value must be in (-1, 1)")
        return 0.5 * math.log((1 + v) / (1 - v))
    end)
end
function TanhTransform:log_abs_det_jacobian(x: TransformValue, y: TransformValue): TransformValue
    return mapScalarOrTensor(y, function(v)
        if v <= -1 or v >= 1 then return -math.huge end
        return math.log(1 - v * v)
    end)
end
setmetatable(TanhTransform, { __call = function(_, ...) return TanhTransform.new(...) end })

local SoftplusTransform = {}
SoftplusTransform.__index = SoftplusTransform
function SoftplusTransform.new() return setmetatable({}, SoftplusTransform) end
function SoftplusTransform:forward(x: TransformValue): TransformValue
    return mapScalarOrTensor(x, function(v)
        if v > 20 then return v end
        if v < -20 then return math.exp(v) end
        return math.log(1 + math.exp(v))
    end)
end
function SoftplusTransform:inverse(y: TransformValue): TransformValue
    return mapScalarOrTensor(y, function(v)
        assert(v > 0, "SoftplusTransform.inverse: value must be > 0")
        if v > 20 then return v end
        return v + math.log(1 - math.exp(-v))
    end)
end
function SoftplusTransform:log_abs_det_jacobian(x: TransformValue, y: TransformValue): TransformValue
    return mapScalarOrTensor(y, function(v)
        if v <= 0 then return -math.huge end
        if v > 30 then return 0 end
        return math.log(1 - math.exp(-v))
    end)
end
setmetatable(SoftplusTransform, { __call = function(_, ...) return SoftplusTransform.new(...) end })

local AffineTransform = {}
AffineTransform.__index = AffineTransform
function AffineTransform.new(loc: Param, scale: Param, event_dim: number?)
    loc = if loc == nil then 0 else loc
    scale = if scale == nil then 1 else scale
    validateParam(loc, "AffineTransform loc")
    validateParam(scale, "AffineTransform scale")
    if type(scale) == "number" then
        assert(scale ~= 0, "AffineTransform: scale must be non-zero")
    else
        for _, v in ipairs(C.flatTable(scale)) do assert(v ~= 0, "AffineTransform: scale must be non-zero") end
    end
    return setmetatable({ loc = loc, scale = scale, event_dim = event_dim or 0 }, AffineTransform)
end
function AffineTransform:forward(x: TransformValue): TransformValue
    return zipScalarOrTensor({ x, self.loc, self.scale }, function(v, l, s) return l + s * v end)
end
function AffineTransform:inverse(y: TransformValue): TransformValue
    return zipScalarOrTensor({ y, self.loc, self.scale }, function(v, l, s) return (v - l) / s end)
end
function AffineTransform:log_abs_det_jacobian(x: TransformValue, y: TransformValue): TransformValue
    return zipScalarOrTensor({ x, self.loc, self.scale }, function(_v, _l, s) return math.log(math.abs(s)) end)
end
setmetatable(AffineTransform, { __call = function(_, ...) return AffineTransform.new(...) end })

local ComposeTransform = {}
ComposeTransform.__index = ComposeTransform
function ComposeTransform.new(parts: {Transform})
    assert(type(parts) == "table", "ComposeTransform: parts must be a table of transforms")
    for i = 1, #parts do
        local p = parts[i]
        assert(type(p) == "table" and type(p.forward) == "function" and type(p.inverse) == "function"
            and type(p.log_abs_det_jacobian) == "function",
            "ComposeTransform: part " .. tostring(i) .. " is not a transform")
    end
    return setmetatable({ parts = table.clone(parts) }, ComposeTransform)
end
function ComposeTransform:forward(x: TransformValue): TransformValue
    local cur = x
    for i = 1, #self.parts do cur = self.parts[i]:forward(cur) end
    return cur
end
function ComposeTransform:inverse(y: TransformValue): TransformValue
    local cur = y
    for i = #self.parts, 1, -1 do cur = self.parts[i]:inverse(cur) end
    return cur
end
function ComposeTransform:log_abs_det_jacobian(x: TransformValue, y: TransformValue): TransformValue
    local cur = x
    local lads = {}
    for i = 1, #self.parts do
        local nxt = self.parts[i]:forward(cur)
        lads[i] = self.parts[i]:log_abs_det_jacobian(cur, nxt)
        cur = nxt
    end
    if #lads == 0 then return mapScalarOrTensor(x, function() return 0 end) end
    return zipScalarOrTensor(lads, function(...)
        local s = 0
        for k = 1, select("#", ...) do s += select(k, ...) end
        return s
    end)
end
setmetatable(ComposeTransform, { __call = function(_, ...) return ComposeTransform.new(...) end })

transforms.IdentityTransform = IdentityTransform
transforms.ExpTransform = ExpTransform
transforms.SigmoidTransform = SigmoidTransform
transforms.TanhTransform = TanhTransform
transforms.SoftplusTransform = SoftplusTransform
transforms.AffineTransform = AffineTransform
transforms.ComposeTransform = ComposeTransform

--////////////////////////////////////////////////////////////////////
-- exports
--////////////////////////////////////////////////////////////////////

local M = {}
M.Distribution = Distribution
M.distributions = {
    Distribution = Distribution,
    Normal = Normal,
    Uniform = Uniform,
    Bernoulli = Bernoulli,
    Categorical = Categorical,
    Exponential = Exponential,
    Beta = Beta,
    Gamma = Gamma,
    Laplace = Laplace,
    Cauchy = Cauchy,
    Chi2 = Chi2,
    StudentT = StudentT,
    Poisson = Poisson,
    Multinomial = Multinomial,
    MultivariateNormal = MultivariateNormal,
    Dirichlet = Dirichlet,
    Independent = Independent,
}
M.constraints = constraints
M.transforms = transforms

return M
