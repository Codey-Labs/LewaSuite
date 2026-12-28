--!strict
-- LewaTorch.NN.FunctionalNorm
-- Extra activations, normalization, dropout, embedding bag and pooling helpers.
local Types = require(script.Parent.Parent.Types)
local ExtraCommon = require(script.Parent.Parent.ExtraCommon)
local Activations = require(script.Parent.Activations)
type Tensor = Types.Tensor
type DType = Types.DType
export type NumberOrTable = number | {number}
local Enums = Types.Enums
local M = {}

local function floatingDtype(dt: DType): DType
    local Desc = require(script.Parent.Parent.Core.DType.Descriptor)
    if Desc.IsFloating(dt) then return dt end
    return Enums.DType.Float32
end

local function stridesOf(shape: {number}): {number}
    local st = table.create(#shape)
    local s = 1
    for d = #shape, 1, -1 do
        st[d] = s
        s *= shape[d]
    end
    return st
end

local function prodOf(shape: {number}, from: number?, to: number?): number
    local p = 1
    local a = from or 1
    local b = to or #shape
    for i = a, b do p *= shape[i] end
    return p
end

function M.softmin(input: Tensor, dim: number?): Tensor
    local x = ExtraCommon.check(input, "softmin")
    local d = dim
    if d == nil then d = x.ndim end
    if d < 0 then d = d + x.ndim + 1 end
    assert(d >= 1 and d <= x.ndim and d % 1 == 0, "softmin: dim out of range")
    return Activations.softmax(x:neg(), d)
end

function M.threshold(input: Tensor, threshold: number, value: number): Tensor
    local x = ExtraCommon.check(input, "threshold")
    assert(type(threshold) == "number" and type(value) == "number", "threshold: threshold and value must be numbers")
    return x:map(function(v: number): number
        if v > threshold then return v end
        return value
    end, function(v: number): number
        return if v > threshold then 1 else 0
    end)
end

function M.hardshrink(input: Tensor, lambd: number?): Tensor
    local x = ExtraCommon.check(input, "hardshrink")
    local l = if lambd == nil then 0.5 else lambd
    assert(type(l) == "number" and l >= 0, "hardshrink: lambd must be non-negative")
    return x:map(function(v: number): number
        if math.abs(v) > l then return v end
        return 0
    end, function(v: number): number
        return if math.abs(v) > l then 1 else 0
    end)
end

function M.softshrink(input: Tensor, lambd: number?): Tensor
    local x = ExtraCommon.check(input, "softshrink")
    local l = if lambd == nil then 0.5 else lambd
    assert(type(l) == "number" and l >= 0, "softshrink: lambd must be non-negative")
    return x:map(function(v: number): number
        if v > l then return v - l end
        if v < -l then return v + l end
        return 0
    end, function(v: number): number
        return if math.abs(v) > l then 1 else 0
    end)
end

function M.tanhshrink(input: Tensor): Tensor
    local x = ExtraCommon.check(input, "tanhshrink")
    return x:sub(x:tanh())
end

function M.normalize(input: Tensor, p: number?, dim: number?, eps: number?): Tensor
    local x = ExtraCommon.check(input, "normalize")
    local pv = if p == nil then 2 else p
    assert(type(pv) == "number" and pv > 0, "normalize: p must be positive")
    local d = dim
    if d == nil then d = x.ndim end
    if d < 0 then d = d + x.ndim + 1 end
    assert(d >= 1 and d <= x.ndim and d % 1 == 0, "normalize: dim out of range")
    local ev = if eps == nil then 1e-12 else eps
    local norm = x:abs():pow(pv):sum(d, true):pow(1 / pv)
    local denom = norm:clamp(ev, math.huge)
    return x:div(denom)
end

function M.gumbel_softmax(logits: Tensor, tau: number?, hard: boolean?, dim: number?): Tensor
    local x = ExtraCommon.check(logits, "gumbel_softmax")
    local t = if tau == nil then 1 else tau
    assert(type(t) == "number" and t > 0, "gumbel_softmax: tau must be positive")
    local d = dim
    if d == nil then d = -1 end
    if d < 0 then d = d + x.ndim + 1 end
    assert(d >= 1 and d <= x.ndim and d % 1 == 0, "gumbel_softmax: dim out of range")
    local n = x.numel
    local noiseVals = table.create(n)
    local flat = x:to_table()
    -- Straight-through hard variant needs original logits only through softmax.
    for i = 1, n do
        local u = math.max(math.random(), 1e-12)
        noiseVals[i] = -math.log(-math.log(math.min(u, 1 - 1e-12)))
    end
    local noise = ExtraCommon.fromFlat(x.shape, noiseVals, floatingDtype(x.dtype))
    local y = Activations.softmax(x:add(noise):div(t), d)
    if hard ~= true then return y end
    local yFlat = y:to_table()
    local shape = x.shape
    local st = stridesOf(shape)
    local best = {}
    local keys = {}
    local C = shape[d]
    for li = 0, x.numel - 1 do
        local rem = li
        local parts = {}
        local coords = {}
        for dd = 1, x.ndim do
            local c = math.floor(rem / st[dd])
            rem -= c * st[dd]
            coords[dd] = c + 1
            if dd ~= d then parts[#parts + 1] = tostring(c + 1) end
        end
        local key = table.concat(parts, ",")
        local v = yFlat[li + 1]
        local cur = best[key]
        if cur == nil then
            best[key] = { val = v, coords = coords }
            keys[#keys + 1] = key
        elseif v > cur.val then
            cur.val = v
            cur.coords = coords
        end
    end
    local ohVals = table.create(x.numel, 0)
    for _, key in ipairs(keys) do
        local coords = best[key].coords
        local off = 0
        for dd = 1, x.ndim do off += (coords[dd] - 1) * st[dd] end
        ohVals[off + 1] = 1
    end
    local onehot = ExtraCommon.fromFlat(shape, ohVals, floatingDtype(x.dtype))
    return onehot:add(y:sub(y:detach()))
end

local function channelShape(ndim: number, cIdx: number, C: number): {number}
    local s = table.create(ndim, 1)
    s[cIdx] = C
    if cIdx == 2 then s[1] = 1 end
    return s
end

function M.batch_norm(input: Tensor, running_mean: Tensor?, running_var: Tensor?, weight: Tensor?, bias: Tensor?, training: boolean?, momentum: number?, eps: number?): Tensor
    local x = ExtraCommon.check(input, "batch_norm")
    local ndim = x.ndim
    assert(ndim >= 2 and ndim <= 5, "batch_norm: expected 2-D to 5-D input")
    local shape = x.shape
    local N, C = shape[1], shape[2]
    assert(running_mean == nil or ExtraCommon.isTensor(running_mean), "batch_norm: running_mean must be a Tensor")
    assert(running_var == nil or ExtraCommon.isTensor(running_var), "batch_norm: running_var must be a Tensor")
    local epsV = if eps == nil then 1e-5 else eps
    local momentumV = if momentum == nil then 0.1 else momentum
    local train = training == true
    local vals = x:to_table()
    local st = stridesOf(shape)
    local spatialProd = prodOf(shape, 3, ndim)
    local count = N * spatialProd
    local bcShape = channelShape(ndim, 2, C)
    local meanVals = table.create(C)
    local varVals = table.create(C)
    local useBatch = train or running_mean == nil or running_var == nil
    if useBatch then
        local sums = table.create(C, 0)
        local sq = table.create(C, 0)
        for n = 0, N - 1 do
            for c = 0, C - 1 do
                local base = n * st[1] + c * st[2]
                for sp = 0, spatialProd - 1 do
                    local rem = sp
                    local off = 0
                    for d = ndim, 3, -1 do
                        local dimSize = shape[d]
                        local coord = rem % dimSize
                        rem = math.floor(rem / dimSize)
                        off += coord * st[d]
                    end
                    local v = vals[base + off + 1]
                    sums[c + 1] += v
                    sq[c + 1] += v * v
                end
            end
        end
        for c = 1, C do
            local m = sums[c] / count
            local v = sq[c] / count - m * m
            if v < 0 then v = 0 end
            meanVals[c] = m
            varVals[c] = v
        end
    else
        local rm = running_mean:to_table()
        local rv = running_var:to_table()
        assert(#rm == C and #rv == C, "batch_norm: running_mean/running_var must have C elements")
        for c = 1, C do
            meanVals[c] = rm[c]
            varVals[c] = rv[c]
        end
    end
    if train and running_mean ~= nil and running_var ~= nil and momentumV ~= nil then
        local rm = running_mean:to_table()
        local rv = running_var:to_table()
        local unbiasedFactor = if count > 1 then count / (count - 1) else 1
        for c = 1, C do
            local newM = (1 - momentumV) * rm[c] + momentumV * meanVals[c]
            local bv = varVals[c]
            if useBatch then bv = varVals[c] * unbiasedFactor end
            local newV = (1 - momentumV) * rv[c] + momentumV * bv
            running_mean:set_flat_(c, newM)
            running_var:set_flat_(c, newV)
        end
    end
    local meanT = ExtraCommon.fromFlat(bcShape, meanVals, floatingDtype(x.dtype))
    local varT = ExtraCommon.fromFlat(bcShape, varVals, floatingDtype(x.dtype))
    local out = x:sub(meanT):div(varT:add(epsV):sqrt())
    if weight ~= nil then
        local w = ExtraCommon.check(weight, "batch_norm weight")
        assert(w.numel == C, "batch_norm: weight must have C elements")
        out = out:mul(w:reshape(bcShape))
    end
    if bias ~= nil then
        local b = ExtraCommon.check(bias, "batch_norm bias")
        assert(b.numel == C, "batch_norm: bias must have C elements")
        out = out:add(b:reshape(bcShape))
    end
    return out
end

local function decodeSpatial(sp: number, shape: {number}, st: {number}, ndim: number): number
    local rem = sp
    local off = 0
    for d = ndim, 3, -1 do
        local dimSize = shape[d]
        local coord = rem % dimSize
        rem = math.floor(rem / dimSize)
        off += coord * st[d]
    end
    return off
end

function M.instance_norm(input: Tensor, running_mean: Tensor?, running_var: Tensor?, weight: Tensor?, bias: Tensor?, use_input_stats: boolean?, momentum: number?, eps: number?): Tensor
    local x = ExtraCommon.check(input, "instance_norm")
    local ndim = x.ndim
    assert(ndim >= 3 and ndim <= 5, "instance_norm: expected 3-D to 5-D input")
    local shape = x.shape
    local N, C = shape[1], shape[2]
    local useStats = use_input_stats ~= false
    if not useStats then
        assert(running_mean ~= nil and running_var ~= nil, "instance_norm: use_input_stats=false needs running_mean and running_var")
    end
    local st = stridesOf(shape)
    local vals = x:to_table()
    local S = prodOf(shape, 3, ndim)
    local meanVals = table.create(N * C)
    local varVals = table.create(N * C)
    if useStats then
        local chSum = table.create(C, 0)
        local chSq = table.create(C, 0)
        for n = 0, N - 1 do
            for c = 0, C - 1 do
                local base = n * st[1] + c * st[2]
                local sum = 0
                local sq = 0
                for sp = 0, S - 1 do
                    local v = vals[base + decodeSpatial(sp, shape, st, ndim) + 1]
                    sum += v
                    sq += v * v
                end
                local m = sum / S
                local vv = sq / S - m * m
                if vv < 0 then vv = 0 end
                meanVals[n * C + c + 1] = m
                varVals[n * C + c + 1] = vv
                chSum[c + 1] += m
                chSq[c + 1] += vv
            end
        end
        if running_mean ~= nil and running_var ~= nil and momentum ~= nil then
            local mom = momentum
            local rm = running_mean:to_table()
            local rv = running_var:to_table()
            assert(#rm == C and #rv == C, "instance_norm: running stats must have C elements")
            local unbiased = if S > 1 then S / (S - 1) else 1
            for c = 1, C do
                local avgM = chSum[c] / N
                local avgV = chSq[c] / N * unbiased
                running_mean:set_flat_(c, (1 - mom) * rm[c] + mom * avgM)
                running_var:set_flat_(c, (1 - mom) * rv[c] + mom * avgV)
            end
        end
    else
        local rm = running_mean:to_table()
        local rv = running_var:to_table()
        assert(#rm == C and #rv == C, "instance_norm: running stats must have C elements")
        for n = 0, N - 1 do
            for c = 1, C do
                meanVals[n * C + c] = rm[c]
                varVals[n * C + c] = rv[c]
            end
        end
    end
    local statShape = table.create(ndim, 1)
    statShape[1] = N
    statShape[2] = C
    local dt = floatingDtype(x.dtype)
    local meanT = ExtraCommon.fromFlat(statShape, meanVals, dt)
    local varT = ExtraCommon.fromFlat(statShape, varVals, dt)
    local epsV = if eps == nil then 1e-5 else eps
    local out = x:sub(meanT):div(varT:add(epsV):sqrt())
    local bcShape = channelShape(ndim, 2, C)
    if weight ~= nil then
        local w = ExtraCommon.check(weight, "instance_norm weight")
        assert(w.numel == C, "instance_norm: weight must have C elements")
        out = out:mul(w:reshape(bcShape))
    end
    if bias ~= nil then
        local b = ExtraCommon.check(bias, "instance_norm bias")
        assert(b.numel == C, "instance_norm: bias must have C elements")
        out = out:add(b:reshape(bcShape))
    end
    return out
end

function M.local_response_norm(input: Tensor, size: number, alpha: number?, beta: number?, k: number?): Tensor
    local x = ExtraCommon.check(input, "local_response_norm")
    assert(x.ndim >= 3, "local_response_norm: expected at least 3-D input")
    assert(type(size) == "number" and size >= 1 and size % 1 == 0, "local_response_norm: size must be a positive integer")
    local a = if alpha == nil then 1e-4 else alpha
    local b = if beta == nil then 0.75 else beta
    local kv = if k == nil then 1.0 else k
    local shape = x.shape
    local ndim = x.ndim
    local N, C = shape[1], shape[2]
    local st = stridesOf(shape)
    local vals = x:to_table()
    local S = prodOf(shape, 3, ndim)
    local outVals = table.create(x.numel, 0)
    local half = math.floor((size - 1) / 2)
    for n = 0, N - 1 do
        for c = 0, C - 1 do
            local cLo = math.max(0, c - half)
            local cHi = math.min(C - 1, c - half + size - 1)
            for sp = 0, S - 1 do
                local off = decodeSpatial(sp, shape, st, ndim)
                local sumSq = 0
                for cc = cLo, cHi do
                    local v = vals[n * st[1] + cc * st[2] + off + 1]
                    sumSq += v * v
                end
                local denom = (kv + (a / size) * sumSq) ^ b
                local idx = n * st[1] + c * st[2] + off + 1
                outVals[idx] = vals[idx] / denom
            end
        end
    end
    return ExtraCommon.fromFlat(shape, outVals, floatingDtype(x.dtype))
end

local function validateDropoutProb(p: number?, name: string): number
    local prob = if p == nil then 0.5 else p
    assert(type(prob) == "number" and prob >= 0 and prob <= 1, name .. ": p must be in [0, 1]")
    return prob
end

local function channelDropout(x: Tensor, p: number?, training: boolean?, name: string, batched: boolean): Tensor
    local prob = validateDropoutProb(p, name)
    if training == false or prob == 0 then return x end
    if prob == 1 then return x:mul(0) end
    local ndim = x.ndim
    local shape = x.shape
    local cIdx = if batched then 2 else 1
    local C = shape[cIdx]
    local scale = 1 / (1 - prob)
    local maskShape = table.create(ndim, 1)
    maskShape[cIdx] = C
    if batched then maskShape[1] = 1 end
    local vals = table.create(C)
    for c = 1, C do vals[c] = if math.random() < prob then 0 else scale end
    return x:mul(ExtraCommon.fromFlat(maskShape, vals, x.dtype))
end

function M.dropout1d(input: Tensor, p: number?, training: boolean?, inplace: boolean?): Tensor
    local x = ExtraCommon.check(input, "dropout1d")
    if x.ndim == 2 then
        local prob = validateDropoutProb(p, "dropout1d")
        if training == false or prob == 0 then return x end
        if prob == 1 then return x:mul(0) end
        local scale = 1 / (1 - prob)
        local vals = table.create(x.numel)
        for i = 1, x.numel do vals[i] = if math.random() < prob then 0 else scale end
        return x:mul(ExtraCommon.fromFlat(x.shape, vals, x.dtype))
    end
    assert(x.ndim == 3, "dropout1d: expected 2-D or 3-D input")
    return channelDropout(x, p, training, "dropout1d", true)
end

function M.dropout2d(input: Tensor, p: number?, training: boolean?, inplace: boolean?): Tensor
    local x = ExtraCommon.check(input, "dropout2d")
    assert(x.ndim == 3 or x.ndim == 4, "dropout2d: expected 3-D or 4-D input")
    return channelDropout(x, p, training, "dropout2d", x.ndim == 4)
end

function M.dropout3d(input: Tensor, p: number?, training: boolean?, inplace: boolean?): Tensor
    local x = ExtraCommon.check(input, "dropout3d")
    assert(x.ndim == 4 or x.ndim == 5, "dropout3d: expected 4-D or 5-D input")
    return channelDropout(x, p, training, "dropout3d", x.ndim == 5)
end

function M.embedding_bag(input: Tensor, weight: Tensor, offsets: Tensor?, max_norm: number?, norm_type: number?, scale_grad_by_freq: boolean?, mode: string?, sparse: boolean?, per_sample_weights: Tensor?, include_last_offset: boolean?): Tensor
    local idx = ExtraCommon.check(input, "embedding_bag")
    local w = ExtraCommon.check(weight, "embedding_bag")
    assert(w.ndim == 2, "embedding_bag: weight must be 2-D")
    assert(idx.ndim == 1 or idx.ndim == 2, "embedding_bag: input must be 1-D or 2-D")
    local E, D = w.shape[1], w.shape[2]
    local idxVals = idx:to_table()
    local wVals = w:to_table()
    local m = mode or "sum"
    assert(m == "sum" or m == "mean" or m == "max", "embedding_bag: mode must be sum, mean or max")
    local normType = if norm_type == nil then 2 else norm_type
    local pswVals = nil
    if per_sample_weights ~= nil then
        pswVals = ExtraCommon.check(per_sample_weights, "embedding_bag per_sample_weights"):to_table()
        assert(#pswVals == #idxVals, "embedding_bag: per_sample_weights length must match input length")
    end
    local bags = {}
    if idx.ndim == 2 then
        local B, L = idx.shape[1], idx.shape[2]
        for b = 1, B do bags[b] = { (b - 1) * L + 1, b * L } end
    else
        local n = #idxVals
        if offsets == nil then
            bags[1] = { 1, n }
        else
            local off = ExtraCommon.check(offsets, "embedding_bag offsets"):to_table()
            local numBags = if include_last_offset == true then #off - 1 else #off
            assert(numBags >= 0, "embedding_bag: offsets must not be empty")
            for b = 1, numBags do
                local start0 = off[b]
                local stop0 = if b < #off then off[b + 1] else n
                assert(type(start0) == "number" and start0 == math.floor(start0) and start0 >= 0 and start0 <= n,
                    "embedding_bag: offset out of range")
                assert(type(stop0) == "number" and stop0 == math.floor(stop0) and stop0 >= start0 and stop0 <= n,
                    "embedding_bag: offsets must be non-decreasing and in range")
                bags[b] = { start0 + 1, stop0 }
            end
        end
    end
    local B = #bags
    local outVals = table.create(B * D, 0)
    local function scaleRow(idxv: number): number
        if max_norm == nil then return 1 end
        local base = (idxv - 1) * D
        local sum = 0
        for d = 0, D - 1 do
            local v = math.abs(wVals[base + d + 1])
            if normType == 2 then sum += v * v
            elseif normType == 1 then sum += v
            elseif normType == math.huge then sum = math.max(sum, v)
            else sum += v ^ normType end
        end
        local norm
        if normType == 2 then norm = math.sqrt(sum)
        elseif normType == math.huge then norm = sum
        else norm = sum ^ (1 / normType) end
        assert(norm ~= 0, "embedding_bag: max_norm on a zero embedding is undefined")
        if norm > max_norm then return max_norm / norm end
        return 1
    end
    for b = 1, B do
        local startP, stopP = bags[b][1], bags[b][2]
        local count = stopP - startP + 1
        local outBase = (b - 1) * D
        if m == "max" then
            for d = 1, D do outVals[outBase + d] = -math.huge end
        end
        for pos = startP, stopP do
            local idxv = idxVals[pos]
            assert(type(idxv) == "number" and idxv == math.floor(idxv) and idxv >= 1 and idxv <= E,
                "embedding_bag: index out of range for weight with " .. E .. " rows")
            local base = (idxv - 1) * D
            local sc = scaleRow(idxv)
            local pw = if pswVals ~= nil then pswVals[pos] else 1
            for d = 0, D - 1 do
                local v = wVals[base + d + 1] * sc * pw
                if m == "max" then
                    if v > outVals[outBase + d + 1] then outVals[outBase + d + 1] = v end
                else
                    outVals[outBase + d + 1] += v
                end
            end
        end
        if m == "mean" then
            if count > 0 then
                for d = 1, D do outVals[outBase + d] /= count end
            end
        elseif m == "max" and count == 0 then
            for d = 1, D do outVals[outBase + d] = 0 end
        end
    end
    return ExtraCommon.fromFlat({ B, D }, outVals, floatingDtype(w.dtype))
end

local function dimsArg(v: NumberOrTable, K: number, name: string): {number}
    if type(v) == "number" then return table.create(K, v) end
    assert(type(v) == "table" and #v == K, name .. ": expected a number or a table of " .. K .. " entries")
    return v
end

local function maxUnpool(input: Tensor, indices: Tensor, kernelSize: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, outputSize: NumberOrTable?, K: number, name: string): Tensor
    local x = ExtraCommon.check(input, name)
    local ind = ExtraCommon.check(indices, name)
    assert(x.ndim == K + 2 and ind.ndim == K + 2, name .. ": input and indices must be " .. (K + 2) .. "-D")
    local shape = x.shape
    local N, C = shape[1], shape[2]
    local outSpatial = {}
    if outputSize ~= nil then
        local o = if type(outputSize) == "number" then table.create(K, outputSize) else outputSize
        assert(type(o) == "table" and #o == K, name .. ": output_size must have " .. K .. " entries")
        for i = 1, K do
            assert(type(o[i]) == "number" and o[i] >= 1 and o[i] % 1 == 0, name .. ": bad output_size")
            outSpatial[i] = o[i]
        end
    else
        assert(kernelSize ~= nil, name .. ": either output_size or kernel_size must be given")
        local ks = dimsArg(kernelSize, K, name)
        local st = if stride == nil then ks else dimsArg(stride, K, name)
        local pd = if padding == nil then table.create(K, 0) else dimsArg(padding, K, name)
        for i = 1, K do
            outSpatial[i] = (shape[i + 2] - 1) * st[i] - 2 * pd[i] + ks[i]
            assert(outSpatial[i] >= 1, name .. ": computed output size is non-positive")
        end
    end
    local inPlane = 1
    local outPlane = 1
    for i = 1, K do
        inPlane *= shape[i + 2]
        outPlane *= outSpatial[i]
    end
    local src = x:to_table()
    local iv = ind:to_table()
    local vals = table.create(N * C * outPlane, 0)
    for b = 0, N * C - 1 do
        for p = 0, inPlane - 1 do
            local pos = iv[b * inPlane + p + 1]
            assert(type(pos) == "number" and pos == math.floor(pos) and pos >= 1 and pos <= outPlane,
                name .. ": index out of range for output of size " .. outPlane)
            vals[b * outPlane + pos] = src[b * inPlane + p + 1]
        end
    end
    local outShape = { N, C }
    for i = 1, K do outShape[i + 2] = outSpatial[i] end
    return ExtraCommon.fromFlat(outShape, vals, floatingDtype(x.dtype))
end

function M.max_unpool1d(input: Tensor, indices: Tensor, kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, output_size: NumberOrTable?): Tensor
    return maxUnpool(input, indices, kernel_size, stride, padding, output_size, 1, "max_unpool1d")
end
function M.max_unpool2d(input: Tensor, indices: Tensor, kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, output_size: NumberOrTable?): Tensor
    return maxUnpool(input, indices, kernel_size, stride, padding, output_size, 2, "max_unpool2d")
end
function M.max_unpool3d(input: Tensor, indices: Tensor, kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, output_size: NumberOrTable?): Tensor
    return maxUnpool(input, indices, kernel_size, stride, padding, output_size, 3, "max_unpool3d")
end

local function lpPool(input: Tensor, p: number, kernelSize: NumberOrTable, stride: NumberOrTable?, ceilMode: boolean?, K: number, name: string): Tensor
    local x = ExtraCommon.check(input, name)
    assert(type(p) == "number" and p > 0, name .. ": norm_type must be positive")
    assert(x.ndim == K + 2, name .. ": expected " .. (K + 2) .. "-D input")
    local shape = x.shape
    local N, C = shape[1], shape[2]
    local ks = dimsArg(kernelSize, K, name)
    local st = if stride == nil then ks else dimsArg(stride, K, name)
    local inSpatial = {}
    local outSpatial = {}
    for i = 1, K do
        assert(type(ks[i]) == "number" and ks[i] >= 1 and ks[i] % 1 == 0, name .. ": kernel_size must be positive integers")
        assert(type(st[i]) == "number" and st[i] >= 1 and st[i] % 1 == 0, name .. ": stride must be positive integers")
        inSpatial[i] = shape[i + 2]
        local o
        if ceilMode == true then o = math.ceil((inSpatial[i] - ks[i]) / st[i]) + 1
        else o = math.floor((inSpatial[i] - ks[i]) / st[i]) + 1 end
        assert(o >= 1, name .. ": output size is non-positive")
        outSpatial[i] = o
    end
    local inPlane, outPlane = 1, 1
    for i = 1, K do
        inPlane *= inSpatial[i]
        outPlane *= outSpatial[i]
    end
    local inStrides = table.create(K)
    local acc = 1
    for i = K, 1, -1 do
        inStrides[i] = acc
        acc *= inSpatial[i]
    end
    local src = x:to_table()
    local vals = table.create(N * C * outPlane, 0)
    local outCoords = table.create(K, 1)
    local winCoords = table.create(K, 1)
    for b = 0, N * C - 1 do
        for s = 0, outPlane - 1 do
            local rem = s
            for i = K, 1, -1 do
                local dimOut = outSpatial[i]
                local oc = rem % dimOut
                rem = math.floor(rem / dimOut)
                outCoords[i] = oc + 1
            end
            local total = 0
            local maxAbs = 0
            for i = 1, K do winCoords[i] = 0 end
            while true do
                local off = 0
                local valid = true
                for i = 1, K do
                    local pos = (outCoords[i] - 1) * st[i] + winCoords[i]
                    if pos < 0 or pos >= inSpatial[i] then
                        valid = false
                        break
                    end
                    off += pos * inStrides[i]
                end
                if valid then
                    local v = src[b * inPlane + off + 1]
                    if p == math.huge then
                        local av = math.abs(v)
                        if av > maxAbs then maxAbs = av end
                    else
                        total += math.abs(v) ^ p
                    end
                end
                local d = K
                while d >= 1 do
                    winCoords[d] += 1
                    if winCoords[d] < ks[d] then break end
                    winCoords[d] = 0
                    d -= 1
                end
                if d < 1 then break end
            end
            local val
            if p == math.huge then val = maxAbs else val = total ^ (1 / p) end
            vals[b * outPlane + s + 1] = val
        end
    end
    local outShape = { N, C }
    for i = 1, K do outShape[i + 2] = outSpatial[i] end
    return ExtraCommon.fromFlat(outShape, vals, floatingDtype(x.dtype))
end

function M.lp_pool1d(input: Tensor, norm_type: number, kernel_size: NumberOrTable, stride: NumberOrTable?, ceil_mode: boolean?): Tensor
    return lpPool(input, norm_type, kernel_size, stride, ceil_mode, 1, "lp_pool1d")
end
function M.lp_pool2d(input: Tensor, norm_type: number, kernel_size: NumberOrTable, stride: NumberOrTable?, ceil_mode: boolean?): Tensor
    return lpPool(input, norm_type, kernel_size, stride, ceil_mode, 2, "lp_pool2d")
end
function M.lp_pool3d(input: Tensor, norm_type: number, kernel_size: NumberOrTable, stride: NumberOrTable?, ceil_mode: boolean?): Tensor
    return lpPool(input, norm_type, kernel_size, stride, ceil_mode, 3, "lp_pool3d")
end

local function fractionalMaxPool(input: Tensor, kernelSize: NumberOrTable, outputSize: NumberOrTable?, outputRatio: NumberOrTable?, returnIndices: boolean?, K: number, name: string): (Tensor, Tensor?)
    local x = ExtraCommon.check(input, name)
    assert(x.ndim == K + 2, name .. ": expected " .. (K + 2) .. "-D input")
    local shape = x.shape
    local N, C = shape[1], shape[2]
    local ks = dimsArg(kernelSize, K, name)
    local inSpatial = {}
    local outSpatial = {}
    for i = 1, K do
        inSpatial[i] = shape[i + 2]
        assert(type(ks[i]) == "number" and ks[i] >= 1 and ks[i] % 1 == 0, name .. ": kernel_size must be positive integers")
        assert(ks[i] <= inSpatial[i], name .. ": kernel_size cannot exceed input size")
        local o
        if outputSize ~= nil then
            local v = if type(outputSize) == "number" then outputSize else outputSize[i]
            assert(type(v) == "number" and v >= 1 and v % 1 == 0, name .. ": output_size must be positive integers")
            o = v
        elseif outputRatio ~= nil then
            local r = if type(outputRatio) == "number" then outputRatio else outputRatio[i]
            assert(type(r) == "number" and r > 0, name .. ": output_ratio must be positive")
            o = math.max(1, math.floor(inSpatial[i] * r))
        else
            error(name .. ": either output_size or output_ratio must be given")
        end
        outSpatial[i] = o
    end
    local inPlane, outPlane = 1, 1
    for i = 1, K do
        inPlane *= inSpatial[i]
        outPlane *= outSpatial[i]
    end
    local inStrides = table.create(K)
    local acc = 1
    for i = K, 1, -1 do
        inStrides[i] = acc
        acc *= inSpatial[i]
    end
    local starts = {}
    for d = 1, K do
        local list = table.create(outSpatial[d])
        local L = inSpatial[d]
        local k = ks[d]
        local o = outSpatial[d]
        local maxStart = L - k
        if o == 1 then
            list[1] = math.random(0, maxStart)
        else
            local step = maxStart / o
            for oi = 0, o - 1 do
                local lo = math.min(maxStart, math.floor(oi * step))
                local hi = math.min(maxStart, math.floor((oi + 1) * step))
                if hi < lo then hi = lo end
                list[oi + 1] = math.random(lo, hi)
            end
        end
        starts[d] = list
    end
    local src = x:to_table()
    local outVals = table.create(N * C * outPlane, 0)
    local idxVals = table.create(N * C * outPlane, 1)
    local outCoords = table.create(K, 1)
    local winCoords = table.create(K, 1)
    for b = 0, N * C - 1 do
        for s = 0, outPlane - 1 do
            local rem = s
            for i = K, 1, -1 do
                local dimOut = outSpatial[i]
                local oc = rem % dimOut
                rem = math.floor(rem / dimOut)
                outCoords[i] = oc + 1
            end
            local bestVal = nil
            local bestIdx = 1
            for i = 1, K do winCoords[i] = 0 end
            while true do
                local off = 0
                for i = 1, K do
                    local pos = starts[i][outCoords[i]] + winCoords[i]
                    off += pos * inStrides[i]
                end
                local v = src[b * inPlane + off + 1]
                if bestVal == nil or v > bestVal then
                    bestVal = v
                    bestIdx = off + 1
                end
                local d = K
                while d >= 1 do
                    winCoords[d] += 1
                    if winCoords[d] < ks[d] then break end
                    winCoords[d] = 0
                    d -= 1
                end
                if d < 1 then break end
            end
            outVals[b * outPlane + s + 1] = bestVal
            idxVals[b * outPlane + s + 1] = bestIdx
        end
    end
    local outShape = { N, C }
    for i = 1, K do outShape[i + 2] = outSpatial[i] end
    local outT = ExtraCommon.fromFlat(outShape, outVals, floatingDtype(x.dtype))
    if returnIndices == true then
        return outT, ExtraCommon.fromFlat(outShape, idxVals, Enums.DType.Int64)
    end
    return outT
end

function M.fractional_max_pool2d(input: Tensor, kernel_size: NumberOrTable, output_size: NumberOrTable?, output_ratio: NumberOrTable?, return_indices: boolean?): (Tensor, Tensor?)
    return fractionalMaxPool(input, kernel_size, output_size, output_ratio, return_indices, 2, "fractional_max_pool2d")
end
function M.fractional_max_pool3d(input: Tensor, kernel_size: NumberOrTable, output_size: NumberOrTable?, output_ratio: NumberOrTable?, return_indices: boolean?): (Tensor, Tensor?)
    return fractionalMaxPool(input, kernel_size, output_size, output_ratio, return_indices, 3, "fractional_max_pool3d")
end

return M
