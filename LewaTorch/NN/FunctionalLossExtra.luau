--!strict
-- LewaTorch.NN.FunctionalLossExtra
-- Extra loss functions merged into NN.Functional. Class labels use 1-based
-- indices, matching the rest of LewaTorch.
local Types = require(script.Parent.Parent.Types)
local ExtraCommon = require(script.Parent.Parent.ExtraCommon)
local Enums = Types.Enums
type Tensor = Types.Tensor
export type Reduction = "mean" | "sum" | "none"
local M = {}

local function checkReduction(reduction: Reduction?, name: string): Reduction
    local r = if reduction == nil then "mean" else reduction
    assert(r == "mean" or r == "sum" or r == "none", name .. ': reduction must be "mean", "sum" or "none"')
    return r :: Reduction
end

local function finishLoss(vals: {number}, outShape: {number}, reduction: string): Tensor
    local sum = 0
    for i = 1, #vals do sum += vals[i] end
    if reduction == "none" then
        return ExtraCommon.fromFlat(outShape, vals, Enums.DType.Float32)
    end
    if reduction == "mean" then
        sum = if #vals > 0 then sum / #vals else 0
    end
    return ExtraCommon.scalar(sum, Enums.DType.Float32)
end

local function softplus(t: number): number
    if t > 30 then return t end
    return math.log(1 + math.exp(t))
end

function M.multi_margin_loss(input: Tensor, target: Tensor, p: number?, margin: number?, weight: Tensor?, reduction: Reduction?): Tensor
    local x = ExtraCommon.check(input, "multi_margin_loss")
    local tgt = ExtraCommon.check(target, "multi_margin_loss target")
    local pv = if p == nil then 1 else p
    local mv = if margin == nil then 1.0 else margin
    assert(pv == 1 or pv == 2, "multi_margin_loss: p must be 1 or 2")
    local red = checkReduction(reduction, "multi_margin_loss")
    local C = x.shape[x.ndim]
    local samples = math.floor(x.numel / C)
    local xv = x:to_table()
    local tv = tgt:to_table()
    assert(#tv == samples, "multi_margin_loss: target must have " .. samples .. " elements")
    local wv = nil
    if weight ~= nil then
        wv = ExtraCommon.check(weight, "multi_margin_loss weight"):to_table()
        assert(#wv == C, "multi_margin_loss: weight must have C elements")
    end
    local vals = table.create(samples, 0)
    for i = 0, samples - 1 do
        local ti = tv[i + 1]
        assert(ti == math.floor(ti) and ti >= 1 and ti <= C, "multi_margin_loss: target class out of range")
        local base = i * C
        local xt = xv[base + ti]
        local sum = 0
        for j = 1, C do
            if j ~= ti then
                local d = mv - xt + xv[base + j]
                if d > 0 then
                    local term = if pv == 1 then d else d * d
                    if wv ~= nil then term *= wv[j] end
                    sum += term
                end
            end
        end
        vals[i + 1] = sum / C
    end
    local outShape = if x.ndim == 1 then {} else { samples }
    return finishLoss(vals, outShape, red)
end

function M.soft_margin_loss(input: Tensor, target: Tensor, reduction: Reduction?): Tensor
    local x = ExtraCommon.check(input, "soft_margin_loss")
    local tgt = ExtraCommon.check(target, "soft_margin_loss target")
    assert(x.numel == tgt.numel, "soft_margin_loss: input and target must have the same number of elements")
    local red = checkReduction(reduction, "soft_margin_loss")
    local xv = x:to_table()
    local tv = tgt:to_table()
    local vals = table.create(#xv)
    for i = 1, #xv do
        vals[i] = softplus(-tv[i] * xv[i])
    end
    return finishLoss(vals, x.shape, red)
end

function M.multi_label_margin_loss(input: Tensor, target: Tensor, reduction: Reduction?): Tensor
    local x = ExtraCommon.check(input, "multi_label_margin_loss")
    local tgt = ExtraCommon.check(target, "multi_label_margin_loss target")
    assert(x.ndim == 1 or x.ndim == 2, "multi_label_margin_loss: input must be 1-D or 2-D")
    local C = x.shape[x.ndim]
    local samples = math.floor(x.numel / C)
    local tv = tgt:to_table()
    assert(#tv >= samples and #tv % samples == 0, "multi_label_margin_loss: target has wrong size")
    local perSample = math.floor(#tv / samples)
    local xv = x:to_table()
    local red = checkReduction(reduction, "multi_label_margin_loss")
    local vals = table.create(samples, 0)
    for i = 0, samples - 1 do
        local base = i * C
        local tbase = i * perSample
        local inTarget = {}
        local labels = {}
        for k = 0, perSample - 1 do
            local lab = tv[tbase + k + 1]
            if lab > 0 then
                assert(lab == math.floor(lab) and lab <= C, "multi_label_margin_loss: label out of range")
                if not inTarget[lab] then
                    inTarget[lab] = true
                    labels[#labels + 1] = lab
                end
            end
        end
        local sum = 0
        for _, lab in ipairs(labels) do
            local xlab = xv[base + lab]
            for j = 1, C do
                if not inTarget[j] then
                    local d = 1 - xlab + xv[base + j]
                    if d > 0 then sum += d * d end
                end
            end
        end
        vals[i + 1] = sum / C
    end
    local outShape = if x.ndim == 1 then {} else { samples }
    return finishLoss(vals, outShape, red)
end

local function defaultPairwise(a: Tensor, b: Tensor, name: string): {number}
    assert(a.numel == b.numel, name .. ": inputs must have the same number of elements")
    local batch = if a.ndim >= 2 then a.shape[1] else 1
    local D = math.floor(a.numel / batch)
    local av = a:to_table()
    local bv = b:to_table()
    local out = table.create(batch)
    for n = 0, batch - 1 do
        local sum = 0
        for d = 0, D - 1 do
            local diff = av[n * D + d + 1] - bv[n * D + d + 1]
            sum += diff * diff
        end
        out[n + 1] = math.sqrt(sum)
    end
    return out
end

local function pairDists(anchor: Tensor, other: Tensor, distance_function: ((Tensor, Tensor) -> Tensor)?, name: string): {number}
    if distance_function ~= nil then
        assert(type(distance_function) == "function", name .. ": distance_function must be a function")
        local d = (distance_function :: (Tensor, Tensor) -> Tensor)(anchor, other)
        assert(ExtraCommon.isTensor(d), name .. ": distance_function must return a Tensor")
        return (d :: Tensor):to_table()
    end
    return defaultPairwise(anchor, other, name)
end

function M.triplet_margin_with_distance_loss(anchor: Tensor, positive: Tensor, negative: Tensor, distance_function: ((Tensor, Tensor) -> Tensor)?, margin: number?, swap: boolean?, reduction: Reduction?): Tensor
    local name = "triplet_margin_with_distance_loss"
    local a = ExtraCommon.check(anchor, name)
    local pos = ExtraCommon.check(positive, name)
    local neg = ExtraCommon.check(negative, name)
    local mv = if margin == nil then 1.0 else margin
    local red = checkReduction(reduction, name)
    local dp = pairDists(a, pos, distance_function, name)
    local dn = pairDists(a, neg, distance_function, name)
    if swap == true then
        local dswap = pairDists(pos, neg, distance_function, name)
        assert(#dswap == #dn, name .. ": distance outputs must have the same length")
        for i = 1, #dn do
            if dswap[i] < dn[i] then dn[i] = dswap[i] end
        end
    end
    assert(#dp == #dn, name .. ": distance outputs must have the same length")
    local vals = table.create(#dp)
    for i = 1, #dp do
        local v = mv + dp[i] - dn[i]
        vals[i] = if v > 0 then v else 0
    end
    return finishLoss(vals, { #vals }, red)
end

return M
