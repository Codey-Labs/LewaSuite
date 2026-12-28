--!strict
--!optimize 2
-- Task 620: cdist and pdist backward. These two bodies were duplicated verbatim in two dispatch tables in Execution/Router - the same
-- 24 lines twice per op - so they live here once instead. That is not cosmetic: a fix applied to one copy and not the other is a silent
-- wrong gradient on whichever path the caller happened to take, and 613's sweep is exactly the kind of work that edits one copy.
--
-- Both accumulate into BOTH operand gradients (cdist) or into both rows of one tensor (pdist), which is the Store.accumulator case
-- (task 616). The non-differentiable points are preserved as they were: p=1 at a tie gives sgn 0, and a zero distance contributes
-- nothing at all.
local Types = require(script.Parent.Parent.Types)
local Store = require(script.Parent.Parent.Kernels.Store)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)

local M = {}

local function signedTerm(scale: number, diff: number, p: number): number
    local sgn = if diff > 0 then 1 elseif diff < 0 then -1 else 0
    return scale * sgn * (math.abs(diff) ^ (p - 1))
end

-- dA[i, k] += sum_j d/dA[i,k] dist(a_i, b_j), and the same term negated into dB.
function M.cdist(a: Types.Tensor, b: Types.Tensor, grad: Types.Tensor, p: number): (Types.Tensor, Types.Tensor)
    local P, Mdim, R = a.shape[1], a.shape[2], b.shape[1]
    local aFlat = Store.readFlat(a)
    local bFlat = Store.readFlat(b)
    local gFlat = Store.readFlat(grad)
    local dA = Tensor.new({ P, Mdim }, { dtype = a.dtype }); dA:zero_()
    local dB = Tensor.new({ R, Mdim }, { dtype = a.dtype }); dB:zero_()
    local accA = Store.accumulator(dA)
    local accB = Store.accumulator(dB)
    for i = 1, P do
        local iA = (i - 1) * Mdim
        for j = 1, R do
            local g = gFlat[(i - 1) * R + j]
            if g ~= 0 then
                local jB = (j - 1) * Mdim
                local dist = 0
                for k = 1, Mdim do dist += math.abs(aFlat[iA + k] - bFlat[jB + k]) ^ p end
                dist = dist ^ (1 / p)
                if dist ~= 0 then
                    local scale = g / (dist ^ (p - 1))
                    for k = 1, Mdim do
                        local t = signedTerm(scale, aFlat[iA + k] - bFlat[jB + k], p)
                        Store.accumAdd(accA, iA + k, t)
                        Store.accumAdd(accB, jB + k, -t)
                    end
                end
            end
        end
    end
    Store.accumFlush(accA)
    Store.accumFlush(accB)
    return dA, dB
end

-- pdist's gradient is the same shape, with the pair index walking i<j in row-major order and both rows of x receiving it.
function M.pdist(x: Types.Tensor, grad: Types.Tensor, p: number): Types.Tensor
    local N, Mdim = x.shape[1], x.shape[2]
    local xFlat = Store.readFlat(x)
    local gFlat = Store.readFlat(grad)
    local d = Tensor.new({ N, Mdim }, { dtype = x.dtype }); d:zero_()
    local acc = Store.accumulator(d)
    local li = 0
    for i = 1, N do
        local iX = (i - 1) * Mdim
        for j = i + 1, N do
            li += 1
            local g = gFlat[li]
            if g ~= 0 then
                local jX = (j - 1) * Mdim
                local dist = 0
                for k = 1, Mdim do dist += math.abs(xFlat[iX + k] - xFlat[jX + k]) ^ p end
                dist = dist ^ (1 / p)
                if dist ~= 0 then
                    local scale = g / (dist ^ (p - 1))
                    for k = 1, Mdim do
                        local t = signedTerm(scale, xFlat[iX + k] - xFlat[jX + k], p)
                        Store.accumAdd(acc, iX + k, t)
                        Store.accumAdd(acc, jX + k, -t)
                    end
                end
            end
        end
    end
    Store.accumFlush(acc)
    return d
end

return M
