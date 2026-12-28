--!strict
--!optimize 2
-- Task 621: kron and bilinear backward. Both are products of two factors, both accumulate, and kron's body was duplicated
-- verbatim in two dispatch tables (the same shape of problem 620 found for cdist/pdist), so they live here once.
--
-- kron forward is out[(i1-1)*n1+j1, (i2-1)*n2+j2] = a[i1,i2] * b[j1,j2]. Its gradient is a sum over the other factor, which
-- means every destination cell is written exactly once with a full sum, so the accumulation here is only about reading flat.
-- bilinear forward is out[b,o] = sum_{i,j} w[o,i,j] * x1[b,i] * x2[b,j]; all three gradients accumulate over (b,o) or over (i,j).
local Types = require(script.Parent.Parent.Types)
local Store = require(script.Parent.Parent.Kernels.Store)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)

local M = {}

function M.kron(a: Types.Tensor, b: Types.Tensor, grad: Types.Tensor): (Types.Tensor, Types.Tensor)
    local m1, m2 = a.shape[1], a.shape[2]
    local n1, n2 = b.shape[1], b.shape[2]
    local aFlat = Store.readFlat(a)
    local bFlat = Store.readFlat(b)
    local gFlat = Store.readFlat(grad)
    local rowStride = m2 * n2
    local dA = Tensor.new({ m1, m2 }, { dtype = a.dtype }); dA:zero_()
    local dB = Tensor.new({ n1, n2 }, { dtype = a.dtype }); dB:zero_()
    local accA = Store.accumulator(dA)
    local accB = Store.accumulator(dB)
    for i1 = 1, m1 do
        for i2 = 1, m2 do
            local acc = 0
            for j1 = 1, n1 do
                local gRow = ((i1 - 1) * n1 + j1 - 1) * rowStride
                local bRow = (j1 - 1) * n2
                for j2 = 1, n2 do
                    acc += gFlat[gRow + (i2 - 1) * n2 + j2] * bFlat[bRow + j2]
                end
            end
            Store.accumAdd(accA, (i1 - 1) * m2 + i2, acc)
        end
    end
    for j1 = 1, n1 do
        for j2 = 1, n2 do
            local acc = 0
            for i1 = 1, m1 do
                local gRow = ((i1 - 1) * n1 + j1 - 1) * rowStride
                local aRow = (i1 - 1) * m2
                for i2 = 1, m2 do
                    acc += gFlat[gRow + (i2 - 1) * n2 + j2] * aFlat[aRow + i2]
                end
            end
            Store.accumAdd(accB, (j1 - 1) * n2 + j2, acc)
        end
    end
    Store.accumFlush(accA)
    Store.accumFlush(accB)
    return dA, dB
end

function M.bilinear(x1: Types.Tensor, x2: Types.Tensor, w: Types.Tensor, grad: Types.Tensor): (Types.Tensor, Types.Tensor, Types.Tensor)
    local B, I1, I2, O = x1.shape[1], x1.shape[2], x2.shape[2], w.shape[1]
    local x1Flat = Store.readFlat(x1)
    local x2Flat = Store.readFlat(x2)
    local wFlat = Store.readFlat(w)
    local gFlat = Store.readFlat(grad)
    local dW = Tensor.new({ O, I1, I2 }, { dtype = w.dtype }); dW:zero_()
    local dX1 = Tensor.new({ B, I1 }, { dtype = x1.dtype }); dX1:zero_()
    local dX2 = Tensor.new({ B, I2 }, { dtype = x2.dtype }); dX2:zero_()
    local accW = Store.accumulator(dW)
    local acc1 = Store.accumulator(dX1)
    local acc2 = Store.accumulator(dX2)
    local wPlane = I1 * I2
    for b = 1, B do
        local x1Base = (b - 1) * I1
        local x2Base = (b - 1) * I2
        for o = 1, O do
            local g = gFlat[(b - 1) * O + o]
            if g ~= 0 then
                local wBase = (o - 1) * wPlane
                for i = 1, I1 do
                    local a = x1Flat[x1Base + i]
                    local wRow = wBase + (i - 1) * I2
                    for j = 1, I2 do
                        local wv = wFlat[wRow + j]
                        local c = x2Flat[x2Base + j]
                        Store.accumAdd(accW, wRow + j, g * a * c)
                        Store.accumAdd(acc1, x1Base + i, g * wv * c)
                        Store.accumAdd(acc2, x2Base + j, g * wv * a)
                    end
                end
            end
        end
    end
    Store.accumFlush(accW)
    Store.accumFlush(acc1)
    Store.accumFlush(acc2)
    return dX1, dX2, dW
end

return M
