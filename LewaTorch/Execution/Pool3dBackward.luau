--!strict
--!optimize 2
-- Task 630: the 3-D pooling backwards. Both are scatters - every output position writes into a window of the input - so unlike the conv
-- backward (a gather) they need Store.accumulator, and that is exactly the treatment max_pool2d/avg_pool2d got in 618 while their 3-D
-- siblings kept the per-element get/set_ path. They live together because they differ only in how the target cell is chosen: avg adds a
-- share to every in-bounds tap, max recomputes the argmax and adds the whole gradient to the winner.
local Types = require(script.Parent.Parent.Types)
local Store = require(script.Parent.Parent.Kernels.Store)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)

local M = {}

local function geometry(input: Types.Tensor, grad: Types.Tensor, kernel: {number}, stride: {number}, padding: {number})
    return input.shape[1], input.shape[2], input.shape[3], input.shape[4], input.shape[5],
        grad.shape[3], grad.shape[4], grad.shape[5],
        kernel[1], kernel[2], kernel[3], stride[1], stride[2], stride[3], padding[1], padding[2], padding[3]
end

function M.avg(input: Types.Tensor, grad: Types.Tensor, kernel: {number}, stride: {number}, padding: {number}, countIncludePad: boolean?): Types.Tensor
    if countIncludePad == nil then countIncludePad = true end
    local N, C, D, H, W, D_out, H_out, W_out, KD, KH, KW, st1, st2, st3, pd1, pd2, pd3 =
        geometry(input, grad, kernel, stride, padding)
    local gFlat = Store.readFlat(grad)
    local gradInput = Tensor.new(input.shape, { dtype = input.dtype }); gradInput:zero_()
    local acc = Store.accumulator(gradInput)
    local area = KD * KH * KW
    local HW, DHW = H * W, D * H * W
    local planeOut, spatialOut = H_out * W_out, D_out * H_out * W_out
    for n = 1, N do for ch = 1, C do
        local outBase = ((n - 1) * C + (ch - 1)) * spatialOut
        local inBase = ((n - 1) * C + (ch - 1)) * DHW
        for od = 1, D_out do
            local dBase = outBase + (od - 1) * planeOut
            for oh = 1, H_out do
                local rowBase = dBase + (oh - 1) * W_out
                for ow = 1, W_out do
                    local g = gFlat[rowBase + ow]
                    if g ~= 0 then
                        local divisor = area
                        if countIncludePad == false then
                            local dLo = (od - 1) * st1 - pd1 + 1
                            local hLo = (oh - 1) * st2 - pd2 + 1
                            local wLo = (ow - 1) * st3 - pd3 + 1
                            local vd = math.min(dLo + KD - 1, D) - math.max(dLo, 1) + 1
                            local vh = math.min(hLo + KH - 1, H) - math.max(hLo, 1) + 1
                            local vw = math.min(wLo + KW - 1, W) - math.max(wLo, 1) + 1
                            if vd < 0 then vd = 0 end
                            if vh < 0 then vh = 0 end
                            if vw < 0 then vw = 0 end
                            divisor = vd * vh * vw
                        end
                        local share = if divisor > 0 then g / divisor else 0
                        for kd = 1, KD do
                            local id = (od - 1) * st1 - pd1 + kd
                            if id >= 1 and id <= D then
                                local idBase = inBase + (id - 1) * HW
                                for kh = 1, KH do
                                    local ih = (oh - 1) * st2 - pd2 + kh
                                    if ih >= 1 and ih <= H then
                                        local ihBase = idBase + (ih - 1) * W
                                        for kw = 1, KW do
                                            local iw = (ow - 1) * st3 - pd3 + kw
                                            if iw >= 1 and iw <= W then
                                                Store.accumAdd(acc, ihBase + iw, share)
                                            end
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
    end end
    Store.accumFlush(acc)
    return gradInput
end

function M.max(input: Types.Tensor, grad: Types.Tensor, kernel: {number}, stride: {number}, padding: {number}): Types.Tensor
    local N, C, D, H, W, D_out, H_out, W_out, KD, KH, KW, st1, st2, st3, pd1, pd2, pd3 =
        geometry(input, grad, kernel, stride, padding)
    local xFlat = Store.readFlat(input)
    local gFlat = Store.readFlat(grad)
    local gradInput = Tensor.new(input.shape, { dtype = input.dtype }); gradInput:zero_()
    local acc = Store.accumulator(gradInput)
    local HW, DHW = H * W, D * H * W
    local planeOut, spatialOut = H_out * W_out, D_out * H_out * W_out
    for n = 1, N do for ch = 1, C do
        local outBase = ((n - 1) * C + (ch - 1)) * spatialOut
        local inBase = ((n - 1) * C + (ch - 1)) * DHW
        for od = 1, D_out do
            local dBase = outBase + (od - 1) * planeOut
            for oh = 1, H_out do
                local rowBase = dBase + (oh - 1) * W_out
                for ow = 1, W_out do
                    local gv = gFlat[rowBase + ow]
                    if gv ~= 0 then
                        local bestV = -math.huge
                        local bestAt = 0
                        -- Strictly-greater wins, so ties pick the first tap in (kd, kh, kw) order, as the per-element loop did.
                        for kd = 1, KD do
                            local id = (od - 1) * st1 - pd1 + kd
                            if id >= 1 and id <= D then
                                local idBase = inBase + (id - 1) * HW
                                for kh = 1, KH do
                                    local ih = (oh - 1) * st2 - pd2 + kh
                                    if ih >= 1 and ih <= H then
                                        local ihBase = idBase + (ih - 1) * W
                                        for kw = 1, KW do
                                            local iw = (ow - 1) * st3 - pd3 + kw
                                            if iw >= 1 and iw <= W then
                                                local at = ihBase + iw
                                                local v = xFlat[at]
                                                if v > bestV then bestV = v; bestAt = at end
                                            end
                                        end
                                    end
                                end
                            end
                        end
                        if bestAt ~= 0 then Store.accumAdd(acc, bestAt, gv) end
                    end
                end
            end
        end
    end end
    Store.accumFlush(acc)
    return gradInput
end

return M
