--!strict
--!optimize 2
-- Task 224: conv_transpose2d/3d backward. dx is the swapped-weight conv2d gather of grad
-- and dw is the input/grad correlation; both now read operands flat once and write the
-- result through Store.storeSlice. M.reference keeps the old per-element get/set loops
-- (selectable with _G.__lewaTorchConvTransposeBwdRef = true) for exact parity and timing probes.
local Types = require(script.Parent.Parent.Types)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local Store = require(script.Parent.Parent.Kernels.Store)

local M = {}

function M.reference(input: Types.Tensor, weight: Types.Tensor, grad: Types.Tensor, stride: {number}, padding: {number}, dilation: {number}, dims: number): (Types.Tensor, Types.Tensor)
    local N, C_in = input.shape[1], input.shape[2]
    local C_out = weight.shape[2]
    local inS: {number} = {}
    local kS: {number} = {}
    for e = 1, dims do
        inS[e] = input.shape[2 + e]
        kS[e] = weight.shape[2 + e]
    end
    local outS: {number} = {}
    for e = 1, dims do outS[e] = grad.shape[2 + e] end
    local dInput = Tensor.new(input.shape, {dtype = input.dtype})
    dInput:zero_()
    local dWeight = Tensor.new(weight.shape, {dtype = weight.dtype})
    dWeight:zero_()
    if dims == 2 then
        for n=1,N do for ci=1,C_in do for ih=1,inS[1] do for iw=1,inS[2] do
            local acc = 0
            for co=1,C_out do
                for kh=1,kS[1] do
                    local oh = (ih - 1) * stride[1] - padding[1] + (kh - 1) * dilation[1] + 1
                    if oh >= 1 and oh <= outS[1] then
                        for kw=1,kS[2] do
                            local ow = (iw - 1) * stride[2] - padding[2] + (kw - 1) * dilation[2] + 1
                            if ow >= 1 and ow <= outS[2] then
                                acc += grad:get({n, co, oh, ow}) * weight:get({ci, co, kh, kw})
                            end
                        end
                    end
                end
            end
            dInput:set_({n, ci, ih, iw}, acc)
        end end end end
        for ci=1,C_in do for co=1,C_out do for kh=1,kS[1] do for kw=1,kS[2] do
            local acc = 0
            for n=1,N do for ih=1,inS[1] do
                local oh = (ih - 1) * stride[1] - padding[1] + (kh - 1) * dilation[1] + 1
                if oh >= 1 and oh <= outS[1] then
                    for iw=1,inS[2] do
                        local ow = (iw - 1) * stride[2] - padding[2] + (kw - 1) * dilation[2] + 1
                        if ow >= 1 and ow <= outS[2] then
                            acc += input:get({n, ci, ih, iw}) * grad:get({n, co, oh, ow})
                        end
                    end
                end
            end end
            dWeight:set_({ci, co, kh, kw}, acc)
        end end end end
    else
        for n=1,N do for ci=1,C_in do for id=1,inS[1] do for ih=1,inS[2] do for iw=1,inS[3] do
            local acc = 0
            for co=1,C_out do
                for kd=1,kS[1] do
                    local od = (id - 1) * stride[1] - padding[1] + (kd - 1) * dilation[1] + 1
                    if od >= 1 and od <= outS[1] then
                        for kh=1,kS[2] do
                            local oh = (ih - 1) * stride[2] - padding[2] + (kh - 1) * dilation[2] + 1
                            if oh >= 1 and oh <= outS[2] then
                                for kw=1,kS[3] do
                                    local ow = (iw - 1) * stride[3] - padding[3] + (kw - 1) * dilation[3] + 1
                                    if ow >= 1 and ow <= outS[3] then
                                        acc += grad:get({n, co, od, oh, ow}) * weight:get({ci, co, kd, kh, kw})
                                    end
                                end
                            end
                        end
                    end
                end
            end
            dInput:set_({n, ci, id, ih, iw}, acc)
        end end end end end
        for ci=1,C_in do for co=1,C_out do for kd=1,kS[1] do for kh=1,kS[2] do for kw=1,kS[3] do
            local acc = 0
            for n=1,N do for id=1,inS[1] do
                local od = (id - 1) * stride[1] - padding[1] + (kd - 1) * dilation[1] + 1
                if od >= 1 and od <= outS[1] then
                    for ih=1,inS[2] do
                        local oh = (ih - 1) * stride[2] - padding[2] + (kh - 1) * dilation[2] + 1
                        if oh >= 1 and oh <= outS[2] then
                            for iw=1,inS[3] do
                                local ow = (iw - 1) * stride[3] - padding[3] + (kw - 1) * dilation[3] + 1
                                if ow >= 1 and ow <= outS[3] then
                                    acc += input:get({n, ci, id, ih, iw}) * grad:get({n, co, od, oh, ow})
                                end
                            end
                        end
                    end
                end
            end end
            dWeight:set_({ci, co, kd, kh, kw}, acc)
        end end end end end
    end
    return dInput, dWeight
end

local function spanImpl(input: Types.Tensor, weight: Types.Tensor, grad: Types.Tensor, stride: {number}, padding: {number}, dilation: {number}, dims: number): (Types.Tensor, Types.Tensor)
    local N, C_in = input.shape[1], input.shape[2]
    local C_out = weight.shape[2]
    local inS: {number} = {}
    local outS: {number} = {}
    local kS: {number} = {}
    for e = 1, dims do
        inS[e] = input.shape[2 + e]
        outS[e] = grad.shape[2 + e]
        kS[e] = weight.shape[2 + e]
    end
    local xFlat = Store.readFlat(input)
    local gFlat = Store.readFlat(grad)
    local wFlat = Store.readFlat(weight)
    local diFlat = table.create(input.numel, 0)
    local dwFlat = table.create(weight.numel, 0)
    if dims == 2 then
        local H, W = inS[1], inS[2]
        local KH, KW = kS[1], kS[2]
        local Ho, Wo = outS[1], outS[2]
        local stH, stW = stride[1], stride[2]
        local pdH, pdW = padding[1], padding[2]
        local dlH, dlW = dilation[1], dilation[2]
        local gSpan = C_out * Ho * Wo
        local xSpan = C_in * H * W
        local idx = 0
        for n = 1, N do
            local nG = (n - 1) * gSpan
            for ci = 1, C_in do
                for ih = 1, H do
                    for iw = 1, W do
                        local a = 0
                        for co = 1, C_out do
                            local gC = nG + (co - 1) * Ho * Wo
                            local wC = ((ci - 1) * C_out + (co - 1)) * KH * KW
                            for kh = 1, KH do
                                local oh = (ih - 1) * stH - pdH + (kh - 1) * dlH + 1
                                if oh >= 1 and oh <= Ho then
                                    local gRow = gC + (oh - 1) * Wo
                                    local wRow = wC + (kh - 1) * KW
                                    for kw = 1, KW do
                                        local ow = (iw - 1) * stW - pdW + (kw - 1) * dlW + 1
                                        if ow >= 1 and ow <= Wo then
                                            a += gFlat[gRow + ow] * wFlat[wRow + kw]
                                        end
                                    end
                                end
                            end
                        end
                        idx += 1
                        diFlat[idx] = a
                    end
                end
            end
        end
        local widx = 0
        for ci = 1, C_in do
            for co = 1, C_out do
                for kh = 1, KH do
                    for kw = 1, KW do
                        local a = 0
                        for n = 1, N do
                            local nG = (n - 1) * gSpan
                            local nX = (n - 1) * xSpan + (ci - 1) * H * W
                            for ih = 1, H do
                                local oh = (ih - 1) * stH - pdH + (kh - 1) * dlH + 1
                                if oh >= 1 and oh <= Ho then
                                    local gRow0 = nG + (co - 1) * Ho * Wo + (oh - 1) * Wo
                                    local xRow = nX + (ih - 1) * W
                                    for iw = 1, W do
                                        local ow = (iw - 1) * stW - pdW + (kw - 1) * dlW + 1
                                        if ow >= 1 and ow <= Wo then
                                            a += xFlat[xRow + iw] * gFlat[gRow0 + ow]
                                        end
                                    end
                                end
                            end
                        end
                        widx += 1
                        dwFlat[widx] = a
                    end
                end
            end
        end
    else
        local D, H, W = inS[1], inS[2], inS[3]
        local KD, KH, KW = kS[1], kS[2], kS[3]
        local Do, Ho, Wo = outS[1], outS[2], outS[3]
        local stD, stH, stW = stride[1], stride[2], stride[3]
        local pdD, pdH, pdW = padding[1], padding[2], padding[3]
        local dlD, dlH, dlW = dilation[1], dilation[2], dilation[3]
        local gSpan = C_out * Do * Ho * Wo
        local xSpan = C_in * D * H * W
        local idx = 0
        for n = 1, N do
            local nG = (n - 1) * gSpan
            for ci = 1, C_in do
                local wCi = (ci - 1) * C_out * KD * KH * KW
                for id = 1, D do
                    for ih = 1, H do
                        for iw = 1, W do
                            local a = 0
                            for co = 1, C_out do
                                local gC = nG + (co - 1) * Do * Ho * Wo
                                local wC = wCi + (co - 1) * KD * KH * KW
                                for kd = 1, KD do
                                    local od = (id - 1) * stD - pdD + (kd - 1) * dlD + 1
                                    if od >= 1 and od <= Do then
                                        local gD = gC + (od - 1) * Ho * Wo
                                        local wD = wC + (kd - 1) * KH * KW
                                        for kh = 1, KH do
                                            local oh = (ih - 1) * stH - pdH + (kh - 1) * dlH + 1
                                            if oh >= 1 and oh <= Ho then
                                                local gRow = gD + (oh - 1) * Wo
                                                local wRow = wD + (kh - 1) * KW
                                                for kw = 1, KW do
                                                    local ow = (iw - 1) * stW - pdW + (kw - 1) * dlW + 1
                                                    if ow >= 1 and ow <= Wo then
                                                        a += gFlat[gRow + ow] * wFlat[wRow + kw]
                                                    end
                                                end
                                            end
                                        end
                                    end
                                end
                            end
                            idx += 1
                            diFlat[idx] = a
                        end
                    end
                end
            end
        end
        local widx = 0
        for ci = 1, C_in do
            for co = 1, C_out do
                for kd = 1, KD do
                    for kh = 1, KH do
                        for kw = 1, KW do
                            local a = 0
                            for n = 1, N do
                                local nG = (n - 1) * gSpan
                                local nX = (n - 1) * xSpan + (ci - 1) * D * H * W
                                for id = 1, D do
                                    local od = (id - 1) * stD - pdD + (kd - 1) * dlD + 1
                                    if od >= 1 and od <= Do then
                                        local gOD = nG + (co - 1) * Do * Ho * Wo + (od - 1) * Ho * Wo
                                        local xD = nX + (id - 1) * H * W
                                        for ih = 1, H do
                                            local oh = (ih - 1) * stH - pdH + (kh - 1) * dlH + 1
                                            if oh >= 1 and oh <= Ho then
                                                local gRow0 = gOD + (oh - 1) * Wo
                                                local xRow = xD + (ih - 1) * W
                                                for iw = 1, W do
                                                    local ow = (iw - 1) * stW - pdW + (kw - 1) * dlW + 1
                                                    if ow >= 1 and ow <= Wo then
                                                        a += xFlat[xRow + iw] * gFlat[gRow0 + ow]
                                                    end
                                                end
                                            end
                                        end
                                    end
                                end
                            end
                            widx += 1
                            dwFlat[widx] = a
                        end
                    end
                end
            end
        end
    end
    local dInput = Tensor.new(input.shape, {dtype = input.dtype})
    Store.storeSlice(dInput, 0, dInput.numel, diFlat)
    local dWeight = Tensor.new(weight.shape, {dtype = weight.dtype})
    Store.storeSlice(dWeight, 0, dWeight.numel, dwFlat)
    return dInput, dWeight
end

function M.run(input: Types.Tensor, weight: Types.Tensor, grad: Types.Tensor, stride: {number}, padding: {number}, dilation: {number}, dims: number): (Types.Tensor, Types.Tensor)
    if rawget(_G, "__lewaTorchConvTransposeBwdRef") == true then
        return M.reference(input, weight, grad, stride, padding, dilation, dims)
    end
    return spanImpl(input, weight, grad, stride, padding, dilation, dims)
end

return M
