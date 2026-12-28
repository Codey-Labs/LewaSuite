--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Kernels.Pooling  naive correct max/avg pool2d
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local Registry = require(script.Parent.Registry)
local Store = require(script.Parent.Store)
local TensorStride = require(script.Parent.Parent.Core.Tensor.Stride)
local Enums = Types.Enums
type Kernel = Types.Kernel
type KernelContext = Types.KernelContext
local function makePoolKernel(opName: string, isMax: boolean): Kernel
    local kernel: Kernel = {
        name = opName,
        kind = Enums.KernelKind.Generic,
        signature = {operation = opName, dtype = nil, device = Enums.Device.CPU, inputCount = 1, outputCount = 1, kind = Enums.KernelKind.Generic},
        canExecute = function() return true end,
        execute = function(_, ctx: KernelContext)
            local input = ctx.inputs[1] :: Types.Tensor
            local c: Types.ExecutionContext = ctx.execution
            local kernelSz = c.kernel or {2, 2}
            local stride = c.stride or kernelSz
            local padding = c.padding or {0, 0}
            local KH = kernelSz[1]
            local KW = kernelSz[2]
            local N = input.shape[1]
            local C = input.shape[2]
            local H = input.shape[3]
            local W = input.shape[4]
            local H_out = math.floor((H + 2 * padding[1] - KH) / stride[1] + 1)
            local W_out = math.floor((W + 2 * padding[2] - KW) / stride[2] + 1)
            local out = ctx.outputs[1] :: Types.Tensor
            if not out then
                out = Tensor.new({N, C, H_out, W_out}, {dtype = input.dtype})
                ctx.outputs[1] = out
            end
            local outNumel = N * C * H_out * W_out
            local startIdx = 0
            local endIdx = outNumel
            if ctx.workRange then startIdx = ctx.workRange[1]; endIdx = ctx.workRange[2] end
            local oFlat = table.create(endIdx - startIdx)
            local inFlat = Store.readFlat(input)
            local inN, inC = C * H * W, H * W
            local padH, padW = padding[1], padding[2]
            local strideH, strideW = stride[1], stride[2]
            local checked = padH ~= 0 or padW ~= 0
            local countIncludePad = true
            if c.count_include_pad == false then countIncludePad = false end
            -- Task 650: walk the output coordinates instead of decomposing every flat
            -- index with three mods and three math.floor calls (measured 487 -> 56
            -- ns/output on 8x64x64 k2, identical elements), and read the input once.
            local tmp = startIdx
            local ow = tmp % W_out; tmp = tmp // W_out
            local oh = tmp % H_out; tmp = tmp // H_out
            local ch = tmp % C; tmp = tmp // C
            local n = tmp
            local oi = 0
            for _ = startIdx, endIdx - 1 do
                local base = n * inN + ch * inC
                local acc = if isMax then -math.huge else 0
                local valid = 0
                if checked then
                    local ihBase = oh * strideH - padH
                    local iwBase = ow * strideW - padW
                    for kh = 0, KH - 1 do
                        local ih = ihBase + kh
                        if ih >= 0 and ih < H then
                            local row = base + ih * W
                            for kw = 0, KW - 1 do
                                local iw = iwBase + kw
                                if iw >= 0 and iw < W then
                                    local v = inFlat[row + iw + 1]
                                    if isMax then
                                        if v > acc then acc = v end
                                    else
                                        acc += v
                                        valid += 1
                                    end
                                end
                            end
                        end
                    end
                    if not isMax then acc /= (if countIncludePad then KH * KW else valid) end
                elseif KH == 2 and KW == 2 then
                    local c0 = base + oh * strideH * W + ow * strideW
                    local v1 = inFlat[c0 + 1]
                    local v2 = inFlat[c0 + 2]
                    local v3 = inFlat[c0 + W + 1]
                    local v4 = inFlat[c0 + W + 2]
                    if isMax then
                        local m = v1
                        if v2 > m then m = v2 end
                        if v3 > m then m = v3 end
                        if v4 > m then m = v4 end
                        acc = m
                    else
                        acc = (v1 + v2 + v3 + v4) / 4
                    end
                else
                    local ihBase = oh * strideH
                    local iwBase = ow * strideW
                    for kh = 0, KH - 1 do
                        local row = base + (ihBase + kh) * W
                        for kw = 0, KW - 1 do
                            local v = inFlat[row + iwBase + kw + 1]
                            if isMax then
                                if v > acc then acc = v end
                            else
                                acc += v
                            end
                        end
                    end
                    if not isMax then acc /= (KH * KW) end
                end
                oi += 1
                oFlat[oi] = acc
                ow += 1
                if ow == W_out then
                    ow = 0
                    oh += 1
                    if oh == H_out then
                        oh = 0
                        ch += 1
                        if ch == C then
                            ch = 0
                            n += 1
                        end
                    end
                end
            end
            Store.storeSlice(out, startIdx, endIdx - startIdx, oFlat)
        end,
    }
    return kernel
end
Registry.Register(makePoolKernel("max_pool2d", true))
Registry.Register(makePoolKernel("avg_pool2d", false))
local function makePool3DKernel(opName: string, isMax: boolean): Kernel
    local kernel: Kernel = {
        name = opName,
        kind = Enums.KernelKind.Generic,
        signature = {operation = opName, dtype = nil, device = Enums.Device.CPU, inputCount = 1, outputCount = 1, kind = Enums.KernelKind.Generic},
        canExecute = function() return true end,
        execute = function(_, ctx: KernelContext)
            local input = ctx.inputs[1] :: Types.Tensor
            local c: Types.ExecutionContext = ctx.execution
            local kernelSz = c.kernel or {2, 2, 2}
            local stride = c.stride or kernelSz
            local padding = c.padding or {0, 0, 0}
            local KD, KH, KW = kernelSz[1], kernelSz[2], kernelSz[3]
            local N = input.shape[1]
            local C = input.shape[2]
            local D = input.shape[3]
            local H = input.shape[4]
            local W = input.shape[5]
            local D_out = math.floor((D + 2 * padding[1] - KD) / stride[1] + 1)
            local H_out = math.floor((H + 2 * padding[2] - KH) / stride[2] + 1)
            local W_out = math.floor((W + 2 * padding[3] - KW) / stride[3] + 1)
            local out = ctx.outputs[1] :: Types.Tensor
            if not out then
                out = Tensor.new({N, C, D_out, H_out, W_out}, {dtype = input.dtype})
                ctx.outputs[1] = out
            end
            local outNumel = N * C * D_out * H_out * W_out
            local startIdx = 0
            local endIdx = outNumel
            if ctx.workRange then startIdx = ctx.workRange[1]; endIdx = ctx.workRange[2] end
            local oFlat = table.create(endIdx - startIdx)
            local inFlat = Store.readFlat(input)
            local inN3 = C * D * H * W
            local inC3 = D * H * W
            local inD3 = H * W
            local padD, padH, padW = padding[1], padding[2], padding[3]
            local sD, sH, sW = stride[1], stride[2], stride[3]
            local checked = padD ~= 0 or padH ~= 0 or padW ~= 0
            local norm = KD * KH * KW
            local countIncludePad = true
            if c.count_include_pad == false then countIncludePad = false end
            -- Task 654: walk the output cursor and read the input once, as 650 did for
            -- the 2-D kernel. The old loop paid four mods, four math.floor calls and
            -- an index-table allocation on every tap.
            local tmp = startIdx
            local ow = tmp % W_out; tmp = tmp // W_out
            local oh = tmp % H_out; tmp = tmp // H_out
            local od = tmp % D_out; tmp = tmp // D_out
            local ch = tmp % C; tmp = tmp // C
            local n = tmp
            local oi = 0
            for _ = startIdx, endIdx - 1 do
                local base = n * inN3 + ch * inC3
                local acc = if isMax then -math.huge else 0
                local valid = 0
                if checked then
                    local dBase = od * sD - padD
                    local hBase = oh * sH - padH
                    local wBase = ow * sW - padW
                    for kd = 0, KD - 1 do
                        local id = dBase + kd
                        if id >= 0 and id < D then
                            local dRow = base + id * inD3
                            for kh = 0, KH - 1 do
                                local ih = hBase + kh
                                if ih >= 0 and ih < H then
                                    local hRow = dRow + ih * W
                                    for kw = 0, KW - 1 do
                                        local iw = wBase + kw
                                        if iw >= 0 and iw < W then
                                            local v = inFlat[hRow + iw + 1]
                                            if isMax then
                                                if v > acc then acc = v end
                                            else
                                                acc += v
                                                valid += 1
                                            end
                                        end
                                    end
                                end
                            end
                        end
                    end
                    if not isMax then acc /= (if countIncludePad then norm else valid) end
                else
                    local dBase = od * sD
                    local hBase = oh * sH
                    local wBase = ow * sW
                    for kd = 0, KD - 1 do
                        local dRow = base + (dBase + kd) * inD3
                        for kh = 0, KH - 1 do
                            local row = dRow + (hBase + kh) * W
                            for kw = 0, KW - 1 do
                                local v = inFlat[row + wBase + kw + 1]
                                if isMax then
                                    if v > acc then acc = v end
                                else
                                    acc += v
                                end
                            end
                        end
                    end
                    if not isMax then acc /= norm end
                end
                oi += 1
                oFlat[oi] = acc
                ow += 1
                if ow == W_out then
                    ow = 0
                    oh += 1
                    if oh == H_out then
                        oh = 0
                        od += 1
                        if od == D_out then
                            od = 0
                            ch += 1
                            if ch == C then
                                ch = 0
                                n += 1
                            end
                        end
                    end
                end
            end
            Store.storeSlice(out, startIdx, endIdx - startIdx, oFlat)
        end,
    }
    return kernel
end
Registry.Register(makePool3DKernel("max_pool3d", true))
Registry.Register(makePool3DKernel("avg_pool3d", false))
local function makeAdaptivePoolKernel(opName: string, ndim: number, isMax: boolean): Kernel
    local kernel: Kernel = {
        name = opName,
        kind = Enums.KernelKind.Generic,
        signature = {operation = opName, dtype = nil, device = Enums.Device.CPU, inputCount = 1, outputCount = 1, kind = Enums.KernelKind.Generic},
        canExecute = function() return true end,
        execute = function(_, ctx: KernelContext)
            local input = ctx.inputs[1] :: Types.Tensor
            local c: Types.ExecutionContext = ctx.execution
            local dims = ndim - 2
            local osRaw: number | {number}? = c.outputSize
            assert(osRaw ~= nil, "adaptive pool needs outputSize in context")
            local os: {number}
            if typeof(osRaw) == "number" then
                os = {}
                for _ = 1, dims do table.insert(os, osRaw) end
            else
                os = table.clone(osRaw :: {number})
            end
            local outShape: {number} = {input.shape[1], input.shape[2]}
            for e = 1, dims do table.insert(outShape, os[e]) end
            local inSpatial: {number} = {}
            for e = 1, dims do inSpatial[e] = input.shape[2 + e] end
            local out = ctx.outputs[1] :: Types.Tensor
            if not out then
                out = Tensor.new(outShape, {dtype = input.dtype})
                ctx.outputs[1] = out
            end
            local outStrides = TensorStride.Contiguous(outShape)
            local s, e2 = 0, out.numel
            if ctx.workRange then s = ctx.workRange[1]; e2 = ctx.workRange[2] end
            for li = s, e2 - 1 do
                local rem = li
                local oc: {number} = table.create(ndim, 0)
                for d = 1, ndim do
                    local cc = math.floor(rem / outStrides[d])
                    rem -= cc * outStrides[d]
                    oc[d] = cc
                end
                -- window bounds per spatial dim (torch adaptive formula)
                local lo: {number} = {}
                local hi: {number} = {}
                for e = 1, dims do
                    lo[e] = math.floor(oc[2 + e] * inSpatial[e] / os[e])
                    hi[e] = math.ceil((oc[2 + e] + 1) * inSpatial[e] / os[e])
                end
                local acc = if isMax then -math.huge else 0
                local count = 1
                local function visit(depth: number, idx: {number})
                    if depth > dims then
                        local v = input:get(idx)
                        if isMax then
                            if v > acc then acc = v end
                        else
                            acc += v
                        end
                        return
                    end
                    for k = lo[depth], hi[depth] - 1 do
                        idx[2 + depth] = k + 1
                        visit(depth + 1, idx)
                    end
                end
                local base: {number} = {oc[1] + 1, oc[2] + 1}
                for e = 1, dims do base[2 + e] = 1 end
                visit(1, base)
                if not isMax then
                    count = 1
                    for e = 1, dims do count *= (hi[e] - lo[e]) end
                    acc /= count
                end
                local oidx: {number} = table.create(ndim, 1)
                for d = 1, ndim do oidx[d] = oc[d] + 1 end
                out:set_(oidx, acc)
            end
        end,
    }
    return kernel
end
Registry.Register(makeAdaptivePoolKernel("adaptive_avg_pool2d", 4, false))
Registry.Register(makeAdaptivePoolKernel("adaptive_max_pool2d", 4, true))
Registry.Register(makeAdaptivePoolKernel("adaptive_avg_pool3d", 5, false))
Registry.Register(makeAdaptivePoolKernel("adaptive_max_pool3d", 5, true))
return {}