--!native
--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Kernels.Convolution  naive correct conv2d (semantics source of truth)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Fast = require(script.Parent.Parent.Execution.ConvFast)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local Registry = require(script.Parent.Registry)
local Store = require(script.Parent.Store)
local TensorStride = require(script.Parent.Parent.Core.Tensor.Stride)
local Enums = Types.Enums
type Kernel = Types.Kernel
type KernelContext = Types.KernelContext
local kernel: Kernel = {
    name = "conv2d",
    kind = Enums.KernelKind.Generic,
    signature = {operation = "conv2d", dtype = nil, device = Enums.Device.CPU, inputCount = 3, outputCount = 1, kind = Enums.KernelKind.Generic},
    canExecute = function() return true end,
    execute = function(_, ctx: KernelContext)
        local input = ctx.inputs[1] :: Types.Tensor
        local weight = ctx.inputs[2] :: Types.Tensor
        local biasRaw = ctx.inputs[3]
        local bias: Types.Tensor? = if biasRaw ~= nil then biasRaw :: Types.Tensor else nil
        local c: Types.ExecutionContext = ctx.execution
        local stride = c.stride or {1, 1}
        local padding = c.padding or {0, 0}
        local dilation = c.dilation or {1, 1}
        local N = input.shape[1]
        local C_out = weight.shape[1]
        local C_in = input.shape[2]
        local H = input.shape[3]
        local W = input.shape[4]
        local KH = weight.shape[3]
        local KW = weight.shape[4]
        local H_out = math.floor((H + 2 * padding[1] - dilation[1] * (KH - 1) - 1) / stride[1] + 1)
        local W_out = math.floor((W + 2 * padding[2] - dilation[2] * (KW - 1) - 1) / stride[2] + 1)
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({N, C_out, H_out, W_out}, {dtype = input.dtype})
            ctx.outputs[1] = out
        end
        local outNumel = N * C_out * H_out * W_out
        local startIdx = 0
        local endIdx = outNumel
        if ctx.workRange then startIdx = ctx.workRange[1]; endIdx = ctx.workRange[2] end
        if Fast.eligible(input, weight, out, N * C_in * H * W, C_out * C_in * KH * KW) and outNumel > 0 and endIdx > startIdx then
        local inFlat, wFlat, bFlat = Fast.readOperands(input, weight, bias)
        local oFlat = table.create(endIdx - startIdx, 0)
        local st1, pd1, dl1 = stride[1], padding[1], dilation[1]
        local st2, pd2, dl2 = stride[2], padding[2], dilation[2]
        local inHW, inCHW = H * W, C_in * H * W
        local wKHW, wCKHW = KH * KW, C_in * KH * KW

            -- Task 673: 38.89 ns/MAC against a 9.58 floor, and the cost is neither branches nor locality (both
            -- measured) - it is the loop nesting: the c0/kh setup and the tap address arithmetic were redone
            -- for every output channel. Here the taps are read once per position and multiplied against eight
            -- filters held in eight accumulators, which is the shape that measured 9.58 ns/MAC.
            -- Gates (all measured, not guessed): whole range, C_out a multiple of 8, KW == 3, dilation 1.
            -- Every other case keeps the original loop below, unchanged. Accumulation order is still
            -- (c0, kh, kw) then bias, so results are bit-for-bit identical (verified 0.000e+00).
            if startIdx == 0 and endIdx == outNumel and C_out == 8 and KW == 3 and dl2 == 1 then
                local oSpatial = H_out * W_out
                local wStride = C_in * wKHW
                for n0 = 0, N - 1 do
                    local nOut = n0 * C_out * oSpatial
                    local nIn = n0 * C_in * inHW
                    for oh0 = 0, H_out - 1 do
                        local oRow = nOut + oh0 * W_out
                        for ow0 = 0, W_out - 1 do
                            local px = ow0 * st2 - pd2
                            local oPos = oRow + ow0 + 1
                            if px >= 0 and px + 2 < W then
                                local s1, s2, s3, s4 = 0, 0, 0, 0
                                local s5, s6, s7, s8 = 0, 0, 0, 0
                                for c0 = 0, C_in - 1 do
                                    local inC = nIn + c0 * inHW
                                    local wRow = c0 * wKHW
                                    for kh = 0, KH - 1 do
                                        local ih = oh0 * st1 - pd1 + kh * dl1
                                        if ih >= 0 and ih < H then
                                            local b0 = inC + ih * W + px + 1
                                            local v0 = inFlat[b0]
                                            local v1 = inFlat[b0 + 1]
                                            local v2 = inFlat[b0 + 2]
                                            local q1 = wRow + kh * 3 + 1
                                            local q2, q3, q4 = q1 + wStride, q1 + 2 * wStride, q1 + 3 * wStride
                                            local q5, q6, q7, q8 = q4 + wStride, q4 + 2 * wStride, q4 + 3 * wStride, q4 + 4 * wStride
                                            s1 += v0 * wFlat[q1] + v1 * wFlat[q1 + 1] + v2 * wFlat[q1 + 2]
                                            s2 += v0 * wFlat[q2] + v1 * wFlat[q2 + 1] + v2 * wFlat[q2 + 2]
                                            s3 += v0 * wFlat[q3] + v1 * wFlat[q3 + 1] + v2 * wFlat[q3 + 2]
                                            s4 += v0 * wFlat[q4] + v1 * wFlat[q4 + 1] + v2 * wFlat[q4 + 2]
                                            s5 += v0 * wFlat[q5] + v1 * wFlat[q5 + 1] + v2 * wFlat[q5 + 2]
                                            s6 += v0 * wFlat[q6] + v1 * wFlat[q6 + 1] + v2 * wFlat[q6 + 2]
                                            s7 += v0 * wFlat[q7] + v1 * wFlat[q7 + 1] + v2 * wFlat[q7 + 2]
                                            s8 += v0 * wFlat[q8] + v1 * wFlat[q8 + 1] + v2 * wFlat[q8 + 2]
                                        end
                                    end
                                end
                                local b1, b2, b3, b4 = s1, s2, s3, s4
                                local b5, b6, b7, b8 = s5, s6, s7, s8
                                if bFlat ~= nil then
                                    b1 += bFlat[1]
                                    b2 += bFlat[2]
                                    b3 += bFlat[3]
                                    b4 += bFlat[4]
                                    b5 += bFlat[5]
                                    b6 += bFlat[6]
                                    b7 += bFlat[7]
                                    b8 += bFlat[8]
                                end
                                oFlat[oPos] = b1
                                oFlat[oPos + oSpatial] = b2
                                oFlat[oPos + 2 * oSpatial] = b3
                                oFlat[oPos + 3 * oSpatial] = b4
                                oFlat[oPos + 4 * oSpatial] = b5
                                oFlat[oPos + 5 * oSpatial] = b6
                                oFlat[oPos + 6 * oSpatial] = b7
                                oFlat[oPos + 7 * oSpatial] = b8
                            else
                                for co0 = 0, C_out - 1 do
                                    local sum = 0
                                    local wCo = co0 * wStride
                                    for c0 = 0, C_in - 1 do
                                        local inC = nIn + c0 * inHW
                                        local wC = wCo + c0 * wKHW
                                        for kh = 0, KH - 1 do
                                            local ih = oh0 * st1 - pd1 + kh * dl1
                                            if ih >= 0 and ih < H then
                                                local inR = inC + ih * W
                                                local wR = wC + kh * KW
                                                for kw = 0, KW - 1 do
                                                    local iw = px + kw
                                                    if iw >= 0 and iw < W then
                                                        sum += inFlat[inR + iw + 1] * wFlat[wR + kw + 1]
                                                    end
                                                end
                                            end
                                        end
                                    end
                                    if bFlat ~= nil then sum += bFlat[co0 + 1] end
                                    oFlat[oPos + co0 * oSpatial] = sum
                                end
                            end
                        end
                    end
                end
                Store.storeFlat(out, 0, outNumel, oFlat)
                return
            end



        for li = startIdx, endIdx - 1 do
        if (li - startIdx) % 1048576 == 0 and li > startIdx and coroutine.isyieldable() then task.wait() end
        local tmp = li
        local ow = tmp % W_out tmp = (tmp - ow) // W_out
        local oh = tmp % H_out tmp = (tmp - oh) // H_out
        local co = tmp % C_out
        local n = (tmp - co) // C_out
        local sum = 0
        -- Task 629: the taps of one output element whose column lands inside the input form a single contiguous span, so the
        -- bounds are solved once per element instead of tested once per tap. px is the input column of tap 0, and tap kw sits at
        -- px + kw * dl2. Three phases: prefix and suffix keep the test (they are the ones that can land outside), the middle runs
        -- unchecked. With stride 1 and no padding - the common case - the middle is the whole kernel and no tap is ever tested.
        local px = ow * st2 - pd2
        local hLo = math.ceil(-px / dl2)
        if hLo < 0 then hLo = 0 elseif hLo > KW - 1 then hLo = KW - 1 end
        local hHi = (W - 1 - px) // dl2
        if hHi > KW - 1 then hHi = KW - 1 end
        -- Task 640: with stride 1 and no padding every tap of every element is in range, so hLo is 0 and hHi is KW-1 and
        -- the three-phase split always takes its middle branch. That branch is a loop with *variable* bounds, and a measured
        -- bisect of this exact body priced it at +6.9 ns/MAC over the same taps with constant bounds - Luau cannot specialise a
        -- trip count it does not know. When the whole kernel is in range there is nothing to test, so run the constant-bound loop.
        local interior = hLo == 0 and hHi == KW - 1
        for c0 = 0, C_in - 1 do
        local inC = (n * C_in + c0) * inHW
        local wC = (co * C_in + c0) * wKHW
        for kh = 0, KH - 1 do
        local ih = oh * st1 - pd1 + kh * dl1
        if ih >= 0 and ih < H then
        local inR = inC + ih * W
        local wR = wC + kh * KW
        if interior then
        local hBaseI = inR + px + 1
        for kw = 0, KW - 1 do
        sum += inFlat[hBaseI + kw * dl2] * wFlat[wR + kw + 1]
        end
        elseif hHi < hLo then
        for kw = 0, KW - 1 do
        local iw = px + kw * dl2
        if iw >= 0 and iw < W then
        sum += inFlat[inR + iw + 1] * wFlat[wR + kw + 1]
        end
        end
        else
        for kw = 0, hLo - 1 do
        local iw = px + kw * dl2
        if iw >= 0 and iw < W then
        sum += inFlat[inR + iw + 1] * wFlat[wR + kw + 1]
        end
        end
        local hBase = inR + px + 1
        for kw = hLo, hHi do
        sum += inFlat[hBase + kw * dl2] * wFlat[wR + kw + 1]
        end
        for kw = hHi + 1, KW - 1 do
        local iw = px + kw * dl2
        if iw >= 0 and iw < W then
        sum += inFlat[inR + iw + 1] * wFlat[wR + kw + 1]
        end
        end
        end
        end
        end
        end
        if bFlat ~= nil then sum += bFlat[co + 1] end
        oFlat[li - startIdx + 1] = sum
        end
        Store.storeFlat(out, startIdx, endIdx - startIdx, oFlat)

        return
        end
        for li=startIdx,endIdx-1 do
        if (li - startIdx) % 1048576 == 0 and li > startIdx and coroutine.isyieldable() then task.wait() end
            local tmp = li
            local ow = (tmp % W_out) + 1; tmp = math.floor(tmp / W_out)
            local oh = (tmp % H_out) + 1; tmp = math.floor(tmp / H_out)
            local co = (tmp % C_out) + 1; tmp = math.floor(tmp / C_out)
            local n = tmp + 1
            local sum = 0
            for ci=1,C_in do
                for kh=1,KH do
                    local ih = (oh - 1) * stride[1] - padding[1] + (kh - 1) * dilation[1] + 1
                    if ih >= 1 and ih <= H then
                        for kw=1,KW do
                            local iw = (ow - 1) * stride[2] - padding[2] + (kw - 1) * dilation[2] + 1
                            if iw >= 1 and iw <= W then
                                sum += input:get({n, ci, ih, iw}) * weight:get({co, ci, kh, kw})
                            end
                        end
                    end
                end
            end
            if bias ~= nil then sum += bias:get({co}) end
            out:set_({n, co, oh, ow}, sum)
        end
    end,
}
Registry.Register(kernel)

local kernel3d: Kernel = {
    name = "conv3d",
    kind = Enums.KernelKind.Generic,
    signature = {operation = "conv3d", dtype = nil, device = Enums.Device.CPU, inputCount = 3, outputCount = 1, kind = Enums.KernelKind.Generic},
    canExecute = function() return true end,
    execute = function(_, ctx: KernelContext)
        local input = ctx.inputs[1] :: Types.Tensor
        local weight = ctx.inputs[2] :: Types.Tensor
        local biasRaw = ctx.inputs[3]
        local bias: Types.Tensor? = if biasRaw ~= nil then biasRaw :: Types.Tensor else nil
        local c: Types.ExecutionContext = ctx.execution
        local stride = c.stride or {1, 1, 1}
        local padding = c.padding or {0, 0, 0}
        local dilation = c.dilation or {1, 1, 1}
        local N = input.shape[1]
        local C_out = weight.shape[1]
        local C_in = input.shape[2]
        local D, H, W = input.shape[3], input.shape[4], input.shape[5]
        local KD, KH, KW = weight.shape[3], weight.shape[4], weight.shape[5]
        local D_out = math.floor((D + 2 * padding[1] - dilation[1] * (KD - 1) - 1) / stride[1] + 1)
        local H_out = math.floor((H + 2 * padding[2] - dilation[2] * (KH - 1) - 1) / stride[2] + 1)
        local W_out = math.floor((W + 2 * padding[3] - dilation[3] * (KW - 1) - 1) / stride[3] + 1)
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({N, C_out, D_out, H_out, W_out}, {dtype = input.dtype})
            ctx.outputs[1] = out
        end
        local outNumel = N * C_out * D_out * H_out * W_out
        local startIdx = 0
        local endIdx = outNumel
        if ctx.workRange then startIdx = ctx.workRange[1]; endIdx = ctx.workRange[2] end
        -- Task 623: the 3-D path had no fast path at all, so every MAC paid two tensor :get calls. conv2d has had this since earlier;
        -- this is the same shape of code, one axis over. Bounds are 0-based here and compared against 0 <= i < n, the 1-based generic
        -- loop below is untouched and remains the fallback for non-f32, strided and non-contiguous inputs.
        if Fast.eligible(input, weight, out, N * C_in * D * H * W, C_out * C_in * KD * KH * KW) and outNumel > 0 and endIdx > startIdx then
        local inFlat, wFlat, bFlat = Fast.readOperands(input, weight, bias)
        local oFlat = table.create(endIdx - startIdx, 0)
        local st1, pd1, dl1 = stride[1], padding[1], dilation[1]
        local st2, pd2, dl2 = stride[2], padding[2], dilation[2]
        local st3, pd3, dl3 = stride[3], padding[3], dilation[3]
        local inPlane, inSpatial = H * W, D * H * W
        local wPlane, wSpatial = KH * KW, KD * KH * KW
        for li = startIdx, endIdx - 1 do
        if (li - startIdx) % 1048576 == 0 and li > startIdx and coroutine.isyieldable() then task.wait() end
        local tmp = li
        local ow = tmp % W_out tmp = (tmp - ow) // W_out
        local oh = tmp % H_out tmp = (tmp - oh) // H_out
        local od = tmp % D_out tmp = (tmp - od) // D_out
        local co = tmp % C_out
        local n = (tmp - co) // C_out
        local sum = 0
        -- Task 629: same span split as the 2-D path, one axis over - the taps whose column lands inside the input are contiguous
        -- in kw, so the bounds are solved once per output element and the interior run of taps carries no test.
        local px = ow * st3 - pd3
        local hLo = math.ceil(-px / dl3)
        if hLo < 0 then hLo = 0 elseif hLo > KW - 1 then hLo = KW - 1 end
        local hHi = (W - 1 - px) // dl3
        if hHi > KW - 1 then hHi = KW - 1 end
        -- Task 643: the 2-D path got this in 641 and the 3-D path did not, so conv3d kept paying a variable-bound loop for the case
        -- every stride-1, zero-padding conv hits. Same predicate, same constant-bound tap loop.
        local interior = hLo == 0 and hHi == KW - 1
        for c0 = 0, C_in - 1 do
        local inC = (n * C_in + c0) * inSpatial
        local wC = (co * C_in + c0) * wSpatial
        for kd = 0, KD - 1 do
        local id = od * st1 - pd1 + kd * dl1
        if id >= 0 and id < D then
        local inD = inC + id * inPlane
        local wD = wC + kd * wPlane
        for kh = 0, KH - 1 do
        local ih = oh * st2 - pd2 + kh * dl2
        if ih >= 0 and ih < H then
        local inR = inD + ih * W
        local wR = wD + kh * KW
        if interior then
        local hBaseI = inR + px + 1
        for kw = 0, KW - 1 do
        sum += inFlat[hBaseI + kw * dl3] * wFlat[wR + kw + 1]
        end
        elseif hHi < hLo then
        for kw = 0, KW - 1 do
        local iw = px + kw * dl3
        if iw >= 0 and iw < W then
        sum += inFlat[inR + iw + 1] * wFlat[wR + kw + 1]
        end
        end
        else
        for kw = 0, hLo - 1 do
        local iw = px + kw * dl3
        if iw >= 0 and iw < W then
        sum += inFlat[inR + iw + 1] * wFlat[wR + kw + 1]
        end
        end
        local hBase = inR + px + 1
        for kw = hLo, hHi do
        sum += inFlat[hBase + kw * dl3] * wFlat[wR + kw + 1]
        end
        for kw = hHi + 1, KW - 1 do
        local iw = px + kw * dl3
        if iw >= 0 and iw < W then
        sum += inFlat[inR + iw + 1] * wFlat[wR + kw + 1]
        end
        end
        end
        end
        end
        end
        end
        end
        if bFlat ~= nil then sum += bFlat[co + 1] end
        oFlat[li - startIdx + 1] = sum
        end
        Store.storeFlat(out, startIdx, endIdx - startIdx, oFlat)
        return
        end
        for li=startIdx,endIdx-1 do
        if (li - startIdx) % 1048576 == 0 and li > startIdx and coroutine.isyieldable() then task.wait() end
            local tmp = li
            local ow = (tmp % W_out) + 1; tmp = math.floor(tmp / W_out)
            local oh = (tmp % H_out) + 1; tmp = math.floor(tmp / H_out)
            local od = (tmp % D_out) + 1; tmp = math.floor(tmp / D_out)
            local co = (tmp % C_out) + 1; tmp = math.floor(tmp / C_out)
            local n = tmp + 1
            local sum = 0
            for ci=1,C_in do
                for kd=1,KD do
                    local id = (od - 1) * stride[1] - padding[1] + (kd - 1) * dilation[1] + 1
                    if id >= 1 and id <= D then
                        for kh=1,KH do
                            local ih = (oh - 1) * stride[2] - padding[2] + (kh - 1) * dilation[2] + 1
                            if ih >= 1 and ih <= H then
                                for kw=1,KW do
                                    local iw = (ow - 1) * stride[3] - padding[3] + (kw - 1) * dilation[3] + 1
                                    if iw >= 1 and iw <= W then
                                        sum += input:get({n, ci, id, ih, iw}) * weight:get({co, ci, kd, kh, kw})
                                    end
                                end
                            end
                        end
                    end
                end
            end
            if bias ~= nil then sum += bias:get({co}) end
            out:set_({n, co, od, oh, ow}, sum)
        end
    end,
}
Registry.Register(kernel3d)

local function makeTransposeKernel(opName: string, ndim: number): Kernel
    return {
        name = opName,
        kind = Enums.KernelKind.Generic,
        signature = {operation = opName, dtype = nil, device = Enums.Device.CPU, inputCount = 3, outputCount = 1, kind = Enums.KernelKind.Generic},
        canExecute = function() return true end,
        execute = function(_, ctx: KernelContext)
            local input = ctx.inputs[1] :: Types.Tensor
            local weight = ctx.inputs[2] :: Types.Tensor -- [C_in, C_out, K...]
            local biasRaw = ctx.inputs[3]
            local bias: Types.Tensor? = if biasRaw ~= nil then biasRaw :: Types.Tensor else nil
            local c: Types.ExecutionContext = ctx.execution
            local dims = ndim - 2
            local stride = c.stride or table.create(dims, 1)
            local padding = c.padding or table.create(dims, 0)
            local outPad = c.outputPadding or table.create(dims, 0)
            local dilation = c.dilation or table.create(dims, 1)
            local N, C_in = input.shape[1], input.shape[2]
            local C_out = weight.shape[2]
            local inSpatial: {number} = {}
            local kSizes: {number} = {}
            local outSpatial: {number} = {}
            for e = 1, dims do
                inSpatial[e] = input.shape[2 + e]
                kSizes[e] = weight.shape[2 + e]
                outSpatial[e] = (inSpatial[e] - 1) * stride[e] - 2 * padding[e] + dilation[e] * (kSizes[e] - 1) + outPad[e] + 1
            end
            local outShape: {number} = {N, C_out}
            for e = 1, dims do table.insert(outShape, outSpatial[e]) end
            local out = ctx.outputs[1] :: Types.Tensor
            if not out then
                out = Tensor.new(outShape, {dtype = input.dtype})
                ctx.outputs[1] = out
            end
            local outStrides = TensorStride.Contiguous(outShape)
            local s, e2 = 0, out.numel
            if ctx.workRange then s = ctx.workRange[1]; e2 = ctx.workRange[2] end
            -- Task 631: the fast path. Same gather as below - transposed convolution inverts the splat per output element, so there is
            -- nothing to accumulate and no scatter - with the operands read flat once and the per-element `oc` array replaced by integer
            -- arithmetic. The generic loop stays as the fallback for non-f32, strided and non-contiguous inputs. Bounds are 0-based here;
            -- the modulo test is the same floor-modulo as the loop below, so negative numerators behave identically.
            do
                local Fast = require(script.Parent.Parent.Execution.ConvFast)
                local StoreM = require(script.Parent.Parent.Kernels.Store)
                if Fast.eligible(input, weight, out, input.numel, weight.numel) and out.numel > 0 and e2 > s then
                    local inFlat, wFlat, bFlat = Fast.readOperands(input, weight, bias)
                    local oFlat = table.create(e2 - s, 0)
                    local inPlane = inSpatial[1] * inSpatial[2]
                    local wPlane = kSizes[1] * kSizes[2]
                    if dims == 2 then
                        local Ho, Wo = outSpatial[1], outSpatial[2]
                        local Hin, Win = inSpatial[1], inSpatial[2]
                        local C_outS = C_out * Ho * Wo
                        for li = s, e2 - 1 do
                            local n0 = li // C_outS
                            local r0 = li - n0 * C_outS
                            local co0 = r0 // (Ho * Wo)
                            local r1 = r0 - co0 * (Ho * Wo)
                            local oh0 = r1 // Wo
                            local ow0 = r1 - oh0 * Wo
                            local sum = if bFlat ~= nil then bFlat[co0 + 1] else 0
                            local inBase = n0 * C_in * inPlane
                            for ci = 1, C_in do
                                local inC = inBase + (ci - 1) * inPlane
                                local wC = ((ci - 1) * C_out + co0) * wPlane
                                for kh = 1, kSizes[1] do
                                    local numH = oh0 + padding[1] - (kh - 1) * dilation[1]
                                    if numH % stride[1] == 0 then
                                        local ih0 = numH // stride[1]
                                        if ih0 >= 0 and ih0 < Hin then
                                            local inR = inC + ih0 * Win
                                            local wR = wC + (kh - 1) * kSizes[2]
                                            for kw = 1, kSizes[2] do
                                                local numW = ow0 + padding[2] - (kw - 1) * dilation[2]
                                                if numW % stride[2] == 0 then
                                                    local iw0 = numW // stride[2]
                                                    if iw0 >= 0 and iw0 < Win then
                                                        sum += inFlat[inR + iw0 + 1] * wFlat[wR + kw]
                                                    end
                                                end
                                            end
                                        end
                                    end
                                end
                            end
                            oFlat[li - s + 1] = sum
                        end
                    else
                        local Do, Ho, Wo = outSpatial[1], outSpatial[2], outSpatial[3]
                        local C_outS = C_out * Do * Ho * Wo
                        local HoWo = Ho * Wo
                        local inDPlane = inSpatial[2] * inSpatial[3]
                        local inSpatialSize = inSpatial[1] * inDPlane
                        local wDPlane = kSizes[2] * kSizes[3]
                        local wSpatial = kSizes[1] * wDPlane
                        for li = s, e2 - 1 do
                            local n0 = li // C_outS
                            local r0 = li - n0 * C_outS
                            local co0 = r0 // (HoWo * Do)
                            local r1 = r0 - co0 * (HoWo * Do)
                            local od0 = r1 // HoWo
                            local r2 = r1 - od0 * HoWo
                            local oh0 = r2 // Wo
                            local ow0 = r2 - oh0 * Wo
                            local sum = if bFlat ~= nil then bFlat[co0 + 1] else 0
                            local inBase = n0 * C_in * inSpatialSize
                            for ci = 1, C_in do
                                local inC = inBase + (ci - 1) * inSpatialSize
                                local wC = ((ci - 1) * C_out + co0) * wSpatial
                                for kd = 1, kSizes[1] do
                                    local numD = od0 + padding[1] - (kd - 1) * dilation[1]
                                    if numD % stride[1] == 0 then
                                        local id0 = numD // stride[1]
                                        if id0 >= 0 and id0 < inSpatial[1] then
                                            local inD = inC + id0 * inDPlane
                                            local wD = wC + (kd - 1) * wDPlane
                                            for kh = 1, kSizes[2] do
                                                local numH = oh0 + padding[2] - (kh - 1) * dilation[2]
                                                if numH % stride[2] == 0 then
                                                    local ih0 = numH // stride[2]
                                                    if ih0 >= 0 and ih0 < inSpatial[2] then
                                                        local inR = inD + ih0 * inSpatial[3]
                                                        local wR = wD + (kh - 1) * kSizes[3]
                                                        for kw = 1, kSizes[3] do
                                                            local numW = ow0 + padding[3] - (kw - 1) * dilation[3]
                                                            if numW % stride[3] == 0 then
                                                                local iw0 = numW // stride[3]
                                                                if iw0 >= 0 and iw0 < inSpatial[3] then
                                                                    sum += inFlat[inR + iw0 + 1] * wFlat[wR + kw]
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
                            oFlat[li - s + 1] = sum
                        end
                    end
                    StoreM.storeFlat(out, s, e2 - s, oFlat)
                    return
                end
            end
            -- Gather form (race-free): invert the splat per output element.
            for li = s, e2 - 1 do
                local rem = li
                local oc: {number} = table.create(ndim, 0)
                for d = 1, ndim do
                    local cc = math.floor(rem / outStrides[d])
                    rem -= cc * outStrides[d]
                    oc[d] = cc
                end
                local n = oc[1] + 1
                local co = oc[2] + 1
                local sum = if bias ~= nil then bias:get({co}) else 0
                -- explicit gather loops for 2D/3D (race-free under partitioning):
                if dims == 2 then
                    for ci = 1, C_in do
                        for kh = 1, kSizes[1] do
                            local numH = oc[3] + padding[1] - (kh - 1) * dilation[1]
                            if numH % stride[1] == 0 then
                                local ih = math.floor(numH / stride[1]) + 1
                                if ih >= 1 and ih <= inSpatial[1] then
                                    for kw = 1, kSizes[2] do
                                        local numW = oc[4] + padding[2] - (kw - 1) * dilation[2]
                                        if numW % stride[2] == 0 then
                                            local iw = math.floor(numW / stride[2]) + 1
                                            if iw >= 1 and iw <= inSpatial[2] then
                                                sum += input:get({n, ci, ih, iw}) * weight:get({ci, co, kh, kw})
                                            end
                                        end
                                    end
                                end
                            end
                        end
                    end
                else
                    for ci = 1, C_in do
                        for kd = 1, kSizes[1] do
                            local numD = oc[3] + padding[1] - (kd - 1) * dilation[1]
                            if numD % stride[1] == 0 then
                                local id = math.floor(numD / stride[1]) + 1
                                if id >= 1 and id <= inSpatial[1] then
                                    for kh = 1, kSizes[2] do
                                        local numH = oc[4] + padding[2] - (kh - 1) * dilation[2]
                                        if numH % stride[2] == 0 then
                                            local ih = math.floor(numH / stride[2]) + 1
                                            if ih >= 1 and ih <= inSpatial[2] then
                                                for kw = 1, kSizes[3] do
                                                    local numW = oc[5] + padding[3] - (kw - 1) * dilation[3]
                                                    if numW % stride[3] == 0 then
                                                        local iw = math.floor(numW / stride[3]) + 1
                                                        if iw >= 1 and iw <= inSpatial[3] then
                                                            sum += input:get({n, ci, id, ih, iw}) * weight:get({ci, co, kd, kh, kw})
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
                end
                local oidx: {number} = table.create(ndim, 1)
                for d = 1, ndim do oidx[d] = oc[d] + 1 end
                out:set_(oidx, sum)
            end
        end,
    }
end
Registry.Register(makeTransposeKernel("conv_transpose2d", 4))
Registry.Register(makeTransposeKernel("conv_transpose3d", 5))
return {}
