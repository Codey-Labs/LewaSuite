--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Execution.Router  canonical entrance
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type ExecutionContext = Types.ExecutionContext
type Operation = Types.Operation
type OperationDefinition = Types.OperationDefinition
type Tensor = Types.Tensor
type TensorPrivate = Types.TensorPrivate
local Enums = Types.Enums

local OperationMod = require(script.Parent.Operation)
local Dispatcher = require(script.Parent.Dispatcher)
local Backend = require(script.Parent.Backend)
local ContextMod = require(script.Parent.Context)
local ExecShape = require(script.Parent.Shape)
local ExecDType = require(script.Parent.DType)
local ConfigMod = require(script.Parent.Parent.Core.Config.Config)
local ParamsMod = require(script.Parent.Params)
local Profiler = require(script.Parent.Parent.Utils.Debug.Profiler)

local Router = {}

-- Compiled-mode dispatch cache: same kernels, so numerical equivalence holds
-- by construction; repeated compiled dispatches skip kernel lookup.
local dispatchCache: {[string]: Types.Kernel} = {}
local compiledHits = 0
local compiledMisses = 0
function Router.CompiledStats(): {hits: number, misses: number}
    return {hits = compiledHits, misses = compiledMisses}
end
function Router.ResetCompiled(): ()
    table.clear(dispatchCache)
    compiledHits = 0
    compiledMisses = 0
end
-- Backward closures create temporary transpose views of their inputs. During an
-- ordinary backward (grad disabled) they are released at once. When the backward is
-- building a higher-order graph (grad enabled) they must live on as captured operands;
-- mark them so the next graph release destroys them after traversal.
local function releaseBackwardTemp(t: Types.Tensor): ()
    local tt = t :: TensorPrivate
    if ConfigMod.IsGradEnabled() then
        tt._releaseOnGraphFree = true
    else
        if not tt._destroyed then t:destroy() end
    end
end
-- Reduce a broadcast grad back to an input's shape: drop leading extra
-- dims, then sum (keepdim) over dims where the input has size 1.
-- Same-shape fast path returns grad untouched.
local function shapesEqual(a: Types.Shape, b: Types.Shape): boolean
    if #a ~= #b then return false end
    for i = 1, #a do if a[i] ~= b[i] then return false end end
    return true
end
local function unbroadcast(g: Types.Tensor, shape: Types.Shape): Types.Tensor
    if shapesEqual(g.shape, shape) then return g end
    local gg = g
    -- Task 104: a 0D target shape is a real scalar target. sum(1) on a 1D grad
    -- keeps shape {1} in this library, so the old leading-dim loop never ended.
    if #shape == 0 then
        local s = if gg.numel == 1 then gg:reshape({}) else gg:sum():reshape({})
        return s:clone()
    end
    while #gg.shape > #shape do gg = gg:sum(1) end
    for d = 1, #shape do
        if shape[d] == 1 and gg.shape[d] ~= 1 then
            gg = gg:sum(d, true)
        end
    end
    return gg
end

local function _makeBackward(opName: string, inputs: {Types.Tensor}, output: Types.Tensor, ctx: ExecutionContext): ((Types.Tensor, Types.Tensor) -> {Types.Tensor?})?
    -- Returns closure (node, grad) -> {gradForParent}
    -- User kernels (LewaTorch.RegisterKernel) carry their own number-level backward.
    do
        local Custom = require(script.Parent.Parent.Kernels.Custom)
        local customBw = Custom.MakeBackward(opName, inputs, ctx, output)
        if customBw ~= nil then return customBw end
    end
    if opName=="add" then
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- grad broadcast handling via unbroadcast later, but for same shape just pass through
            local g1 = grad
            local g2 = grad
            -- handle scalar broadcast: if input is scalar-shaped vs grad shape, unbroadcast will reduce
            return {unbroadcast(grad, (inputs[1] :: Types.Tensor).shape), unbroadcast(grad, (inputs[2] :: Types.Tensor).shape)}
        end
    elseif opName=="sub" then
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local neg = grad:neg()
            return {unbroadcast(grad, (inputs[1] :: Types.Tensor).shape), unbroadcast(neg, (inputs[2] :: Types.Tensor).shape)}
        end
    elseif opName=="mul" then
        -- need saved inputs
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- dA = grad * B, dB = grad * A
            local g1 = grad:mul(b)
            local g2 = grad:mul(a)
            return {unbroadcast(g1, a.shape), unbroadcast(g2, b.shape)}
        end
    elseif opName=="div" then
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local g1 = grad:div(b)
            -- dB = -grad * A / B^2
            -- Task 145: b is often an expanded view (LayerNorm divides by a
            -- [.., 1] std expanded over the input). Squaring it left mul with
            -- TWO non-contiguous operands, which no fast branch accepts; a
            -- single compact copy of b keeps b2 a one-view multiply.
            local bForSquare = b
            do
                local StrideMod3 = require(script.Parent.Parent.Core.Tensor.Stride)
                if not StrideMod3.IsContiguous(b.shape, b.strides) then
                    bForSquare = b:contiguous()
                end
            end
            local b2 = bForSquare:mul(bForSquare)
            local g2 = grad:mul(a):div(b2):neg()
            return {unbroadcast(g1, a.shape), unbroadcast(g2, b.shape)}
        end
    elseif opName=="neg" then
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:neg()}
        end
    elseif opName=="pow" then
        local a = inputs[1] :: Types.Tensor
        local exp = ctx.dim or 2 -- ctx.dim carries exponent for pow hack
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- dA = grad * exp * a^(exp-1)
            local powm1 = a:pow(exp-1)
            local coeff = powm1:mul(exp)
            return {grad:mul(coeff)}
        end
    elseif opName=="sin" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:mul(x:cos())}
        end
    elseif opName=="cos" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:mul(x:sin()):neg()}
        end
    elseif opName=="tan" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local c = x:cos()
            local sec2 = c:mul(c):reciprocal()
            return {grad:mul(sec2)}
        end
    elseif opName=="exp" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:mul(x:exp())}
        end
    elseif opName=="log" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:div(x)}
        end
    elseif opName=="sqrt" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:div(x:sqrt():mul(2))}
        end
    elseif opName=="abs" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:mul(x:sign())}
        end
    elseif opName=="square" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:mul(x:mul(2))}
        end
    elseif opName=="reciprocal" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:div(x:mul(x)):neg()}
        end
    elseif opName=="log2" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:div(x:mul(math.log(2)))}
        end
    elseif opName=="log10" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:div(x:mul(math.log(10)))}
        end
    elseif opName=="log1p" then
        local x = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:div(x:add(1))}
        end
    elseif opName=="clamp" then
        local x = inputs[1] :: Types.Tensor
        local lo = ctx.minV
        local hi = ctx.maxV
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- Task 174bp: ge/le give Bool; cast once to grad's dtype so grad:mul is not mixed.
            local mask = x:ge(lo):to(grad.dtype):mul(x:le(hi):to(grad.dtype))
            return {grad:mul(mask)}
        end
    elseif opName=="prod" then
        -- Task 214: prod has its own derivative. It used to share the sum/mean/max/min
        -- rule, which simply broadcasts the incoming grad (and Op/Prod disabled autograd
        -- outright, so it produced no gradient at all). dP/dx_k = prod(x)/x_k, except:
        -- exactly one zero in a slice -> only that element gets the product of the
        -- rest; two or more zeros -> the whole slice gets zero.
        local inp = inputs[1] :: Types.Tensor
        local dim = ctx.dim
        local inShape = table.clone(inp.shape)
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
            local out = Tensor.new(inShape, {dtype=grad.dtype})
            local xf = inp:flatten()
            local gf = grad:flatten()
            local total = inp.numel
            local dimSize, inner, outer
            if dim then
                dimSize = inShape[dim]
                inner, outer = 1, 1
                for d = dim + 1, #inShape do inner *= inShape[d] end
                for d = 1, dim - 1 do outer *= inShape[d] end
            else
                dimSize, inner, outer = total, 1, 1
            end
            local of = out:flatten()
            for o = 1, outer do
                for i = 1, inner do
                    local gScale = if dim then gf:get({ (o - 1) * inner + i }) else grad:item()
                    local prod, zeros, zeroK = 1, 0, -1
                    for k = 1, dimSize do
                        local v = xf:get({ (o - 1) * dimSize * inner + (k - 1) * inner + i })
                        if v == 0 then
                            zeros += 1
                            zeroK = k
                        else
                            prod *= v
                        end
                    end
                    for k = 1, dimSize do
                        local base = (o - 1) * dimSize * inner + (k - 1) * inner + i
                        local gv = 0
                        if zeros == 0 then
                            gv = prod / xf:get({ base })
                        elseif zeros == 1 and k == zeroK then
                            gv = prod
                        end
                        of:set_({ base }, gv * gScale)
                    end
                end
            end
            return {of:reshape(inShape)}
        end
    elseif opName=="sum" or opName=="mean" or opName=="max" or opName=="min" then
        local inp = inputs[1] :: Types.Tensor
        local dim = ctx.dim
        local keepdim = ctx.keepdim
        -- capture shapes for closure
        local inShape = table.clone(inp.shape)
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- expand grad to input shape
            if not dim then
                local TensorR = require(script.Parent.Parent.Core.Tensor.Tensor)
                if opName == "max" or opName == "min" then
                    -- Task 174bl: whole-tensor max()/min() backward broadcast the gradient to EVERY element
                    -- ({5,2,4}:max() backward gave 1,1,1). Like the dim reduction, the first winner takes
                    -- the gradient and every other element gets zero.
                    local out = TensorR.new(inShape, {dtype=grad.dtype})
                    out:zero_()
                    if inp.numel > 0 then
                        local wantMax = opName == "max"
                        local flat = inp:contiguous():reshape({ inp.numel })
                        local best, bi = nil, 1
                        for i = 1, inp.numel do
                            local v = flat:get({ i })
                            if best == nil or (if wantMax then v > best else v < best) then
                                best = v
                                bi = i
                            end
                        end
                        local coords = {}
                        local rem = bi - 1
                        for d = #inShape, 1, -1 do
                            coords[d] = rem % inShape[d] + 1
                            rem = rem // inShape[d]
                        end
                        out:set_(coords, grad:item())
                    end
                    return {out}
                end
                -- Task 142: one allocation instead of clone + fill_ + mul(scale).
                local gv = grad:item()
                if opName=="mean" then gv = gv / inp.numel end
                local out = TensorR.new(inShape, {dtype=grad.dtype})
                out:fill_(gv)
                rawset(_G, "__lewaTorchMeanFill", ((rawget(_G, "__lewaTorchMeanFill") or 0) + 1))
                return {out}
            else
                -- Task 138: broadcast the reduced grad back along `dim` with span
                -- cursors. The previous path decoded coordinates for every element,
                -- built three tables per element and called get/set_ (~6 us/element:
                -- 1.92 s for a [32,10000] sum(2,true) backward).
                local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
                local StrideMod2 = require(script.Parent.Parent.Core.Tensor.Stride)
                local Types2 = require(script.Parent.Parent.Types)
                local out = Tensor.new(inShape, {dtype=grad.dtype})
                local dimSize = inShape[dim]

                -- Task 144 scope fix: inner/outer are declared far below (line ~273), so the
                -- guard below compared nil and the branch was dead code. For a last-dim keepdim
                -- reduce: inner = 1, outer = number of rows.
                local inner, outer = 1, inp.numel // dimSize
                -- Tasks 213/215: one shared helper handles both max and min for
                -- every layout/dtype (span scatter, with the flattened reference
                -- kept behind __lewaTorchMaxBwdGeneralRef for exact pins).
                if (opName == "max" or opName == "min") and rawget(_G, "__lewaTorchMaxBwdBroadcast") ~= true then
                    local MaxMinBackward = require(script.Parent.Parent.Core.Tensor.Op.MaxMinBackward)
                    local scattered = MaxMinBackward.backward(opName, inp, grad, dim, inShape)
                    if scattered ~= nil then
                        return { scattered }
                    end
                end
                local scale = if opName=="mean" then 1/dimSize else 1
                local inner, outer = 1, 1
                for d = dim + 1, #inShape do inner *= inShape[d] end
                for d = 1, dim - 1 do outer *= inShape[d] end
                local gContig = StrideMod2.IsContiguous(grad.shape, grad.strides)
                if rawget(_G, "__lewaTorchReduceBwdSlow") ~= true and grad.dtype == Types2.Enums.DType.Float32 and gContig
                    and grad.numel == outer * inner and inner > 0 and outer > 0 then
                    local gStor = (grad :: TensorPrivate)._storageHandle.storage
                    local oStor = (out :: TensorPrivate)._storageHandle.storage
                    local gSpans = gStor:GetSpans((grad :: TensorPrivate).offset, outer * inner * 4)
                    local oSpans = oStor:GetSpans(0, outer * inner * dimSize * 4)
                    local ng, no = #gSpans, #oSpans
                    if ng > 0 and no > 0 then
                        local gi, oi = 1, 1
                        local gb, go = gSpans[1].buffer, gSpans[1].offset
                        local gEnd = go + gSpans[1].length
                        local ob, oo = oSpans[1].buffer, oSpans[1].offset
                        local oEnd = oo + oSpans[1].length
                        local block = table.create(inner)
                        for _o = 0, outer - 1 do
                            for i = 1, inner do
                                block[i] = buffer.readf32(gb, go) * scale
                                go += 4
                                if go >= gEnd and gi < ng then
                                    gi += 1
                                    gb = gSpans[gi].buffer
                                    go = gSpans[gi].offset
                                    gEnd = go + gSpans[gi].length
                                end
                            end
                            for _k = 1, dimSize do
                                for i = 1, inner do
                                    buffer.writef32(ob, oo, block[i])
                                    oo += 4
                                    if oo >= oEnd and oi < no then
                                        oi += 1
                                        ob = oSpans[oi].buffer
                                        oo = oSpans[oi].offset
                                        oEnd = oo + oSpans[oi].length
                                    end
                                end
                            end
                        end
                        local st138 = rawget(_G, "__lewaTorchReduceBwdStats")
                        if type(st138) ~= "table" then
                            st138 = { fast = 0, slow = 0 }
                            rawset(_G, "__lewaTorchReduceBwdStats", st138)
                        end
                        st138.fast += 1
                        return {out}
                    end
                end
                local st3 = rawget(_G, "__lewaTorchReduceBwdStats")
                if type(st3) ~= "table" then
                    st3 = { fast = 0, slow = 0 }
                    rawset(_G, "__lewaTorchReduceBwdStats", st3)
                end
                st3.slow += 1
                -- fallback: strided or non-f32 grad, per-element
                local gradShape = grad.shape
                local gradStrides = StrideMod2.Contiguous(gradShape)
                local keep = keepdim
                local contigStrides = StrideMod2.Contiguous(inShape)
                for li=0,inp.numel-1 do
                    local inCoords = {}
                    local r = li
                    for d=1,#inShape do
                        local c = math.floor(r / contigStrides[d])
                        r -= c * contigStrides[d]
                        inCoords[d]=c
                    end
                    local gradCoords = {}
                    if keep then
                        for d=1,#inShape do gradCoords[d]= if d==dim then 0 else inCoords[d] end
                    else
                        local idx=1
                        for d=1,#inShape do if d~=dim then gradCoords[idx]=inCoords[d]; idx+=1 end end
                    end
                    local gv = grad:get(if #gradShape==1 then {gradCoords[1]+1} else (function()
                        local t={}
                        for d=1,#gradShape do t[d]=gradCoords[d]+1 end
                        return t
                    end)())
                    out:set_((function()
                        local t={}
                        for d=1,#inShape do t[d]=inCoords[d]+1 end
                        return t
                    end)(), gv * (if opName=="mean" then 1/dimSize else 1))
                end
                return {out}
            end
        end
    elseif opName=="matmul" then
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- dA = grad @ B^T, dB = A^T @ grad
            local bt = b:t()
            local at = a:t()
            local dA = grad:matmul(bt)
            local dB = at:matmul(grad)
            releaseBackwardTemp(bt)
            releaseBackwardTemp(at)
            return {dA, dB}
        end
    elseif opName=="where" then
        local cond = inputs[1] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- cond is Bool; cast a float copy for masking.
            local cf = cond:clone()
            cf:requires_grad_(false)
            cf:set_config({dtype = grad.dtype})
            local ones = grad:clone()
            ones:requires_grad_(false)
            ones:fill_(1)
            local notCond = ones:sub(cf)
            return {nil, grad:mul(cf), grad:mul(notCond)}
        end
    elseif opName=="masked_fill" then
        local mask = inputs[2] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:masked_fill(mask, 0), nil}
        end
    elseif opName=="gather" then
        local selfT = inputs[1] :: Types.Tensor
        local index = inputs[2] :: Types.Tensor
        local dim = ctx.dim
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local g = selfT:clone()
            g:requires_grad_(false)
            g:zero_()
            -- Task 344: this must ACCUMULATE. `scatter_` overwrites, so when the same
            -- source element is gathered twice only the last contribution survived: a
            -- 4x8 dim-2 gather mis-scattered 7 of 32 gradient entries.
            local acc = g:scatter_add(dim, index, grad)
            return {acc, nil}
        end
    elseif opName=="max_pool2d" then
        local input = inputs[1] :: Types.Tensor
        local c = ctx
        local kernel = c.kernel or {2, 2}
        local stride = c.stride or kernel
        local padding = c.padding or {0, 0}
        local KH, KW = kernel[1], kernel[2]
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local N, C, H, W = input.shape[1], input.shape[2], input.shape[3], input.shape[4]
            local H_out, W_out = grad.shape[3], grad.shape[4]
            -- Task 618: same routing and the same first-maximal tie-break, but read flat and accumulated through Store.accumulator
            -- instead of a get/set pair per contribution. Several windows can route to the same cell, which is exactly the case the
            -- accumulator contract (task 616) exists for.
            local Store = require(script.Parent.Parent.Kernels.Store)
            local gFlat = Store.readFlat(grad)
            local xFlat = Store.readFlat(input)
            local sH, sW = stride[1], stride[2]
            local pH, pW = padding[1], padding[2]
            local gSpan, xSpan = H_out * W_out, H * W
            local gradInput = input:clone()
            gradInput:requires_grad_(false)
            gradInput:zero_()
            local acc = Store.accumulator(gradInput)
            for n = 1, N do
                local nG = (n - 1) * C * gSpan
                local nX = (n - 1) * C * xSpan
                for ch = 1, C do
                    local gC = nG + (ch - 1) * gSpan
                    local xC = nX + (ch - 1) * xSpan
                    for oh = 1, H_out do
                        for ow = 1, W_out do
                            local gv = gFlat[gC + (oh - 1) * W_out + ow]
                            if gv ~= 0 then
                                -- Route to the first maximal window position.
                                local bestV = -math.huge
                                local bi, bj = -1, -1
                                for kh = 1, KH do
                                    local ih = (oh - 1) * sH - pH + kh
                                    if ih >= 1 and ih <= H then
                                        local xRow = xC + (ih - 1) * W
                                        for kw = 1, KW do
                                            local iw = (ow - 1) * sW - pW + kw
                                            if iw >= 1 and iw <= W then
                                                local v = xFlat[xRow + iw]
                                                if v > bestV then bestV = v; bi = ih; bj = iw end
                                            end
                                        end
                                    end
                                end
                                if bi >= 1 then
                                    Store.accumAdd(acc, xC + (bi - 1) * W + bj, gv)
                                end
                            end
                        end
                    end
                end
            end
            Store.accumFlush(acc)
            return {gradInput}
        end
    elseif opName=="avg_pool2d" then
        local input = inputs[1] :: Types.Tensor
        local c = ctx
        local kernel = c.kernel or {2, 2}
        local stride = c.stride or kernel
        local padding = c.padding or {0, 0}
        local KH, KW = kernel[1], kernel[2]
        local countIncludePad = true
        if c.count_include_pad == false then countIncludePad = false end
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local N, C, H, W = input.shape[1], input.shape[2], input.shape[3], input.shape[4]
            local H_out, W_out = grad.shape[3], grad.shape[4]
            local gradInput = input:clone()
            gradInput:requires_grad_(false)
            gradInput:zero_()
            local area = KH * KW
            -- Task 618/218: overlapping windows add several shares to one cell, so this is the accumulator's case. The divisor is the
            -- full kernel area by default, or the in-bounds tap count for count_include_pad = false.
            local Store = require(script.Parent.Parent.Kernels.Store)
            local gFlat = Store.readFlat(grad)
            local sH, sW = stride[1], stride[2]
            local pH, pW = padding[1], padding[2]
            local gSpan, xSpan = H_out * W_out, H * W
            local acc = Store.accumulator(gradInput)
            for n = 1, N do
                local nG = (n - 1) * C * gSpan
                local nX = (n - 1) * C * xSpan
                for ch = 1, C do
                    local gC = nG + (ch - 1) * gSpan
                    local xC = nX + (ch - 1) * xSpan
                    for oh = 1, H_out do
                        for ow = 1, W_out do
                            local gv = gFlat[gC + (oh - 1) * W_out + ow]
                            if gv ~= 0 then
                                local divisor = area
                                if not countIncludePad then
                                    local ihLo = (oh - 1) * sH - pH + 1
                                    local ihHi = ihLo + KH - 1
                                    local iwLo = (ow - 1) * sW - pW + 1
                                    local iwHi = iwLo + KW - 1
                                    local vh = math.min(ihHi, H) - math.max(ihLo, 1) + 1
                                    local vw = math.min(iwHi, W) - math.max(iwLo, 1) + 1
                                    if vh < 0 then vh = 0 end
                                    if vw < 0 then vw = 0 end
                                    divisor = vh * vw
                                end
                                local share = if divisor > 0 then gv / divisor else 0
                                if share ~= 0 then
                                for kh = 1, KH do
                                    local ih = (oh - 1) * sH - pH + kh
                                    if ih >= 1 and ih <= H then
                                        local xRow = xC + (ih - 1) * W
                                        for kw = 1, KW do
                                            local iw = (ow - 1) * sW - pW + kw
                                            if iw >= 1 and iw <= W then
                                                Store.accumAdd(acc, xRow + iw, share)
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
            Store.accumFlush(acc)
            return {gradInput}
        end
    elseif opName=="conv2d" then
        local input = inputs[1] :: Types.Tensor
        local weight = inputs[2] :: Types.Tensor
        local hasBias = inputs[3] ~= nil
        local c = ctx
        local stride = c.stride or {1, 1}
        local padding = c.padding or {0, 0}
        local dilation = c.dilation or {1, 1}
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local N, C_in, H, W = input.shape[1], input.shape[2], input.shape[3], input.shape[4]
            local C_out, KH, KW = weight.shape[1], weight.shape[3], weight.shape[4]
            local H_out, W_out = grad.shape[3], grad.shape[4]
            -- Task 617: the same gather, but every operand is read flat and the result written once. The old loop paid two
            -- coordinate lookups (~4 us each) per (co,kh,kw) of every input element. The arithmetic and the modulo bounds tests are
            -- copied verbatim, because Lua's % is floor-based and the negative-numH case is reachable (ih + pad < kh).
            local Store = require(script.Parent.Parent.Kernels.Store)
            local gFlat = Store.readFlat(grad)
            local xFlat = Store.readFlat(input)
            local wFlat = Store.readFlat(weight)
            local sH, sW = stride[1], stride[2]
            local pH, pW = padding[1], padding[2]
            local dH, dW = dilation[1], dilation[2]
            local gSpan, xSpan = C_out * H_out * W_out, C_in * H * W
            local dInput = input:clone()
            dInput:requires_grad_(false)
            dInput:zero_()
            local accI = Store.accumulator(dInput)
            for n = 1, N do
                local nG = (n - 1) * gSpan
                local nI = (n - 1) * xSpan
                for ci = 1, C_in do
                    local iBase = nI + (ci - 1) * H * W
                    local wCi = (ci - 1) * KH * KW
                    for ih = 1, H do
                        for iw = 1, W do
                            local a = 0
                            for co = 1, C_out do
                                local gC = nG + (co - 1) * H_out * W_out
                                local wC = (co - 1) * C_in * KH * KW + wCi
                                for kh = 1, KH do
                                    local numH = ih + pH - 1 - (kh - 1) * dH
                                    if numH % sH == 0 then
                                        local oh = math.floor(numH / sH) + 1
                                        if oh >= 1 and oh <= H_out then
                                            local gRow = gC + (oh - 1) * W_out
                                            local wRow = wC + (kh - 1) * KW
                                            for kw = 1, KW do
                                                local numW = iw + pW - 1 - (kw - 1) * dW
                                                if numW % sW == 0 then
                                                    local ow = math.floor(numW / sW) + 1
                                                    if ow >= 1 and ow <= W_out then
                                                        a += gFlat[gRow + ow] * wFlat[wRow + kw]
                                                    end
                                                end
                                            end
                                        end
                                    end
                                end
                            end
                            Store.accumAdd(accI, iBase + (ih - 1) * W + iw, a)
                        end
                    end
                end
            end
            Store.accumFlush(accI)
            -- dWeight: correlation of input with grad, same treatment.
            local dWeight = weight:clone()
            dWeight:requires_grad_(false)
            dWeight:zero_()
            local accW = Store.accumulator(dWeight)
            for co = 1, C_out do
                local gC = (co - 1) * H_out * W_out
                for ci = 1, C_in do
                    local xC = (ci - 1) * H * W
                    for kh = 1, KH do
                        for kw = 1, KW do
                            local a = 0
                            for n = 1, N do
                                local gN = (n - 1) * gSpan
                                local xN = (n - 1) * xSpan + xC
                                for oh = 1, H_out do
                                    local ih = (oh - 1) * sH - pH + (kh - 1) * dH + 1
                                    if ih >= 1 and ih <= H then
                                        local gRow = gN + gC + (oh - 1) * W_out
                                        local xRow = xN + (ih - 1) * W
                                        for ow = 1, W_out do
                                            local iw = (ow - 1) * sW - pW + (kw - 1) * dW + 1
                                            if iw >= 1 and iw <= W then
                                                a += xFlat[xRow + iw] * gFlat[gRow + ow]
                                            end
                                        end
                                    end
                                end
                            end
                            Store.accumAdd(accW, ((co - 1) * C_in + (ci - 1)) * KH * KW + (kh - 1) * KW + kw, a)
                        end
                    end
                end
            end
            Store.accumFlush(accW)
            local results: {Types.Tensor?} = {dInput, dWeight}
            if hasBias then
                table.insert(results, grad:sum(4, false):sum(3, false):sum(1, false))
            end
            return results
        end
    elseif opName=="conv_transpose2d" or opName=="conv_transpose3d" then
        -- Task 224: conv_transpose backward lives in Execution/ConvTransposeBackward. dx is the
        -- swapped-weight conv2d gather of grad; dw is the input/grad correlation. Both read operands
        -- flat once and write through Store.storeSlice; the old get/set loops stay as reference.
        local input = inputs[1] :: Types.Tensor
        local weight = inputs[2] :: Types.Tensor
        local hasBias = inputs[3] ~= nil
        local c = ctx
        local dims = input.ndim - 2
        local stride = c.stride or table.create(dims, 1)
        local padding = c.padding or table.create(dims, 0)
        local dilation = c.dilation or table.create(dims, 1)
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local ConvTransposeBackward = require(script.Parent.Parent.Execution.ConvTransposeBackward)
            local dInput, dWeight = ConvTransposeBackward.run(input, weight, grad, stride, padding, dilation, dims)
            local results: {Types.Tensor?} = {dInput, dWeight}
            if hasBias then
                local db = grad
                for d = input.ndim, 3, -1 do
                    db = db:sum(d, false)
                end
                table.insert(results, db:sum(1, false))
            end
            return results
        end
    elseif opName=="mv" then
        local a = inputs[1] :: Types.Tensor
        local x = inputs[2] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- y = A@x: dA = grad (x) outer x, dx = A^T@grad
            local dA = grad:outer(x)
            local at = a:t()
            local dx = at:mv(grad)
            releaseBackwardTemp(at)
            return {dA, dx}
        end
    elseif opName=="bmm" then
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
            local B, N, M, P = a.shape[1], a.shape[2], a.shape[3], b.shape[3]
            -- Task 353: dA = grad @ bᵀ, dB = aᵀ @ grad. The old version was a
            -- B×N×P×M loop with two get+set per term and a fresh coordinate table
            -- per call; parity with it is 0 entries beyond 1e-6 (worst 1.2e-7).
            local bt = b:transpose(2, 3)
            local at = a:transpose(2, 3)
            local dA = grad:bmm(bt)
            local dB = at:bmm(grad)
            releaseBackwardTemp(bt)
            releaseBackwardTemp(at)
            return {dA, dB}
        end
    elseif opName=="outer" then
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- C = a (x) b: dA = grad@b, dB = grad^T@a
            local gt = grad:t()
            local db = gt:mv(a)
            releaseBackwardTemp(gt)
            return {grad:mv(b), db}
        end
    elseif opName=="dot" then
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local g = grad:item()
            return {b:mul(g), a:mul(g)}
        end
    elseif opName=="addmm" then
        local selfT = inputs[1] :: Types.Tensor
        local m1 = inputs[2] :: Types.Tensor
        local m2 = inputs[3] :: Types.Tensor
        local c = ctx
        local alpha = c.alpha or 1
        local beta = c.beta or 1
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- An identity alpha/beta must not cost a full copy: on this size of
            -- gradient the elementwise mul alone measured ~29 s, and beta == 0
            -- means self contributes nothing at all.
            local dSelf: Types.Tensor? = grad
            if beta == 0 then
                dSelf = nil
            elseif beta ~= 1 then
                dSelf = grad:mul(beta)
            end
            local m2t = m2:t()
            local m1t = m1:t()
            local dM1 = grad:matmul(m2t)
            local dM2 = m1t:matmul(grad)
            releaseBackwardTemp(m2t)
            releaseBackwardTemp(m1t)
            if alpha ~= 1 then
                dM1 = dM1:mul(alpha)
                dM2 = dM2:mul(alpha)
            end
            return {dSelf, dM1, dM2}
        end
    elseif opName=="diag" then
        local t = inputs[1] :: Types.Tensor
        local k = ctx.offset or 0
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
            local d = Tensor.new(t.shape, {dtype = t.dtype}); d:zero_()
            if t.ndim == 2 then
                local len = grad.numel
                for i=1,len do
                    local r, c2
                    if k >= 0 then r, c2 = i, i + k else r, c2 = i - k, i end
                    d:set_({r, c2}, grad:get({i}))
                end
            else
                local n = t.shape[1]
                for i=1,n do
                    local r, c2
                    if k >= 0 then r, c2 = i, i + k else r, c2 = i - k, i end
                    d:set_({i}, grad:get({r, c2}))
                end
            end
            return {d}
        end
    elseif opName=="triu" then
        local k = ctx.k or 0
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:triu(k)}
        end
    elseif opName=="tril" then
        local k = ctx.k or 0
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:tril(k)}
        end
    elseif opName=="index_select" then
        local selfT = inputs[1] :: Types.Tensor
        local indices = inputs[2] :: Types.Tensor
        local dim = ctx.dim
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
            local StrideMod = require(script.Parent.Parent.Core.Tensor.Stride)
            local g = Tensor.new(selfT.shape, {dtype = selfT.dtype}); g:zero_()
            local gStrides = StrideMod.Contiguous(grad.shape)
            for li=0,grad.numel-1 do
                local rem = li
                local oc: {number} = table.create(#grad.shape, 0)
                for dd=1,#grad.shape do
                    local c = math.floor(rem / gStrides[dd])
                    rem -= c * gStrides[dd]
                    oc[dd] = c
                end
                local iv: Types.RuntimeValue = indices:get({oc[dim] + 1})
                local pos = if typeof(iv) == "number" then iv else (iv :: Types.Int64Value).lo
                -- Task 155: index_select backward keeps ndim (a 1-D index list only
                -- replaces size(dim) with #indices), so every other coordinate maps
                -- identity. The old code shifted with oc[dd - 1] for dd > dim, which
                -- is a gather/drop-dim mapping: it scattered into the wrong axis and
                -- raised out-of-bounds for any dim ~= ndim.
                local sc: {number} = table.create(selfT.ndim, 1)
                for dd=1,selfT.ndim do
                    if dd == dim then sc[dd] = pos else sc[dd] = oc[dd] + 1 end
                end
                local go: {number} = table.create(#grad.shape, 1)
                for dd=1,#grad.shape do go[dd] = oc[dd] + 1 end
                g:set_(sc, g:get(sc) + grad:get(go))
            end
            return {g, nil}
        end
    elseif opName=="cross" then
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- (a x b).g = a.(b x g) = b.(g x a)
            return {b:cross(grad), grad:cross(a)}
        end
    elseif opName=="cumsum" then
        local selfT = inputs[1] :: Types.Tensor
        local dim = ctx.dim
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
            local StrideMod = require(script.Parent.Parent.Core.Tensor.Stride)
            local g = Tensor.new(selfT.shape, {dtype = selfT.dtype}); g:zero_()
            local gStrides = StrideMod.Contiguous(grad.shape)
            local dimSize = selfT.shape[dim]
            for li=0,grad.numel-1 do
                local rem = li
                local oc: {number} = table.create(#grad.shape, 0)
                for dd=1,#grad.shape do
                    local c = math.floor(rem / gStrides[dd])
                    rem -= c * gStrides[dd]
                    oc[dd] = c
                end
                -- dInput[pos] accumulates grad over suffix pos..dimSize
                local acc = 0
                for p=oc[dim],dimSize-1 do
                    local gc: {number} = table.clone(oc)
                    gc[dim] = p
                    local go: {number} = table.create(#grad.shape, 1)
                    for dd=1,#grad.shape do go[dd] = gc[dd] + 1 end
                    acc += grad:get(go)
                end
                local sc: {number} = table.create(selfT.ndim, 1)
                for dd=1,selfT.ndim do sc[dd] = oc[dd] + 1 end
                g:set_(sc, acc)
            end
            return {g}
        end
    elseif opName=="cumprod" then
        local selfT = inputs[1] :: Types.Tensor
        local dim = ctx.dim
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            -- y[j] = y[j-1] * x[j], with y[-1] = 1. Walk each line backwards:
            -- total = grad_y[j] + carry; grad_x[j] = total * y[j-1]; carry = total * x[j].
            -- This handles every line along dim (the old global total mixed slices) and
            -- stays correct when an element is zero (the old formula divided by x[j]).
            local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
            local gx = Tensor.new(selfT.shape, {dtype = selfT.dtype})
            gx:zero_()
            local dimSize = selfT.shape[dim]
            if selfT.numel == 0 or dimSize == 0 then return {gx} end
            local nd = selfT.ndim
            local idx = table.create(nd, 1)
            local done = false
            while not done do
                local carry = 0
                for j = dimSize, 1, -1 do
                    idx[dim] = j
                    local gy = grad:get(idx)
                    local xj = selfT:get(idx)
                    local total = gy + carry
                    local prevY = 1
                    if j > 1 then
                        idx[dim] = j - 1
                        prevY = _self:get(idx)
                        idx[dim] = j
                    end
                    gx:set_(idx, total * prevY)
                    carry = total * xj
                end
                local d = nd
                while d >= 1 do
                    if d ~= dim then
                        idx[d] += 1
                        if idx[d] <= selfT.shape[d] then break end
                        idx[d] = 1
                    end
                    d -= 1
                end
                if d == 0 then done = true end
            end
            return {gx}
        end
    elseif opName=="kron" then
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local KB = require(script.Parent.Parent.Execution.KronBilinearBackward)
            local dA, dB = KB.kron(a, b, grad)
            return {dA, dB}
        end
    elseif opName=="cdist" then
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        local p = ctx.p or 2
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local DB = require(script.Parent.Parent.Execution.DistanceBackward)
            local dA, dB = DB.cdist(a, b, grad, p)
            return {dA, dB}
        end
    elseif opName=="pdist" then
        local x = inputs[1] :: Types.Tensor
        local p = ctx.p or 2
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local DB = require(script.Parent.Parent.Execution.DistanceBackward)
            return {DB.pdist(x, grad, p)}
        end
    elseif opName=="conv3d" then
        local input = inputs[1] :: Types.Tensor
        local weight = inputs[2] :: Types.Tensor
        local hasBias = inputs[3] ~= nil
        local c = ctx
        local stride = c.stride or {1, 1, 1}
        local padding = c.padding or {0, 0, 0}
        local dilation = c.dilation or {1, 1, 1}
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
            local N, C_in = input.shape[1], input.shape[2]
            local D, H, W = input.shape[3], input.shape[4], input.shape[5]
            local C_out, KD, KH, KW = weight.shape[1], weight.shape[3], weight.shape[4], weight.shape[5]
            local D_out, H_out, W_out = grad.shape[3], grad.shape[4], grad.shape[5]
            -- Task 619: conv2d backward's treatment, one axis over. Same gather, same modulo bounds tests verbatim, but every offset
            -- is built explicitly in five dimensions - a transposed (d,h,w) term still produces plausible numbers, which is why this
            -- one is checked against the old loop AND a finite difference rather than either alone.
            local Store = require(script.Parent.Parent.Kernels.Store)
            local gFlat = Store.readFlat(grad)
            local xFlat = Store.readFlat(input)
            local wFlat = Store.readFlat(weight)
            local sD, sH, sW = stride[1], stride[2], stride[3]
            local pD, pH, pW = padding[1], padding[2], padding[3]
            local dD, dH, dW = dilation[1], dilation[2], dilation[3]
            local gPlane, gSpan = H_out * W_out, D_out * H_out * W_out
            local xPlane, xSpan = H * W, D * H * W
            local wPlane, wSpan = KH * KW, KD * KH * KW
            local dInput = Tensor.new(input.shape, {dtype = input.dtype}); dInput:zero_()
            local accI = Store.accumulator(dInput)
            for n = 1, N do
                local nG = (n - 1) * C_out * gSpan
                local nX = (n - 1) * C_in * xSpan
                for ci = 1, C_in do
                    local iBase = nX + (ci - 1) * xSpan
                    local wCi = (ci - 1) * wSpan
                    for id = 1, D do
                        for ih = 1, H do
                            for iw = 1, W do
                                local a = 0
                                for co = 1, C_out do
                                    local gCo = nG + (co - 1) * gSpan
                                    local wCo = (co - 1) * C_in * wSpan + wCi
                                    for kd = 1, KD do
                                        local numD = id + pD - 1 - (kd - 1) * dD
                                        if numD % sD == 0 then
                                            local od = math.floor(numD / sD) + 1
                                            if od >= 1 and od <= D_out then
                                                local gOd = gCo + (od - 1) * gPlane
                                                local wOd = wCo + (kd - 1) * wPlane
                                                for kh = 1, KH do
                                                    local numH = ih + pH - 1 - (kh - 1) * dH
                                                    if numH % sH == 0 then
                                                        local oh = math.floor(numH / sH) + 1
                                                        if oh >= 1 and oh <= H_out then
                                                            local gOh = gOd + (oh - 1) * W_out
                                                            local wOh = wOd + (kh - 1) * KW
                                                            for kw = 1, KW do
                                                                local numW = iw + pW - 1 - (kw - 1) * dW
                                                                if numW % sW == 0 then
                                                                    local ow = math.floor(numW / sW) + 1
                                                                    if ow >= 1 and ow <= W_out then
                                                                        a += gFlat[gOh + ow] * wFlat[wOh + kw]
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
                                Store.accumAdd(accI, iBase + (id - 1) * xPlane + (ih - 1) * W + iw, a)
                            end
                        end
                    end
                end
            end
            Store.accumFlush(accI)
            local dWeight = Tensor.new(weight.shape, {dtype = weight.dtype}); dWeight:zero_()
            local accW = Store.accumulator(dWeight)
            for co = 1, C_out do
                local gCo = (co - 1) * gSpan
                for ci = 1, C_in do
                    local xCi = (ci - 1) * xSpan
                    for kd = 1, KD do
                        for kh = 1, KH do
                            for kw = 1, KW do
                                local a = 0
                                for n = 1, N do
                                    local gN = (n - 1) * C_out * gSpan + gCo
                                    local xN = (n - 1) * C_in * xSpan + xCi
                                    for od = 1, D_out do
                                        local id = (od - 1) * sD - pD + (kd - 1) * dD + 1
                                        if id >= 1 and id <= D then
                                            local gOd = gN + (od - 1) * gPlane
                                            local xOd = xN + (id - 1) * xPlane
                                            for oh = 1, H_out do
                                                local ih = (oh - 1) * sH - pH + (kh - 1) * dH + 1
                                                if ih >= 1 and ih <= H then
                                                    local gOh = gOd + (oh - 1) * W_out
                                                    local xOh = xOd + (ih - 1) * W
                                                    for ow = 1, W_out do
                                                        local iw = (ow - 1) * sW - pW + (kw - 1) * dW + 1
                                                        if iw >= 1 and iw <= W then
                                                            a += xFlat[xOh + iw] * gFlat[gOh + ow]
                                                        end
                                                    end
                                                end
                                            end
                                        end
                                    end
                                end
                                Store.accumAdd(accW, (((co - 1) * C_in + (ci - 1)) * KD + (kd - 1)) * wPlane + (kh - 1) * KW + kw, a)
                            end
                        end
                    end
                end
            end
            Store.accumFlush(accW)
            local results: {Types.Tensor?} = {dInput, dWeight}
            if hasBias then
                table.insert(results, grad:sum(5, false):sum(4, false):sum(3, false):sum(1, false))
            end
            return results
        end
    elseif opName=="max_pool3d" then
        local input = inputs[1] :: Types.Tensor
        local c = ctx
        local kernel = c.kernel or {2, 2, 2}
        local stride = c.stride or kernel
        local padding = c.padding or {0, 0, 0}
        local KD, KH, KW = kernel[1], kernel[2], kernel[3]
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local PB = require(script.Parent.Parent.Execution.Pool3dBackward)
            local gradInput = PB.max(input, grad, kernel, stride, padding)
            return {gradInput}
        end
    elseif opName=="kron" then
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local KB = require(script.Parent.Parent.Execution.KronBilinearBackward)
            local dA, dB = KB.kron(a, b, grad)
            return {dA, dB}
        end
    elseif opName=="cdist" then
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        local p = ctx.p or 2
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local DB = require(script.Parent.Parent.Execution.DistanceBackward)
            local dA, dB = DB.cdist(a, b, grad, p)
            return {dA, dB}
        end
    elseif opName=="pdist" then
        local x = inputs[1] :: Types.Tensor
        local p = ctx.p or 2
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local DB = require(script.Parent.Parent.Execution.DistanceBackward)
            return {DB.pdist(x, grad, p)}
        end
    elseif opName=="bilinear" then
        local x1 = inputs[1] :: Types.Tensor
        local x2 = inputs[2] :: Types.Tensor
        local w = inputs[3] :: Types.Tensor
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local KB = require(script.Parent.Parent.Execution.KronBilinearBackward)
            local dX1, dX2, dW = KB.bilinear(x1, x2, w, grad)
            return {dX1, dX2, dW}
        end
    elseif opName=="ctc" then
        local lp = inputs[1] :: Types.Tensor
        local targets = inputs[2] :: Types.Tensor
        local inLens = inputs[3] :: Types.Tensor
        local tarLens = inputs[4] :: Types.Tensor
        local blank = ctx.blank or 1
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local Ctc = require(script.Parent.Parent.Execution.CtcBackward)
            local blank = ctx.blank or 1
            local d = Ctc.run(lp, targets, inLens, tarLens, blank, grad)
            return {d, nil, nil, nil}
        end
    elseif opName=="avg_pool3d" then
        local input = inputs[1] :: Types.Tensor
        local c = ctx
        local kernel = c.kernel or {2, 2, 2}
        local stride = c.stride or kernel
        local padding = c.padding or {0, 0, 0}
        local KD, KH, KW = kernel[1], kernel[2], kernel[3]
        local countIncludePad = true
        if c.count_include_pad == false then countIncludePad = false end
        return function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local PB = require(script.Parent.Parent.Execution.Pool3dBackward)
            local gradInput = PB.avg(input, grad, kernel, stride, padding, countIncludePad)
            return {gradInput}
        end
    end
    return nil
end

-- Simple execution without autograd for now; autograd will wrap
-- Pointwise ops eligible for Tensor.in_place output redirection. These are
-- kernel-backed, same-shape, per-element safe (read-before-write per index).
-- Map-based math unaries redirect at the TensorMethods.map level instead.
local INPLACE_POINTWISE: {[string]: boolean} = {
    add = true, sub = true, mul = true, div = true,
    neg = true, pow = true,
    eq = true, ne = true, lt = true, le = true, gt = true, ge = true,
    sin = true, cos = true, tan = true, exp = true, log = true,
    sqrt = true, abs = true, square = true, reciprocal = true,
    log2 = true, log10 = true, log1p = true, clamp = true,
    sign = true, floor = true, ceil = true, round = true, frac = true,
    where = true, masked_fill = true, triu = true, tril = true,
}
local function shapesEqual(a: Types.Shape, b: Types.Shape): boolean
    if #a ~= #b then return false end
    for i = 1, #a do if a[i] ~= b[i] then return false end end
    return true
end
local function gradUnsafe(def: Types.OperationDefinition, target: Types.Tensor, inputs: Types.OperationInputs): boolean
    -- Non-differentiable ops wire no grads, so they are always safe.
    if not def.differentiable then return false end
    if not ConfigMod.IsGradEnabled() then return false end
    if target.requires_grad then return true end
    for _, inp in ipairs(inputs) do
        if typeof(inp) == "table" and (inp :: Types.Tensor).requires_grad == true then return true end
    end
    return false
end
-- Tensor.in_place capture: with an active target and a shape/dtype-
-- fitting op, decide how the output reaches the target. "redirect"
-- writes zero-alloc straight into it (whitelisted pointwise ops on a
-- contiguous zero-offset target). "copyback" runs the op normally into a
-- temp, then copies the temp into the target -- this is how allocating
-- ops (matmul, …) write back, and the temp makes it aliasing-safe.
-- Anything else allocates normally (caller discards it). Fitting +
-- autograd-tracked is a loud error, never silent grad corruption.
type InPlacePlan = {action: string, target: Types.Tensor?}
-- Task 675: the common no-in-place result is a shared read-only table, not a
-- fresh 112.6 B table on every op.
local NO_INPLACE: InPlacePlan = {action = "none", target = nil}
local function inPlacePlan(opName: string, def: Types.OperationDefinition, inputs: Types.OperationInputs, ctx: ExecutionContext): InPlacePlan
    local target = ConfigMod.PeekInPlace()
    if target == nil then return NO_INPLACE end
    local okS, sh = pcall(function() return def.inferShape(inputs, ctx) end)
    if not okS then return NO_INPLACE end
    local okD, dt = pcall(function() return def.inferDType(inputs) end)
    if not okD then return NO_INPLACE end
    if not shapesEqual(sh :: Types.Shape, target.shape) then return NO_INPLACE end
    if dt ~= target.dtype then return NO_INPLACE end
    if gradUnsafe(def, target, inputs) then
        error("Tensor.in_place: cannot capture autograd-tracked op '" .. opName .. "' (use untracked tensors or disable grad)")
    end
    if INPLACE_POINTWISE[opName] and target.offset == 0 and (target :: Types.Tensor):is_contiguous() then
        return {action = "redirect", target = target}
    end
    return {action = "copyback", target = target}
end
function Router.WireOutput(out: Types.Tensor, opName: string, inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
local def = OperationMod.Get(opName)
if def == nil then return end
    do
        local autogradEnabled = ctx.autograd ~= Enums.AutogradMode.Disabled and ctx.autograd ~= Enums.AutogradMode.Inference
        if autogradEnabled then
            -- Task 675: only build tensorInputs when an input actually requires grad;
            -- the default no-grad-input op no longer allocates an empty table per call.
            local needsGrad = false
            for _,inp in ipairs(inputs) do
                if typeof(inp)=="table" and (inp :: Types.Tensor).requires_grad then
                    needsGrad = true
                    break
                end
            end
            -- Also check global grad enabled
            if not ConfigMod.IsGradEnabled() then needsGrad = false end
            if needsGrad then
                local tensorInputs: {Types.Tensor} = {}
                for _,inp in ipairs(inputs) do
                    if typeof(inp)=="table" and (inp :: Types.Tensor).requires_grad then
                        table.insert(tensorInputs, inp :: Types.Tensor)
                    elseif typeof(inp)=="table" and getmetatable(inp :: Types.Tensor) ~= nil then
                        -- still collect for children if it is tensor but not requires_grad? we only need grad parents that require grad
                        table.insert(tensorInputs, inp :: Types.Tensor)
                    end
                end
                local def2 = def
                if def2.differentiable then
                    out.requires_grad = true
                    out._op = opName
                    out._children = tensorInputs
                    local bw = _makeBackward(opName, tensorInputs, out, ctx)
                    out._backward = bw
                    -- fire OpRecorded signal if present
                    for _,inp in ipairs(tensorInputs) do
                        if inp.OnOpRecorded then pcall(function() inp.OnOpRecorded:Fire(opName, inputs, out) end) end
                    end
                    if out.OnOpRecorded then pcall(function() out.OnOpRecorded:Fire(opName, inputs, out) end) end
                end
            end
        end
    end
end

function Router.Execute(opName: string, inputs: Types.OperationInputs, ctx: ExecutionContext?): Tensor
    ctx = ctx or ContextMod.Default()
    ConfigMod.NoteOp(inputs)
    local def = OperationMod.Get(opName)
    assert(def ~= nil, "Unknown operation "..opName)
    -- validation
    def.validate(inputs, ctx)
    -- For binary ops we assume first two are tensors
    -- Kernel dispatch
    -- infer dtype
    local dtype = def.inferDType(inputs)
    -- infer shape not needed here, kernel will allocate
    local device = def.inferDevice and def.inferDevice(inputs) or ctx.device
    local kernel = Dispatcher.Dispatch(opName, dtype, device, ctx)
    -- Compiled tensors (see Tensor:compile): the flag propagates through
    -- pure-compiled chains (like requires_grad) and dispatch reuses the
    -- cache. Same kernels run, so numerical equivalence holds by construction.
    local allCompiled = true
    for _, inp in ipairs(inputs) do
        if typeof(inp) == "table" and (inp :: TensorPrivate).shape ~= nil and (inp :: TensorPrivate)._compiled ~= true then
            allCompiled = false
            break
        end
    end
    if allCompiled then
        local key = opName .. ":" .. tostring(dtype) .. ":" .. tostring(device)
        local hit = dispatchCache[key]
        if hit ~= nil then
            compiledHits += 1
            kernel = hit
        else
            compiledMisses += 1
            dispatchCache[key] = kernel
        end
    end
    -- Build kernel context: need to handle allocation inside kernel for now
    -- Our kernels will allocate output tensor themselves and return it via context outputs
    -- (unless Tensor.in_place redirected this op into its target).
    local ip = inPlacePlan(opName, def, inputs, ctx)
    local kctx: Types.KernelContext = {
        execution = ctx,
        inputs = inputs,
        outputs = if ip.action == "redirect" then {ip.target :: Types.Tensor} else {},
    }
    local profOn0 = Profiler.IsEnabled()
    local profT00 = os.clock()
    Backend.Execute(kernel, kctx)
    assert(#kctx.outputs > 0, "Kernel produced no outputs")
    local out = kctx.outputs[1]
    if profOn0 then Profiler.Record(opName, os.clock() - profT00, out.numel) end
    if ip.action == "copyback" then
        -- Allocating op inside in_place: temp holds the values, copy them
        -- into the target (same shape/dtype verified) and return the target.
        (ip.target :: Types.Tensor):copy_(out)
        out = ip.target :: Types.Tensor
    end
    if allCompiled then (out :: TensorPrivate)._compiled = true end
    -- Graph capture: record node while still executing numerically
    do
        local builder = rawget(_G, "__LewaTorchCaptureBuilder") :: Types.CaptureBuilder?
        if builder ~= nil then
            local idMap = rawget(_G, "__LewaTorchTensorIds") :: { [Tensor]: number }?
            if idMap == nil then
                idMap = {}
                rawset(_G, "__LewaTorchTensorIds", idMap)
            end
            local inputIds: {number} = {}
            for _, inp in ipairs(inputs) do
                if typeof(inp) == "table" and (inp :: Tensor).shape ~= nil then
                    local t = inp :: Types.Tensor
                    local id = idMap[t]
                    if id == nil then
                        id = builder:AddConstant(t)
                        idMap[t] = id
                    end
                    table.insert(inputIds, id)
                end
            end
            local operation: Types.Operation = { name = opName, differentiable = def.differentiable, fusible = def.fusible }
            local outId = builder:AddNode(operation, inputIds, out.shape, out.dtype, ParamsMod.Extract(ctx))
            idMap[out] = outId
        end
    end
    -- Propagate Parallel execution policy downstream so per-tensor
    -- Workers survive multi-op chains (explicit downstream wins; 0 vetoes).
    do
    local curO = (out :: TensorPrivate)._configOverride
    local curW = if curO ~= nil and curO.Parallel ~= nil then curO.Parallel.Workers else nil
    if curW == nil then
    local best: number? = nil
    local veto = false
    for _, inp in ipairs(inputs) do
    if typeof(inp) == "table" then
    local o = (inp :: TensorPrivate)._configOverride
    local w = if o ~= nil and o.Parallel ~= nil then o.Parallel.Workers else nil
    if w ~= nil then
    if w == 0 then veto = true break end
    if best == nil then best = w else if (w :: number) > (best :: number) then best = w end end
    end
    end
    end
    if veto or best ~= nil then
    local merged: Types.TensorConfig = {}
    if curO ~= nil then for k, v in pairs(curO) do merged[k] = v end end
    if veto then merged.Parallel = {Workers = 0} else merged.Parallel = {Workers = best} end
    (out :: TensorPrivate)._configOverride = merged
    end
    end
    end
    Router.WireOutput(out, opName, inputs, ctx)
    return out
end

-- Multi-output route for kernels whose operation defines inferShapes.
function Router.ExecuteMulti(opName: string, inputs: Types.OperationInputs, ctx: ExecutionContext?): {Tensor}
    ctx = ctx or ContextMod.Default()
    ConfigMod.NoteOp(inputs)
    local def = OperationMod.Get(opName)
    assert(def ~= nil, "Unknown operation "..opName)
    def.validate(inputs, ctx)
    local dtype = def.inferDType(inputs)
    local device = def.inferDevice and def.inferDevice(inputs) or ctx.device
    local kernel = Dispatcher.Dispatch(opName, dtype, device, ctx)
    local shapesFn = def.inferShapes
    local shapes: {{number}} = if shapesFn ~= nil then shapesFn(inputs, ctx) else { def.inferShape(inputs, ctx) }
    local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
    local outputs: {Tensor} = {}
    for i = 1, #shapes do
        local t = Tensor.new(shapes[i], { dtype = dtype })
        t._customOutputIndex = i
        outputs[i] = t
    end
    local kctx: Types.KernelContext = {
        execution = ctx,
        inputs = inputs,
        outputs = outputs,
    }
    local profOn = Profiler.IsEnabled()
    local profT0 = os.clock()
    Backend.Execute(kernel, kctx)
    if profOn then Profiler.Record(opName, os.clock() - profT0, outputs[1].numel) end
    for i = 1, #outputs do
        Router.WireOutput(outputs[i], opName, inputs, ctx)
    end
    return outputs
end

-- Route for already-allocated outputs (in-place)
function Router.ExecuteWithOutputs(opName: string, inputs: Types.OperationInputs, outputs: {Tensor}, ctx: ExecutionContext?)
    ctx = ctx or ContextMod.Default()
    local def = OperationMod.Get(opName)
    assert(def ~= nil, "Unknown operation "..opName)
    def.validate(inputs, ctx)
    local dtype = def.inferDType(inputs)
    local device = def.inferDevice and def.inferDevice(inputs) or ctx.device
    local kernel = Dispatcher.Dispatch(opName, dtype, device, ctx)
    local kctx: Types.KernelContext = {
        execution = ctx,
        inputs = inputs,
        outputs = outputs,
    }
    local profOn1 = Profiler.IsEnabled()
    local profT01 = os.clock()
    Backend.Execute(kernel, kctx)
    -- Task 173e: the in-place path used to record under the same name as the out-of-place path, so `add` and
    -- `add_` merged in every profile and a hot in-place path could hide inside an innocent out-of-place row.
    if profOn1 then Profiler.Record(opName .. "_", os.clock() - profT01, if #outputs > 0 then outputs[1].numel else 0) end
    do
        local builder = rawget(_G, "__LewaTorchCaptureBuilder") :: Types.CaptureBuilder?
        if builder ~= nil then
            local idMap = rawget(_G, "__LewaTorchTensorIds") :: { [Tensor]: number }?
            if idMap == nil then
                idMap = {}
                rawset(_G, "__LewaTorchTensorIds", idMap)
            end
            local inputIds: {number} = {}
            for _, inp in ipairs(inputs) do
                if typeof(inp) == "table" and (inp :: Tensor).shape ~= nil then
                    local t = inp :: Types.Tensor
                    local id = idMap[t]
                    if id == nil then
                        id = builder:AddConstant(t)
                        idMap[t] = id
                    end
                    table.insert(inputIds, id)
                end
            end
            local capOut = outputs[1]
            local operation: Types.Operation = { name = opName, differentiable = def.differentiable, fusible = def.fusible }
            local outId = builder:AddNode(operation, inputIds, capOut.shape, capOut.dtype, ParamsMod.Extract(ctx))
            idMap[capOut] = outId
        end
    end
    return outputs[1]
end
-- Route for custom multi-output kernels: returns every output tensor.
function Router.ExecuteList(opName: string, inputs: Types.OperationInputs, ctx: ExecutionContext?): {Tensor}
    return Router.ExecuteMulti(opName, inputs, ctx)
end
--////////////////////////////////////////////////////////////////////
-- Debug: drop the compiled-kernel dispatch cache (memory trim helper).
-- The next dispatch rebuilds entries from the operation registry.
--////////////////////////////////////////////////////////////////////
function Router.ClearDispatchCache(): number
    local n = 0
    for _ in pairs(dispatchCache) do n += 1 end
    table.clear(dispatchCache)
    return n
end

return Router