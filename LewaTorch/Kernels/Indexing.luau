--!native
--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Kernels.Indexing  naive correct where/masked_fill/index_select/gather/isclose/argmax/argmin
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local Registry = require(script.Parent.Registry)
local StrideMod = require(script.Parent.Parent.Core.Tensor.Stride)
local OperationMod = require(script.Parent.Parent.Execution.Operation)
local Codec = require(script.Parent.Parent.Core.DType.Codec)
local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
local Access = require(script.Parent.Parent.Core.Storage.Access)
local Enums = Types.Enums
type Kernel = Types.Kernel
type KernelContext = Types.KernelContext
type TensorValue = number | Types.UInt64Value | Types.Int64Value | Types.UInt128Value | Types.Int128Value
type IndexTable = {lo: number?, w0: number?}

-- Task 278: reused by the masked_select fallback (cleared at entry and exit) so
-- the slow side allocates no 65k-entry value table per call and its samples
-- stop swinging with GC.
local maskedSelectVals: {TensorValue} = {}

local function decode(li: number, shape: Types.Shape, strides: {number}): {number}
    local coords: {number} = table.create(#shape, 0)
    local r = li
    for d = 1, #shape do
        local c = math.floor(r / strides[d])
        r -= c * strides[d]
        coords[d] = c
    end
    return coords
end

-- Map row-major output coords (0-based) to 1-based :get indices of a broadcastable input.
local function mapCoords(outCoords0: {number}, inShape: Types.Shape): {number}
    local nOut = #outCoords0
    local nIn = #inShape
    local idx: {number} = table.create(nIn, 1)
    for k = 1, nIn do
        local outD = nOut - nIn + k
        if inShape[k] == 1 then
            idx[k] = 1
        else
            idx[k] = outCoords0[outD] + 1
        end
    end
    return idx
end

local function oneBased(coords0: {number}): {number}
    local idx: {number} = table.create(#coords0, 1)
    for d = 1, #coords0 do idx[d] = coords0[d] + 1 end
    return idx
end

-- Index tensors may store Int64; :get returns a wide table there. Positions fit 32 bits.
local function asIndex(v: TensorValue): number
    if typeof(v) == "number" then return v end
    local t = v :: IndexTable
    if t.lo ~= nil then return t.lo end
    if t.w0 ~= nil then return t.w0 end
    error("Indexing kernel: non-numeric index value")
end

local function range(total: number, ctx: KernelContext): (number, number)
    if ctx.workRange then return ctx.workRange[1], ctx.workRange[2] end
    return 0, total
end

-- Fast contiguous paths (same rationale as Kernels.Elementwise walkers).
local F32DType = Enums.DType.Float32
local BoolDType = Enums.DType.Bool
local rawReadF32 = buffer.readf32
local rawWriteF32 = buffer.writef32
local rawReadU8 = buffer.readu8
local function shapesEqual(sa, sb)
if #sa ~= #sb then return false end
for d = 1, #sa do if sa[d] ~= sb[d] then return false end end
return true
end
local function walkWhere(storC, baseC, readC, storX, baseX, bsX, readX, storY, baseY, readY, storO, baseO, bsO, writeO, count)
if count <= 0 then return end
local spC = storC:GetSpans(baseC, count)
local spX = storX:GetSpans(baseX, count * bsX)
local spY = storY:GetSpans(baseY, count * bsX)
local spO = storO:GetSpans(baseO, count * bsO)
local iC, iX, iY, iO = 1, 1, 1, 1
local bufC, offC, remC = spC[1].buffer, spC[1].offset, spC[1].length
local bufX, offX, remX = spX[1].buffer, spX[1].offset, spX[1].length
local bufY, offY, remY = spY[1].buffer, spY[1].offset, spY[1].length
local bufO, offO, remO = spO[1].buffer, spO[1].offset, spO[1].length
local done = 0
while done < count do
if done % 1048576 == 0 and done > 0 and coroutine.isyieldable() then task.wait() end
local m = math.min(math.min(remC, remX // bsX, remY // bsX), remO // bsO)
assert(m >= 1, "where fast path: span holds no whole element")
for k = 1, m do
local v
if readC(bufC, offC) ~= 0 then v = readX(bufX, offX) else v = readY(bufY, offY) end
writeO(bufO, offO, v)
offC += 1
offX += bsX
offY += bsX
offO += bsO
end
done += m
remC -= m
remX -= m * bsX
remY -= m * bsX
remO -= m * bsO
if done < count then
if remC == 0 then iC += 1 local sp = spC[iC] bufC, offC, remC = sp.buffer, sp.offset, sp.length end
if remX == 0 then iX += 1 local sp = spX[iX] bufX, offX, remX = sp.buffer, sp.offset, sp.length end
if remY == 0 then iY += 1 local sp = spY[iY] bufY, offY, remY = sp.buffer, sp.offset, sp.length end
if remO == 0 then iO += 1 local sp = spO[iO] bufO, offO, remO = sp.buffer, sp.offset, sp.length end
end
end
end
local function walkMaskedFill(storS, baseS, bsS, readS, storM, baseM, readM, storO, baseO, bsO, writeO, count, value)
if count <= 0 then return end
local spS = storS:GetSpans(baseS, count * bsS)
local spM = storM:GetSpans(baseM, count)
local spO = storO:GetSpans(baseO, count * bsO)
local iS, iM, iO = 1, 1, 1
local bufS, offS, remS = spS[1].buffer, spS[1].offset, spS[1].length
local bufM, offM, remM = spM[1].buffer, spM[1].offset, spM[1].length
local bufO, offO, remO = spO[1].buffer, spO[1].offset, spO[1].length
local done = 0
while done < count do
if done % 1048576 == 0 and done > 0 and coroutine.isyieldable() then task.wait() end
local m = math.min(remS // bsS, math.min(remM, remO // bsO))
assert(m >= 1, "masked_fill fast path: span holds no whole element")
for k = 1, m do
local v = value
if readM(bufM, offM) == 0 then v = readS(bufS, offS) end
writeO(bufO, offO, v)
offS += bsS
offM += 1
offO += bsO
end
done += m
remS -= m * bsS
remM -= m
remO -= m * bsO
if done < count then
if remS == 0 then iS += 1 local sp = spS[iS] bufS, offS, remS = sp.buffer, sp.offset, sp.length end
if remM == 0 then iM += 1 local sp = spM[iM] bufM, offM, remM = sp.buffer, sp.offset, sp.length end
if remO == 0 then iO += 1 local sp = spO[iO] bufO, offO, remO = sp.buffer, sp.offset, sp.length end
end
end
end
-- Fast contiguous paths (same rationale as Kernels.Elementwise walkers).
local F32DType = Enums.DType.Float32
local BoolDType = Enums.DType.Bool
local rawReadF32 = buffer.readf32
local rawWriteF32 = buffer.writef32
local rawReadU8 = buffer.readu8
local function shapesEqual(sa, sb)
if #sa ~= #sb then return false end
for d = 1, #sa do if sa[d] ~= sb[d] then return false end end
return true
end
local function walkWhere(storC, baseC, readC, storX, baseX, bsX, readX, storY, baseY, readY, storO, baseO, bsO, writeO, count)
if count <= 0 then return end
local spC = storC:GetSpans(baseC, count)
local spX = storX:GetSpans(baseX, count * bsX)
local spY = storY:GetSpans(baseY, count * bsX)
local spO = storO:GetSpans(baseO, count * bsO)
local iC, iX, iY, iO = 1, 1, 1, 1
local bufC, offC, remC = spC[1].buffer, spC[1].offset, spC[1].length
local bufX, offX, remX = spX[1].buffer, spX[1].offset, spX[1].length
local bufY, offY, remY = spY[1].buffer, spY[1].offset, spY[1].length
local bufO, offO, remO = spO[1].buffer, spO[1].offset, spO[1].length
local done = 0
while done < count do
local m = math.min(math.min(remC, remX // bsX, remY // bsX), remO // bsO)
assert(m >= 1, "where fast path: span holds no whole element")
for k = 1, m do
local v
if readC(bufC, offC) ~= 0 then v = readX(bufX, offX) else v = readY(bufY, offY) end
writeO(bufO, offO, v)
offC += 1
offX += bsX
offY += bsX
offO += bsO
end
done += m
remC -= m
remX -= m * bsX
remY -= m * bsX
remO -= m * bsO
if done < count then
if remC == 0 then iC += 1 local sp = spC[iC] bufC, offC, remC = sp.buffer, sp.offset, sp.length end
if remX == 0 then iX += 1 local sp = spX[iX] bufX, offX, remX = sp.buffer, sp.offset, sp.length end
if remY == 0 then iY += 1 local sp = spY[iY] bufY, offY, remY = sp.buffer, sp.offset, sp.length end
if remO == 0 then iO += 1 local sp = spO[iO] bufO, offO, remO = sp.buffer, sp.offset, sp.length end
end
end
end
local function walkMaskedFill(storS, baseS, bsS, readS, storM, baseM, readM, storO, baseO, bsO, writeO, count, value)
if count <= 0 then return end
local spS = storS:GetSpans(baseS, count * bsS)
local spM = storM:GetSpans(baseM, count)
local spO = storO:GetSpans(baseO, count * bsO)
local iS, iM, iO = 1, 1, 1
local bufS, offS, remS = spS[1].buffer, spS[1].offset, spS[1].length
local bufM, offM, remM = spM[1].buffer, spM[1].offset, spM[1].length
local bufO, offO, remO = spO[1].buffer, spO[1].offset, spO[1].length
local done = 0
while done < count do
local m = math.min(remS // bsS, math.min(remM, remO // bsO))
assert(m >= 1, "masked_fill fast path: span holds no whole element")
for k = 1, m do
local v = value
if readM(bufM, offM) == 0 then v = readS(bufS, offS) end
writeO(bufO, offO, v)
offS += bsS
offM += 1
offO += bsO
end
done += m
remS -= m * bsS
remM -= m
remO -= m * bsO
if done < count then
if remS == 0 then iS += 1 local sp = spS[iS] bufS, offS, remS = sp.buffer, sp.offset, sp.length end
if remM == 0 then iM += 1 local sp = spM[iM] bufM, offM, remM = sp.buffer, sp.offset, sp.length end
if remO == 0 then iO += 1 local sp = spO[iO] bufO, offO, remO = sp.buffer, sp.offset, sp.length end
end
end
end
local function generic(opName: string, inputCount: number): Kernel
    return {
        name = opName,
        kind = Enums.KernelKind.Generic,
        signature = {operation = opName, dtype = nil, device = Enums.Device.CPU, inputCount = inputCount, outputCount = 1, kind = Enums.KernelKind.Generic},
        canExecute = function() return true end,
        execute = function(_, ctx: KernelContext)
            error(opName .. " kernel body replaced below")
        end,
    }
end

local whereKernel = generic("where", 3)
whereKernel.execute = function(_, ctx: KernelContext)
    local cond = ctx.inputs[1] :: Types.Tensor
    local x = ctx.inputs[2] :: Types.Tensor
    local y = ctx.inputs[3] :: Types.Tensor
    local out = ctx.outputs[1] :: Types.Tensor
    if not out then
        local def = OperationMod.Get("where")
        assert(def ~= nil, "where op not registered")
        out = Tensor.new(def.inferShape(ctx.inputs, ctx.execution), {dtype = def.inferDType(ctx.inputs)})
        ctx.outputs[1] = out
    end
    local outStrides = StrideMod.Contiguous(out.shape)
    local startIdx, endIdx = range(out.numel, ctx)
    local xType = x.dtype
    if cond.dtype == BoolDType and xType == y.dtype and xType == out.dtype and shapesEqual(cond.shape, x.shape) and shapesEqual(x.shape, y.shape) and shapesEqual(y.shape, out.shape) and StrideMod.IsContiguous(cond.shape, cond.strides) and StrideMod.IsContiguous(x.shape, x.strides) and StrideMod.IsContiguous(y.shape, y.strides) and StrideMod.IsContiguous(out.shape, out.strides) then
    local bsX = DTypeDescriptor.ByteSize(xType)
    local readX = if xType == F32DType then rawReadF32 else Access.NumberReader(xType)
    local readY = if xType == F32DType then rawReadF32 else Access.NumberReader(xType)
    local writeO = if xType == F32DType then rawWriteF32 else Codec.Get(xType).Write
    if endIdx > startIdx then
    walkWhere(cond._storageHandle.storage, cond.offset + startIdx, rawReadU8, x._storageHandle.storage, x.offset + startIdx * bsX, bsX, readX, y._storageHandle.storage, y.offset + startIdx * bsX, readY, out._storageHandle.storage, startIdx * bsX, bsX, writeO, endIdx - startIdx)
    end
    return
    end
    for li = startIdx, endIdx - 1 do
        local oc = decode(li, out.shape, outStrides)
        local cv = cond:get(mapCoords(oc, cond.shape))
        local v = if cv ~= 0 then x:get(mapCoords(oc, x.shape)) else y:get(mapCoords(oc, y.shape))
        out:set_(oneBased(oc), v)
    end
end
Registry.Register(whereKernel)

-- MASK SEMANTICS (task 255, deliberate): masks are compared by ELEMENT COUNT and read
-- positionally over the flat element order -- a {4} mask is valid for a {2,2} input.
-- This is NOT numpy broadcasting: a {1} mask is rejected rather than broadcast, and a
-- mask whose count differs from the input's is rejected with an explicit message below.
-- Do not "fix" this to broadcast semantics at one call site; the pins in Verification
-- (`masked_fill flat mask`, `masked_fill numel loud`, `masked_fill nobroadcast loud`)
-- encode this contract and would have to change with it.
local maskedFillKernel = generic("masked_fill", 2)
maskedFillKernel.execute = function(_, ctx: KernelContext)
    local selfT = ctx.inputs[1] :: Types.Tensor
    local mask = ctx.inputs[2] :: Types.Tensor
    local valueRaw = ctx.execution.value
    assert(valueRaw ~= nil, "masked_fill needs value in context")
    local value: number = valueRaw :: number
    local out = ctx.outputs[1] :: Types.Tensor
    if not out then
        out = Tensor.new(selfT.shape, {dtype = selfT.dtype})
        ctx.outputs[1] = out
    end
    local selfStrides = StrideMod.Contiguous(selfT.shape)
    local maskStrides = StrideMod.Contiguous(mask.shape)
    local startIdx, endIdx = range(selfT.numel, ctx)
    local sType = selfT.dtype
    assert(mask.numel == selfT.numel, string.format("masked_fill: mask must have the same element count as input (%d vs %d); masks are read positionally, broadcasting is not supported", mask.numel, selfT.numel))
    if mask.dtype == BoolDType and out.dtype == sType and shapesEqual(selfT.shape, out.shape) and selfT.numel == mask.numel and StrideMod.IsContiguous(selfT.shape, selfT.strides) and StrideMod.IsContiguous(mask.shape, mask.strides) and StrideMod.IsContiguous(out.shape, out.strides) then
    local bsS = DTypeDescriptor.ByteSize(sType)
    local readS = if sType == F32DType then rawReadF32 else Access.NumberReader(sType)
    local writeO = if sType == F32DType then rawWriteF32 else Codec.Get(sType).Write
    if endIdx > startIdx then
    walkMaskedFill(selfT._storageHandle.storage, selfT.offset + startIdx * bsS, bsS, readS, mask._storageHandle.storage, mask.offset + startIdx, rawReadU8, out._storageHandle.storage, startIdx * bsS, bsS, writeO, endIdx - startIdx, value)
    end
    return
    end
    for li = startIdx, endIdx - 1 do
        local sc = decode(li, selfT.shape, selfStrides)
        local mc = decode(li, mask.shape, maskStrides)
        local mv = mask:get(oneBased(mc))
        local v = if mv ~= 0 then value else selfT:get(oneBased(sc))
        out:set_(oneBased(sc), v)
    end
end
Registry.Register(maskedFillKernel)

local indexSelectKernel = generic("index_select", 2)
indexSelectKernel.execute = function(_, ctx: KernelContext)
    local selfT = ctx.inputs[1] :: Types.Tensor
    local indices = ctx.inputs[2] :: Types.Tensor
    local dimRaw = ctx.execution.dim
    assert(dimRaw ~= nil, "index_select needs dim in context")
    local dim: number = dimRaw :: number
    local out = ctx.outputs[1] :: Types.Tensor
    if not out then
        local def = OperationMod.Get("index_select")
        assert(def ~= nil, "index_select op not registered")
        out = Tensor.new(def.inferShape(ctx.inputs, ctx.execution), {dtype = selfT.dtype})
        ctx.outputs[1] = out
    end
    local outStrides = StrideMod.Contiguous(out.shape)
    local startIdx, endIdx = range(out.numel, ctx)
    for li = startIdx, endIdx - 1 do
        local oc = decode(li, out.shape, outStrides)
        local pos = asIndex(indices:get({oc[dim] + 1}))
        -- 697: the same message shape as gather (695), so one failure reads one way whichever kernel raised it.
        assert(
            pos >= 1 and pos <= selfT.shape[dim],
            string.format(
                "index_select: index %s out of range for dim %d (valid 1..%d)",
                tostring(pos),
                dim,
                selfT.shape[dim]
            )
        )
        local sc = table.clone(oc)
        sc[dim] = pos - 1
        out:set_(oneBased(oc), selfT:get(oneBased(sc)))
    end
end
Registry.Register(indexSelectKernel)

local gatherKernel = generic("gather", 2)
gatherKernel.execute = function(_, ctx: KernelContext)
    local selfT = ctx.inputs[1] :: Types.Tensor
    local index = ctx.inputs[2] :: Types.Tensor
    local dimRaw = ctx.execution.dim
    assert(dimRaw ~= nil, "gather needs dim in context")
    local dim: number = dimRaw :: number
    local out = ctx.outputs[1] :: Types.Tensor
    if not out then
        out = Tensor.new(index.shape, {dtype = selfT.dtype})
        ctx.outputs[1] = out
    end
    local outStrides = StrideMod.Contiguous(out.shape)
    local startIdx, endIdx = range(out.numel, ctx)
    for li = startIdx, endIdx - 1 do
        local oc = decode(li, out.shape, outStrides)
        local raw = asIndex(index:get(oneBased(oc)))
        local pos = math.floor(raw)
        -- 695: name the axis, the offending value and the legal range, so the caller does not have to
        -- re-derive which dim was bad from a bare "index out of range".
        assert(
            pos >= 1 and pos <= selfT.shape[dim],
            string.format(
                "gather: index %s out of range for dim %d (valid 1..%d)",
                tostring(raw),
                dim,
                selfT.shape[dim]
            )
        )
        local sc = table.clone(oc)
        sc[dim] = pos - 1
        out:set_(oneBased(oc), selfT:get(oneBased(sc)))
    end
end
Registry.Register(gatherKernel)

local iscloseKernel = generic("isclose", 2)
iscloseKernel.execute = function(_, ctx: KernelContext)
    local a = ctx.inputs[1] :: Types.Tensor
    local b = ctx.inputs[2] :: Types.Tensor
    local ex: Types.ExecutionContext = ctx.execution
    local rtol = ex.rtol or 1e-05
    local atol = ex.atol or 1e-08
    local out = ctx.outputs[1] :: Types.Tensor
    if not out then
        local def = OperationMod.Get("isclose")
        assert(def ~= nil, "isclose op not registered")
        out = Tensor.new(def.inferShape(ctx.inputs, ctx.execution), {dtype = Enums.DType.Bool})
        ctx.outputs[1] = out
    end
    local outStrides = StrideMod.Contiguous(out.shape)
    local startIdx, endIdx = range(out.numel, ctx)
    for li = startIdx, endIdx - 1 do
        local oc = decode(li, out.shape, outStrides)
        local av = a:get(mapCoords(oc, a.shape))
        local bv = b:get(mapCoords(oc, b.shape))
        local ok = math.abs(av - bv) <= atol + rtol * math.abs(bv)
        out:set_(oneBased(oc), if ok then 1 else 0)
    end
end
Registry.Register(iscloseKernel)

local function makeArgKernel(opName: string, findMax: boolean): Kernel
    local k = generic(opName, 1)
    k.execute = function(_, ctx: KernelContext)
        local selfT = ctx.inputs[1] :: Types.Tensor
        local ex: Types.ExecutionContext = ctx.execution
        local dim = ex.dim
        local keepdim = ex.keepdim
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            local outShape: {number}
            if dim == nil then
                -- Task 174fm: full reduction over every axis is a 0D scalar.
                outShape = {}
            elseif keepdim then
                outShape = table.clone(selfT.shape)
                outShape[dim] = 1
            else
                outShape = {}
                for i = 1, #selfT.shape do
                    if i ~= dim then table.insert(outShape, selfT.shape[i]) end
                end
            end
            out = Tensor.new(outShape, {dtype = Enums.DType.Int64})
            ctx.outputs[1] = out
        end
        local outStrides = StrideMod.Contiguous(out.shape)
        local startIdx, endIdx = range(out.numel, ctx)
        -- Fast path: contiguous f32 reduced over the last dim. The tensor is then a
        -- sequence of contiguous rows, so one forward span cursor serves every row;
        -- the generic loop below rebuilds and :get()s a coordinate table per element.
        if dim ~= nil and startIdx == 0 and endIdx == out.numel
            and dim == #selfT.shape and selfT.dtype == F32DType
            and StrideMod.IsContiguous(selfT.shape, selfT.strides) then
            local dimSize = selfT.shape[dim]
            local bs = 4
            local spans = selfT._storageHandle.storage:GetSpans(selfT.offset, selfT.numel * bs)
            local si = 1
            local sBuf, sOff, sRem = spans[1].buffer, spans[1].offset, spans[1].length
            local read = rawReadF32
            local idx = {1}
            for r = 0, out.numel - 1 do
                local bestVal = 0
                local bestPos = 1
                for p = 0, dimSize - 1 do
                    while sRem < bs do
                        si += 1
                        local sp = spans[si]
                        sBuf, sOff, sRem = sp.buffer, sp.offset, sp.length
                    end
                    local v = read(sBuf, sOff)
                    if p == 0 then
                        bestVal = v
                    elseif (findMax and v > bestVal) or ((not findMax) and v < bestVal) then
                        bestVal = v
                        bestPos = p + 1
                    end
                    sOff += bs
                    sRem -= bs
                end
                if keepdim or #out.shape == 0 then
                    out:set_(oneBased(decode(r, out.shape, outStrides)), bestPos)
                else
                    idx[1] = r + 1
                    out:set_(idx, bestPos)
                end
            end
            return
        end
        for li = startIdx, endIdx - 1 do
            local oc = decode(li, out.shape, outStrides)
            if dim == nil then
                local selfStrides = StrideMod.Contiguous(selfT.shape)
                local first = decode(0, selfT.shape, selfStrides)
                local bestVal = selfT:get(oneBased(first))
                local bestIdx = 1
                for sj = 1, selfT.numel - 1 do
                    local sc = decode(sj, selfT.shape, selfStrides)
                    local v = selfT:get(oneBased(sc))
                    if (findMax and v > bestVal) or ((not findMax) and v < bestVal) then
                        bestVal = v
                        bestIdx = sj + 1
                    end
                end
                out:set_(oneBased(oc), bestIdx)
            else
                local dimSize = selfT.shape[dim]
                local function selfCoords0(pos: number): {number}
                    local sc: {number} = table.create(#selfT.shape, 0)
                    if keepdim then
                        for kk = 1, #selfT.shape do sc[kk] = oc[kk] end
                        sc[dim] = pos - 1
                    else
                        for kk = 1, #selfT.shape do
                            if kk < dim then sc[kk] = oc[kk]
                            elseif kk == dim then sc[kk] = pos - 1
                            else sc[kk] = oc[kk - 1] end
                        end
                    end
                    return sc
                end
                local bestVal = selfT:get(oneBased(selfCoords0(1)))
                local bestPos = 1
                for p = 2, dimSize do
                    local v = selfT:get(oneBased(selfCoords0(p)))
                    if (findMax and v > bestVal) or ((not findMax) and v < bestVal) then
                        bestVal = v
                        bestPos = p
                    end
                end
                out:set_(oneBased(oc), bestPos)
            end
        end
    end
    return k
end
Registry.Register(makeArgKernel("argmax", true))
Registry.Register(makeArgKernel("argmin", false))

local maskedSelectKernel = generic("masked_select", 2)
maskedSelectKernel.execute = function(_, ctx: KernelContext)
    local selfT = ctx.inputs[1] :: Types.Tensor
    local mask = ctx.inputs[2] :: Types.Tensor
    assert(mask.numel == selfT.numel, string.format("masked_select: mask must have the same element count as input (%d vs %d); masks are read positionally, broadcasting is not supported", mask.numel, selfT.numel))
    -- Task 269: contiguous Float32 fast path. The original loop pays a coordinate
    -- decode plus a get() and a set_() per element; here the mask is read through
    -- buffer spans, and selected values are written straight into the output spans.
    -- Order and the positional (element-count) mask rule are unchanged. Anything
    -- non-contiguous, non-f32, or __lewaTorchMaskedSelectSlow takes the original loop.
    local n = selfT.numel
    local fast = rawget(_G, "__lewaTorchMaskedSelectSlow") ~= true
        and rawget(_G, "__LewaTorchCaptureBuilder") == nil
        and n >= 1
        and tostring(selfT.dtype):find("Float32", 1, true) ~= nil
        and tostring(mask.dtype):find("Float32", 1, true) ~= nil
        and StrideMod.IsContiguous(selfT.shape, selfT.strides)
        and StrideMod.IsContiguous(mask.shape, mask.strides)
    if fast then
        rawset(_G, "__lewaTorchMaskedSelectFast", (rawget(_G, "__lewaTorchMaskedSelectFast") or 0) + 1)
        local function makeReader(t: Types.Tensor)
            local spans = t._storageHandle.storage:GetSpans(t.offset, n * 4)
            if spans == nil or #spans == 0 then
                return nil
            end
            local si = 1
            local buf, off, rem = spans[1].buffer, spans[1].offset, spans[1].length
            return function(): number?
                if rem < 4 then
                    si += 1
                    local s = spans[si]
                    if s == nil then
                        return nil
                    end
                    buf, off, rem = s.buffer, s.offset, s.length
                end
                local v = buffer.readf32(buf, off)
                off += 4
                rem -= 4
                return v
            end
        end
        local readMask = makeReader(mask)
        if readMask ~= nil then
            local count = 0
            for _ = 1, n do
                local mv = readMask()
                if mv ~= nil and mv ~= 0 then
                    count += 1
                end
            end
            local out = Tensor.new({count}, {dtype = selfT.dtype})
            if count == 0 then
                ctx.outputs[1] = out
                return
            end
            local readMask2 = makeReader(mask)
            local readSelf = makeReader(selfT)
            local wsp = out._storageHandle.storage:GetSpans(out.offset, count * 4)
            local wi = 1
            local wbuf, woff, wrem = wsp[1].buffer, wsp[1].offset, wsp[1].length
            local wrote = 0
            for _ = 1, n do
                local mv = readMask2 and readMask2()
                local sv = readSelf and readSelf()
                if mv ~= nil and mv ~= 0 and sv ~= nil then
                    if wrem < 4 then
                        wi += 1
                        local s = wsp[wi]
                        if s ~= nil then
                            wbuf, woff, wrem = s.buffer, s.offset, s.length
                        end
                    end
                    buffer.writef32(wbuf, woff, sv)
                    woff += 4
                    wrem -= 4
                    wrote += 1
                end
            end
            if wrote == count then
                ctx.outputs[1] = out
                return
            end
        end
    end
    -- Data-dependent output: always scan the full input so every
    -- parallel partition converges on the same exact result.
    -- Task 278: the slow side used to allocate a coords + index table per
    -- element per side and a fresh `vals` table per call, so its samples swung
    -- up to 67 % on GC. Scratch tables are reused: the module-level
    -- `maskedSelectVals` (cleared at entry and exit), per-call coordinate and
    -- index buffers written in place, and one reused output index table.
    local selfStrides = StrideMod.Contiguous(selfT.shape)
    local maskStrides = StrideMod.Contiguous(mask.shape)
    local maskNd = #mask.shape
    local selfNd = #selfT.shape
    local mc = table.create(maskNd, 0)
    local mi = table.create(maskNd, 1)
    local sc = table.create(selfNd, 0)
    local si = table.create(selfNd, 1)
    local pos = { 1 }
    local vals = maskedSelectVals
    table.clear(vals)
    local nSelf = selfT.numel
    for li = 0, nSelf - 1 do
        local r = li
        for d = 1, maskNd do
            local st = maskStrides[d]
            local c = math.floor(r / st)
            r -= c * st
            mc[d] = c
        end
        for d = 1, maskNd do
            mi[d] = mc[d] + 1
        end
        if mask:get(mi) ~= 0 then
            r = li
            for d = 1, selfNd do
                local st = selfStrides[d]
                local c = math.floor(r / st)
                r -= c * st
                sc[d] = c
            end
            for d = 1, selfNd do
                si[d] = sc[d] + 1
            end
            table.insert(vals, selfT:get(si))
        end
    end
    local out = Tensor.new({ #vals }, { dtype = selfT.dtype })
    for i = 1, #vals do
        pos[1] = i
        out:set_(pos, vals[i])
    end
    table.clear(vals)
    ctx.outputs[1] = out
end
Registry.Register(maskedSelectKernel)
local scatterKernel = generic("scatter", 3)
scatterKernel.execute = function(_, ctx: KernelContext)
    local selfT = ctx.inputs[1] :: Types.Tensor
    local index = ctx.inputs[2] :: Types.Tensor
    local src = ctx.inputs[3] :: Types.Tensor
    local dimRaw = ctx.execution.dim
    assert(dimRaw ~= nil, "scatter needs dim in context")
    local dim: number = dimRaw :: number
    local out = ctx.outputs[1] :: Types.Tensor
    assert(out ~= nil, "scatter needs preallocated output")
    assert(src.numel == index.numel, "scatter v1: src must have same numel as index")
    local indexStrides = StrideMod.Contiguous(index.shape)
    local srcStrides = StrideMod.Contiguous(src.shape)
    local s, e = 0, index.numel
    if ctx.workRange then s = ctx.workRange[1]; e = ctx.workRange[2] end
    for li = s, e - 1 do
        local ic = decode(li, index.shape, indexStrides)
        local pos = asIndex(index:get(oneBased(ic)))
        assert(pos >= 1 and pos <= selfT.shape[dim], "scatter: index out of range")
        local sc = table.clone(ic)
        sc[dim] = pos - 1
        local vc = decode(li, src.shape, srcStrides)
        out:set_(oneBased(sc), src:get(oneBased(vc)))
    end
end
Registry.Register(scatterKernel)
return {}
