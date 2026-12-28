--!native
--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Kernels.Reduction (sum/mean/max/min/prod)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local Registry = require(script.Parent.Registry)
local Enums = Types.Enums
type Kernel = Types.Kernel
type KernelContext = Types.KernelContext
local ShapeMod = require(script.Parent.Parent.Core.Tensor.Shape)
local StrideMod = require(script.Parent.Parent.Core.Tensor.Stride)
local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
-- Fast reduction paths (see Kernels.Elementwise walkers for rationale).
local F32DType = Enums.DType.Float32
local rawReadF32 = buffer.readf32
local rawWriteF32 = buffer.writef32
local Access = require(script.Parent.Parent.Core.Storage.Access)
local Codec = require(script.Parent.Parent.Core.DType.Codec)
local IndexMod = require(script.Parent.Parent.Core.Tensor.Index)
-- Cached-span scalar reader: one GetSpans for the whole range, then cursor hops.
-- Falls back to Access.Read when numel == 0 (matches generic behavior exactly).
local function makeSpanReader(stor: Types.Storage, base: number, totalBytes: number, dtype: Types.DType, numel: number): (number) -> number
local read = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
local sp: {Types.StorageSpan}? = nil
local si = 1
local curBuf, curS, curE, curOff = nil, base, base, 0
return function(addr: number): number
if sp == nil then
if numel == 0 then return Access.ReadNumber(stor, dtype, addr) end
sp = stor:GetSpans(base, totalBytes)
local s0 = (sp :: {Types.StorageSpan})[1]
si = 1
curBuf, curS, curE, curOff = s0.buffer, base, base + s0.length, s0.offset
end
if addr < (curS :: number) or addr >= (curE :: number) then
si = 1
local s0 = (sp :: {Types.StorageSpan})[1]
curBuf, curS, curE, curOff = s0.buffer, base, base + s0.length, s0.offset
while addr >= (curE :: number) do
si += 1
local ssp = (sp :: {Types.StorageSpan})[si]
curBuf = ssp.buffer
local prevE = curE
curS = prevE
curE = (prevE :: number) + ssp.length
curOff = ssp.offset
end
end
return read(curBuf, (curOff :: number) + (addr - (curS :: number)))
end
end

local function makeReductionKernel(name: string, init: number, combine: (number, number) -> number, finalize: ((number, number) -> number)?, outDtype): Kernel
    local k: Kernel = {
        name=name,
        kind=Enums.KernelKind.Generic,
        signature={operation=name, dtype=nil, device=Enums.Device.CPU, inputCount=1, outputCount=1, kind=Enums.KernelKind.Generic},
        canExecute=function() return true end,
        execute=function(_, ctx: KernelContext)
            local inp = ctx.inputs[1] :: Types.Tensor
            local out = ctx.outputs[1] :: Types.Tensor
            local dim = ctx.execution.dim
            local keepdim = ctx.execution.keepdim
            local writeDtype = if outDtype ~= nil then outDtype else inp.dtype
            if not out then
                if dim then
                    local inShape = inp.shape
                    local outShape: {number} = {}
                    if keepdim then
                        outShape = table.clone(inShape)
                        outShape[dim] = 1
                    else
                        for i=1,#inShape do if i ~= dim then table.insert(outShape, inShape[i]) end end
                    end
                    out = Tensor.new(outShape, {dtype=writeDtype})
                else
                    local scalarShape: {number} = {}
                    out = Tensor.new(scalarShape, {dtype=writeDtype})
                end
                ctx.outputs[1]=out
            end
            local dtype = inp.dtype
            -- Task 174gw audit: averaging an integer tensor through the integer codec would
            -- truncate silently (10 / 4 -> 2); refuse with a named error instead.
            if name == "mean" and not DTypeDescriptor.IsFloating(dtype) then
                error("mean: dtype " .. tostring(dtype) .. " is not floating point; cast to Float32 or Float64 first")
            end
            local byteSize = DTypeDescriptor.ByteSize(dtype)
            local writeByteSize = DTypeDescriptor.ByteSize(writeDtype)
            if not dim then
                local total = init
                local n = inp.numel
                if StrideMod.IsContiguous(inp.shape, inp.strides) and n > 0 then
                local storF = inp._storageHandle.storage
                local spF = storF:GetSpans(inp.offset, n * byteSize)
                local fi = 1
                local fBuf, fOff, fRem = spF[1].buffer, spF[1].offset, spF[1].length
                local fDone = 0
                if dtype == F32DType and (name == "sum" or name == "mean") then
                while fDone < n do
                if fDone % 1048576 == 0 and fDone > 0 and coroutine.isyieldable() then task.wait() end
                local fm = fRem // byteSize
                assert(fm >= 1, "reduction fast path: span holds no whole element")
                for q=1,fm do total += rawReadF32(fBuf, fOff) fOff += byteSize end
                fDone += fm
                fRem -= fm * byteSize
                if fDone < n and fRem == 0 then fi += 1 local ssp = spF[fi] fBuf, fOff, fRem = ssp.buffer, ssp.offset, ssp.length end
                end
                else
                local readF = Access.NumberReader(dtype)
                while fDone < n do
                local fm = fRem // byteSize
                assert(fm >= 1, "reduction fast path: span holds no whole element")
                for q=1,fm do total = combine(total, readF(fBuf, fOff)) fOff += byteSize end
                fDone += fm
                fRem -= fm * byteSize
                if fDone < n and fRem == 0 then fi += 1 local ssp = spF[fi] fBuf, fOff, fRem = ssp.buffer, ssp.offset, ssp.length end
                end
                end
                else
                for li=0,n-1 do
                    local off = IndexMod.LinearToOffset(inp, li)
                    local v = Access.ReadNumber(inp._storageHandle.storage, dtype, inp.offset + off*byteSize)
                    total = combine(total, v)
                end
                end
                if finalize then total = finalize(total, n) end
                local spans = out._storageHandle.storage:GetSpans(0, writeByteSize)
                Codec.Write(writeDtype, spans[1].buffer, spans[1].offset, total)
            else
                local inShape = inp.shape
                local outShape = out.shape
                local inStrides = inp.strides
                local outStrides = StrideMod.Contiguous(outShape)
                local dimSize = inShape[dim]
                local stepBytes = inStrides[dim] * byteSize
                -- Task 174dm: contiguous f32 sum/mean over one dim is the backward bias
                -- gradient shape (16x128 sum(1,true), four calls per attention backward).
                -- The generic dim loop reads through a closure and GetSpans per output
                -- element; sum straight through two storage spans when both fit one span.
                if (name == "sum" or name == "mean") and dtype == F32DType and writeDtype == F32DType
                    and rawget(_G, "__lewaTorchReductionDimSlow") ~= true
                    and dimSize > 0 and StrideMod.IsContiguous(inShape, inStrides)
                    and StrideMod.IsContiguous(outShape, outStrides) then
                    local inner = 1
                    for d = dim + 1, #inShape do inner *= inShape[d] end
                    local outer = 1
                    for d = 1, dim - 1 do outer *= inShape[d] end
                    if out.numel == inner * outer then
                        local inSpans = inp._storageHandle.storage:GetSpans(inp.offset, inp.numel * 4)
                        local outSpans = out._storageHandle.storage:GetSpans(out.offset, out.numel * 4)
                        if #inSpans == 1 and inSpans[1].length == inp.numel * 4
                            and #outSpans == 1 and outSpans[1].length == out.numel * 4 then
                            rawset(_G, "__lewaTorchReductionDimFast", (rawget(_G, "__lewaTorchReductionDimFast") or 0) + 1)
                            local inBuf, inOff = inSpans[1].buffer, inSpans[1].offset
                            local outBuf, outOff = outSpans[1].buffer, outSpans[1].offset
                            local stepIn = inner * 4
                            local outLi = 0
                            for o = 0, outer - 1 do
                                local base = inOff + o * dimSize * inner * 4
                                for j = 0, inner - 1 do
                                    if outLi % 1048576 == 0 and outLi > 0 and coroutine.isyieldable() then task.wait() end
                                    local acc = 0
                                    local idx = base + j * 4
                                    for k = 0, dimSize - 1 do
                                        acc += rawReadF32(inBuf, idx)
                                        idx += stepIn
                                    end
                                    if name == "mean" then acc = acc / dimSize end
                                    rawWriteF32(outBuf, outOff + outLi * 4, acc)
                                    outLi += 1
                                end
                            end
                            return
                        end
                    end
                end
                local storR = inp._storageHandle.storage
                -- Footprint, not numel: strided views address bytes beyond
                -- offset + numel * byteSize, so size the span window to cover them.
                local totalRBytes = byteSize
                for fd = 1, #inShape do
                    totalRBytes += (inShape[fd] - 1) * math.abs(inStrides[fd]) * byteSize
                end
                local readR = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
                local spR: typeof(storR:GetSpans(0, 1))? = nil
                local siR = 1
                local curBufR, curSR, curER, curOffR = nil, 0, -1, 0
                local function readAt(addr: number): number
                if spR == nil then
                if inp.numel == 0 then return Access.ReadNumber(storR, dtype, addr) end
                spR = storR:GetSpans(inp.offset, totalRBytes)
                local s0 = (spR :: {Types.StorageSpan})[1]
                curBufR, curSR, curER, curOffR = s0.buffer, inp.offset, inp.offset + s0.length, s0.offset
                end
                if addr < (curSR :: number) or addr >= (curER :: number) then
                siR = 1
                local s0 = (spR :: {Types.StorageSpan})[1]
                curBufR, curSR, curER, curOffR = s0.buffer, inp.offset, inp.offset + s0.length, s0.offset
                while addr >= (curER :: number) do
                siR += 1
                local ssp = (spR :: {Types.StorageSpan})[siR]
                curBufR = ssp.buffer
                curSR = curER
                curER = (curER :: number) + ssp.length
                curOffR = ssp.offset
                end
                end
                return readR(curBufR, (curOffR :: number) + (addr - (curSR :: number)))
                end
                for outLi=0,out.numel-1 do
                if outLi % 1048576 == 0 and outLi > 0 and coroutine.isyieldable() then task.wait() end
                    local outRem = outLi
                    local outCoords: {number} = {}
                    for d=1,#outShape do
                        local c = math.floor(outRem / outStrides[d])
                        outRem -= c * outStrides[d]
                        outCoords[d] = c
                    end
                    local inBase = 0
                    for d=1,#inShape do
                        if d ~= dim then
                        local outD = if keepdim then d else if d < dim then d else d-1
                        inBase += outCoords[outD] * inStrides[d]
                        end
                    end
                    local total = init
                    local startByte = inp.offset + inBase * byteSize
                    for k=0,dimSize-1 do
                        total = combine(total, readAt(startByte + k * stepBytes))
                    end
                    if finalize then total = finalize(total, dimSize) end
                    local outByte = outLi * writeByteSize
                    local spans = out._storageHandle.storage:GetSpans(outByte, writeByteSize)
                    Codec.Write(writeDtype, spans[1].buffer, spans[1].offset, total)
                end
            end
        end,
    }
    return k
end

Registry.Register(makeReductionKernel("sum", 0, function(a,b) return a+b end))
Registry.Register(makeReductionKernel("mean", 0, function(a,b) return a+b end, function(s,n) return s/n end))
Registry.Register(makeReductionKernel("max", -math.huge, function(a,b) return if b>a then b else a end))
Registry.Register(makeReductionKernel("min", math.huge, function(a,b) return if b<a then b else a end))
Registry.Register(makeReductionKernel("prod", 1, function(a,b) return a*b end))
local BoolDType = Enums.DType.Bool
Registry.Register(makeReductionKernel("all", 1, function(a,b) return if a ~= 0 and b ~= 0 then 1 else 0 end, nil, BoolDType))
Registry.Register(makeReductionKernel("any", 0, function(a,b) return if a ~= 0 or b ~= 0 then 1 else 0 end, nil, BoolDType))

local cumsumKernel: Kernel = {
    name="cumsum",
    kind=Enums.KernelKind.Generic,
    signature={operation="cumsum", dtype=nil, device=Enums.Device.CPU, inputCount=1, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local inp = ctx.inputs[1] :: Types.Tensor
        local dim = ctx.execution.dim
        assert(dim ~= nil and dim >= 1 and dim <= inp.ndim, "cumsum needs dim in context")
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new(inp.shape, {dtype=inp.dtype})
            ctx.outputs[1]=out
        end
        local inStrides = StrideMod.Contiguous(inp.shape)
        local outStrides = StrideMod.Contiguous(out.shape)
        local dimSize = inp.shape[dim]
        local s, e = 0, out.numel
        if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
        if ctx.workRange == nil and dimSize > 0 then
        local byteSizeC = DTypeDescriptor.ByteSize(inp.dtype)
        local numelC = out.numel
        local fiberCount = numelC // dimSize
        local contigC = StrideMod.Contiguous(inp.shape)
        local inStepC = inp.strides[dim]
        local outStepC = contigC[dim]
        local readC = makeSpanReader(inp._storageHandle.storage, inp.offset, numelC * byteSizeC, inp.dtype, numelC)
        local outStorC = out._storageHandle.storage
        for f=0,fiberCount-1 do
        if f % 1048576 == 0 and f > 0 and coroutine.isyieldable() then task.wait() end
        local remF = f
        local inBase = 0
        local outBase = 0
        for d=#inp.shape,1,-1 do
        if d ~= dim then
        local sz = inp.shape[d]
        local c = remF % sz
        remF = (remF - c) // sz
        inBase += c * inp.strides[d]
        outBase += c * contigC[d]
        end
        end
        local totalC = 0
        for k=0,dimSize-1 do
        totalC += readC(inp.offset + (inBase + k * inStepC) * byteSizeC)
        local outByte = (outBase + k * outStepC) * byteSizeC
        local spansC = outStorC:GetSpans(outByte, byteSizeC)
        Codec.Write(out.dtype, spansC[1].buffer, spansC[1].offset, totalC)
        end
        end
        return
        end
        for outLi=s,e-1 do
        if outLi % 1048576 == 0 and outLi > s and coroutine.isyieldable() then task.wait() end
            local rem = outLi
            local coords: {number} = table.create(#inp.shape, 0)
            for d=1,#inp.shape do
                local c = math.floor(rem / outStrides[d])
                rem -= c * outStrides[d]
                coords[d] = c
            end
            local total = 0
            for k=0,coords[dim] do
                local ic = table.clone(coords)
                ic[dim] = k
                local inOff = 0
                for d=1,#inp.shape do inOff += ic[d] * inp.strides[d] end
                total += Access.ReadNumber(inp._storageHandle.storage, inp.dtype, inp.offset + inOff*DTypeDescriptor.ByteSize(inp.dtype))
            end
            local outByte = outLi * DTypeDescriptor.ByteSize(out.dtype)
            local spans = out._storageHandle.storage:GetSpans(outByte, DTypeDescriptor.ByteSize(out.dtype))
            Codec.Write(out.dtype, spans[1].buffer, spans[1].offset, total)
        end
    end,
}
Registry.Register(cumsumKernel)

local cumprodKernel: Kernel = {
    name="cumprod",
    kind=Enums.KernelKind.Generic,
    signature={operation="cumprod", dtype=nil, device=Enums.Device.CPU, inputCount=1, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local inp = ctx.inputs[1] :: Types.Tensor
        local dim = ctx.execution.dim
        assert(dim ~= nil and dim >= 1 and dim <= inp.ndim, "cumprod needs dim in context")
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
        out = Tensor.new(inp.shape, {dtype=inp.dtype})
        ctx.outputs[1]=out
        end
        local inStrides = StrideMod.Contiguous(inp.shape)
        local outStrides = StrideMod.Contiguous(out.shape)
        local dimSize = inp.shape[dim]
        local s, e = 0, out.numel
        if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
        if ctx.workRange == nil and dimSize > 0 then
        local byteSizeC = DTypeDescriptor.ByteSize(inp.dtype)
        local numelC = out.numel
        local fiberCount = numelC // dimSize
        local contigC = StrideMod.Contiguous(inp.shape)
        local inStepC = inp.strides[dim]
        local outStepC = contigC[dim]
        local readC = makeSpanReader(inp._storageHandle.storage, inp.offset, numelC * byteSizeC, inp.dtype, numelC)
        local outStorC = out._storageHandle.storage
        for f=0,fiberCount-1 do
        local remF = f
        local inBase = 0
        local outBase = 0
        for d=#inp.shape,1,-1 do
        if d ~= dim then
        local sz = inp.shape[d]
        local c = remF % sz
        remF = (remF - c) // sz
        inBase += c * inp.strides[d]
        outBase += c * contigC[d]
        end
        end
        local totalC = 1
        for k=0,dimSize-1 do
        totalC *= readC(inp.offset + (inBase + k * inStepC) * byteSizeC)
        local outByte = (outBase + k * outStepC) * byteSizeC
        local spansC = outStorC:GetSpans(outByte, byteSizeC)
        Codec.Write(out.dtype, spansC[1].buffer, spansC[1].offset, totalC)
        end
        end
        return
        end
        for outLi=s,e-1 do
        if outLi % 1048576 == 0 and outLi > s and coroutine.isyieldable() then task.wait() end
        local rem = outLi
        local coords: {number} = table.create(#inp.shape, 0)
        for d=1,#inp.shape do
        local c = math.floor(rem / outStrides[d])
        rem -= c * outStrides[d]
        coords[d] = c
        end
        local total = 1
        for k=0,coords[dim] do
        local ic = table.clone(coords)
        ic[dim] = k
        local inOff = 0
        for d=1,#inp.shape do inOff += ic[d] * inp.strides[d] end
        total *= Access.ReadNumber(inp._storageHandle.storage, inp.dtype, inp.offset + inOff*DTypeDescriptor.ByteSize(inp.dtype))
        end
        local outByte = outLi * DTypeDescriptor.ByteSize(out.dtype)
        local spans = out._storageHandle.storage:GetSpans(outByte, DTypeDescriptor.ByteSize(out.dtype))
        Codec.Write(out.dtype, spans[1].buffer, spans[1].offset, total)
        end
        end,
}
Registry.Register(cumprodKernel)

return {}
