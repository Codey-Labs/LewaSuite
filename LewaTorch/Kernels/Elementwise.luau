--!native
--!strict
--!optimize 2
local Types = require(script.Parent.Parent.Types)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local Registry = require(script.Parent.Registry)
local Enums = Types.Enums
type Kernel = Types.Kernel
type KernelContext = Types.KernelContext
local ShapeMod = require(script.Parent.Parent.Core.Tensor.Shape)
local StrideMod = require(script.Parent.Parent.Core.Tensor.Stride)
local Codec = require(script.Parent.Parent.Core.DType.Codec)
local Promote = require(script.Parent.Parent.Core.DType.Promote)
local Access = require(script.Parent.Parent.Core.Storage.Access)
local Broadcast = require(script.Parent.Parent.Execution.Broadcast)
local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
-- Fast contiguous paths: single GetSpans per tensor + chunk-cursor walk.
-- Generic loops call GetSpans + Codec dispatch PER ELEMENT; these hoist both.
-- Semantics identical: same addresses, same values, same workRange support.
local F32DType = Enums.DType.Float32
local F64DType = Enums.DType.Float64
local rawReadF32 = buffer.readf32
local rawWriteF32 = buffer.writef32
local rawReadF64 = buffer.readf64
local rawWriteF64 = buffer.writef64
-- Task 145: an operand that is a [.., N] broadcast of one shared N-vector
-- (an expand() view: trailing stride 1, every other stride 0) holds only N
-- real elements, so a span request sized by numel would overrun its storage.
local function isRowTiled(t, n: number): boolean
    local nd = #t.shape
    if nd == 0 or t.shape[nd] ~= n then return false end
    local st = t.strides
    if st[nd] ~= 1 then return false end
    for d = 1, nd - 1 do
        if st[d] ~= 0 then return false end
    end
    return true
end
-- A trailing vector broadcasts to [.., N] only when every leading dimension is 1
-- (shape [N], [1,N], [1,1,N], ...). A column like [B,1] has numel == N too but
-- broadcasts along rows, not as a shared N-vector.
local function isTrailingVector(t, n: number): boolean
    local nd = #t.shape
    if nd == 0 or t.shape[nd] ~= n then return false end
    for d = 1, nd - 1 do
        if t.shape[d] ~= 1 then return false end
    end
    return StrideMod.IsContiguous(t.shape, t.strides)
end
-- Task 123: an operand that broadcasts to outShape and holds one scalar per row,
-- read once into an R-entry array. Covers a raw [B,1] column, a [C,1,1] channel
-- bias for [B,C,H,W], and an already-expanded row view (last stride 0).
local function isRowScalarBroadcast(t, outShape: Types.Shape, n: number): boolean
    local nd = #outShape
    local od = #t.shape
    if od < 1 or od > nd then return false end
    if t.numel == 0 then return false end
    local shift = nd - od
    for k = 1, od do
        local dim = t.shape[k]
        local target = outShape[k + shift]
        if dim ~= 1 and dim ~= target then return false end
    end
    local lastSize = t.shape[od]
    if lastSize == 1 then return true end
    return lastSize == n and t.strides[od] == 0
end

local function shapesEqual(sa: Types.Shape, sb: Types.Shape): boolean
if #sa ~= #sb then return false end
for d = 1, #sa do if sa[d] ~= sb[d] then return false end end
return true
end
local function walkBinary(storA, baseA: number, bsA: number, readA: (buffer, number) -> number, storB, baseB: number, bsB: number, readB: (buffer, number) -> number, storO, baseO: number, bsO: number, writeO: (buffer, number, number) -> (), count: number, fwd: (number, number) -> number)
if count <= 0 then return end
local spA = storA:GetSpans(baseA, count * bsA)
local spB = storB:GetSpans(baseB, count * bsB)
local spO = storO:GetSpans(baseO, count * bsO)
local ia, ib, io = 1, 1, 1
local bufA, offA, remA = spA[1].buffer, spA[1].offset, spA[1].length
local bufB, offB, remB = spB[1].buffer, spB[1].offset, spB[1].length
local bufO, offO, remO = spO[1].buffer, spO[1].offset, spO[1].length
local done = 0
while done < count do
if done % 1048576 == 0 and done > 0 and coroutine.isyieldable() then task.wait() end
local m = math.min(remA // bsA, remB // bsB, remO // bsO)
assert(m >= 1, "elementwise fast path: span holds no whole element")
for k = 1, m do
writeO(bufO, offO, fwd(readA(bufA, offA), readB(bufB, offB)))
offA += bsA
offB += bsB
offO += bsO
end
done += m
remA -= m * bsA
remB -= m * bsB
remO -= m * bsO
if done < count then
if remA == 0 then ia += 1 local sp = spA[ia] bufA, offA, remA = sp.buffer, sp.offset, sp.length end
if remB == 0 then ib += 1 local sp = spB[ib] bufB, offB, remB = sp.buffer, sp.offset, sp.length end
if remO == 0 then io += 1 local sp = spO[io] bufO, offO, remO = sp.buffer, sp.offset, sp.length end
end
end
end
-- Task 659: specialised f32 binary walk. The generic walkBinary calls three
-- closures per element (readA, readB, writeO) plus fwd. These four ops are
-- dispatched once per span chunk with direct buffer.readf32/writef32 loops.
-- __lewaTorchBinaryF32Slow=true forces the generic walkBinary for parity.
local binaryFastOps = { add = true, sub = true, mul = true, div = true }
local function walkBinaryF32(opName: string, storA, baseA: number, storB, baseB: number, storO, baseO: number, count: number): boolean
    if count <= 0 or not binaryFastOps[opName] then
        return false
    end
    local spA = storA:GetSpans(baseA, count * 4)
    local spB = storB:GetSpans(baseB, count * 4)
    local spO = storO:GetSpans(baseO, count * 4)
    local iA, iB, iO = 1, 1, 1
    local bufA, offA, remA = spA[1].buffer, spA[1].offset, spA[1].length
    local bufB, offB, remB = spB[1].buffer, spB[1].offset, spB[1].length
    local bufO, offO, remO = spO[1].buffer, spO[1].offset, spO[1].length
    local done = 0
    while done < count do
        if done % 1048576 == 0 and done > 0 and coroutine.isyieldable() then task.wait() end
        local m = math.min(remA // 4, remB // 4, remO // 4)
        assert(m >= 1, "binary f32 fast path: span holds no whole element")
        if opName == "sub" then
            for _ = 1, m do
                rawWriteF32(bufO, offO, rawReadF32(bufA, offA) - rawReadF32(bufB, offB))
                offA += 4
                offB += 4
                offO += 4
            end
        elseif opName == "add" then
            for _ = 1, m do
                rawWriteF32(bufO, offO, rawReadF32(bufA, offA) + rawReadF32(bufB, offB))
                offA += 4
                offB += 4
                offO += 4
            end
        elseif opName == "mul" then
            for _ = 1, m do
                rawWriteF32(bufO, offO, rawReadF32(bufA, offA) * rawReadF32(bufB, offB))
                offA += 4
                offB += 4
                offO += 4
            end
        else
            for _ = 1, m do
                rawWriteF32(bufO, offO, rawReadF32(bufA, offA) / rawReadF32(bufB, offB))
                offA += 4
                offB += 4
                offO += 4
            end
        end
        done += m
        remA -= m * 4
        remB -= m * 4
        remO -= m * 4
        if done < count then
            if remA == 0 then iA += 1 local sp = spA[iA] bufA, offA, remA = sp.buffer, sp.offset, sp.length end
            if remB == 0 then iB += 1 local sp = spB[iB] bufB, offB, remB = sp.buffer, sp.offset, sp.length end
            if remO == 0 then iO += 1 local sp = spO[iO] bufO, offO, remO = sp.buffer, sp.offset, sp.length end
        end
    end
    return true
end
local function allZeroStrides(st)
for _, s in ipairs(st) do if s ~= 0 then return false end end
return true
end
local function readScalar(stor, base: number, bs: number, read: (buffer, number) -> number): number
local sp = stor:GetSpans(base, bs)
return read(sp[1].buffer, sp[1].offset)
end
-- Task 66: specialised f32 scalar walk. The generic walkScalarCore calls three
-- closures per element (readC, fwd, writeO) and branches on scalarIsFirst
-- inside the loop. Here the op is chosen once, before the loop, and the f32
-- accessors are called directly. Returns false for an op it does not know, so
-- the caller can fall back without having written anything.
local scalarFastOps = { add = true, sub = true, mul = true, div = true }
local function walkScalarF32(sv: number, scalarIsFirst: boolean, opName: string, storC, baseC: number, storO, baseO: number, count: number): boolean
    if count <= 0 or not scalarFastOps[opName] then
        return false
    end
    local spC = storC:GetSpans(baseC, count * 4)
    local spO = storO:GetSpans(baseO, count * 4)
    local iC, iO = 1, 1
    local bufC, offC, remC = spC[1].buffer, spC[1].offset, spC[1].length
    local bufO, offO, remO = spO[1].buffer, spO[1].offset, spO[1].length
    local done = 0
    while done < count do
        local m = math.min(remC // 4, remO // 4)
        assert(m >= 1, "scalar f32 fast path: span holds no whole element")
        if opName == "sub" then
            if scalarIsFirst then
                for _ = 1, m do
                    rawWriteF32(bufO, offO, sv - rawReadF32(bufC, offC))
                    offC += 4
                    offO += 4
                end
            else
                for _ = 1, m do
                    rawWriteF32(bufO, offO, rawReadF32(bufC, offC) - sv)
                    offC += 4
                    offO += 4
                end
            end
        elseif opName == "div" then
            if scalarIsFirst then
                for _ = 1, m do
                    rawWriteF32(bufO, offO, sv / rawReadF32(bufC, offC))
                    offC += 4
                    offO += 4
                end
            else
                for _ = 1, m do
                    rawWriteF32(bufO, offO, rawReadF32(bufC, offC) / sv)
                    offC += 4
                    offO += 4
                end
            end
        elseif opName == "add" then
            if scalarIsFirst then
                for _ = 1, m do
                    rawWriteF32(bufO, offO, sv + rawReadF32(bufC, offC))
                    offC += 4
                    offO += 4
                end
            else
                for _ = 1, m do
                    rawWriteF32(bufO, offO, rawReadF32(bufC, offC) + sv)
                    offC += 4
                    offO += 4
                end
            end
        else
            if scalarIsFirst then
                for _ = 1, m do
                    rawWriteF32(bufO, offO, sv * rawReadF32(bufC, offC))
                    offC += 4
                    offO += 4
                end
            else
                for _ = 1, m do
                    rawWriteF32(bufO, offO, rawReadF32(bufC, offC) * sv)
                    offC += 4
                    offO += 4
                end
            end
        end
        done += m
        remC -= m * 4
        remO -= m * 4
        if done < count then
            if remC == 0 then iC += 1 local sp = spC[iC] bufC, offC, remC = sp.buffer, sp.offset, sp.length end
            if remO == 0 then iO += 1 local sp = spO[iO] bufO, offO, remO = sp.buffer, sp.offset, sp.length end
        end
    end
    return true
end

-- Task 658: specialised f64 scalar walk. Same four ops and both operand
-- orders as walkScalarF32, but with native 8-byte span cursors and
-- buffer.readf64/writef64. __lewaTorchScalarF64Slow forces the generic
-- walkScalarCore so parity can be checked against the previous path.
local function walkScalarF64(sv: number, scalarIsFirst: boolean, opName: string, storC, baseC: number, storO, baseO: number, count: number): boolean
    if count <= 0 or not scalarFastOps[opName] then
        return false
    end
    local spC = storC:GetSpans(baseC, count * 8)
    local spO = storO:GetSpans(baseO, count * 8)
    local iC, iO = 1, 1
    local bufC, offC, remC = spC[1].buffer, spC[1].offset, spC[1].length
    local bufO, offO, remO = spO[1].buffer, spO[1].offset, spO[1].length
    local done = 0
    while done < count do
        if done % 1048576 == 0 and done > 0 and coroutine.isyieldable() then task.wait() end
        local m = math.min(remC // 8, remO // 8)
        assert(m >= 1, "scalar f64 fast path: span holds no whole element")
        if opName == "sub" then
            if scalarIsFirst then
                for _ = 1, m do
                    rawWriteF64(bufO, offO, sv - rawReadF64(bufC, offC))
                    offC += 8
                    offO += 8
                end
            else
                for _ = 1, m do
                    rawWriteF64(bufO, offO, rawReadF64(bufC, offC) - sv)
                    offC += 8
                    offO += 8
                end
            end
        elseif opName == "div" then
            if scalarIsFirst then
                for _ = 1, m do
                    rawWriteF64(bufO, offO, sv / rawReadF64(bufC, offC))
                    offC += 8
                    offO += 8
                end
            else
                for _ = 1, m do
                    rawWriteF64(bufO, offO, rawReadF64(bufC, offC) / sv)
                    offC += 8
                    offO += 8
                end
            end
        elseif opName == "add" then
            if scalarIsFirst then
                for _ = 1, m do
                    rawWriteF64(bufO, offO, sv + rawReadF64(bufC, offC))
                    offC += 8
                    offO += 8
                end
            else
                for _ = 1, m do
                    rawWriteF64(bufO, offO, rawReadF64(bufC, offC) + sv)
                    offC += 8
                    offO += 8
                end
            end
        else
            if scalarIsFirst then
                for _ = 1, m do
                    rawWriteF64(bufO, offO, sv * rawReadF64(bufC, offC))
                    offC += 8
                    offO += 8
                end
            else
                for _ = 1, m do
                    rawWriteF64(bufO, offO, rawReadF64(bufC, offC) * sv)
                    offC += 8
                    offO += 8
                end
            end
        end
        done += m
        remC -= m * 8
        remO -= m * 8
        if done < count then
            if remC == 0 then iC += 1 local sp = spC[iC] bufC, offC, remC = sp.buffer, sp.offset, sp.length end
            if remO == 0 then iO += 1 local sp = spO[iO] bufO, offO, remO = sp.buffer, sp.offset, sp.length end
        end
    end
    return true
end

local function walkScalarCore(sv: number, scalarIsFirst: boolean, fwd, storC, baseC: number, bsC: number, readC: (buffer, number) -> number, storO, baseO: number, bsO: number, writeO: (buffer, number, number) -> (), count: number)
if count <= 0 then return end
local spC = storC:GetSpans(baseC, count * bsC)
local spO = storO:GetSpans(baseO, count * bsO)
local iC, iO = 1, 1
local bufC, offC, remC = spC[1].buffer, spC[1].offset, spC[1].length
local bufO, offO, remO = spO[1].buffer, spO[1].offset, spO[1].length
local done = 0
while done < count do
if done % 1048576 == 0 and done > 0 and coroutine.isyieldable() then task.wait() end
local m = math.min(remC // bsC, remO // bsO)
assert(m >= 1, "scalar-broadcast fast path: span holds no whole element")
for k = 1, m do
local c = readC(bufC, offC)
local r
if scalarIsFirst then r = fwd(sv, c) else r = fwd(c, sv) end
writeO(bufO, offO, r)
offC += bsC
offO += bsO
end
done += m
remC -= m * bsC
remO -= m * bsO
if done < count then
if remC == 0 then iC += 1 local sp = spC[iC] bufC, offC, remC = sp.buffer, sp.offset, sp.length end
if remO == 0 then iO += 1 local sp = spO[iO] bufO, offO, remO = sp.buffer, sp.offset, sp.length end
end
end
end
local function walkUnary(storA, baseA: number, bsA: number, readA: (buffer, number) -> number, storO, baseO: number, bsO: number, writeO: (buffer, number, number) -> (), count: number, fwd: (number) -> number)
if count <= 0 then return end
local spA = storA:GetSpans(baseA, count * bsA)
local spO = storO:GetSpans(baseO, count * bsO)
local ia, io = 1, 1
local bufA, offA, remA = spA[1].buffer, spA[1].offset, spA[1].length
local bufO, offO, remO = spO[1].buffer, spO[1].offset, spO[1].length
local done = 0
while done < count do
if done % 1048576 == 0 and done > 0 and coroutine.isyieldable() then task.wait() end
local m = math.min(remA // bsA, remO // bsO)
assert(m >= 1, "elementwise fast path: span holds no whole element")
for k = 1, m do
writeO(bufO, offO, fwd(readA(bufA, offA)))
offA += bsA
offO += bsO
end
done += m
remA -= m * bsA
remO -= m * bsO
if done < count then
if remA == 0 then ia += 1 local sp = spA[ia] bufA, offA, remA = sp.buffer, sp.offset, sp.length end
if remO == 0 then io += 1 local sp = spO[io] bufO, offO, remO = sp.buffer, sp.offset, sp.length end
end
end
end
-- Task 174gn: unary strided fast path. Unary kernels used IndexMod.LinearToOffset
-- and GetSpans per element for non-contiguous views. Walk contiguous output rows,
-- decode one input base per row, and advance by the last stride with chunk cursors.
-- Non-negative strides only; unsupported layouts return false for the generic loop.
local function walkUnaryStrided(a, out, s: number, e: number, readA, writeO, byteSize: number, writeByteSize: number, fwd): boolean
    if e <= s then return true end
    local shape = a.shape
    local rank = #shape
    if rank < 1 then return false end
    if not StrideMod.IsContiguous(out.shape, out.strides) then return false end
    local N = shape[rank]
    if N <= 0 then return false end
    local strides = a.strides
    local maxA = 0
    for d = 1, rank do
        local st = strides[d]
        if st < 0 then return false end
        maxA += (shape[d] - 1) * st
    end
    local storA = a._storageHandle.storage
    local storO = out._storageHandle.storage
    local spA = storA:GetSpans(a.offset, (maxA + 1) * byteSize)
    local spO = storO:GetSpans(out.offset + s * writeByteSize, (e - s) * writeByteSize)
    if #spA == 0 or #spO == 0 then return false end
    local cszA, cszO = storA:GetChunkSize(), storO:GetChunkSize()
    local firstA, firstO = spA[1].chunkIndex - 1, spO[1].chunkIndex - 1
    local bufsA, bufsO = table.create(#spA), table.create(#spO)
    for i = 1, #spA do bufsA[i] = spA[i].buffer end
    for i = 1, #spO do bufsO[i] = spO[i].buffer end
    local colA = strides[rank] * byteSize
    local flat = s
    local r = s // N
    local c = s % N
    local yieldAt = s + 1048576
    local function rowBase(row: number): number
        local rem = row
        local off = 0
        for d = rank - 1, 1, -1 do
            local sz = shape[d]
            local q = rem % sz
            rem = (rem - q) // sz
            off += q * strides[d]
        end
        return off
    end
    while flat < e do
        local cnt = math.min(N - c, e - flat)
        local oA = a.offset + (rowBase(r) + c * strides[rank]) * byteSize
        local ciA = oA // cszA
        local offA = oA - ciA * cszA
        local bA = bufsA[ciA - firstA + 1]
        local oO = out.offset + flat * writeByteSize
        local ciO = oO // cszO
        local offO = oO - ciO * cszO
        local bO = bufsO[ciO - firstO + 1]
        local left = cnt
        while left > 0 do
            local chunk = left
            if flat + chunk > yieldAt then chunk = math.max(1, yieldAt - flat) end
            for _ = 1, chunk do
                writeO(bO, offO, fwd(readA(bA, offA)))
                if colA ~= 0 then
                    oA += colA
                    offA += colA
                    if offA >= cszA then
                        ciA = oA // cszA
                        offA = oA - ciA * cszA
                        bA = bufsA[ciA - firstA + 1]
                    end
                end
                oO += writeByteSize
                offO += writeByteSize
                if offO >= cszO then
                    ciO = oO // cszO
                    offO = oO - ciO * cszO
                    bO = bufsO[ciO - firstO + 1]
                end
            end
            flat += chunk
            left -= chunk
            if flat >= yieldAt then
                yieldAt = flat + 1048576
                if coroutine.isyieldable() then task.wait() end
            end
        end
        r += 1
        c = 0
    end
    local st = rawget(_G, "__lewaTorchStridedStats")
    if type(st) ~= "table" then
        st = { fast = 0 }
        rawset(_G, "__lewaTorchStridedStats", st)
    end
    st.fast += 1
    return true
end
-- Scalar forward functions: single source for kernel execution (fwd below)
-- and graph fusion (Compiler.FusedKernel composes these into one kernel).
local scalarFns: {[string]: (vals: {number}) -> number} = {}
local function makeBinaryKernel(opName, fwd, outDtype)
    local kernel: Kernel = {
        name=opName,
        kind=Enums.KernelKind.Generic,
        signature={operation=opName,dtype=nil,device=Enums.Device.CPU,inputCount=2,outputCount=1,kind=Enums.KernelKind.Generic},
        canExecute=function() return true end,
        execute=function(self, ctx: KernelContext)
            local a=ctx.inputs[1] :: Types.Tensor
            local b=ctx.inputs[2] :: Types.Tensor
            -- Task 675: equal-shape contiguous f32 add/sub/mul/div with an
            -- already-allocated contiguous output needs no Broadcast.Plan and
            -- no outStrides table. Skip five temporary tables per op; all
            -- other shapes/dtypes and the slow flag use the full plan path.
            local outEarly = ctx.outputs[1] :: Types.Tensor?
            if outEarly ~= nil and outEarly.dtype == F32DType
                and a.dtype == F32DType and b.dtype == F32DType
                and (outDtype == nil or outDtype == F32DType)
                and binaryFastOps[opName]
                and rawget(_G, "__lewaTorchBinaryF32Slow") ~= true
                and shapesEqual(a.shape, b.shape)
                and StrideMod.IsContiguous(a.shape, a.strides)
                and StrideMod.IsContiguous(b.shape, b.strides)
                and shapesEqual(outEarly.shape, a.shape)
                and StrideMod.IsContiguous(outEarly.shape, outEarly.strides) then
                local s, e = 0, outEarly.numel
                if ctx.workRange then s = ctx.workRange[1]; e = ctx.workRange[2] end
                if e <= s then return end
                if walkBinaryF32(opName, a._storageHandle.storage, a.offset + s * 4,
                    b._storageHandle.storage, b.offset + s * 4,
                    outEarly._storageHandle.storage, outEarly.offset + s * 4, e - s) then
                    return
                end
            end
            local plan = Broadcast.Plan(a.shape, b.shape, a.strides, b.strides)
            assert(plan ~= nil, "broadcast: shapes [" .. table.concat(a.shape, "x") .. "] vs [" .. table.concat(b.shape, "x") .. "] are not broadcast-compatible")
            local outShape=plan.outShape
            local outNumel=ShapeMod.Numel(outShape)
            local outStrides=StrideMod.Contiguous(outShape)
			local aType = a.dtype
			local bType = b.dtype
			-- Task 174bp: mixed dtypes used to write a.dtype and silently downcast the wider operand.
			-- Promote to the wider dtype (same order as Execution.DType.InferBinary);
			-- comparisons still write Bool through outDtype.
			local writeDtype = if outDtype ~= nil then outDtype else Promote.Promote(aType, bType)
			-- Task 174gw audit: true division on an integer result would truncate silently
			-- (10 / 4 -> 2). Refuse with a named error instead, like PyTorch does for
			-- integer mean and float-only unary ops.
			if opName == "div" and not DTypeDescriptor.IsFloating(writeDtype) then
				error("div: dtype " .. tostring(writeDtype) .. " is not floating point; cast to Float32 or Float64 first")
			end
			local aByteSize = DTypeDescriptor.ByteSize(aType)
			local bByteSize = DTypeDescriptor.ByteSize(bType)
			local writeByteSize = DTypeDescriptor.ByteSize(writeDtype)
            local out=ctx.outputs[1] :: Types.Tensor
            if not out then
                out=(Tensor :: Types.Tensor).new(outShape,{dtype=writeDtype})
                ctx.outputs[1]=out
            end
            local aScalar = a.numel == 1 or allZeroStrides(a.strides)
local bScalar = b.numel == 1 or allZeroStrides(b.strides)
if (aScalar or bScalar) and not (aScalar and bScalar) then
local core = if aScalar then b else a
local coreBs = if aScalar then bByteSize else aByteSize
local coreType = if aScalar then bType else aType
local scalarIsFirst = aScalar
if shapesEqual(core.shape, outShape) and StrideMod.IsContiguous(core.shape, core.strides) and StrideMod.IsContiguous(outShape, outStrides) then
local readC = if coreType == F32DType then rawReadF32 else Access.NumberReader(coreType)
local writeO2: ((buffer, number, number) -> ())? = nil
local bsO2 = writeByteSize
if writeDtype == coreType then
writeO2 = if coreType == F32DType then rawWriteF32 else Codec.Get(coreType).Write
elseif writeDtype == Enums.DType.Bool then
writeO2 = Codec.Get(Enums.DType.Bool).Write
bsO2 = DTypeDescriptor.ByteSize(Enums.DType.Bool)
end
if writeO2 ~= nil then
local s2, e2 = 0, outNumel
if ctx.workRange then s2 = ctx.workRange[1] e2 = ctx.workRange[2] end
if e2 > s2 then
local scalar = if aScalar then a else b
local scalarBs = if aScalar then aByteSize else bByteSize
local scalarType = if aScalar then aType else bType
local readS = if scalarType == F32DType then rawReadF32 else Access.NumberReader(scalarType)
local sv = readScalar(scalar._storageHandle.storage, scalar.offset, scalarBs, readS)
local didFast = false
if coreType == F32DType and writeDtype == F32DType then
    didFast = walkScalarF32(sv, scalarIsFirst, opName, core._storageHandle.storage, core.offset + s2 * coreBs, out._storageHandle.storage, out.offset + s2 * bsO2, e2 - s2)
elseif coreType == F64DType and writeDtype == F64DType and rawget(_G, "__lewaTorchScalarF64Slow") ~= true then
    didFast = walkScalarF64(sv, scalarIsFirst, opName, core._storageHandle.storage, core.offset + s2 * coreBs, out._storageHandle.storage, out.offset + s2 * bsO2, e2 - s2)
end
if not didFast then
    walkScalarCore(sv, scalarIsFirst, fwd, core._storageHandle.storage, core.offset + s2 * coreBs, coreBs, readC, out._storageHandle.storage, out.offset + s2 * bsO2, bsO2, writeO2, e2 - s2)
end
end
return
end
end
end
if shapesEqual(a.shape, b.shape) and StrideMod.IsContiguous(a.shape, a.strides) and StrideMod.IsContiguous(b.shape, b.strides) then
local readA = if aType == F32DType then rawReadF32 else Access.NumberReader(aType)
local readB = if bType == F32DType then rawReadF32 else Access.NumberReader(bType)
local writeO: ((buffer, number, number) -> ())? = nil
local bsO = writeByteSize
if writeDtype == aType then
writeO = if aType == F32DType then rawWriteF32 else Codec.Get(aType).Write
elseif writeDtype == bType then
writeO = if bType == F32DType then rawWriteF32 else Codec.Get(bType).Write
elseif writeDtype == Enums.DType.Bool then
writeO = Codec.Get(Enums.DType.Bool).Write
bsO = DTypeDescriptor.ByteSize(Enums.DType.Bool)
end
if writeO ~= nil then
local s, e = 0, outNumel
if ctx.workRange then s = ctx.workRange[1] e = ctx.workRange[2] end
if e > s then
local didFast = false
local outBase = out.offset + s * bsO
if aType == F32DType and bType == F32DType and writeDtype == F32DType and rawget(_G, "__lewaTorchBinaryF32Slow") ~= true then
    didFast = walkBinaryF32(opName, a._storageHandle.storage, a.offset + s * aByteSize, b._storageHandle.storage, b.offset + s * bByteSize, out._storageHandle.storage, outBase, e - s)
end
if not didFast then
    walkBinary(a._storageHandle.storage, a.offset + s * aByteSize, aByteSize, readA, b._storageHandle.storage, b.offset + s * bByteSize, bByteSize, readB, out._storageHandle.storage, outBase, bsO, writeO, e - s, fwd)
end
end
return
end
end
-- Task 18: fused trailing-dim broadcast, [B,N] op [N] (or [N] op [B,N]),
-- contiguous f32 only. The vector is read once into a small Lua array, so no
-- expanded operand is ever materialised, and both operands are walked through
-- span cursors instead of per-element coordinate decomposition.
if writeDtype == F32DType and aType == F32DType and bType == F32DType
	and rawget(_G, "__lewaTorchBcastDisable") == nil
	and out.offset == 0 and StrideMod.IsContiguous(out.shape, out.strides) then
	local N = outShape[#outShape]
	local full: Types.Tensor?, vec: Types.Tensor? = nil, nil
	local vecIsA = false
	if shapesEqual(a.shape, outShape) and StrideMod.IsContiguous(a.shape, a.strides)
		and (isRowTiled(b, N) or isTrailingVector(b, N)) then
		full, vec, vecIsA = a, b, false
	elseif shapesEqual(b.shape, outShape) and StrideMod.IsContiguous(b.shape, b.strides)
		and (isRowTiled(a, N) or isTrailingVector(a, N)) then
		full, vec, vecIsA = b, a, true
	end
	if full ~= nil and vec ~= nil then
		local s3, e3 = 0, outNumel
		if ctx.workRange then s3 = ctx.workRange[1] e3 = ctx.workRange[2] end
		if e3 > s3 then
			local vStorage = (vec :: Types.Tensor)._storageHandle.storage
			local vFlat = table.create(N)
			local q = 0
			for _, ssp in ipairs(vStorage:GetSpans((vec :: Types.Tensor).offset, N * 4)) do
				local vb, vo = ssp.buffer, ssp.offset
				for _ = 1, ssp.length // 4 do
					q += 1
					vFlat[q] = buffer.readf32(vb, vo)
					vo += 4
				end
			end
			if q == N then
				local fStorage = (full :: Types.Tensor)._storageHandle.storage
				local aSpans = fStorage:GetSpans((full :: Types.Tensor).offset + s3 * 4, (e3 - s3) * 4)
				local oStorage2 = out._storageHandle.storage
				local oSpans = oStorage2:GetSpans(s3 * 4, (e3 - s3) * 4)
				local nsA, nsO = #aSpans, #oSpans
				if nsA > 0 and nsO > 0 then
					local ai, oi = 1, 1
					local ab, ao = aSpans[1].buffer, aSpans[1].offset
					local aEnd = ao + aSpans[1].length
					local ob, oo = oSpans[1].buffer, oSpans[1].offset
					local oEnd = oo + oSpans[1].length
					local col = s3 % N
					local yieldAt = s3 + 1048576
					for li = s3, e3 - 1 do
						local fv = buffer.readf32(ab, ao)
						local vv = vFlat[col + 1]
						buffer.writef32(ob, oo, if vecIsA then fwd(vv, fv) else fwd(fv, vv))
						col += 1
						if col == N then col = 0 end
						ao += 4
						if ao >= aEnd and ai < nsA then
							ai += 1
							ab = aSpans[ai].buffer
							ao = aSpans[ai].offset
							aEnd = ao + aSpans[ai].length
						end
						oo += 4
						if oo >= oEnd and oi < nsO then
							oi += 1
							ob = oSpans[oi].buffer
							oo = oSpans[oi].offset
							oEnd = oo + oSpans[oi].length
						end
						if li >= yieldAt then
							yieldAt = li + 1048576
							if coroutine.isyieldable() then task.wait() end
						end
					end
					local st = rawget(_G, "__lewaTorchBcastStats")
					if type(st) ~= "table" then
						st = { fast = 0, generic = 0 }
						rawset(_G, "__lewaTorchBcastStats", st)
					end
					st.fast += 1
					return
				end
			end
		end
	end
end

-- Task 53: fused last-dim ROW-scalar broadcast, [..,N] op [..,1] (the stability
-- shift in softmax/log-softmax is [B,N] - expand([B,1])). The row operand is read
-- once into a Lua array (R values) and the expanded operand is never materialised.
if writeDtype == F32DType and aType == F32DType and bType == F32DType
	and rawget(_G, "__lewaTorchBcastDisable") == nil
	and out.offset == 0 and StrideMod.IsContiguous(out.shape, out.strides)
	and #outShape >= 2 then
	local N = outShape[#outShape]
	local R = if N > 0 then outNumel // N else 0
	local lastDim = #outShape
	local full2: Types.Tensor?, rowOp: Types.Tensor?, rowIsA = nil, nil, false
	if shapesEqual(a.shape, outShape) and StrideMod.IsContiguous(a.shape, a.strides)
		and isRowScalarBroadcast(b, outShape, N) then
		full2, rowOp, rowIsA = a, b, false
	elseif shapesEqual(b.shape, outShape) and StrideMod.IsContiguous(b.shape, b.strides)
		and isRowScalarBroadcast(a, outShape, N) then
		full2, rowOp, rowIsA = b, a, true
	end
	if full2 ~= nil and rowOp ~= nil and N > 1 and R > 0 then
		local s4, e4 = 0, outNumel
		if ctx.workRange then s4 = ctx.workRange[1] e4 = ctx.workRange[2] end
		if e4 > s4 then
			local lead = table.create(lastDim - 1)
			for d = 1, lastDim - 1 do lead[d] = outShape[d] end
			local leadStrides = StrideMod.Contiguous(lead)
			local rowVals = table.create(R)
			local rSrc = rowOp :: Types.Tensor
			local rStorage = rSrc._storageHandle.storage
			local rShift = lastDim - #rSrc.shape
			local rShape = rSrc.shape
			local rStrides = rSrc.strides
			local okRead = true
			for r = 0, R - 1 do
				local rem = r
				local off = 0
				for d = 1, lastDim - 1 do
					local c = math.floor(rem / leadStrides[d])
					rem -= c * leadStrides[d]
					local k = d - rShift
					if k >= 1 and c ~= 0 and rShape[k] ~= 1 then
						off += c * rStrides[k]
					end
				end
				rowVals[r + 1] = Access.Read(rStorage, rSrc.dtype, rSrc.offset + off * 4)
			end
			if okRead then
				local fStorage = (full2 :: Types.Tensor)._storageHandle.storage
				local aSpans = fStorage:GetSpans((full2 :: Types.Tensor).offset + s4 * 4, (e4 - s4) * 4)
				local oStorage2 = out._storageHandle.storage
				local oSpans = oStorage2:GetSpans(s4 * 4, (e4 - s4) * 4)
				local nsA, nsO = #aSpans, #oSpans
				if nsA > 0 and nsO > 0 then
					local ai, oi = 1, 1
					local ab, ao = aSpans[1].buffer, aSpans[1].offset
					local aEnd = ao + aSpans[1].length
					local ob, oo = oSpans[1].buffer, oSpans[1].offset
					local oEnd = oo + oSpans[1].length
					local rIdx = s4 // N
					local col = s4 % N
					local yieldAt = s4 + 1048576
					for li = s4, e4 - 1 do
						local fv = buffer.readf32(ab, ao)
						local sv = rowVals[rIdx + 1]
						buffer.writef32(ob, oo, if rowIsA then fwd(sv, fv) else fwd(fv, sv))
						ao += 4
						oo += 4
						col += 1
						if col == N then
							col = 0
							rIdx += 1
						end
						if ao >= aEnd and ai < nsA then
							ai += 1
							ab = aSpans[ai].buffer
							ao = aSpans[ai].offset
							aEnd = ao + aSpans[ai].length
						end
						if oo >= oEnd and oi < nsO then
							oi += 1
							ob = oSpans[oi].buffer
							oo = oSpans[oi].offset
							oEnd = oo + oSpans[oi].length
						end
						if li >= yieldAt then
							yieldAt = li + 1048576
							if coroutine.isyieldable() then task.wait() end
						end
					end
					local st = rawget(_G, "__lewaTorchBcastStats")
					if type(st) ~= "table" then
						st = { fast = 0, generic = 0, rowFast = 0 }
						rawset(_G, "__lewaTorchBcastStats", st)
					end
					st.rowFast = (st.rowFast or 0) + 1
					return
				end
			end
		end
	end
end
-- Task 174gk: strided 1-D/2-D fast path. A transposed 2-D view, a select
-- chain or a broadcast stack used to fall through to the generic loop, which
-- decomposes coordinates, calls GetSpans and Codec dispatch per element. Here
-- the output is walked in contiguous rows and each operand advances by a byte
-- step per column, using per-chunk buffer cursors so large chunked storages
-- work too. The same read/write codecs and fwd are used, so results are
-- bit-identical to the generic path. Rank > 2 falls back.
local function stridedSteps(t, outR: number, outN: number)
    local rank = #t.shape
    if rank > 2 then return nil end
    local pad = 2 - rank
    local steps = { 0, 0 }
    local dims = { outR, outN }
    for od = 1, 2 do
        local td = od - pad
        if dims[od] == 1 or td < 1 then
            steps[od] = 0
        elseif t.shape[td] == dims[od] then
            local st = t.strides[td]
            if st < 0 then return nil end
            steps[od] = st
        elseif t.shape[td] == 1 then
            steps[od] = 0
        else
            return nil
        end
    end
    return steps
end
if rawget(_G, "__lewaTorchStridedDisable") == nil and #outShape >= 1 and #outShape <= 2
    and StrideMod.IsContiguous(outShape, outStrides) then
    local N = outShape[#outShape]
    local R = if #outShape == 2 then outShape[1] else 1
    if R > 0 and N > 0 and outNumel == R * N then
        local sa = stridedSteps(a, R, N)
        local sb = stridedSteps(b, R, N)
        if sa ~= nil and sb ~= nil then
            local maxA = (R - 1) * sa[1] + (N - 1) * sa[2]
            local maxB = (R - 1) * sb[1] + (N - 1) * sb[2]
            local storA = a._storageHandle.storage
            local storB = b._storageHandle.storage
            local storO = out._storageHandle.storage
            local spA = storA:GetSpans(a.offset, (maxA + 1) * aByteSize)
            local spB = storB:GetSpans(b.offset, (maxB + 1) * bByteSize)
            local spO = storO:GetSpans(out.offset, outNumel * writeByteSize)
            if #spA > 0 and #spB > 0 and #spO > 0 then
                local s, e = 0, outNumel
                if ctx.workRange then s = ctx.workRange[1] e = ctx.workRange[2] end
                if e > s then
                    local readA = if aType == F32DType then rawReadF32 else Access.NumberReader(aType)
                    local readB = if bType == F32DType then rawReadF32 else Access.NumberReader(bType)
                    local writeO = if writeDtype == F32DType then rawWriteF32 else Codec.Get(writeDtype).Write
                    local cszA, cszB, cszO = storA:GetChunkSize(), storB:GetChunkSize(), storO:GetChunkSize()
                    local firstA, firstB, firstO = spA[1].chunkIndex - 1, spB[1].chunkIndex - 1, spO[1].chunkIndex - 1
                    local bufsA, bufsB, bufsO = table.create(#spA), table.create(#spB), table.create(#spO)
                    for i = 1, #spA do bufsA[i] = spA[i].buffer end
                    for i = 1, #spB do bufsB[i] = spB[i].buffer end
                    for i = 1, #spO do bufsO[i] = spO[i].buffer end
                    local absA, absB, absO = a.offset, b.offset, out.offset
                    local colA, rowA = sa[2] * aByteSize, sa[1] * aByteSize
                    local colB, rowB = sb[2] * bByteSize, sb[1] * bByteSize
                    local colO = writeByteSize
                    local flat = s
                    local r = s // N
                    local c = s % N
                    local yieldAt = s + 1048576
                    while flat < e do
                        local cnt = math.min(N - c, e - flat)
                        local oA = absA + r * rowA + c * colA
                        local oB = absB + r * rowB + c * colB
                        local oO = absO + flat * writeByteSize
                        local ciA = oA // cszA
                        local offA = oA - ciA * cszA
                        local bA = bufsA[ciA - firstA + 1]
                        local ciB = oB // cszB
                        local offB = oB - ciB * cszB
                        local bB = bufsB[ciB - firstB + 1]
                        local ciO = oO // cszO
                        local offO = oO - ciO * cszO
                        local bO = bufsO[ciO - firstO + 1]
                        local left = cnt
                        while left > 0 do
                            local chunk = left
                            if flat + chunk > yieldAt then chunk = math.max(1, yieldAt - flat) end
                            for _ = 1, chunk do
                                writeO(bO, offO, fwd(readA(bA, offA), readB(bB, offB)))
                                if colA ~= 0 then
                                    oA += colA
                                    offA += colA
                                    if offA >= cszA then
                                        ciA = oA // cszA
                                        offA = oA - ciA * cszA
                                        bA = bufsA[ciA - firstA + 1]
                                    end
                                end
                                if colB ~= 0 then
                                    oB += colB
                                    offB += colB
                                    if offB >= cszB then
                                        ciB = oB // cszB
                                        offB = oB - ciB * cszB
                                        bB = bufsB[ciB - firstB + 1]
                                    end
                                end
                                oO += colO
                                offO += colO
                                if offO >= cszO then
                                    ciO = oO // cszO
                                    offO = oO - ciO * cszO
                                    bO = bufsO[ciO - firstO + 1]
                                end
                            end
                            flat += chunk
                            left -= chunk
                            if flat >= yieldAt then
                                yieldAt = flat + 1048576
                                if coroutine.isyieldable() then task.wait() end
                            end
                        end
                        r += 1
                        c = 0
                    end
                    local st = rawget(_G, "__lewaTorchStridedStats")
                    if type(st) ~= "table" then
                        st = { fast = 0 }
                        rawset(_G, "__lewaTorchStridedStats", st)
                    end
                    st.fast += 1
                    return
                end
            end
        end
    end
end
-- Task 174gn: rank-3+ strided fast path. The same span-walking idea as 174gk,
-- but rows are laid out over all outer dimensions and each row starts at the
-- operand offset decoded from the outer coordinates. Non-negative strides
-- only; negative strides keep the generic path.
local function stridedEffStrides(t, outShape: Types.Shape): {number}?
    local rank = #outShape
    local tr = #t.shape
    if tr > rank then return nil end
    local shift = rank - tr
    local eff: {number} = table.create(rank, 0)
    for d = 1, rank do
        local td = d - shift
        if td >= 1 then
            local ts = t.shape[td]
            local os = outShape[d]
            if ts == 1 then
                eff[d] = 0
            elseif ts == os then
                local st = t.strides[td]
                if st < 0 then return nil end
                eff[d] = st
            else
                return nil
            end
        end
    end
    return eff
end
if rawget(_G, "__lewaTorchStridedDisable") == nil and #outShape >= 3
    and StrideMod.IsContiguous(outShape, outStrides) then
    local rank = #outShape
    local N = outShape[rank]
    if N > 0 and outNumel > 0 then
        local effA = stridedEffStrides(a, outShape)
        local effB = stridedEffStrides(b, outShape)
        if effA ~= nil and effB ~= nil then
            local maxA, maxB = 0, 0
            for d = 1, rank do
                maxA += (outShape[d] - 1) * effA[d]
                maxB += (outShape[d] - 1) * effB[d]
            end
            local storA = a._storageHandle.storage
            local storB = b._storageHandle.storage
            local storO = out._storageHandle.storage
            local spA = storA:GetSpans(a.offset, (maxA + 1) * aByteSize)
            local spB = storB:GetSpans(b.offset, (maxB + 1) * bByteSize)
            local spO = storO:GetSpans(out.offset, outNumel * writeByteSize)
            if #spA > 0 and #spB > 0 and #spO > 0 then
                local s, e = 0, outNumel
                if ctx.workRange then s = ctx.workRange[1] e = ctx.workRange[2] end
                if e > s then
                    local readA = if aType == F32DType then rawReadF32 else Access.NumberReader(aType)
                    local readB = if bType == F32DType then rawReadF32 else Access.NumberReader(bType)
                    local writeO = if writeDtype == F32DType then rawWriteF32 else Codec.Get(writeDtype).Write
                    local cszA, cszB, cszO = storA:GetChunkSize(), storB:GetChunkSize(), storO:GetChunkSize()
                    local firstA, firstB, firstO = spA[1].chunkIndex - 1, spB[1].chunkIndex - 1, spO[1].chunkIndex - 1
                    local bufsA, bufsB, bufsO = table.create(#spA), table.create(#spB), table.create(#spO)
                    for i = 1, #spA do bufsA[i] = spA[i].buffer end
                    for i = 1, #spB do bufsB[i] = spB[i].buffer end
                    for i = 1, #spO do bufsO[i] = spO[i].buffer end
                    local colA = effA[rank] * aByteSize
                    local colB = effB[rank] * bByteSize
                    local colO = writeByteSize
                    local flat = s
                    local r = s // N
                    local c = s % N
                    local yieldAt = s + 1048576
                    local function rowBase(eff: {number}, row: number): number
                        local rem = row
                        local off = 0
                        for d = rank - 1, 1, -1 do
                            local sz = outShape[d]
                            local q = rem % sz
                            rem = (rem - q) // sz
                            off += q * eff[d]
                        end
                        return off
                    end
                    while flat < e do
                        local cnt = math.min(N - c, e - flat)
                        local oA = a.offset + (rowBase(effA, r) + c * effA[rank]) * aByteSize
                        local oB = b.offset + (rowBase(effB, r) + c * effB[rank]) * bByteSize
                        local oO = out.offset + flat * writeByteSize
                        local ciA = oA // cszA
                        local offA = oA - ciA * cszA
                        local bA = bufsA[ciA - firstA + 1]
                        local ciB = oB // cszB
                        local offB = oB - ciB * cszB
                        local bB = bufsB[ciB - firstB + 1]
                        local ciO = oO // cszO
                        local offO = oO - ciO * cszO
                        local bO = bufsO[ciO - firstO + 1]
                        local left = cnt
                        while left > 0 do
                            local chunk = left
                            if flat + chunk > yieldAt then chunk = math.max(1, yieldAt - flat) end
                            for _ = 1, chunk do
                                writeO(bO, offO, fwd(readA(bA, offA), readB(bB, offB)))
                                if colA ~= 0 then
                                    oA += colA
                                    offA += colA
                                    if offA >= cszA then
                                        ciA = oA // cszA
                                        offA = oA - ciA * cszA
                                        bA = bufsA[ciA - firstA + 1]
                                    end
                                end
                                if colB ~= 0 then
                                    oB += colB
                                    offB += colB
                                    if offB >= cszB then
                                        ciB = oB // cszB
                                        offB = oB - ciB * cszB
                                        bB = bufsB[ciB - firstB + 1]
                                    end
                                end
                                oO += colO
                                offO += colO
                                if offO >= cszO then
                                    ciO = oO // cszO
                                    offO = oO - ciO * cszO
                                    bO = bufsO[ciO - firstO + 1]
                                end
                            end
                            flat += chunk
                            left -= chunk
                            if flat >= yieldAt then
                                yieldAt = flat + 1048576
                                if coroutine.isyieldable() then task.wait() end
                            end
                        end
                        r += 1
                        c = 0
                    end
                    local st = rawget(_G, "__lewaTorchStridedStats")
                    if type(st) ~= "table" then
                        st = { fast = 0 }
                        rawset(_G, "__lewaTorchStridedStats", st)
                    end
                    st.fast += 1
                    return
                end
            end
        end
    end
end
local _bst = rawget(_G, "__lewaTorchBcastStats")
if type(_bst) ~= "table" then
	_bst = { fast = 0, generic = 0 }
	rawset(_G, "__lewaTorchBcastStats", _bst)
end
_bst.generic += 1
local outStorage=out._storageHandle.storage
            local aStridesB=plan.aStrides
            local bStridesB=plan.bStrides
            local outContStrides=outStrides
            local startIdx=0
            local endIdx=outNumel
            if ctx.workRange then startIdx=ctx.workRange[1];endIdx=ctx.workRange[2] end
            for li=startIdx,endIdx-1 do
if li % 1048576 == 0 and li > startIdx and coroutine.isyieldable() then task.wait() end
                local rem=li
                local offA=0
                local offB=0
                for d=1,#outShape do
                    local coord=math.floor(rem/outContStrides[d])
                    rem-=coord*outContStrides[d]
                    offA+=coord*aStridesB[d]
                    offB+=coord*bStridesB[d]
                end
				local av=Access.ReadNumber(a._storageHandle.storage,aType,a.offset+offA*aByteSize)
				local bv=Access.ReadNumber(b._storageHandle.storage,bType,b.offset+offB*bByteSize)
                local rv=fwd(av,bv)
                local spans=outStorage:GetSpans(li*writeByteSize,writeByteSize)
                Codec.Write(writeDtype,spans[1].buffer,spans[1].offset,rv)
            end
        end,
    }
    scalarFns[opName] = function(vals: {number}): number
        return fwd(vals[1], vals[2])
    end
    return kernel
end
Registry.Register(makeBinaryKernel("add",function(a,b) return a+b end))
Registry.Register(makeBinaryKernel("sub",function(a,b) return a-b end))
Registry.Register(makeBinaryKernel("mul",function(a,b) return a*b end))
Registry.Register(makeBinaryKernel("div",function(a,b) return a/b end))
local IndexMod=require(script.Parent.Parent.Core.Tensor.Index)
local function negFwd(v: number): number return -v end
scalarFns["neg"] = function(vals: {number}): number return negFwd(vals[1]) end
local negKernel: Kernel = {
    name="neg",
    kind=Enums.KernelKind.Generic,
    signature={operation="neg",dtype=nil,device=Enums.Device.CPU,inputCount=1,outputCount=1,kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(self,ctx:KernelContext)
        local a=ctx.inputs[1] :: Types.Tensor
        local out=ctx.outputs[1] :: Types.Tensor
        if not out then out=(Tensor :: Types.Tensor).new(a.shape,{dtype=a.dtype});ctx.outputs[1]=out end
        local dtype=a.dtype
        local byteSize=DTypeDescriptor.ByteSize(dtype)
        local n=a.numel
        local s,e=0,n
        if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
        if StrideMod.IsContiguous(a.shape, a.strides) then
        local readA = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
        local writeO = if dtype == F32DType then rawWriteF32 else Codec.Get(dtype).Write
        if e > s then
        walkUnary(a._storageHandle.storage, a.offset + s * byteSize, byteSize, readA, out._storageHandle.storage, s * byteSize, byteSize, writeO, e - s, negFwd)
        end
        return
        end
        if rawget(_G, "__lewaTorchStridedDisable") == nil then
            local readS = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
            local writeS = if dtype == F32DType then rawWriteF32 else Codec.Get(dtype).Write
            if walkUnaryStrided(a, out, s, e, readS, writeS, byteSize, byteSize, negFwd) then return end
        end
        for li=s,e-1 do
            if li % 1048576 == 0 and li > s and coroutine.isyieldable() then task.wait() end
local srcOff=IndexMod.LinearToOffset(a,li)
            local v=Access.ReadNumber(a._storageHandle.storage,dtype,a.offset+srcOff*byteSize)
            local spans=out._storageHandle.storage:GetSpans(li*byteSize,byteSize)
            Codec.Write(dtype,spans[1].buffer,spans[1].offset,negFwd(v))
        end
    end,
}
Registry.Register(negKernel)
local powKernel: Kernel = {
    name="pow",
    kind=Enums.KernelKind.Generic,
    signature={operation="pow",dtype=nil,device=Enums.Device.CPU,inputCount=1,outputCount=1,kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(self,ctx:KernelContext)
        local a=ctx.inputs[1] :: Types.Tensor
        local exp = ctx.execution.dim
        local e = exp or 2
        local dtype=a.dtype
        -- Task 174ha: an integer result would truncate a fractional or negative exponent
        -- (2 ^ -1 -> 0.5 -> 0). Refuse it by name instead.
        if not DTypeDescriptor.IsFloating(dtype) then
            if type(e) ~= "number" or e ~= e or e == math.huge or e == -math.huge or e < 0 or e ~= math.floor(e) then
                error("pow: integer dtype " .. tostring(dtype) .. " requires a non-negative integer exponent, got " .. tostring(e) .. "; cast to Float32 or Float64 first")
            end
        end
        local out=ctx.outputs[1] :: Types.Tensor
        if not out then out=(Tensor :: Types.Tensor).new(a.shape,{dtype=a.dtype});ctx.outputs[1]=out end
        local byteSize=DTypeDescriptor.ByteSize(dtype)
        local n=a.numel
        local s,eIdx=0,n
        if ctx.workRange then s=ctx.workRange[1];eIdx=ctx.workRange[2] end
        if StrideMod.IsContiguous(a.shape, a.strides) then
        local readA = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
        local writeO = if dtype == F32DType then rawWriteF32 else Codec.Get(dtype).Write
        if eIdx > s then
        walkUnary(a._storageHandle.storage, a.offset + s * byteSize, byteSize, readA, out._storageHandle.storage, s * byteSize, byteSize, writeO, eIdx - s, function(v) return v ^ e end)
        end
        return
        end
        if rawget(_G, "__lewaTorchStridedDisable") == nil then
            local readS = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
            local writeS = if dtype == F32DType then rawWriteF32 else Codec.Get(dtype).Write
            if walkUnaryStrided(a, out, s, eIdx, readS, writeS, byteSize, byteSize, function(v) return v ^ e end) then return end
        end
        for li=s,eIdx-1 do
            if li % 1048576 == 0 and li > s and coroutine.isyieldable() then task.wait() end
local srcOff=IndexMod.LinearToOffset(a,li)
            local v=Access.ReadNumber(a._storageHandle.storage,dtype,a.offset+srcOff*byteSize)
            local rv = v ^ e
            local spans=out._storageHandle.storage:GetSpans(li*byteSize,byteSize)
            Codec.Write(dtype,spans[1].buffer,spans[1].offset,rv)
        end
    end,
}
Registry.Register(powKernel)
local BoolDType = Enums.DType.Bool
Registry.Register(makeBinaryKernel("eq", function(a,b) return if a==b then 1 else 0 end, BoolDType))
Registry.Register(makeBinaryKernel("ne", function(a,b) return if a~=b then 1 else 0 end, BoolDType))
Registry.Register(makeBinaryKernel("lt", function(a,b) return if a<b then 1 else 0 end, BoolDType))
Registry.Register(makeBinaryKernel("le", function(a,b) return if a<=b then 1 else 0 end, BoolDType))
Registry.Register(makeBinaryKernel("gt", function(a,b) return if a>b then 1 else 0 end, BoolDType))
Registry.Register(makeBinaryKernel("ge", function(a,b) return if a>=b then 1 else 0 end, BoolDType))
local function makeUnaryBoolKernel(opName, pred)
    local kernel: Kernel = {
        name=opName,
        kind=Enums.KernelKind.Generic,
        signature={operation=opName,dtype=nil,device=Enums.Device.CPU,inputCount=1,outputCount=1,kind=Enums.KernelKind.Generic},
        canExecute=function() return true end,
        execute=function(self,ctx:KernelContext)
            local a=ctx.inputs[1] :: Types.Tensor
            local out=ctx.outputs[1] :: Types.Tensor
            if not out then out=(Tensor :: Types.Tensor).new(a.shape,{dtype=Enums.DType.Bool});ctx.outputs[1]=out end
            local dtype=a.dtype
            local byteSize=DTypeDescriptor.ByteSize(dtype)
            local boolByteSize=DTypeDescriptor.ByteSize(Enums.DType.Bool)
            local n=a.numel
            local s,e=0,n
            if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
            if StrideMod.IsContiguous(a.shape, a.strides) then
            local readA = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
            local writeB = Codec.Get(Enums.DType.Bool).Write
            local bsB = DTypeDescriptor.ByteSize(Enums.DType.Bool)
            if e > s then
            walkUnary(a._storageHandle.storage, a.offset + s * byteSize, byteSize, readA, out._storageHandle.storage, s * bsB, bsB, writeB, e - s, function(v) return if pred(v) then 1 else 0 end)
            end
            return
            end
            if rawget(_G, "__lewaTorchStridedDisable") == nil then
                local readS = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
                if walkUnaryStrided(a, out, s, e, readS, Codec.Get(Enums.DType.Bool).Write, byteSize, boolByteSize, function(v) return if pred(v) then 1 else 0 end) then return end
            end
            for li=s,e-1 do
                if li % 1048576 == 0 and li > s and coroutine.isyieldable() then task.wait() end
local srcOff=IndexMod.LinearToOffset(a,li)
                local v=Access.ReadNumber(a._storageHandle.storage,dtype,a.offset+srcOff*byteSize)
                local spans=out._storageHandle.storage:GetSpans(li*boolByteSize,boolByteSize)
                Codec.Write(Enums.DType.Bool,spans[1].buffer,spans[1].offset,if pred(v) then 1 else 0)
            end
        end,
    }
    scalarFns[opName] = function(vals: {number}): number
        return if pred(vals[1]) then 1 else 0
    end
    return kernel
end
Registry.Register(makeUnaryBoolKernel("isnan", function(v) return v ~= v end))
Registry.Register(makeUnaryBoolKernel("isinf", function(v) return math.abs(v) == math.huge end))
Registry.Register(makeUnaryBoolKernel("isfinite", function(v) return v == v and math.abs(v) ~= math.huge end))
type UnaryFn = (number) -> number
type UnaryResolver = (execution: Types.ExecutionContext) -> UnaryFn
local function makeUnaryKernel(opName: string, fwd: UnaryFn, resolveFwd: UnaryResolver?, floatOnly: boolean?)
    local kernel: Kernel = {
        name=opName,
        kind=Enums.KernelKind.Generic,
        signature={operation=opName,dtype=nil,device=Enums.Device.CPU,inputCount=1,outputCount=1,kind=Enums.KernelKind.Generic},
        canExecute=function() return true end,
        execute=function(self,ctx:KernelContext)
            local apply: UnaryFn = fwd
            if resolveFwd ~= nil then apply = resolveFwd(ctx.execution) end
            local a=ctx.inputs[1] :: Types.Tensor
            if floatOnly and not DTypeDescriptor.IsFloating(a.dtype) then
                error(opName .. ": dtype " .. tostring(a.dtype) .. " is not floating point; cast to Float32 or Float64 first")
            end
            local out=ctx.outputs[1] :: Types.Tensor
            if not out then out=(Tensor :: Types.Tensor).new(a.shape,{dtype=a.dtype});ctx.outputs[1]=out end
            local dtype=a.dtype
            local byteSize=DTypeDescriptor.ByteSize(dtype)
            local n=a.numel
            local s,e=0,n
            if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
            if StrideMod.IsContiguous(a.shape, a.strides) then
            local readA = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
            local writeO = if dtype == F32DType then rawWriteF32 else Codec.Get(dtype).Write
            if e > s then
            walkUnary(a._storageHandle.storage, a.offset + s * byteSize, byteSize, readA, out._storageHandle.storage, s * byteSize, byteSize, writeO, e - s, apply)
            end
            return
            end
            if rawget(_G, "__lewaTorchStridedDisable") == nil then
                local readS = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
                local writeS = if dtype == F32DType then rawWriteF32 else Codec.Get(dtype).Write
                if walkUnaryStrided(a, out, s, e, readS, writeS, byteSize, byteSize, apply) then return end
            end
            for li=s,e-1 do
                if li % 1048576 == 0 and li > s and coroutine.isyieldable() then task.wait() end
local srcOff=IndexMod.LinearToOffset(a,li)
                local v=Access.ReadNumber(a._storageHandle.storage,dtype,a.offset+srcOff*byteSize)
                local spans=out._storageHandle.storage:GetSpans(li*byteSize,byteSize)
                Codec.Write(dtype,spans[1].buffer,spans[1].offset,apply(v))
            end
        end,
    }
    scalarFns[opName] = function(vals: {number}): number
        return fwd(vals[1])
    end
    return kernel
end
-- Task 104: rounding tie rules. The mode is a stable key from Types.RoundModeNames;
-- half_to_even is the default (banker's rounding).
local function roundCore(v: number, mode: string): number
    if v ~= v or v == math.huge or v == -math.huge then return v end
    local f = math.floor(v)
    local d = v - f
    if d < 0.5 then return f end
    if d > 0.5 then return f + 1 end
    if mode == "half_up" then return f + 1 end
    if mode == "half_down" then return f end
    if mode == "half_away_from_zero" then return if v >= 0 then f + 1 else f end
    if mode == "half_toward_zero" then return if v >= 0 then f else f + 1 end
    if mode == "half_to_odd" then return if f % 2 ~= 0 then f else f + 1 end
    return if f % 2 == 0 then f else f + 1
end
local function resolveRoundFwd(exec: Types.ExecutionContext): UnaryFn
    local nd: number = exec.roundNd or 0
    local mode: string = exec.roundMode or "half_to_even"
    if nd == 0 then
        return function(v: number): number return roundCore(v, mode) end
    end
    if nd >= 309 then
        return function(v: number): number return v end
    end
    if nd <= -324 then
        return function(v: number): number
            if v ~= v or v == math.huge or v == -math.huge then return v end
            return 0
        end
    end
    if nd > 0 then
        local scale = 10 ^ nd
        if scale == math.huge then
            return function(v: number): number return v end
        end
        return function(v: number): number
            if v ~= v or v == math.huge or v == -math.huge then return v end
            local x = v * scale
            if x == math.huge or x == -math.huge then return v end
            return roundCore(x, mode) / scale
        end
    end
    local divisor = 10 ^ (-nd)
    if divisor == math.huge then
        return function(v: number): number
            if v ~= v or v == math.huge or v == -math.huge then return v end
            return 0
        end
    end
    return function(v: number): number
        if v ~= v or v == math.huge or v == -math.huge then return v end
        return roundCore(v / divisor, mode) * divisor
    end
end
local LN2 = math.log(2)
local LN10 = math.log(10)
Registry.Register(makeUnaryKernel("sin", math.sin, nil, true))
Registry.Register(makeUnaryKernel("cos", math.cos, nil, true))
Registry.Register(makeUnaryKernel("tan", math.tan, nil, true))
Registry.Register(makeUnaryKernel("exp", math.exp, nil, true))
Registry.Register(makeUnaryKernel("sqrt", math.sqrt, nil, true))
Registry.Register(makeUnaryKernel("abs", math.abs))
Registry.Register(makeUnaryKernel("square", function(v) return v * v end))
Registry.Register(makeUnaryKernel("reciprocal", function(v) return 1 / v end, nil, true))
Registry.Register(makeUnaryKernel("log", math.log, nil, true))
Registry.Register(makeUnaryKernel("log2", function(v) return math.log(v) / LN2 end, nil, true))
Registry.Register(makeUnaryKernel("log10", function(v) return math.log(v) / LN10 end, nil, true))
Registry.Register(makeUnaryKernel("log1p", function(v) return math.log(1 + v) end, nil, true))
Registry.Register(makeUnaryKernel("sign", function(v) return if v > 0 then 1 elseif v < 0 then -1 else 0 end))
Registry.Register(makeUnaryKernel("floor", math.floor))
Registry.Register(makeUnaryKernel("ceil", math.ceil))
Registry.Register(makeUnaryKernel("round", function(v: number): number return roundCore(v, "half_to_even") end, resolveRoundFwd))
Registry.Register(makeUnaryKernel("frac", function(v) return v - (if v >= 0 then math.floor(v) else math.ceil(v)) end, nil, true))
local clampKernel: Kernel = {
    name="clamp",
    kind=Enums.KernelKind.Generic,
    signature={operation="clamp",dtype=nil,device=Enums.Device.CPU,inputCount=1,outputCount=1,kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(self,ctx:KernelContext)
        local a=ctx.inputs[1] :: Types.Tensor
        local loRaw, hiRaw = ctx.execution.minV, ctx.execution.maxV
        assert(loRaw ~= nil and hiRaw ~= nil, "clamp needs minV/maxV")
        local lo = loRaw :: number
        local hi = hiRaw :: number
        local out=ctx.outputs[1] :: Types.Tensor
        if not out then out=(Tensor :: Types.Tensor).new(a.shape,{dtype=a.dtype});ctx.outputs[1]=out end
        local dtype=a.dtype
        local byteSize=DTypeDescriptor.ByteSize(dtype)
        local n=a.numel
        local s,e=0,n
        if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
        if StrideMod.IsContiguous(a.shape, a.strides) then
        local readA = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
        local writeO = if dtype == F32DType then rawWriteF32 else Codec.Get(dtype).Write
        if e > s then
        walkUnary(a._storageHandle.storage, a.offset + s * byteSize, byteSize, readA, out._storageHandle.storage, s * byteSize, byteSize, writeO, e - s, function(v) return math.clamp(v, lo, hi) end)
        end
        return
        end
        if rawget(_G, "__lewaTorchStridedDisable") == nil then
            local readS = if dtype == F32DType then rawReadF32 else Access.NumberReader(dtype)
            local writeS = if dtype == F32DType then rawWriteF32 else Codec.Get(dtype).Write
            if walkUnaryStrided(a, out, s, e, readS, writeS, byteSize, byteSize, function(v) return math.clamp(v, lo, hi) end) then return end
        end
        for li=s,e-1 do
            if li % 1048576 == 0 and li > s and coroutine.isyieldable() then task.wait() end
local srcOff=IndexMod.LinearToOffset(a,li)
            local v=Access.ReadNumber(a._storageHandle.storage,dtype,a.offset+srcOff*byteSize)
            local spans=out._storageHandle.storage:GetSpans(li*byteSize,byteSize)
            Codec.Write(dtype,spans[1].buffer,spans[1].offset,math.clamp(v, lo, hi))
        end
    end,
}
Registry.Register(clampKernel)
return {
    ScalarFn = function(name: string): ((vals: {number}) -> number)?
        return scalarFns[name]
    end,
}
