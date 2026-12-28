--!strict
--////////////////////////////////////////////////////////////////////
-- Parallel.Transport  message-safe tensor encoding for Actor tasks
--
-- Actors accept only plain data. Tensors travel as shape + strides +
-- dtype-name + raw-bytes string; dtypes round-trip through tostring names.
-- Packing reads elements (stride-correct for views); range assembly writes
-- linear spans (callers guarantee contiguity).
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
local Codec = require(script.Parent.Parent.Core.DType.Codec)
local Access = require(script.Parent.Parent.Core.Storage.Access)
local IndexMod = require(script.Parent.Parent.Core.Tensor.Index)
local StrideMod = require(script.Parent.Parent.Core.Tensor.Stride)
type TensorModule = {
    new: (shape: {number}, options: { dtype: Types.DType? }?) -> Types.Tensor,
}

local Transport = {}
local TensorCache: TensorModule? = nil
function Transport.SetTensorModule(m: TensorModule)
    TensorCache = m
end
function Transport.Preload(): TensorModule
    if TensorCache == nil then
        TensorCache = require(script.Parent.Parent.Core.Tensor.Tensor)
    end
    return TensorCache :: TensorModule
end
local nameCache: {[string]: Types.DType} = {}
function Transport.DecodeDType(name: string): Types.DType
    if next(nameCache) == nil then
        for _, d in pairs(Types.Enums.DType) do
            nameCache[tostring(d)] = d
        end
    end
    local found = nameCache[name]
    assert(found ~= nil, "Transport: unknown dtype " .. tostring(name))
    return found
end
-- Weight-cache identity: stable across views sharing one storage handle,
-- versioned on every mutation through any alias (see StorageHandle._hver).
-- Weak keys: dead tensors vanish; the counter never reuses ids.
local uuidCounter = 0
local handleUuids: {[Types.StorageHandle]: number} = setmetatable({}, {__mode = "k"})
local function uuidFor(handle: Types.StorageHandle): number
local u = handleUuids[handle]
if u == nil then uuidCounter += 1 u = uuidCounter handleUuids[handle] = u end
return u
end
function Transport.CacheIdentity(t: Types.Tensor): {uuid: number, hver: number, shape: {number}, strides: {number}, offset: number, dtypeName: string}
local h = (t :: Types.TensorPrivate)._storageHandle
return {
uuid = uuidFor(h),
hver = h._hver or 0,
shape = table.clone(t.shape),
strides = table.clone((t :: Types.TensorPrivate).strides),
offset = (t :: Types.TensorPrivate).offset,
dtypeName = tostring(t.dtype),
}
end
function Transport.CacheKey(id: {uuid: number, hver: number, shape: {number}, strides: {number}, offset: number, dtypeName: string}): string
return id.uuid .. ":" .. id.hver .. ":" .. table.concat(id.shape, "x") .. ":" .. table.concat(id.strides, ",") .. ":" .. id.offset .. ":" .. id.dtypeName
end
function Transport.EncodeTensor(t: Types.Tensor): Types.TensorPayload
    local storage = (t :: Types.TensorPrivate)._storageHandle.storage
    local offset = (t :: Types.TensorPrivate).offset
    local byteSize = DTypeDescriptor.ByteSize(t.dtype)
    local total = t.numel * byteSize
    local buf = buffer.create(total)
    local st = (t :: Types.TensorPrivate).strides
    local off = (t :: Types.TensorPrivate).offset
    local d1 = t.shape[1]
    local d2 = t.shape[2]
    local isT = t.ndim == 2 and d1 ~= nil and d2 ~= nil and st[1] == 1 and st[2] == d1 and off == 0
    if total > 0 and isT then
        local read = Codec.Get(t.dtype).Read
        local write = Codec.Get(t.dtype).Write
        local sp = storage:GetSpans(off, total)
        local si = 1
        local cbuf, cstart, cend, coff = sp[1].buffer, off, off + sp[1].length, sp[1].offset
        for k = 0, d1 - 1 do
            for j = 0, d2 - 1 do
                local addr = off + (j * d1 + k) * byteSize
                if addr < cstart or addr >= cend then
                    si = 1
                    local s0 = sp[1]
                    cbuf, cstart, cend, coff = s0.buffer, off, off + s0.length, s0.offset
                    while addr >= cend do
                        si += 1
                        local ssp = sp[si]
                        cbuf = ssp.buffer
                        cstart = cend
                        cend = cend + ssp.length
                        coff = ssp.offset
                    end
                end
                write(buf, (k * d2 + j) * byteSize, read(cbuf, coff + (addr - cstart)))
            end
        end
    elseif total > 0 and StrideMod.IsContiguous(t.shape, (t :: Types.TensorPrivate).strides) then
        local spans = storage:GetSpans(offset, total)
        local copied = 0
        for _, sp in ipairs(spans) do
            local n = math.min(sp.length, total - copied)
            buffer.copy(buf, copied, sp.buffer, sp.offset, n)
            copied += n
            if copied >= total then break end
        end
        assert(copied == total, "Transport: short encode")
    else
        for li = 0, t.numel - 1 do
            local srcOff = IndexMod.LinearToOffset(t, li)
            local v = Access.Read(storage, t.dtype, offset + srcOff * byteSize)
            Codec.Write(t.dtype, buf, li * byteSize, v)
        end
    end
    return {
        shape = table.clone(t.shape),
        strides = table.clone(t.strides),
        dtypeName = tostring(t.dtype),
        bytes = buffer.tostring(buf),
    }
end
function Transport.DecodeTensor(p: Types.TensorPayload): Types.Tensor
    assert(TensorCache ~= nil, "Transport: preload Tensor serially first")
    local Tensor = TensorCache :: TensorModule
    local dtype = Transport.DecodeDType(p.dtypeName)
    local t = Tensor.new(p.shape, {dtype = dtype})
    local byteSize = DTypeDescriptor.ByteSize(dtype)
    local total = t.numel * byteSize
    local raw = buffer.fromstring(p.bytes)
    assert(buffer.len(raw) == total, "Transport: payload length mismatch")
    local storage = (t :: Types.TensorPrivate)._storageHandle.storage
    local spans = storage:GetSpans(0, total)
    local copied = 0
    for _, sp in ipairs(spans) do
        local n = math.min(sp.length, total - copied)
        buffer.copy(sp.buffer, sp.offset, raw, copied, n)
        copied += n
        if copied >= total then break end
    end
    assert(copied == total, "Transport: short decode")
    return t
end
function Transport.PackRange(t: Types.Tensor, s: number, e: number): string
    local byteSize = DTypeDescriptor.ByteSize(t.dtype)
    local total = (e - s) * byteSize
    if total <= 0 then return "" end
    local storage = (t :: Types.TensorPrivate)._storageHandle.storage
    local spans = storage:GetSpans(s * byteSize, total)
    local out = buffer.create(total)
    local copied = 0
    for _, sp in ipairs(spans) do
        local n = math.min(sp.length, total - copied)
        buffer.copy(out, copied, sp.buffer, sp.offset, n)
        copied += n
        if copied >= total then break end
    end
    assert(copied == total, "Transport: short pack")
    return buffer.tostring(out)
end
function Transport.WriteRange(t: Types.Tensor, s: number, bytes: string)
    local byteSize = DTypeDescriptor.ByteSize(t.dtype)
    local raw = buffer.fromstring(bytes)
    local total = buffer.len(raw)
    if total == 0 then return end
    local storage = (t :: Types.TensorPrivate)._storageHandle.storage
    local spans = storage:GetSpans(s * byteSize, total)
    local copied = 0
    for _, sp in ipairs(spans) do
        local n = math.min(sp.length, total - copied)
        buffer.copy(sp.buffer, sp.offset, raw, copied, n)
        copied += n
        if copied >= total then break end
    end
    assert(copied == total, "Transport: short range write")
end
return Transport