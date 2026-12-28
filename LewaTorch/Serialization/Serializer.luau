--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Serialization.Serializer  versioned tensor round-trip
-- Layout: magic u32, version u32, dtypeIdx u32, ndim u32, dims u32[], raw bytes
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Enums = Types.Enums
local Mod = {}
local MAGIC = 0x53545244 -- "STRD"
local VERSION = 7
local DTYPES = {
    Enums.DType.Float16, Enums.DType.Float32, Enums.DType.Float64, Enums.DType.BFloat16,
    Enums.DType.Int8, Enums.DType.Int16, Enums.DType.Int32, Enums.DType.Int64, Enums.DType.Int128,
    Enums.DType.UInt8, Enums.DType.UInt16, Enums.DType.UInt32, Enums.DType.UInt64, Enums.DType.UInt128,
    Enums.DType.Bool,
}
local function dtypeIndex(dtype: Types.DType): number
    for i, d in ipairs(DTYPES) do if d == dtype then return i end end
    error("Serializer: unsupported dtype")
end
function Mod.Save(tensor: Types.Tensor): buffer
    if typeof(tensor) ~= "table" or tensor.shape == nil then
        error("Serializer.Save: expected a Tensor, got " .. typeof(tensor), 2)
    end
    local Size = require(script.Parent.Parent.Core.DType.Size)
    local src: Types.Tensor = if tensor:is_contiguous() then tensor else tensor:contiguous()
    local raw = src:to_buffer()
    local totalBytes = src.numel * Size.Of(src.dtype)
    assert(buffer.len(raw) == totalBytes, "Serializer: to_buffer length mismatch")
    local header = 16 + 4 * src.ndim
    local out = buffer.create(header + totalBytes)
    buffer.writeu32(out, 0, MAGIC)
    buffer.writeu32(out, 4, VERSION)
    buffer.writeu32(out, 8, dtypeIndex(src.dtype))
    buffer.writeu32(out, 12, src.ndim)
    for i = 1, src.ndim do buffer.writeu32(out, 16 + (i - 1) * 4, src.shape[i]) end
    buffer.copy(out, header, raw, 0, totalBytes)
    return out
end
function Mod.Load(buf: buffer): Types.Tensor
    if typeof(buf) ~= "buffer" then
        error("Serializer.Load: expected a buffer, got " .. typeof(buf), 2)
    end
    assert(buffer.len(buf) >= 16, "Serializer: truncated header")
    assert(buffer.readu32(buf, 0) == MAGIC, "Serializer: bad magic")
    assert(buffer.readu32(buf, 4) == VERSION, "Serializer: version mismatch")
    local di = buffer.readu32(buf, 8)
    assert(di >= 1 and di <= #DTYPES, "Serializer: bad dtype")
    local nd = buffer.readu32(buf, 12)
    assert(buffer.len(buf) >= 16 + 4 * nd, "Serializer: truncated shape")
    local shape: {number} = {}
    for i = 1, nd do shape[i] = buffer.readu32(buf, 16 + (i - 1) * 4) end
    local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
    local t = Tensor.new(shape, {dtype = DTYPES[di]})
    local Size = require(script.Parent.Parent.Core.DType.Size)
    local totalBytes = t.numel * Size.Of(t.dtype)
    assert(buffer.len(buf) == 16 + 4 * nd + totalBytes, "Serializer: truncated data")
    local dataOff = 16 + 4 * nd
    local storage = (t :: Types.TensorPrivate)._storageHandle.storage
    local spans = storage:GetSpans(0, totalBytes)
    local copied = 0
    for _, sp in ipairs(spans) do
        local n = math.min(sp.length, totalBytes - copied)
        buffer.copy(sp.buffer, sp.offset, buf, dataOff + copied, n)
        copied += n
        if copied >= totalBytes then break end
    end
    assert(copied == totalBytes, "Serializer: short copy")
    return t
end
function Mod.Version() return "6.0.0" end
return Mod
