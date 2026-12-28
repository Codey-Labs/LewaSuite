--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- IO.GGUF  Minimal GGUF v3 container reader/writer (F32/F16 tensors).
--
-- Conventions (llama.cpp compatible):
-- - little-endian throughout; header/KV/infos padded to 32 bytes and
--   every tensor payload starts at a 32-aligned offset.
-- - tensor dims are stored REVERSED (ggml memory order): a {2, 3} tensor
--   is recorded as dims [3, 2]. Reversed back on import.
-- - metadata we WRITE: string, boolean, number (as f64), keys sorted for
--   deterministic output. We READ a wider set (all sized scalars plus
--   flat arrays) so foreign files parse.
-- - BFloat16 has no GGUF counterpart: loud error by default, lossless
--   upcast to F32 with allowUpcast = true. Never silent.
-- - v1 scope: float weights only. Integer/quantized/bool tensors fail
--   loudly (their GGUF ids are deliberately not mapped).
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Enums = Types.Enums
local Descriptor = require(script.Parent.Parent.Core.DType.Descriptor)
local Codec = require(script.Parent.Parent.Core.DType.Codec)
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)

local GGUF = {}

export type GGUFMetadataValue = string | number | boolean | { number | string | boolean }
export type GGUFExportInfo = { name: string, revDims: {number}, dtypeId: number, data: buffer, offset: number? }
export type GGUFImportInfo = { name: string, shape: {number}, dtypeId: number, rel: number }
type StorageSpan = { buffer: buffer, offset: number, length: number }
type RawStorage = { GetSpans: (self: RawStorage, offset: number, length: number) -> { StorageSpan } }
type TensorWithStorage = Types.Tensor & { _storageHandle: { storage: RawStorage }, offset: number }

local MAGIC = 0x46554747
local VERSION = 3
local ALIGN = 32

local DTYPE_F32 = 0
local DTYPE_F16 = 1

local MT_BOOL = 7
local MT_STRING = 8
local MT_F64 = 12

local function padTo(n: number, align: number): number
    return (align - (n % align)) % align
end

local function writeU64(buf: buffer, off: number, v: number)
    buffer.writeu32(buf, off, v % 4294967296)
    buffer.writeu32(buf, off + 4, math.floor(v / 4294967296))
end

local function readU64(buf: buffer, off: number): number
    return buffer.readu32(buf, off) + buffer.readu32(buf, off + 4) * 4294967296
end

local function writeStr(buf: buffer, off: number, s: string): number
    writeU64(buf, off, #s)
    buffer.writestring(buf, off + 8, s)
    return 8 + #s
end

local function signConvert(v: number, bits: number): number
    local half = 2 ^ (bits - 1)
    if v >= half then return v - 2 * half end
    return v
end

local function dtypeToId(dtype: Types.DType, allowUpcast: boolean): number
    if dtype == Enums.DType.Float32 then return DTYPE_F32 end
    if dtype == Enums.DType.Float16 then return DTYPE_F16 end
    if dtype == Enums.DType.BFloat16 then
        assert(allowUpcast, "GGUF export: BFloat16 has no GGUF type (pass allowUpcast=true to store as F32)")
        return DTYPE_F32
    end
    error("GGUF export: unsupported dtype (v1: Float32/Float16 only)")
end

local function idToDtype(id: number, name: string): Types.DType
    if id == DTYPE_F32 then return Enums.DType.Float32 end
    if id == DTYPE_F16 then return Enums.DType.Float16 end
    error("GGUF import: unsupported tensor dtype id " .. tostring(id) .. " for tensor '" .. name .. "'")
end

local function tensorBytes(t: Types.Tensor, outDtype: Types.DType): buffer
    local ct: Types.Tensor = t
    if not t:is_contiguous() then ct = t:contiguous() end
    local inBs = Descriptor.ByteSize(t.dtype)
    local outBs = Descriptor.ByteSize(outDtype)
    local total = t.numel * outBs
    local out = buffer.create(total)
    if total == 0 then return out end
    local raw = ct :: TensorWithStorage
    local stor = raw._storageHandle.storage
    local base = raw.offset
    if t.dtype == outDtype then
        local spans = stor:GetSpans(base, total)
        local copied = 0
        for _, sp in ipairs(spans) do
            local n = math.min(sp.length, total - copied)
            buffer.copy(out, copied, sp.buffer, sp.offset, n)
            copied += n
            if copied >= total then break end
        end
        assert(copied == total, "GGUF export: short tensor")
    else
        local read = Codec.Get(t.dtype).Read
        local sp = stor:GetSpans(base, t.numel * inBs)
        local si = 1
        local cbuf, coff, crem = sp[1].buffer, sp[1].offset, sp[1].length
        local done = 0
        while done < t.numel do
            local m = crem // inBs
            assert(m >= 1, "GGUF export: span holds no whole element")
            for q = 1, m do
                buffer.writef32(out, done * outBs, read(cbuf, coff))
                done += 1
                coff += inBs
            end
            crem -= m * inBs
            if done < t.numel and crem == 0 then
                si += 1
                local ssp = sp[si]
                cbuf, coff, crem = ssp.buffer, ssp.offset, ssp.length
            end
        end
    end
    return out
end

export type GGUFEntry = Types.IOEntry
export type GGUFExportConfig = {version: number?, metadata: {[string]: string | number | boolean}?, allowUpcast: boolean?}
export type GGUFImport = Types.IOImport

function GGUF.Export(entries: {GGUFEntry}, config: GGUFExportConfig?): string
    assert(typeof(entries) == "table", "GGUF.Export: entries must be a table of {name=..., tensor=...}, got " .. typeof(entries))
    if config ~= nil then
        assert(typeof(config) == "table", "GGUF.Export: config must be a table, got " .. typeof(config))
    end
    local cfg = config or {}
    assert(cfg.version == nil or cfg.version == VERSION, "GGUF export: only version 3 is supported")
    local allowUpcast = cfg.allowUpcast == true
    local metadata: {[string]: string | number | boolean} = cfg.metadata or {}
    assert(typeof(metadata) == "table", "GGUF.Export: config.metadata must be a table, got " .. typeof(metadata))
    local infos: { GGUFExportInfo } = {}
    for i, e in ipairs(entries) do
        assert(typeof(e) == "table", "GGUF export: entry " .. tostring(i) .. " must be a table with name and tensor, got " .. typeof(e))
        assert(typeof(e.name) == "string" and #e.name > 0, "GGUF export: entry " .. tostring(i) .. " needs a non-empty name")
        local t = e.tensor
        assert(typeof(t) == "table" and t.shape ~= nil, "GGUF export: entry '" .. tostring(e.name) .. "' needs a tensor")
        local id = dtypeToId(t.dtype, allowUpcast)
        local outDtype = if id == DTYPE_F16 then Enums.DType.Float16 else Enums.DType.Float32
        local data = tensorBytes(t, outDtype)
        local revDims: {number} = {}
        for d = #t.shape, 1, -1 do table.insert(revDims, t.shape[d]) end
        table.insert(infos, {name = e.name, revDims = revDims, dtypeId = id, data = data})
    end
    local keys: {string} = {}
    for k in pairs(metadata) do table.insert(keys, k) end
    table.sort(keys)
    local kvLen = 0
    for _, k in ipairs(keys) do
        kvLen += 8 + #k + 4
        local v = metadata[k]
        if typeof(v) == "string" then kvLen += 8 + #v
        elseif typeof(v) == "boolean" then kvLen += 1
        elseif typeof(v) == "number" then kvLen += 8
        else error("GGUF export: metadata value for '" .. k .. "' must be string/boolean/number") end
    end
    local infoLen = 0
    for _, info in ipairs(infos) do
        infoLen += 8 + #info.name + 4 + 8 * #info.revDims + 4 + 8
    end
    local headerTotal = 24 + kvLen + infoLen
    local dataStart = headerTotal + padTo(headerTotal, ALIGN)
    local total = dataStart
    for _, info in ipairs(infos) do
        total += padTo(total, ALIGN) + buffer.len(info.data)
    end
    local buf = buffer.create(total)
    buffer.writeu32(buf, 0, MAGIC)
    buffer.writeu32(buf, 4, VERSION)
    writeU64(buf, 8, #infos)
    writeU64(buf, 16, #keys)
    local pos = 24
    for _, k in ipairs(keys) do
        pos += writeStr(buf, pos, k)
        local v = metadata[k]
        if typeof(v) == "string" then
            buffer.writeu32(buf, pos, MT_STRING)
            pos += writeStr(buf, pos + 4, v) + 4
        elseif typeof(v) == "boolean" then
            buffer.writeu32(buf, pos, MT_BOOL)
            buffer.writeu8(buf, pos + 4, if v then 1 else 0)
            pos += 5
        else
            buffer.writeu32(buf, pos, MT_F64)
            buffer.writef64(buf, pos + 4, v)
            pos += 12
        end
    end
    local dataPos = dataStart
    for _, info in ipairs(infos) do
        dataPos += padTo(dataPos, ALIGN)
        info.offset = dataPos - dataStart
        pos += writeStr(buf, pos, info.name)
        buffer.writeu32(buf, pos, #info.revDims)
        pos += 4
        for _, d in ipairs(info.revDims) do
            writeU64(buf, pos, d)
            pos += 8
        end
        buffer.writeu32(buf, pos, info.dtypeId)
        writeU64(buf, pos + 4, info.offset)
        pos += 12
        local n = buffer.len(info.data)
        buffer.copy(buf, dataPos, info.data, 0, n)
        dataPos += n
    end
    return buffer.tostring(buf)
end

local function checkRange(len: number, off: number, n: number, what: string)
    assert(off >= 0 and n >= 0 and off + n <= len, "GGUF import: truncated " .. what)
end

local function readScalar(buf: buffer, len: number, off: number, ty: number): (number | boolean, number)
    if ty == 0 then checkRange(len, off, 1, "u8") return buffer.readu8(buf, off), off + 1
    elseif ty == 1 then checkRange(len, off, 1, "i8") return signConvert(buffer.readu8(buf, off), 8), off + 1
    elseif ty == 2 then checkRange(len, off, 2, "u16") return buffer.readu16(buf, off), off + 2
    elseif ty == 3 then checkRange(len, off, 2, "i16") return signConvert(buffer.readu16(buf, off), 16), off + 2
    elseif ty == 4 then checkRange(len, off, 4, "u32") return buffer.readu32(buf, off), off + 4
    elseif ty == 5 then checkRange(len, off, 4, "i32") return signConvert(buffer.readu32(buf, off), 32), off + 4
    elseif ty == 6 then checkRange(len, off, 4, "f32") return buffer.readf32(buf, off), off + 4
    elseif ty == 7 then checkRange(len, off, 1, "bool") return buffer.readu8(buf, off) ~= 0, off + 1
    elseif ty == 10 then checkRange(len, off, 8, "u64") return readU64(buf, off), off + 8
    elseif ty == 11 then checkRange(len, off, 8, "i64") return signConvert(readU64(buf, off), 64), off + 8
    elseif ty == 12 then checkRange(len, off, 8, "f64") return buffer.readf64(buf, off), off + 8
    end
    error("GGUF import: unsupported metadata type " .. tostring(ty))
end

local function readMetaValue(buf: buffer, len: number, off: number, ty: number): (GGUFMetadataValue, number)
    if ty == 8 then
        checkRange(len, off, 8, "string len")
        local n = readU64(buf, off)
        checkRange(len, off + 8, n, "string bytes")
        return buffer.readstring(buf, off + 8, n), off + 8 + n
    elseif ty == 9 then
        checkRange(len, off, 12, "array head")
        local et = buffer.readu32(buf, off)
        local count = readU64(buf, off + 4)
        if et == 9 then error("GGUF import: nested arrays unsupported") end
        local arr: { GGUFMetadataValue } = {}
        local p = off + 12
        for _ = 1, count do
            local v: GGUFMetadataValue
            v, p = readScalar(buf, len, p, et)
            table.insert(arr, v)
        end
        return arr, p
    end
    return readScalar(buf, len, off, ty)
end

function GGUF.Import(blob: string): GGUFImport
    local buf = buffer.fromstring(blob)
    local len = buffer.len(buf)
    checkRange(len, 0, 24, "header")
    assert(buffer.readu32(buf, 0) == MAGIC, "GGUF import: bad magic")
    local version = buffer.readu32(buf, 4)
    assert(version == VERSION, "GGUF import: unsupported version " .. tostring(version))
    local nT = readU64(buf, 8)
    local nKV = readU64(buf, 16)
    local pos = 24
    local metadata: {[string]: GGUFMetadataValue} = {}
    for _ = 1, nKV do
        checkRange(len, pos, 8, "kv key len")
        local kn = readU64(buf, pos)
        checkRange(len, pos + 8, kn, "kv key")
        local k = buffer.readstring(buf, pos + 8, kn)
        pos += 8 + kn
        checkRange(len, pos, 4, "kv type")
        local ty = buffer.readu32(buf, pos)
        pos += 4
        local v: GGUFMetadataValue
        v, pos = readMetaValue(buf, len, pos, ty)
        metadata[k] = v
    end
    local infos: { GGUFImportInfo } = {}
    for _ = 1, nT do
        checkRange(len, pos, 8, "tensor name len")
        local nn = readU64(buf, pos)
        checkRange(len, pos + 8, nn, "tensor name")
        local name = buffer.readstring(buf, pos + 8, nn)
        pos += 8 + nn
        checkRange(len, pos, 4, "tensor ndims")
        local nd = buffer.readu32(buf, pos)
        pos += 4
        local rev: {number} = {}
        for _ = 1, nd do
            checkRange(len, pos, 8, "tensor dim")
            table.insert(rev, readU64(buf, pos))
            pos += 8
        end
        checkRange(len, pos, 12, "tensor dtype+offset")
        local did = buffer.readu32(buf, pos)
        local rel = readU64(buf, pos + 4)
        pos += 12
        local shape: {number} = {}
        for d = #rev, 1, -1 do table.insert(shape, rev[d]) end
        table.insert(infos, {name = name, shape = shape, dtypeId = did, rel = rel})
    end
    local dataStart = pos + padTo(pos, ALIGN)
    local entries: {Types.IOEntry} = {}
    for _, info in ipairs(infos) do
        local dt = idToDtype(info.dtypeId, info.name)
        local t = TensorMod.new(info.shape, {dtype = dt})
        local bs = Descriptor.ByteSize(dt)
        local total = t.numel * bs
        local abs = dataStart + info.rel
        checkRange(len, abs, total, "tensor data '" .. info.name .. "'")
        local stor = (t :: TensorWithStorage)._storageHandle.storage
        local spans = stor:GetSpans(0, total)
        local copied = 0
        for _, sp in ipairs(spans) do
            local n = math.min(sp.length, total - copied)
            buffer.copy(sp.buffer, sp.offset, buf, abs + copied, n)
            copied += n
            if copied >= total then break end
        end
        assert(copied == total, "GGUF import: short tensor '" .. info.name .. "'")
        table.insert(entries, {name = info.name, tensor = t})
    end
    return {entries = entries, metadata = metadata}
end

return GGUF
