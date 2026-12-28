--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Storage.Access  scalar access with chunk boundary check
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type Storage = Types.Storage
type DType = Types.DType
local Enums = Types.Enums

local Codec = require(script.Parent.Parent.DType.Codec)
local Descriptor = require(script.Parent.Parent.DType.Descriptor)

local Access = {}

-- Task 174he: scalar access resolves one span without allocating a span table when the
-- storage offers GetSpanAt. A nil result means the scalar crosses a chunk boundary;
-- storages without GetSpanAt keep the GetSpans fallback and the same error message.
function Access.Read(storage: Storage, dtype: DType, byteOffset: number): number
    local byteSize = Descriptor.ByteSize(dtype)
    local buf, off
    local getAt = storage.GetSpanAt
    if getAt ~= nil then
        buf, off = getAt(storage, byteOffset, byteSize)
    else
        local spans = storage:GetSpans(byteOffset, byteSize)
        if #spans == 1 then
            buf = spans[1].buffer
            off = spans[1].offset
        end
    end
    if buf == nil or off == nil then
        error(("Scalar access crosses chunk boundary (dtype %s, offset %d, size %d)"):format(tostring(dtype), byteOffset, byteSize))
    end
    return Codec.Read(dtype, buf, off)
end

function Access.Write(storage: Storage, dtype: DType, byteOffset: number, value: number)
    local byteSize = Descriptor.ByteSize(dtype)
    local buf, off
    local getAt = storage.GetSpanAt
    if getAt ~= nil then
        buf, off = getAt(storage, byteOffset, byteSize)
    else
        local spans = storage:GetSpans(byteOffset, byteSize)
        if #spans == 1 then
            buf = spans[1].buffer
            off = spans[1].offset
        end
    end
    if buf == nil or off == nil then
        error(("Scalar access crosses chunk boundary (dtype %s, offset %d, size %d)"):format(tostring(dtype), byteOffset, byteSize))
    end
    Codec.Write(dtype, buf, off, value)
end

-- Legacy name: returns whatever the codec decodes (a word table for wide dtypes).
-- Use Access.ReadNumber when a Lua number is wanted.
function Access.ReadWide(storage: Storage, dtype: DType, byteOffset: number): number
    return Access.Read(storage, dtype, byteOffset)
end

-- Task 174gw: wide integer codecs (Int64/UInt64/Int128/UInt128) decode to word tables.
-- This is the one owner that folds them into Lua numbers; Tensor:get/item/to_table and
-- every kernel number reader below call it. Values outside the exactly representable
-- integer range fail loudly instead of silently rounding.
local MAX_EXACT = 9007199254740992
local U32N = 4294967296
local U32M = 4294967295
local RANGE_MSG = " scalar read exceeds exactly-representable Lua integer range; use Codec.Read for word access"
local function exactU64(hi: number, lo: number): number?
    if hi < 2097152 then return hi * U32N + lo end
    if hi == 2097152 and lo == 0 then return MAX_EXACT end
    return nil
end
local function scalar64(signed: boolean, hi: number, lo: number, label: string): number
    if not signed then
        local v = exactU64(hi, lo)
        if v == nil then error(label .. RANGE_MSG) end
        return v
    end
    if hi < 2147483648 then
        local v = exactU64(hi, lo)
        if v == nil then error(label .. RANGE_MSG) end
        return v
    end
    local carry = if lo == 0 then 1 else 0
    local m = exactU64((U32M - hi + carry) % U32N, (U32N - lo) % U32N)
    if m == nil then error(label .. RANGE_MSG) end
    return -m
end
function Access.ScalarNumber(dtype: DType, raw: Types.ScalarWord): number
    if type(raw) == "number" then return raw end
    assert(type(raw) == "table", "scalar read of wide dtype returned unusable value")
    local dt = Enums.DType
    if dtype == dt.Int64 or dtype == dt.UInt64 then
        assert(type(raw.lo) == "number" and type(raw.hi) == "number", "malformed 64-bit scalar")
        return scalar64(dtype == dt.Int64, raw.hi, raw.lo, if dtype == dt.Int64 then "Int64" else "UInt64")
    elseif dtype == dt.Int128 or dtype == dt.UInt128 then
        assert(type(raw.w0) == "number" and type(raw.w1) == "number" and type(raw.w2) == "number" and type(raw.w3) == "number", "malformed 128-bit scalar")
        local label = if dtype == dt.Int128 then "Int128" else "UInt128"
        if raw.w3 == 0 and raw.w2 == 0 then
            -- Int128.Encode writes numbers without sign extension, so small
            -- negatives arrive here; read low 64 bits as signed to round-trip.
            if dtype == dt.Int128 then
                return scalar64(true, raw.w1, raw.w0, label)
            end
            local v = exactU64(raw.w1, raw.w0)
            if v == nil then error(label .. RANGE_MSG) end
            return v
        end
        if dtype == dt.Int128 and raw.w3 == U32M and raw.w2 == U32M then
            return scalar64(true, raw.w1, raw.w0, label)
        end
        error(label .. RANGE_MSG)
    end
    error("scalar read returned non-numeric value")
end

-- A codec reader that returns Lua numbers for every dtype. Non-wide dtypes get the raw
-- codec function with no wrapper, so the f64/integer hot paths pay nothing; wide integer
-- dtypes fold the decoded words through Access.ScalarNumber.
function Access.NumberReader(dtype: DType): (buffer, number) -> number
    local read = Codec.Get(dtype).Read
    local dt = Enums.DType
    if dtype == dt.Int64 or dtype == dt.UInt64 or dtype == dt.Int128 or dtype == dt.UInt128 then
        return function(buf: buffer, off: number): number
            return Access.ScalarNumber(dtype, read(buf, off))
        end
    end
    return read
end

-- Single-value numeric read from storage (wide word tables folded).
function Access.ReadNumber(storage: Storage, dtype: DType, byteOffset: number): number
    return Access.ScalarNumber(dtype, Access.Read(storage, dtype, byteOffset))
end

-- Task 286/283: read `count` contiguous elements in one storage-span walk instead of one
-- Tensor:get per element. dtype-aware (Float32 and Int64 are the hot cases) and chunk-safe,
-- because it walks GetSpans rather than assuming a single buffer.
function Access.ReadFlat(storage: Storage, dtype: DType, byteOffset: number, count: number): { number }
    local vals = table.create(count)
    if count == 0 then
        return vals
    end
    local byteSize = Descriptor.ByteSize(dtype)
    local spans = storage:GetSpans(byteOffset, count * byteSize)
    local i = 0
    for _, sp in ipairs(spans) do
        local buf, off, rem = sp.buffer, sp.offset, sp.length
        while rem >= byteSize and i < count do
            i += 1
            local raw = Codec.Read(dtype, buf, off)
            -- Wide codecs (Int64, UInt64, Int128, UInt128) decode to word tables; fold them
            -- through Access.ScalarNumber, the same owner Tensor:get uses (task 174gw).
            vals[i] = if type(raw) == "table" then Access.ScalarNumber(dtype, raw) else raw
            off += byteSize
            rem -= byteSize
        end
    end
    assert(i == count, ("ReadFlat: span read short (%d/%d)"):format(i, count))
    return vals
end

return Access
