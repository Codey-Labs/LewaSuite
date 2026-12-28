--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- DType.Codec  generic dispatcher
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type DType = Types.DType
local Enums = Types.Enums

local Descriptor = require(script.Parent.Descriptor)

local Codec = {}

local codecs: {[DType]: {Read: (buffer, number) -> number, Write: (buffer, number, number) -> ()}} = {}

local function init()
    if next(codecs) ~= nil then return end
    -- Requires run here at module load (serial on every VM, including
    -- worker Actors) so no require ever executes in a parallel phase.
    local Float16 = require(script.Parent.Float16)
    local Float32 = require(script.Parent.Float32)
    local Float64 = require(script.Parent.Float64)
    local BFloat16 = require(script.Parent.BFloat16)
    local Int8 = require(script.Parent.Int8)
    local Int16 = require(script.Parent.Int16)
    local Int32 = require(script.Parent.Int32)
    local Int64 = require(script.Parent.Int64)
    local Int128 = require(script.Parent.Int128)
    local UInt8 = require(script.Parent.UInt8)
    local UInt16 = require(script.Parent.UInt16)
    local UInt32 = require(script.Parent.UInt32)
    local UInt64 = require(script.Parent.UInt64)
    local UInt128 = require(script.Parent.UInt128)
    local Bool = require(script.Parent.Bool)
    codecs[Enums.DType.Float16] = Float16
    codecs[Enums.DType.Float32] = Float32
    codecs[Enums.DType.Float64] = Float64
    codecs[Enums.DType.BFloat16] = BFloat16
    codecs[Enums.DType.Int8] = Int8
    codecs[Enums.DType.Int16] = Int16
    codecs[Enums.DType.Int32] = Int32
    codecs[Enums.DType.Int64] = Int64
    codecs[Enums.DType.Int128] = Int128
    codecs[Enums.DType.UInt8] = UInt8
    codecs[Enums.DType.UInt16] = UInt16
    codecs[Enums.DType.UInt32] = UInt32
    codecs[Enums.DType.UInt64] = UInt64
    codecs[Enums.DType.UInt128] = UInt128
    codecs[Enums.DType.Bool] = Bool
end
init()

function Codec.Get(dtype: DType)
    init()
    local c = codecs[dtype]
    assert(c ~= nil, "Codec.Get: no codec for "..tostring(dtype))
    return c
end

function Codec.Read(dtype: DType, buf: buffer, offset: number): number
    return Codec.Get(dtype).Read(buf, offset)
end

function Codec.Write(dtype: DType, buf: buffer, offset: number, value: number)
    Codec.Get(dtype).Write(buf, offset, value)
end

-- For wide types, return table; for numeric, return number
function Codec.ReadWide(dtype: DType, buf: buffer, offset: number): number
    local c = Codec.Get(dtype)
    if c.Read then
        return c.Read(buf, offset)
    else
        error("ReadWide not implemented for "..tostring(dtype))
    end
end

return Codec
