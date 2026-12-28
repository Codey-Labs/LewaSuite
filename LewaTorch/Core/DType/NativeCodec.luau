--!strict
--////////////////////////////////////////////////////////////////////
-- DType.NativeCodec  dispatch to native buffer ops where possible
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Types)
local Enums = Types.Enums
type DType = Types.DType

local NativeCodec = {}

local map: {[DType]: {Read: (buffer, number) -> number, Write: (buffer, number, number) -> ()}} = {}

function NativeCodec.Register(dtype: DType, codec: {Read: (buffer, number) -> number, Write: (buffer, number, number) -> ()})
    map[dtype] = codec
end

function NativeCodec.Get(dtype: DType)
    return map[dtype]
end

-- auto-register on require
local Float32 = require(script.Parent.Float32)
local Float64 = require(script.Parent.Float64)
local Int8 = require(script.Parent.Int8)
local Int16 = require(script.Parent.Int16)
local Int32 = require(script.Parent.Int32)
local UInt8 = require(script.Parent.UInt8)
local UInt16 = require(script.Parent.UInt16)
local UInt32 = require(script.Parent.UInt32)
local Bool = require(script.Parent.Bool)

NativeCodec.Register(Enums.DType.Float32, Float32)
NativeCodec.Register(Enums.DType.Float64, Float64)
NativeCodec.Register(Enums.DType.Int8, Int8)
NativeCodec.Register(Enums.DType.Int16, Int16)
NativeCodec.Register(Enums.DType.Int32, Int32)
NativeCodec.Register(Enums.DType.UInt8, UInt8)
NativeCodec.Register(Enums.DType.UInt16, UInt16)
NativeCodec.Register(Enums.DType.UInt32, UInt32)
NativeCodec.Register(Enums.DType.Bool, Bool)

return NativeCodec
