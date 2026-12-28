--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- DType.Descriptor
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type DType = Types.DType
type DTypeDescriptor = Types.DTypeDescriptor
type Representation = Types.Representation

local Enums = Types.Enums

local function make(name: DType, byteSize: number, rep: Representation, isFloat: boolean, isInt: boolean, isSigned: boolean, isBool: boolean, supportsGrad: boolean, label: string): DTypeDescriptor
    return {
        name = name,
        byteSize = byteSize,
        representation = rep,
        isFloatingPoint = isFloat,
        isInteger = isInt,
        isSigned = isSigned,
        isBoolean = isBool,
        supportsGrad = supportsGrad,
        label = label,
    }
end

local D = Enums.DType
local R = Enums.Representation

local descriptors: {[DType]: DTypeDescriptor} = {
    [D.Float16] = make(D.Float16, 2, R.Software, true, false, true, false, true, "Float16"),
    [D.Float32] = make(D.Float32, 4, R.Native, true, false, true, false, true, "Float32"),
    [D.Float64] = make(D.Float64, 8, R.Native, true, false, true, false, true, "Float64"),
    [D.BFloat16] = make(D.BFloat16, 2, R.Software, true, false, true, false, true, "BFloat16"),
    [D.Int8] = make(D.Int8, 1, R.Native, false, true, true, false, false, "Int8"),
    [D.Int16] = make(D.Int16, 2, R.Native, false, true, true, false, false, "Int16"),
    [D.Int32] = make(D.Int32, 4, R.Native, false, true, true, false, false, "Int32"),
    [D.Int64] = make(D.Int64, 8, R.Software, false, true, true, false, false, "Int64"),
    [D.Int128] = make(D.Int128, 16, R.Software, false, true, true, false, false, "Int128"),
    [D.UInt8] = make(D.UInt8, 1, R.Native, false, true, false, false, false, "UInt8"),
    [D.UInt16] = make(D.UInt16, 2, R.Native, false, true, false, false, false, "UInt16"),
    [D.UInt32] = make(D.UInt32, 4, R.Native, false, true, false, false, false, "UInt32"),
    [D.UInt64] = make(D.UInt64, 8, R.Software, false, true, false, false, false, "UInt64"),
    [D.UInt128] = make(D.UInt128, 16, R.Software, false, true, false, false, false, "UInt128"),
    [D.Bool] = make(D.Bool, 1, R.Native, false, false, false, true, false, "Bool"),
}

local Descriptor = {}

function Descriptor.Get(dtype: DType): DTypeDescriptor
    local d = descriptors[dtype]
    assert(d ~= nil, "DType.Descriptor.Get: unrecognized dtype "..tostring(dtype))
    return d
end

function Descriptor.All(): {DTypeDescriptor}
    local out = {}
    for _,v in pairs(descriptors) do table.insert(out, v) end
    return out
end

function Descriptor.ByteSize(dtype: DType): number
    return Descriptor.Get(dtype).byteSize
end

function Descriptor.Representation(dtype: DType): Representation
    return Descriptor.Get(dtype).representation
end

function Descriptor.IsFloating(dtype: DType): boolean
    return Descriptor.Get(dtype).isFloatingPoint
end

function Descriptor.IsInteger(dtype: DType): boolean
    return Descriptor.Get(dtype).isInteger
end

function Descriptor.Label(dtype: DType): string
    return Descriptor.Get(dtype).label
end

-- 685/694: one name -> dtype table. The factories and Tensor:to() disagreed - 'float64' worked in
-- zeros() and raised "cannot cast to unknown dtype" in to() - and the short aliases users type
-- ('f64', 'i32') failed everywhere. Every entry point resolves here.
local ALIASES: {[string]: DType} = {
    float16 = D.Float16, f16 = D.Float16, half = D.Float16,
    bfloat16 = D.BFloat16, bf16 = D.BFloat16,
    float32 = D.Float32, f32 = D.Float32, float = D.Float32, single = D.Float32,
    float64 = D.Float64, f64 = D.Float64, double = D.Float64,
    int8 = D.Int8, i8 = D.Int8, int16 = D.Int16, i16 = D.Int16,
    int32 = D.Int32, i32 = D.Int32, int64 = D.Int64, i64 = D.Int64, int128 = D.Int128,
    uint8 = D.UInt8, u8 = D.UInt8, uint16 = D.UInt16, u16 = D.UInt16,
    uint32 = D.UInt32, u32 = D.UInt32, uint64 = D.UInt64, u64 = D.UInt64, uint128 = D.UInt128,
    bool = D.Bool, boolean = D.Bool,
}

function Descriptor.FromName(name: string): DType?
    if name == nil then
        return nil
    end
    return ALIASES[string.lower(name)]
end

function Descriptor.NameList(): {string}
    local out = {}
    for k in pairs(ALIASES) do out[#out + 1] = k end
    table.sort(out)
    return out
end

function Descriptor.Exists(dtype: Types.DTypeSpec): boolean
    return (descriptors :: { [Types.DTypeSpec]: DTypeDescriptor })[dtype] ~= nil
end

-- Task 174ad: one resolver for every public dtype slot. A dtype is either an Enums.DType
-- value or a name/alias ('float64', 'f64', ...); an unknown name lists the names that work.
function Descriptor.Resolve(dtype: Types.DTypeSpec, context: string?): DType
    local label = context or "dtype"
    if type(dtype) == "string" then
        local found = Descriptor.FromName(dtype)
        assert(found ~= nil, string.format("%s: unknown dtype '%s'; known names are %s",
            label, dtype, table.concat(Descriptor.NameList(), ", ")))
        return found
    end
    assert(Descriptor.Exists(dtype), string.format("%s: expected an Enums.DType value or a dtype name, got %s",
        label, tostring(dtype)))
    return dtype :: DType
end

return Descriptor
