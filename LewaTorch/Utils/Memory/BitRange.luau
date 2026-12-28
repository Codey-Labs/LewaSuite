--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Utils.MemoryUtils.BitRange
--
-- Returns the minimum and maximum representable values, bit width,
-- and other properties for each LewaTorch data type.
--
-- This is pure information — does NOT modify tensors or data.
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
local Enums = Types.Enums

-- Cache the result for each dtype to avoid recomputing
type BitRangeResult = Types.BitRangeResult
type DType = Types.DType
local cache = {} :: {[DType]: BitRangeResult}

-- Store all results for ListAll
local allResults = {} :: {[DType]: BitRangeResult}

local function buildRange(dtype: DType): BitRangeResult
	if dtype == Enums.DType.Int8 then
		return {
			min = -128,
			max = 127,
			bits = 8,
			signed = true,
			isFloat = false,
			isInteger = true,
			isBoolean = false,
			label = "Int8",
		}
	elseif dtype == Enums.DType.Int16 then
		return {
			min = -32768,
			max = 32767,
			bits = 16,
			signed = true,
			isFloat = false,
			isInteger = true,
			isBoolean = false,
			label = "Int16",
		}
	elseif dtype == Enums.DType.Int32 then
		return {
			min = -2147483648,
			max = 2147483647,
			bits = 32,
			signed = true,
			isFloat = false,
			isInteger = true,
			isBoolean = false,
			label = "Int32",
		}
	elseif dtype == Enums.DType.Int64 then
		return {
			min = -9223372036854775808,
			max = 9223372036854775807,
			bits = 64,
			signed = true,
			isFloat = false,
			isInteger = true,
			isBoolean = false,
			label = "Int64",
		}
	elseif dtype == Enums.DType.Int128 then
		return {
			min = -1.7e38, -- Approximate, actual is ~1.7e38
			max = 1.7e38,
			bits = 128,
			signed = true,
			isFloat = false,
			isInteger = true,
			isBoolean = false,
			label = "Int128",
		}
	elseif dtype == Enums.DType.UInt8 then
		return {
			min = 0,
			max = 255,
			bits = 8,
			signed = false,
			isFloat = false,
			isInteger = true,
			isBoolean = false,
			label = "UInt8",
		}
	elseif dtype == Enums.DType.UInt16 then
		return {
			min = 0,
			max = 65535,
			bits = 16,
			signed = false,
			isFloat = false,
			isInteger = true,
			isBoolean = false,
			label = "UInt16",
		}
	elseif dtype == Enums.DType.UInt32 then
		return {
			min = 0,
			max = 4294967295,
			bits = 32,
			signed = false,
			isFloat = false,
			isInteger = true,
			isBoolean = false,
			label = "UInt32",
		}
	elseif dtype == Enums.DType.UInt64 then
		return {
			min = 0,
			max = 18446744073709551615,
			bits = 64,
			signed = false,
			isFloat = false,
			isInteger = true,
			isBoolean = false,
			label = "UInt64",
		}
	elseif dtype == Enums.DType.UInt128 then
		return {
			min = 0,
			max = 3.4e38, -- Approximate, actual is ~3.4e38
			bits = 128,
			signed = false,
			isFloat = false,
			isInteger = true,
			isBoolean = false,
			label = "UInt128",
		}
	elseif dtype == Enums.DType.Float16 then
		return {
			min = -65504,
			max = 65504,
			bits = 16,
			signed = true,
			isFloat = true,
			isInteger = false,
			isBoolean = false,
			label = "Float16",
			smallestPositive = 6.0e-5,
			epsilon = 0.0009765625, -- 2^-10
		}
	elseif dtype == Enums.DType.Float32 then
		return {
			min = -3.402823466e38,
			max = 3.402823466e38,
			bits = 32,
			signed = true,
			isFloat = true,
			isInteger = false,
			isBoolean = false,
			label = "Float32",
			smallestPositive = 1.401298464e-45,
			epsilon = 1.192092896e-7, -- 2^-23
		}
	elseif dtype == Enums.DType.Float64 then
		return {
			min = -1.7976931348623157e308,
			max = 1.7976931348623157e308,
			bits = 64,
			signed = true,
			isFloat = true,
			isInteger = false,
			isBoolean = false,
			label = "Float64",
			smallestPositive = 5.0e-324,
			epsilon = 2.220446049250313e-16, -- 2^-52
		}
	elseif dtype == Enums.DType.BFloat16 then
		return {
			min = -3.38953139e38,
			max = 3.38953139e38,
			bits = 16,
			signed = true,
			isFloat = true,
			isInteger = false,
			isBoolean = false,
			label = "BFloat16",
			smallestPositive = 9.183549615e-41, -- 2^-126
			epsilon = 0.0078125, -- 2^-7
		}
	elseif dtype == Enums.DType.Bool then
		return {
			min = 0,
			max = 1,
			bits = 1,
			signed = false,
			isFloat = false,
			isInteger = false,
			isBoolean = true,
			label = "Bool",
		}
	else
		error("BitRange: Unknown dtype: " .. tostring(dtype))
	end
end

-- Public API
local BitRange = {}

function BitRange.Get(dtype: DType)
	if cache[dtype] then
		return cache[dtype]
	end
	local range = buildRange(dtype)
	cache[dtype] = range
	allResults[dtype] = range
	return range
end

--- Returns a table mapping each DType to its BitRangeResult.
--- @return {[DType]: BitRangeResult}
function BitRange.ListAll()
	-- Ensure all dtypes are cached
	local dtypes = {
		Enums.DType.Int8,
		Enums.DType.Int16,
		Enums.DType.Int32,
		Enums.DType.Int64,
		Enums.DType.Int128,
		Enums.DType.UInt8,
		Enums.DType.UInt16,
		Enums.DType.UInt32,
		Enums.DType.UInt64,
		Enums.DType.UInt128,
		Enums.DType.Float16,
		Enums.DType.Float32,
		Enums.DType.Float64,
		Enums.DType.BFloat16,
		Enums.DType.Bool,
	}

	for _, dtype in ipairs(dtypes) do
		if not cache[dtype] then
			BitRange.Get(dtype)
		end
	end

	return allResults
end

--- Returns a sorted list of all dtype labels with their ranges.
--- @return {{label: string, min: number, max: number, bits: number}}
function BitRange.ListAllSorted()
	local results = BitRange.ListAll()
	local list = {}

	for dtype, range in pairs(results) do
		table.insert(list, {
			dtype = dtype,
			label = range.label,
			min = range.min,
			max = range.max,
			bits = range.bits,
			signed = range.signed,
			isFloat = range.isFloat,
			isInteger = range.isInteger,
			isBoolean = range.isBoolean,
		})
	end

	-- Sort by bit width, then by label
	table.sort(list, function(a: BitRangeResult, b: BitRangeResult)
		if a.bits ~= b.bits then
			return a.bits < b.bits
		end
		return a.label < b.label
	end)

	return list
end

function BitRange.Min(dtype: DType)
	return BitRange.Get(dtype).min
end

function BitRange.Max(dtype: DType)
	return BitRange.Get(dtype).max
end

function BitRange.Bits(dtype: DType)
	return BitRange.Get(dtype).bits
end

function BitRange.IsSigned(dtype: DType)
	return BitRange.Get(dtype).signed
end

function BitRange.IsFloat(dtype: DType)
	return BitRange.Get(dtype).isFloat
end

function BitRange.IsInteger(dtype: DType)
	return BitRange.Get(dtype).isInteger
end

function BitRange.IsBoolean(dtype: DType)
	return BitRange.Get(dtype).isBoolean
end

function BitRange.Clamp(value: number, dtype: DType)
	local range = BitRange.Get(dtype)
	if value < range.min then return range.min end
	if value > range.max then return range.max end
	return value
end

function BitRange.CanRepresent(value: number, dtype: DType)
	local range = BitRange.Get(dtype)
	return value >= range.min and value <= range.max
end

return BitRange