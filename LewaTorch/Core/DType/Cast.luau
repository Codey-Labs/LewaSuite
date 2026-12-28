--!strict
--!optimize 2

--////////////////////////////////////////////////////////////////////
-- DType.Cast
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)

type DType = Types.DType

local Enums = Types.Enums
local Cast = {}

local function clamp(value: number, minValue: number, maxValue: number): number
	if value < minValue then
		return minValue
	end

	if value > maxValue then
		return maxValue
	end

	return value
end

local function trunc(value: number): number
	if value >= 0 then
		return math.floor(value)
	end

	return math.ceil(value)
end

local function castInteger(
	value: number,
	minValue: number,
	maxValue: number
): number
	-- NaN
	if value ~= value then
		return 0
	end

	-- +inf / -inf
	if value == math.huge then
		return maxValue
	end

	if value == -math.huge then
		return minValue
	end

	-- Numeric conversion to integer semantics.
	value = trunc(value)

	-- Saturating conversion.
	return clamp(value, minValue, maxValue)
end

function Cast.CanCast(from: DType, to: DType): boolean
	return true
end

function Cast.CastNumber(
	value: number,
	from: DType,
	to: DType
): number
	-- Same dtype: no work.
	if from == to then
		return value
	end

	-- ////////////////////////////////////////////////////////////////
	-- BOOL
	-- ////////////////////////////////////////////////////////////////

	if to == Enums.DType.Bool then
		if value ~= value then
			return 0
		end

		return if value == 0 then 0 else 1
	end

	-- ////////////////////////////////////////////////////////////////
	-- SIGNED INTEGER
	-- ////////////////////////////////////////////////////////////////

	if to == Enums.DType.Int8 then
		return castInteger(value, -128, 127)
	end

	if to == Enums.DType.Int16 then
		return castInteger(value, -32768, 32767)
	end

	if to == Enums.DType.Int32 then
		return castInteger(value, -2147483648, 2147483647)
	end

	-- ////////////////////////////////////////////////////////////////
	-- UNSIGNED INTEGER
	-- ////////////////////////////////////////////////////////////////

	if to == Enums.DType.UInt8 then
		return castInteger(value, 0, 255)
	end

	if to == Enums.DType.UInt16 then
		return castInteger(value, 0, 65535)
	end

	if to == Enums.DType.UInt32 then
		return castInteger(value, 0, 4294967295)
	end

	-- ////////////////////////////////////////////////////////////////
	-- FLOATING POINT
	-- ////////////////////////////////////////////////////////////////

	if to == Enums.DType.Float16
		or to == Enums.DType.Float32
		or to == Enums.DType.Float64
		or to == Enums.DType.BFloat16 then
		return value
	end

	-- Int64 / UInt64 / Int128 / UInt128 may eventually
	-- require dedicated wide-value conversion paths rather than
	-- number-only conversion.
	return value
end

return Cast