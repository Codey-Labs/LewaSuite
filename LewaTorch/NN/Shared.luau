--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.Shared
--
-- Internal shared validators/constants. Single source required by Functional, Activations, Losses, Norm.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type Shape = Types.Shape

local function defaultNumber(value: number?, fallback: number): number
	if value == nil then
		return fallback
	end

	return value
end
local function toPair(
	value: number | {number}?,
	default: number
): {number}
	if value == nil then
		return {default, default}
	end

	if typeof(value) == "number" then
		return {value, value}
	end

	local t = value :: {number}

	return {t[1], t[2] or t[1]}
end
local function requirePositive(
	value: number,
	name: string
)
	if type(value) ~= "number" or value ~= value or value == math.huge then
		error(name .. " must be > 0 and a finite number, got " .. tostring(value), 3)
	end
	assert(value > 0, name .. " must be > 0, got " .. tostring(value))
end
local function validateProbability(
	value: number,
	name: string
)
	if type(value) ~= "number" or value ~= value then
		error(name .. " must be a number in [0, 1], got " .. tostring(value), 3)
	end
	assert(
		value >= 0 and value <= 1,
		name .. " must be in [0, 1], got " .. tostring(value)
	)
end
local function validateDimension(
	x: Tensor,
	dim: number
): number
	if type(x) ~= "table" or x.shape == nil then
		error("Dimension check needs a Tensor input, got " .. type(x), 3)
	end
	if type(dim) ~= "number" or dim ~= dim or dim == math.huge or dim == -math.huge or dim ~= math.floor(dim) then
		error("Dimension out of range: dim must be an integer, got " .. tostring(dim), 3)
	end
	local ndim = x.ndim

	local normalized = dim

	if normalized < 0 then
		normalized += ndim
	end

	assert(
		normalized >= 1 and normalized <= ndim,
		"Dimension out of range"
	)

	return normalized
end
local function validateNormalizedShape(
	x: Tensor,
	normalizedShape: Shape
)
	assert(
		#normalizedShape > 0,
		"normalizedShape cannot be empty"
	)

	assert(
		#normalizedShape <= x.ndim,
		"normalizedShape has too many dimensions"
	)

	local start = x.ndim - #normalizedShape + 1

	for i = 1, #normalizedShape do
		assert(
			x.shape[start + i - 1] == normalizedShape[i],
			"normalizedShape does not match input shape"
		)
	end
end
local function splitTensor(
	x: Tensor,
	dim: number
): (Tensor, Tensor)
	local size = x.shape[dim]

	assert(
		size % 2 == 0,
		"Tensor dimension must be divisible by 2"
	)

	local half = size // 2

	local first = x:narrow(
		dim,
		1,
		half
	)

	local second = x:narrow(
		dim,
		half + 1,
		half
	)

	return first, second
end
local GELU_COEFFICIENT = math.sqrt(2 / math.pi)
local EPSILON = 1e-7
local NORM_EPSILON = 1e-5
local Shared = {}
Shared.defaultNumber = defaultNumber
Shared.toPair = toPair
Shared.requirePositive = requirePositive
Shared.validateProbability = validateProbability
Shared.validateDimension = validateDimension
Shared.validateNormalizedShape = validateNormalizedShape
Shared.splitTensor = splitTensor
Shared.GELU_COEFFICIENT = GELU_COEFFICIENT
Shared.EPSILON = EPSILON
Shared.NORM_EPSILON = NORM_EPSILON
return Shared