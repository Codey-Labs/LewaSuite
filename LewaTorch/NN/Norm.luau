--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.Norm
--
-- Normalization primitives. Single source; Functional re-exports.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type Shape = Types.Shape

local Shared = require(script.Parent.Shared)
local validateNormalizedShape = Shared.validateNormalizedShape
local EPSILON = Shared.EPSILON
local NORM_EPSILON = Shared.NORM_EPSILON
local Norm = {}
function Norm.layer_norm(
	x: Tensor,
	normalizedShape: Shape,
	weight: Tensor?,
	bias: Tensor?,
	eps: number?
): Tensor
	local epsilon = eps or NORM_EPSILON

	assert(
		epsilon > 0,
		"LayerNorm epsilon must be > 0"
	)

	validateNormalizedShape(
		x,
		normalizedShape
	)

	-- The current Tensor reduction API is dimension-oriented.
	-- Reduce the normalized dimensions while retaining them.

	local firstDim =
		x.ndim - #normalizedShape + 1

	local mean = x

	for d = x.ndim, firstDim, -1 do
		mean = mean:mean(d, true)
	end

	local centered = x:sub(
		mean:expand(x.shape)
	)

	local variance = centered:pow(2)

	for d = x.ndim, firstDim, -1 do
		variance = variance:mean(d, true)
	end

	local normalized = centered:div(
		variance
			:add(epsilon)
			:sqrt()
			:expand(x.shape)
	)

	if weight ~= nil then
		normalized = normalized:mul(weight)
	end

	if bias ~= nil then
		normalized = normalized:add(bias)
	end

	return normalized
end
function Norm.rms_norm(
	x: Tensor,
	normalizedShape: Shape,
	weight: Tensor?,
	eps: number?
): Tensor
	local epsilon = eps or NORM_EPSILON

	assert(
		epsilon > 0,
		"RMSNorm epsilon must be > 0"
	)

	validateNormalizedShape(
		x,
		normalizedShape
	)

	local firstDim =
		x.ndim - #normalizedShape + 1

	local meanSquare = x:pow(2)

	for d = x.ndim, firstDim, -1 do
		meanSquare = meanSquare:mean(d, true)
	end

	local normalized = x:div(
		meanSquare
			:add(epsilon)
			:sqrt()
			:expand(x.shape)
	)

	if weight ~= nil then
		normalized = normalized:mul(weight)
	end

	return normalized
end
function Norm.group_norm(
	x: Tensor,
	numGroups: number,
	weight: Tensor?,
	bias: Tensor?,
	eps: number?
): Tensor
	local epsilon = eps or NORM_EPSILON

	assert(
		x.ndim >= 2,
		"GroupNorm requires at least 2 dimensions"
	)

	assert(
		numGroups > 0 and numGroups % 1 == 0,
		"numGroups must be a positive integer"
	)

	local channels = x.shape[2]

	assert(
		channels % numGroups == 0,
		"Channels must be divisible by numGroups"
	)

	-- This function establishes the public API.
	-- A dedicated GroupNorm Operation can replace the implementation
	-- later without changing callers.

	local channelsPerGroup = channels // numGroups

	local groupedShape = table.clone(x.shape)

	groupedShape[2] = numGroups
	table.insert(
		groupedShape,
		3,
		channelsPerGroup
	)

	local grouped = x:reshape(groupedShape)

	local mean = grouped:mean(3, true)

	local centered = grouped:sub(
		mean:expand(grouped.shape)
	)

	local variance = centered
		:pow(2)
		:mean(3, true)

	local normalized = centered:div(
		variance
			:add(epsilon)
			:sqrt()
			:expand(grouped.shape)
	)

	normalized = normalized:reshape(
		x.shape
	)

	if weight ~= nil then
		normalized = normalized:mul(weight)
	end

	if bias ~= nil then
		normalized = normalized:add(bias)
	end

	return normalized
end
-- Tensor <-> FlowTensor<T> bridge: every function below accepts flow
-- tensors (returning FlowTensor<T>) or plain tensors (unchanged).
require(script.Parent.Parent.Flow.Interop).WrapModule(Norm, require(script.Parent.Parent.Flow.FlowTensor))
return Norm