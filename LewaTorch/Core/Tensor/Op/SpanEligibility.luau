--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.SpanEligibility   shared fast-path geometry (task 232)
--
-- One owner for the flat geometry used by the contiguous Float32 fast paths of
-- Op/ScatterAdd and Op/IndexAdd. `Forward(inputShape, indexShape, dim)` returns
-- the derived strides when the span arithmetic can address the target, or nil
-- when the shape template cannot be mapped onto the input slice. For ScatterAdd
-- `indexShape` is the scatter index tensor's shape; for IndexAdd it is
-- `src.shape` (the 1-D index holds only axis offsets, so src carries the
-- trailing extents and dim length). In both cases the trailing extent product
-- must not exceed the input's, and a partial inner extent stays eligible.
--////////////////////////////////////////////////////////////////////
local SpanEligibility = {}

export type Geometry = {
	mid: number,
	inner: number,
	idxInner: number,
	idLen: number,
	midInner: number,
}

function SpanEligibility.Forward(inputShape: { number }, indexShape: { number }, dim: number): Geometry?
	local nd = #inputShape
	if dim < 1 or dim > nd or #indexShape ~= nd then return nil end
	local mid = inputShape[dim]
	local idLen = indexShape[dim]
	if mid == nil or idLen == nil or mid <= 0 or idLen <= 0 then return nil end
	local inner = 1
	for d = dim + 1, nd do inner *= inputShape[d] end
	local idxInner = 1
	for d = dim + 1, nd do idxInner *= indexShape[d] end
	-- The flat position comes from the INDEX shape. A larger trailing extent
	-- than the input slice cannot be addressed by the span arithmetic.
	if idxInner > inner then return nil end
	return { mid = mid, inner = inner, idxInner = idxInner, idLen = idLen, midInner = mid * inner }
end

return SpanEligibility
