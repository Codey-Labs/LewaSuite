--!strict
--!optimize 2
-- Task 626: the two conv forward fast paths differed only in ways that had nothing to do with 2-D vs 3-D. conv2d still read its
-- operands through inline GetSpans loops written before Store.readFlat existed (three near-identical blocks: input, weight, bias),
-- and both paths carried their own copy of the same eligibility condition - three dtype checks and three contiguity checks, long
-- enough that the two copies could drift. 625 tunes this path, and tuning it in two places is how one of them gets missed.
--
-- What is shared here is everything shape-independent: the eligibility test and the operand reads. What stays separate is the
-- kernel loop itself, which is unrolled per rank on purpose - a generic N-d loop would pay an inner-loop branch per MAC, which is
-- the cost 623 removed.
local Types = require(script.Parent.Parent.Types)
local Enums = Types.Enums
type Tensor = Types.Tensor
local TensorStride = require(script.Parent.Parent.Core.Tensor.Stride)
local Store = require(script.Parent.Parent.Kernels.Store)

local M = {}

-- Eligibility for the contiguous gather path. inNumel/wNumel are the operand sizes in elements; the caller still requires
-- outNumel > 0 and endIdx > startIdx, which are about the work range rather than the operands.
--
-- Task 646: this used to admit Float32 only, and everything behind it was already dtype-agnostic - Store.readFlat decodes through
-- Codec.Get(dtype) and storeFlat encodes the same way, and the unrolled loop only ever touches Lua numbers. So f64 was falling through
-- to the generic input:get loop, which measured 5379.0 ns/MAC against f32's 35.0 on 1x8x30x30 (154x) and 23456 against 202 on conv3d
-- (116x). Admitting Float64 here is not a port: it is the same loop, the same order and the same operand reads, so the f64 result stays
-- bit-identical to the generic loop - which the 644 pin asserts against a forward-order double reference.
--
-- Deliberately Float32 and Float64 only. Integer and reduced-precision dtypes could take this path too, but their accumulate-and-write-back
-- semantics are a separate question, and a performance gate is not the place to settle it.
local FAST_DTYPES = { [Enums.DType.Float32] = true, [Enums.DType.Float64] = true }

function M.eligible(input: Tensor, weight: Tensor, out: Tensor, inNumel: number, wNumel: number): boolean
    if not (FAST_DTYPES[input.dtype] and FAST_DTYPES[weight.dtype] and FAST_DTYPES[out.dtype]) then return false end
    if not TensorStride.IsContiguous(input.shape, input.strides) then return false end
    if not TensorStride.IsContiguous(weight.shape, weight.strides) then return false end
    if not TensorStride.IsContiguous(out.shape, out.strides) then return false end
    return inNumel > 0 and wNumel > 0
end

function M.readOperands(input: Tensor, weight: Tensor, bias: Tensor?): ({number}, {number}, {number}?)
    return Store.readFlat(input), Store.readFlat(weight), (if bias ~= nil then Store.readFlat(bias) else nil)
end

return M
