--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.RepeatInterleave   (task 155; span rewrite task 200)
--
-- out[.., j, ..] = input[.., ceil(j / repeats), ..] along `dim`.
-- Implemented as index_select over an explicit index map, so autograd is inherited
-- (index_select's backward accumulates, which is exactly repeat_interleave's adjoint).
-- `repeats` is a positive integer or a 1-D tensor of per-element counts.
--
-- Task 200: the index map is written straight into the new tensor's storage
-- span (the Int64 `set_` path was the slow half of this op). The gather itself
-- is still `index_select`, so semantics and gradients are unchanged.
-- `_G.__lewaTorchRepeatInterleaveSlow = true` restores the `set_` writer.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Enums = Types.Enums
local SpanIO = require(script.Parent.SpanIO)

local Op = {}

function Op.Execute(self: Types.Tensor, repeats: Types.Tensor | number, dim: number?): Types.Tensor
	local TensorMod = require(script.Parent.Parent.Tensor)
	local d = dim or self.ndim
	assert(d >= 1 and d <= self.ndim, "repeat_interleave dim out of range")
	local n = self.shape[d]
	local map = {}
	if typeof(repeats) == "number" then
		local r = math.floor(repeats)
		assert(r >= 1 and r == repeats, "repeat_interleave repeats must be a positive integer")
		local at = 0
		for i = 1, n do
			for _ = 1, r do
				at += 1
				map[at] = i
			end
		end
	else
		assert(repeats ~= nil and repeats.numel == n, "repeat_interleave repeats tensor must have length shape[dim]")
		local at = 0
		for i = 1, n do
			local r = repeats:get({ i })
			assert(r >= 0 and r == math.floor(r), "repeat_interleave repeats must be non-negative integers")
			for _ = 1, r do
				at += 1
				map[at] = i
			end
		end
	end
	local count = #map
	assert(count >= 1, "repeat_interleave produced an empty result")
	local idx: Types.Tensor = TensorMod.new({ count }, { dtype = Enums.DType.Int64 })
	if rawget(_G, "__lewaTorchRepeatInterleaveSlow") ~= true then
		local write = SpanIO.makeWriter(idx)
		for i = 1, count do
			write(map[i])
		end
		rawset(_G, "__lewaTorchRepeatInterleaveFast", (rawget(_G, "__lewaTorchRepeatInterleaveFast") or 0) + 1)
	else
		for i = 1, count do
			idx:set_({ i }, map[i])
		end
	end
	rawset(_G, "__lewaTorchRepeatInterleave", (rawget(_G, "__lewaTorchRepeatInterleave") or 0) + 1)
	return self:index_select(d, idx)
end
return Op
