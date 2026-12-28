--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Bincount   (task 155; span rewrite task 200)
--
-- 1-D non-negative integer values -> counts. Length is max(max(value)+1, minlength).
-- Not differentiable: a histogram of indices has no useful gradient.
--
-- BINS ARE 0-BASED (task 343): a value of 0 lands in output slot 1, so
-- bincount([0,0,1,3]) = [2,1,0,1]. That is torch-compatible but the ONLY 0-based
-- index convention in this library — gather, scatter, scatter_add, index_select
-- and index_add are all 1-based. Pinned in VerificationExtra (task 343).
--
-- FAST PATH (task 200): a contiguous Float32 input is read in one span pass
-- instead of one `get` per element, and the counts are written straight into
-- the output span. Task 229: contiguous Int64 inputs use the same fast path via
-- Codec.Read + DTypeDescriptor.ByteSize (the value is folded through
-- Storage.Access.ScalarNumber), and an optional Float32/Float64 `weights` tensor
-- produces a weighted histogram. `_G.__lewaTorchBincountSlow = true` restores
-- the loop.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Enums = Types.Enums
local StrideMod = require(script.Parent.Parent.Stride)
local SpanIO = require(script.Parent.SpanIO)

-- Weighted Float32 accumulation rounds after each add in the slow loop (each set_
-- writes Float32); the fast path uses the same per-add rounding so both agree bit-for-bit.
local f32Scratch = buffer.create(4)
local function roundF32(v: number): number
	buffer.writef32(f32Scratch, 0, v)
	return buffer.readf32(f32Scratch, 0)
end

local Op = {}

function Op.Execute(self: Types.Tensor, minlength: number?, weights: Types.Tensor?, ...: number | Types.Tensor): Types.Tensor
	-- task 281: minlength is the first positional; task 229 adds one optional trailing
	-- weights tensor.
	if select("#", ...) > 0 then
		error("bincount takes minlength and an optional weights tensor: extra arguments are not accepted")
	end
	local TensorMod = require(script.Parent.Parent.Tensor)
	assert(self.ndim == 1, "bincount needs a 1-D tensor")
	local n = self.shape[1]
	if minlength ~= nil then
		assert(type(minlength) == "number" and minlength >= 0 and minlength == math.floor(minlength),
			"bincount minlength must be a non-negative integer")
	end
	if weights ~= nil then
		assert(type(weights) == "table" and weights.shape ~= nil and weights.dtype ~= nil, "bincount weights must be a Tensor")
		assert(weights.ndim == 1 and weights.shape[1] == n, "bincount weights must be 1-D with the same length as the input")
		assert(weights.dtype == Enums.DType.Float32 or weights.dtype == Enums.DType.Float64,
			"bincount weights must be Float32 or Float64")
	end
	local inputFast = (self.dtype == Enums.DType.Float32 or self.dtype == Enums.DType.Int64)
		and StrideMod.IsContiguous(self.shape, self.strides)
	local weightsFast = weights == nil
		or ((weights.dtype == Enums.DType.Float32 or weights.dtype == Enums.DType.Float64)
			and StrideMod.IsContiguous(weights.shape, weights.strides))
	local fast = rawget(_G, "__lewaTorchBincountSlow") ~= true and inputFast and weightsFast
	local values = if fast then SpanIO.readNumbers(self, "bincount") else table.create(n)
	local maxV = -1
	if fast then
		for i = 1, n do
			local v = values[i]
			assert(v >= 0 and v == math.floor(v), "bincount values must be non-negative integers, got " .. tostring(v))
			if v > maxV then maxV = v end
		end
	else
		for i = 1, n do
			local v = self:get({ i })
			assert(v >= 0 and v == math.floor(v), "bincount values must be non-negative integers, got " .. tostring(v))
			values[i] = v
			if v > maxV then maxV = v end
		end
	end
	local len = math.max(math.floor(maxV) + 1, minlength or 0)
	assert(len >= 1, "bincount needs minlength >= 1 when the input is empty")
	local outDtype = if weights ~= nil then weights.dtype else Enums.DType.Float32
	local out: Types.Tensor = TensorMod.new({ len }, { dtype = outDtype })
	if fast then
		local counts = table.create(len, 0)
		if weights ~= nil then
			local wv = SpanIO.readNumbers(weights, "bincount")
			local round = outDtype == Enums.DType.Float32
			for i = 1, n do
				local b = values[i] + 1
				local cur = counts[b] + wv[i]
				counts[b] = if round then roundF32(cur) else cur
			end
		else
			for i = 1, n do
				local b = values[i] + 1
				counts[b] += 1
			end
		end
		SpanIO.writeAll(out, counts, "bincount")
		rawset(_G, "__lewaTorchBincountFast", (rawget(_G, "__lewaTorchBincountFast") or 0) + 1)
	else
		out:zero_()
		for i = 1, n do
			local b = values[i] + 1
			local wv = if weights ~= nil then weights:get({ i }) else 1
			out:set_({ b }, out:get({ b }) + wv)
		end
	end
	rawset(_G, "__lewaTorchBincount", (rawget(_G, "__lewaTorchBincount") or 0) + 1)
	return out
end
return Op
