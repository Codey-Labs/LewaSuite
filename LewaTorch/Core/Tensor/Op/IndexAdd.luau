--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.IndexAdd   (task 155; span rewrite task 200)
--
-- out = input, then for every slice k of `src`: out[.., index[k], ..] += src[.., k, ..] along `dim`.
-- Duplicate entries of `index` ACCUMULATE.
--   d/d(input) = grad;  d/d(src) = index_select(grad, dim, index).
--
-- FAST PATH (task 200): contiguous Float32 input/src and a contiguous 1-D
-- index -> one span-to-span copy for the input and flat offset arithmetic for
-- the accumulate, instead of numel get/set_ calls. Anything else -- or
-- `_G.__lewaTorchIndexAddSlow = true` -- takes the original coordinate loop.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Enums = Types.Enums
local StrideMod = require(script.Parent.Parent.Stride)
local SpanIO = require(script.Parent.SpanIO)
local SpanEligibility = require(script.Parent.SpanEligibility)

local function forEachCoord(shape: { number }, fn: ({ number }) -> ())
	local nd = #shape
	if nd == 0 then
		fn({})
		return
	end
	local idx = table.create(nd, 1)
	while true do
		fn(idx)
		local d = nd
		while d >= 1 do
			idx[d] += 1
			if idx[d] <= shape[d] then break end
			idx[d] = 1
			d -= 1
		end
		if d < 1 then break end
	end
end

local Op = {}

function Op.Execute(self: Types.Tensor, dim: number, index: Types.Tensor, src: Types.Tensor): Types.Tensor
	local TensorMod = require(script.Parent.Parent.Tensor)
	local sh = self.shape
	assert(index.ndim == 1, "index_add index must be 1-D")
	assert(dim >= 1 and dim <= self.ndim, "index_add dim out of range")
	local k = index.shape[1]
	local want = table.clone(sh)
	want[dim] = k
	assert(table.concat(src.shape, ",") == table.concat(want, ","), "index_add src shape must be input shape with dim replaced by #index")
	local out: Types.Tensor = TensorMod.new(sh, { dtype = self.dtype })
	local didFast = false
	-- src.shape carries the geometry (index is 1-D and holds only axis offsets).
	local geo = SpanEligibility.Forward(sh, src.shape, dim)
	if geo ~= nil
		and rawget(_G, "__lewaTorchIndexAddSlow") ~= true
		and self.dtype == Enums.DType.Float32
		and index.dtype == Enums.DType.Float32
		and src.dtype == Enums.DType.Float32
		and StrideMod.IsContiguous(sh, self.strides)
		and StrideMod.IsContiguous(index.shape, index.strides)
		and StrideMod.IsContiguous(src.shape, src.strides)
	then
		local mid, inner, idLen, midInner = geo.mid, geo.inner, geo.idLen, geo.midInner
		local idxFlat = SpanIO.readAll(index, "index_add")
		for j = 1, k do
			local iv = idxFlat[j]
			assert(iv == math.floor(iv), "index_add index must be integral")
			local t = math.floor(iv)
			assert(t >= 1 and t <= mid, "index_add index out of range: " .. tostring(t))
			idxFlat[j] = t
		end
		local srcFlat = SpanIO.readAll(src, "index_add")
		if SpanIO.copyFlat(out, self) then
			local readAt, writeAt = SpanIO.makeAccessor(out, "index_add")
			for p = 0, src.numel - 1 do
				local ip = p % inner
				local rest = p // inner
				local o0 = rest // idLen
				local kk = rest % idLen
				local target = o0 * midInner + (idxFlat[kk + 1] - 1) * inner + ip
				writeAt(target, readAt(target) + srcFlat[p + 1])
			end
			didFast = true
			rawset(_G, "__lewaTorchIndexAddFast", (rawget(_G, "__lewaTorchIndexAddFast") or 0) + 1)
		end
	end
	if not didFast then
		forEachCoord(sh, function(c)
			out:set_(c, self:get(c))
		end)
		forEachCoord(src.shape, function(c)
			local iv = index:get({ c[dim] })
			assert(iv == math.floor(iv), "index_add index must be integral")
			local t = math.floor(iv)
			assert(t >= 1 and t <= sh[dim], "index_add index out of range: " .. tostring(t))
			local target = table.clone(c)
			target[dim] = t
			out:set_(target, out:get(target) + src:get(c))
		end)
	end
	if self.requires_grad or src.requires_grad then
		out.requires_grad = true
		out._op = "index_add"
		out._children = { self, src }
		out._backward = function(_self: Types.Tensor, grad: Types.Tensor): { Types.Tensor? }
			local intIdx: Types.Tensor = TensorMod.new({ k }, { dtype = Enums.DType.Int64 })
			for i = 1, k do intIdx:set_({ i }, index:get({ i })) end
			return { grad:clone(), grad:index_select(dim, intIdx) }
		end
	end
	rawset(_G, "__lewaTorchIndexAdd", (rawget(_G, "__lewaTorchIndexAdd") or 0) + 1)
	return out
end
return Op
