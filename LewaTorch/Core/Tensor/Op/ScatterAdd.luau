--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.ScatterAdd   (task 155; span rewrite task 200)
--
-- out = input, then for every position p of `index`: out[p with dim set to index[p]] += src[p].
-- Duplicate indices ACCUMULATE -- that is the difference from `scatter`.
-- Partial indices: `index` may have smaller trailing extents than the input. Writes
-- still target out[.., index[p], ..] keeping the index's own trailing coordinates, so
-- only the first `idxInner` trailing slots of the target slice are touched. The span
-- fast path (via `idxInner`) and the coordinate loop implement this identically.
-- Tensor-side op (the Topk precedent) so it can carry its own autograd:
--   d/d(input) = grad;  d/d(src) = gather(grad, dim, index).
--
-- FAST PATH (task 200): when input/index/src are contiguous Float32 and src
-- matches index shape, the copy is one span-to-span buffer.copy and the
-- accumulate is flat offset arithmetic over storage-span reads/writes instead
-- of numel get/set_ calls. Same assertions, same arithmetic. Anything else --
-- or `_G.__lewaTorchScatterAddSlow = true` -- takes the original coordinate loop.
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
	local nd = self.ndim
	assert(dim >= 1 and dim <= nd, "scatter_add dim out of range")
	-- Task 342: the ndim rule is deliberate (a scatter index carries one coordinate per
	-- dim), so keep it but name the shapes — a 1-D index against a 2-D input is the
	-- first mistake anyone makes here, and `index_add` accepts that shape.
	assert(index.ndim == nd,
		"scatter_add: index ndim (" .. index.ndim .. ") must match input ndim (" .. nd .. "); index ["
			.. table.concat(index.shape, "x") .. "] for input [" .. table.concat(sh, "x") .. "]")
	assert(#src.shape == #index.shape, "scatter_add src must match index shape")
	for d = 1, nd do
		assert(src.shape[d] == index.shape[d], "scatter_add src must match index shape exactly (dim " .. tostring(d) .. ": " .. tostring(src.shape[d]) .. " vs " .. tostring(index.shape[d]) .. ")")
	end
	local out: Types.Tensor = TensorMod.new(sh, { dtype = self.dtype })
	local didFast = false
	local geo = SpanEligibility.Forward(sh, index.shape, dim)
	if geo ~= nil
		and rawget(_G, "__lewaTorchScatterAddSlow") ~= true
		and self.dtype == Enums.DType.Float32
		and index.dtype == Enums.DType.Float32
		and src.dtype == Enums.DType.Float32
		and StrideMod.IsContiguous(sh, self.strides)
		and StrideMod.IsContiguous(index.shape, index.strides)
		and StrideMod.IsContiguous(src.shape, src.strides)
	then
		local mid, inner, idxInner, idLen, midInner = geo.mid, geo.inner, geo.idxInner, geo.idLen, geo.midInner
		local n = index.numel
		local srcFlat = SpanIO.readAll(src, "scatter_add")
		local idxFlat = SpanIO.readAll(index, "scatter_add")
		-- Validate before writing, so a bad index cannot leave a half-updated tensor.
		for p = 1, n do
			local v = idxFlat[p]
			assert(v == math.floor(v), "scatter_add index must be integral")
			local t = math.floor(v)
			assert(t >= 1 and t <= mid, "scatter_add index out of range: " .. tostring(t))
			idxFlat[p] = t
		end
		if SpanIO.copyFlat(out, self) then
			local readAt, writeAt = SpanIO.makeAccessor(out, "scatter_add")
			if idxInner == 1 and inner == 1 then
				for p = 0, n - 1 do
					local o0 = p // idLen
					local target = o0 * mid + idxFlat[p + 1] - 1
					writeAt(target, readAt(target) + srcFlat[p + 1])
				end
			else
				-- Flat position comes from the INDEX shape, so a partial trailing
				-- extent (idxInner < inner) writes only the first idxInner slots of
				-- the target slice, exactly as the coordinate loop does (task 234).
				for p = 0, n - 1 do
					local ip = p % idxInner
					local rest = p // idxInner
					local o0 = rest // idLen
					local target = o0 * midInner + (idxFlat[p + 1] - 1) * inner + ip
					writeAt(target, readAt(target) + srcFlat[p + 1])
				end
			end
			didFast = true
			rawset(_G, "__lewaTorchScatterAddFast", (rawget(_G, "__lewaTorchScatterAddFast") or 0) + 1)
		end
	end
	if not didFast then
		forEachCoord(sh, function(c)
			out:set_(c, self:get(c))
		end)
		forEachCoord(index.shape, function(c)
			local v = index:get(c)
			assert(v == math.floor(v), "scatter_add index must be integral")
			local t = math.floor(v)
			assert(t >= 1 and t <= sh[dim], "scatter_add index out of range: " .. tostring(t))
			local target = table.clone(c)
			target[dim] = t
			out:set_(target, out:get(target) + src:get(c))
		end)
	end
	if self.requires_grad or src.requires_grad then
		out.requires_grad = true
		out._op = "scatter_add"
		out._children = { self, src }
		out._backward = function(_self: Types.Tensor, grad: Types.Tensor): { Types.Tensor? }
			return { grad:clone(), grad:gather(dim, index) }
		end
	end
	rawset(_G, "__lewaTorchScatterAdd", (rawget(_G, "__lewaTorchScatterAdd") or 0) + 1)
	return out
end
return Op
