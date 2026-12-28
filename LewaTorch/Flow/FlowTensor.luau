--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Flow.FlowTensor  custom-element tensors, v2
--
-- The element array is the source of truth. The numeric Tensor used by
-- interop, printing and the main autograd graph is built LAZILY, on the
-- first read of `.tensor` / `:to_tensor()` / `:toString()`, and cached
-- until an in-place op invalidates it. v1 rebuilt it after every op with
-- one `set_` per element, which was the dominant cost of every forward.
--
-- Backward is analytic:
--   * add/sub/mul/div/pow/neg, matmul, sum/mean have built-in rules that
--     use the flow's own element ops, so they stay correct for rings that
--     are not numbers (complex, dual, quantized, tropical).
--   * A custom op can override any rule with `autograd[name] = fn`, the
--     signature from the Flow showcase: fn(g, a, b) -> ga, gb.
--   * Only ops with no rule and no built-in (delegated Tensor methods,
--     custom ops without autograd) fall back to central finite differences.
-- Gradients stay element-typed (T) until read; `.grad` is a FlowTensor so
-- `.grad:get({1,1}).v` / `.grad.tensor` both work.
--
-- Binary elementwise ops broadcast (right-aligned, size-1 dims expand) and
-- the backward pass sums a broadcast gradient back down to its operand.
-- v2 limits: matmul is 2D, sum/mean are reduce-all.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local Enums = Types.Enums

-- Flow modules hold one runtime flow each, so the custom element type is
-- opaque here. Typed code uses the public FlowTensor<T> methods in Types;
-- inside the module Elem names that dynamic element value.
type Elem = Types.RuntimeValue
type Flow = Types.FlowInstance<Elem>
type FT = Types.FlowTensor<Elem>
type Operand = FT | Types.Tensor | number | Elem
type TensorLike = { shape: Types.Shape, numel: number, to_table: () -> {number} }
type Replay = (E: {{Elem}}) -> {Elem}
type Node = FT & {
	_flow: Flow,
	_kind: string,
	_op: string,
	_arg: Elem?,
	_argElem: Elem?,
	_argElems: {Elem}?,
	_fwd: Replay?,
	_cache: Types.Tensor?,
	_unary: boolean?,
	_shapeIdentity: boolean?,
	_mask: {boolean}?,
	_map: {number}?,
	_dims: {number}?,
	_keep: boolean?,
	_argIndex: {number}?,
	_scan: {dim: number?, outer: number, n: number, inner: number}?,
	_index: number?,
}

local mfloor = math.floor
local msqrt = math.sqrt
local mexp = math.exp
local mlog = math.log
local CLONE = table.clone
local CREATE = table.create

local FlowTensor = {}

--////////////////////////////////////////////////////////////////////
-- Shape helpers
--////////////////////////////////////////////////////////////////////
local function contigStrides(shape: Types.Shape): {number}
	local s: {number} = CREATE(#shape)
	local acc = 1
	for d = #shape, 1, -1 do
		s[d] = acc
		acc *= shape[d]
	end
	return s
end

local function numelOf(shape: Types.Shape): number
	local n = 1
	for i = 1, #shape do n *= shape[i] end
	return n
end

local function decode(li: number, shape: Types.Shape, strides: {number}): {number}
	local idx: {number} = CREATE(#shape, 1)
	local r = li
	for d = 1, #shape do
		local c = mfloor(r / strides[d])
		r -= c * strides[d]
		idx[d] = c + 1
	end
	return idx
end

-- Right-aligned broadcast rule. Returns nil when the shapes do not match.
local function bcastShape(a: Types.Shape, b: Types.Shape): Types.Shape?
	local na, nb = #a, #b
	local nd = if na > nb then na else nb
	local out: Types.Shape = CREATE(nd)
	for d = 1, nd do
		local da = if d > nd - na then a[d - (nd - na)] else 1
		local db = if d > nd - nb then b[d - (nd - nb)] else 1
		if da == db then
			out[d] = da
		elseif da == 1 then
			out[d] = db
		elseif db == 1 then
			out[d] = da
		else
			return nil
		end
	end
	return out
end

-- Flat element array `elems` (shaped `fromShape`) expanded to `shape`,
-- without copying when the shapes already match.
local function expandTo(shape: Types.Shape, elems: {Elem}, fromShape: Types.Shape): {Elem}
	local nd, m = #shape, #fromShape
	local same = nd == m
	if same then
		for d = 1, nd do
			if shape[d] ~= fromShape[d] then
				same = false
				break
			end
		end
		if same then return elems end
	end
	local fs = contigStrides(fromShape)
	local strides: {number} = CREATE(nd, 0)
	for d = 1, m do
		local od = nd - m + d
		if fromShape[d] ~= 1 then strides[od] = fs[d] end
	end
	local n = numelOf(shape)
	local out: {Elem} = CREATE(n)
	local idx: {number} = CREATE(nd, 1)
	local off = 0
	for li = 1, n do
		out[li] = elems[off + 1]
		for d = nd, 1, -1 do
			idx[d] += 1
			off += strides[d]
			if idx[d] <= shape[d] then break end
			off -= strides[d] * shape[d]
			idx[d] = 1
		end
	end
	return out
end

--////////////////////////////////////////////////////////////////////
-- Fast numeric bridge (flat f32, contiguous, version bump skipped on a
-- fresh projection tensor). Falls back to set_/to_table if the internals
-- are not reachable, so a storage change cannot silently corrupt values.
--////////////////////////////////////////////////////////////////////
local bulkOK: boolean? = nil

local function isContiguous(t: Types.Tensor): boolean
	local acc = 1
	for d = #t.shape, 1, -1 do
		if t.strides[d] ~= acc then return false end
		acc *= t.shape[d]
	end
	return true
end

local function writeF32(t: Types.Tensor, nums: {number}): boolean
	if bulkOK == false then return false end
	local n = #nums
	local ok, res = pcall(function()
		local storage = t._storageHandle.storage
		local spans = storage:GetSpans(t.offset, n * 4)
		local i = 1
		for si = 1, #spans do
			local sp = spans[si]
			local b, o = sp.buffer, sp.offset
			local cnt = mfloor(sp.length / 4)
			for k = 0, cnt - 1 do
				if i > n then break end
				buffer.writef32(b, o + k * 4, nums[i])
				i += 1
			end
			if i > n then break end
		end
		return i > n
	end)
	if not ok then
		bulkOK = false
		return false
	end
	if not res then return false end
	bulkOK = true
	return true
end

local function readF32(t: Types.Tensor): {number}?
	if bulkOK == false then return nil end
	local n = t.numel
	local out: {number} = CREATE(n)
	local ok, res = pcall(function()
		local storage = t._storageHandle.storage
		local spans = storage:GetSpans(t.offset, n * 4)
		local i = 1
		for si = 1, #spans do
			local sp = spans[si]
			local b, o = sp.buffer, sp.offset
			local cnt = mfloor(sp.length / 4)
			for k = 0, cnt - 1 do
				if i > n then break end
				out[i] = buffer.readf32(b, o + k * 4)
				i += 1
			end
			if i > n then break end
		end
		return i > n
	end)
	if not ok or not res then return nil end
	bulkOK = true
	return out
end

local function flatNums(t: Types.Tensor): {number}
	if t.dtype == Enums.DType.Float32 and isContiguous(t) then
		local fast = readF32(t)
		if fast ~= nil then return fast end
	end
	return t:to_table()
end

local function isTensorLike(v: Elem): boolean
	if typeof(v) ~= "table" then return false end
	local t = v :: TensorLike
	return t.shape ~= nil and t.numel ~= nil and typeof(t.to_table) == "function"
end

local function isFT(v: Elem): boolean
	return typeof(v) == "table" and getmetatable(v) == FlowTensor
end

local function copyValue(v: Elem): Elem
	if typeof(v) == "table" then
		local out: {[Elem]: Elem} = {}
		for k, x in pairs(v) do out[k] = copyValue(x) end
		return out
	end
	return v
end

--////////////////////////////////////////////////////////////////////
-- Element op resolution: custom op -> native metamethod (opt-in) ->
-- numeric fallback through elementToNumber/elementConstructor.
--////////////////////////////////////////////////////////////////////
local NUM_BIN: {[string]: (number, number) -> number} = {
	add = function(a, b) return a + b end,
	sub = function(a, b) return a - b end,
	mul = function(a, b) return a * b end,
	div = function(a, b) return a / b end,
}

local NATIVE_BIN: {[string]: (Elem, Elem) -> Elem} = {
	add = function(a, b) return a + b end,
	sub = function(a, b) return a - b end,
	mul = function(a, b) return a * b end,
	div = function(a, b) return a / b end,
}

local function resolveBin(flow: Flow, name: string, sampleA: Elem?, sampleB: Elem?): (Elem, Elem) -> Elem
	local ops = flow.config.operations
	if ops ~= nil then
		local custom = (ops :: {[string]: Elem})[name]
		if typeof(custom) == "function" then return custom :: (Elem, Elem) -> Elem end
	end
	local plain = NUM_BIN[name]
	if plain == nil then
		error("Flow has no operation '" .. tostring(name) .. "'; define config.operations." .. tostring(name), 3)
	end
	local cfg = flow.config
	if cfg.metamethodAttempt and sampleA ~= nil and sampleB ~= nil then
		local native = NATIVE_BIN[name]
		if native ~= nil and pcall(native, sampleA, sampleB) then return native end
	end
	return function(a: Elem, b: Elem): Elem
		return cfg.elementConstructor(plain(cfg.elementToNumber(a), cfg.elementToNumber(b)))
	end
end

local NUM_UN: {[string]: (number) -> number} = {
	neg = function(n) return -n end,
	abs = math.abs,
	sqrt = msqrt,
	exp = mexp,
	log = mlog,
	tanh = math.tanh,
	sin = math.sin,
	cos = math.cos,
	sigmoid = function(n) return 1 / (1 + mexp(-n)) end,
	relu = function(n) return if n > 0 then n else 0 end,
	sign = function(n) return if n > 0 then 1 elseif n < 0 then -1 else 0 end,
	floor = mfloor,
	ceil = math.ceil,
	round = function(n) return mfloor(n + 0.5) end,
	square = function(n) return n * n end,
	reciprocal = function(n) return 1 / n end,
}

local function resolveUn(flow: Flow, name: string, sample: Elem?): (Elem) -> Elem
	local ops = flow.config.operations
	if ops ~= nil then
		local custom = (ops :: {[string]: Elem})[name]
		if typeof(custom) == "function" then return custom :: (Elem) -> Elem end
	end
	local plain = NUM_UN[name]
	if plain == nil then
		error("Flow has no operation '" .. tostring(name) .. "'; define config.operations." .. tostring(name), 3)
	end
	local cfg = flow.config
	if cfg.metamethodAttempt and name == "neg" and sample ~= nil then
		if pcall(function() return -sample end) then
			return function(a: Elem): Elem return -a end
		end
	end
	return function(a: Elem): Elem
		return cfg.elementConstructor(plain(cfg.elementToNumber(a)))
	end
end

local function resolvePow(flow: Flow, sample: Elem?): (Elem, number) -> Elem
	local ops = flow.config.operations
	if ops ~= nil then
		local custom = (ops :: {[string]: Elem}).pow
		if typeof(custom) == "function" then return custom :: (Elem, number) -> Elem end
	end
	local cfg = flow.config
	return function(a: Elem, e: number): Elem
		return cfg.elementConstructor(cfg.elementToNumber(a) ^ e)
	end
end

--////////////////////////////////////////////////////////////////////
-- Node construction
--////////////////////////////////////////////////////////////////////
local function newNode(flow: Flow, shape: Types.Shape, elems: {Elem}, requires_grad: boolean): Node
	local ft = {
		shape = shape,
		strides = contigStrides(shape),
		numel = #elems,
		ndim = #shape,
		dtype = Enums.DType.Float32,
		device = Enums.Device.CPU,
		offset = 0,
		requires_grad = requires_grad and flow.config.differentiable ~= false,
		parents = {},
		elements = elems,
		_flow = flow,
		_kind = "leaf",
		_op = "leaf",
		_arg = nil,
		_argElem = nil,
		_fwd = nil,
		_cache = nil,
	}
	return setmetatable(ft, FlowTensor) :: Node
end

local function makeNode(flow: Flow, shape: Types.Shape, elems: {Elem}, parents: {FT}, kind: string, opName: string, arg: Elem?, argElem: Elem?): Node
	local node: Node = newNode(flow, shape, elems, false)
	node.parents = parents
	node._kind = kind
	node._op = opName
	node._arg = arg
	node._argElem = argElem
	for i = 1, #parents do
		if parents[i].requires_grad then
			node.requires_grad = true
			break
		end
	end
	if flow.config.differentiable == false then node.requires_grad = false end
	return node
end

--////////////////////////////////////////////////////////////////////
-- Numeric projection (lazy)
--////////////////////////////////////////////////////////////////////
local function project(self: Node): Types.Tensor
	local cached = rawget(self, "_cache") :: Types.Tensor?
	if cached ~= nil then return cached end
	local cfg = self._flow.config
	local t = Tensor.new(CLONE(self.shape), { dtype = Enums.DType.Float32 })
	local els = self.elements
	local n = #els
	if n > 0 then
		local nums: {number} = CREATE(n)
		for i = 1, n do
			local v = cfg.elementToNumber(els[i])
			assert(typeof(v) == "number", "Flow elementToNumber must return a number")
			nums[i] = v
		end
		if not writeF32(t, nums) then
			local shape = self.shape
			local st = self.strides
			for li = 0, n - 1 do t:set_(decode(li, shape, st), nums[li + 1]) end
		end
	end
	rawset(self, "_cache", t)
	return t
end

local function numbersOf(self: Node): {number}
	local cfg = self._flow.config
	local els = self.elements
	local out: {number} = CREATE(#els)
	for i = 1, #els do
		local v = cfg.elementToNumber(els[i])
		assert(typeof(v) == "number", "Flow elementToNumber must return a number")
		out[i] = v
	end
	return out
end

--////////////////////////////////////////////////////////////////////
-- Forward ops
--////////////////////////////////////////////////////////////////////
local function boxTensorNums(flow: Flow, t: Types.Tensor): {Elem}
	local cfg = flow.config
	local nums = flatNums(t)
	local out: {Elem} = CREATE(#nums)
	local numeric = typeof(cfg.elementConstructor(0)) == "number"
	if numeric then
		for i = 1, #nums do out[i] = nums[i] end
	else
		for i = 1, #nums do out[i] = cfg.elementConstructor(nums[i]) end
	end
	return out
end

local function binaryForward(self: Node, name: string, other: Operand): Node
	local flow = self._flow
	local aE = self.elements
	local aShape = self.shape
	local bE: {Elem}? = nil
	local bShape: Types.Shape? = nil
	local bParent: FT? = nil
	local scalar: Elem = nil
	if typeof(other) == "number" then
		scalar = flow.config.elementConstructor(other)
	elseif isFT(other) then
		local of = other :: Node
		if of._flow ~= flow then
			error("FlowTensor: flow mismatch (operands come from different Flow definitions)", 3)
		end
		bE = of.elements
		bShape = of.shape
		bParent = of
	elseif isTensorLike(other) then
		local ot = other :: TensorLike
		bE = boxTensorNums(flow, ot :: Types.Tensor)
		bShape = ot.shape
	else
		-- A bare element value (e.g. sym("b"), a table T): treat as a constant.
		scalar = copyValue(other)
	end

	local outShape: Types.Shape
	if bShape == nil then
		outShape = CLONE(aShape)
	else
		local bcast = bcastShape(aShape, bShape)
		assert(bcast ~= nil, "FlowTensor: operand shapes are not broadcastable")
		outShape = bcast :: Types.Shape
	end
	local outNumel = numelOf(outShape)
	local A = expandTo(outShape, aE, aShape)
	local out: {Elem} = CREATE(outNumel)
	local parentList: {FT} = { self }

	if bShape ~= nil and bParent ~= nil then
		local B = expandTo(outShape, bE :: {Elem}, bShape)
		local fn = resolveBin(flow, name, A[1], B[1])
		for i = 1, outNumel do out[i] = fn(A[i], B[i]) end
		parentList[2] = bParent
	elseif bShape ~= nil then
		local B = expandTo(outShape, bE :: {Elem}, bShape)
		local fn = resolveBin(flow, name, A[1], B[1])
		for i = 1, outNumel do out[i] = fn(A[i], B[i]) end
		local node = makeNode(flow, outShape, out, parentList, "elementwise", name, bShape, nil)
		node._argElems = B
		return node
	else
		local sb = scalar
		local fn = resolveBin(flow, name, A[1], sb)
		for i = 1, outNumel do out[i] = fn(A[i], sb) end
	end
	return makeNode(flow, outShape, out, parentList, "elementwise", name, bShape, scalar)
end

local function unaryForward(self: Node, name: string, arg: Elem): Node
	local flow = self._flow
	local aE = self.elements
	local out: {Elem} = CREATE(#aE)
	if name == "clamp" then
		local cfg = flow.config
		local bounds = arg :: {number}
		local lo, hi = bounds[1], bounds[2]
		local custom = flow.config.operations and (flow.config.operations :: {[string]: Elem}).clamp
		if typeof(custom) == "function" then
			for i = 1, #aE do out[i] = custom(aE[i], lo, hi) end
		else
			for i = 1, #aE do out[i] = cfg.elementConstructor(math.clamp(cfg.elementToNumber(aE[i]), lo, hi)) end
		end
		return makeNode(flow, CLONE(self.shape), out, { self }, "elementwise", name, arg, nil)
	end
	if name == "pow" then
		assert(typeof(arg) == "number", "FlowTensor pow needs a number exponent")
		local fn = resolvePow(flow, aE[1])
		for i = 1, #aE do out[i] = fn(aE[i], arg) end
	else
		local fn = resolveUn(flow, name, aE[1])
		for i = 1, #aE do out[i] = fn(aE[i]) end
	end
	return makeNode(flow, CLONE(self.shape), out, { self }, "elementwise", name, arg, nil)
end

-- Element accumulate: mul then add in T, so rings that are not numbers
-- (complex, dual, tropical, intervals) keep their meaning. Numeric flows
-- resolve to plain +/* and pay one extra call per element.
local function matmulElems(flow: Flow, n: number, m: number, p: number, A: {Elem}, B: {Elem}): {Elem}
	local mul = resolveBin(flow, "mul", A[1], B[1])
	local add = resolveBin(flow, "add", A[1], B[1])
	local cfg = flow.config
	local out: {Elem} = CREATE(n * p)
	local idx = 1
	for i = 1, n do
		local aRow = (i - 1) * m
		for j = 1, p do
			local acc = mul(A[aRow + 1], B[j])
			for k = 2, m do
				acc = add(acc, mul(A[aRow + k], B[(k - 1) * p + j]))
			end
			out[idx] = acc
			idx += 1
		end
	end
	if #out == 0 then out[1] = cfg.elementConstructor(0) end
	return out
end

local function matmulForward(self: Node, other: FT | Types.Tensor): Node
	local flow = self._flow
	assert(typeof(other) ~= "number", "FlowTensor.matmul needs a tensor operand")
	local bE: {Elem}
	local bShape: Types.Shape
	local bParent: FT? = nil
	if isFT(other) then
		local of = other :: Node
		if of._flow ~= flow then error("FlowTensor: flow mismatch", 3) end
		bE = of.elements
		bShape = of.shape
		bParent = of
	elseif isTensorLike(other) then
		local ot = other :: TensorLike
		bE = boxTensorNums(flow, ot :: Types.Tensor)
		bShape = ot.shape
	else
		error("FlowTensor.matmul needs a tensor operand, got " .. typeof(other), 3)
	end
	local aShape = self.shape
	assert(#aShape == 2, "FlowTensor matmul needs 2D input")
	assert(#bShape == 2, "FlowTensor matmul needs 2D operand")
	assert(aShape[2] == bShape[1], "FlowTensor matmul inner dimension mismatch")
	local n, m, p = aShape[1], aShape[2], bShape[2]
	local elems = matmulElems(flow, n, m, p, self.elements, bE)
	local parents: {FT} = { self }
	if bParent ~= nil then parents[2] = bParent end
	return makeNode(flow, { n, p }, elems, parents, "matmul", "matmul", nil, nil)
end

-- Map an input shape to an output shape with the dims in `dims` reduced.
-- Returns the output shape, the per-input-dim offset weights (0 on a reduced
-- dim, so it never contributes) and the number of reduced elements. The
-- weights come from the contiguous strides of the shape with the reduced
-- dims REMOVED: a keepdim size-1 dim does not change element order, and using
-- the keepdim shape's own strides would be wrong (its later dims are tighter).
local function dimMapMany(shape: Types.Shape, dims: {number}, keep: boolean): (Types.Shape, {number}, number)
	local nd = #shape
	local red: {[number]: boolean} = {}
	local count = 1
	for i = 1, #dims do
		red[dims[i]] = true
		count *= shape[dims[i]]
	end
	local base: Types.Shape = {}
	for i = 1, nd do
		if not red[i] then table.insert(base, shape[i]) end
	end
	local ost = contigStrides(base)
	local mst: {number} = CREATE(nd, 0)
	local k = 0
	for i = 1, nd do
		if not red[i] then
			k += 1
			mst[i] = ost[k]
		end
	end
	local outShape: Types.Shape
	if keep then
		outShape = CREATE(nd)
		for i = 1, nd do outShape[i] = if red[i] then 1 else shape[i] end
	else
		outShape = base
	end
	return outShape, mst, count
end

-- A dim may be a number or a list; negatives count from the end.
local function normalizeDims(nd: number, dim: number | {number}): {number}
	local list: {number} = {}
	if typeof(dim) == "number" then
		table.insert(list, dim)
	else
		assert(typeof(dim) == "table", "FlowTensor: dim must be a number or a list of numbers")
		local ds = dim :: {number}
		for i = 1, #ds do table.insert(list, ds[i]) end
	end
	local seen: {[number]: boolean} = {}
	for i = 1, #list do
		local d = list[i]
		local v = if d < 0 then nd + d + 1 else d
		assert(v >= 1 and v <= nd, "FlowTensor: dim out of range")
		assert(not seen[v], "FlowTensor: duplicate dim")
		seen[v] = true
		list[i] = v
	end
	table.sort(list)
	return list
end

-- Reduce one dim: accumulate the elements in T, so min-plus, complex and any
-- other ring keeps its meaning. O(n), odometer over the input, no decode.
local function reduceDimForward(self: Node, name: string, dims: {number}, keep: boolean): Node
	local flow = self._flow
	local cfg = flow.config
	local shape = self.shape
	local outShape, mst, count = dimMapMany(shape, dims, keep)
	local outNumel = numelOf(outShape)
	local elems = self.elements
	local acc: {Elem} = CREATE(outNumel)
	local has: {boolean} = CREATE(outNumel, false)
	if #elems == 0 then
		for i = 1, outNumel do acc[i] = cfg.elementConstructor(0) end
	else
		local add = resolveBin(flow, "add", elems[1], elems[1])
		local idx: {number} = CREATE(#shape, 1)
		local off = 0
		for li = 1, #elems do
			if has[off + 1] then
				acc[off + 1] = add(acc[off + 1], elems[li])
			else
				acc[off + 1] = elems[li]
				has[off + 1] = true
			end
			for q = #shape, 1, -1 do
				idx[q] += 1
				off += mst[q]
				if idx[q] <= shape[q] then break end
				off -= mst[q] * shape[q]
				idx[q] = 1
			end
		end
	end
	if name == "mean" then
		local denom = if count > 0 then count else 1
		for i = 1, outNumel do acc[i] = cfg.elementConstructor(cfg.elementToNumber(acc[i]) / denom) end
	end
	local node = makeNode(flow, outShape, acc, { self }, "reduction", name, nil, nil)
	node._dims = dims
	node._keep = keep
	return node
end

local function reduceForward(self: Node, name: string): Node
	local flow = self._flow
	local cfg = flow.config
	local aE = self.elements
	if #aE == 0 then
		return makeNode(flow, { 1 }, { cfg.elementConstructor(0) }, { self }, "reduction", name, nil, nil)
	end
	local add = resolveBin(flow, "add", aE[1], aE[1])
	local acc = aE[1]
	for i = 2, #aE do acc = add(acc, aE[i]) end
	if name == "mean" then
		acc = cfg.elementConstructor(cfg.elementToNumber(acc) / #aE)
	end
	return makeNode(flow, { 1 }, { acc }, { self }, "reduction", name, nil, nil)
end

--////////////////////////////////////////////////////////////////////
-- Backward
--////////////////////////////////////////////////////////////////////
local function replay(node: Node, E: {{Elem}}): {Elem}
	local kind = node._kind
	local flow = node._flow
	if kind == "general" then
		local f = node._fwd
		assert(typeof(f) == "function", "FlowTensor: this op cannot replay for finite differences")
		return (f :: Replay)(E)
	elseif kind == "elementwise" then
		local name = node._op
		local A = E[1]
		if node.parents[2] ~= nil then
			local outShape = node.shape
			local AA = expandTo(outShape, A, node.parents[1].shape)
			local BB = expandTo(outShape, E[2], node.parents[2].shape)
			local fn = resolveBin(flow, name, AA[1], BB[1])
			local out: {Elem} = CREATE(#AA)
			for i = 1, #AA do out[i] = fn(AA[i], BB[i]) end
			return out
		elseif name == "pow" then
			local fn = resolvePow(flow, A[1])
			local out: {Elem} = CREATE(#A)
			for i = 1, #A do out[i] = fn(A[i], node._arg) end
			return out
		elseif name == "clamp" then
			local cfg2 = flow.config
			local lo, hi = node._arg[1], node._arg[2]
			local out: {Elem} = CREATE(#A)
			for i = 1, #A do out[i] = cfg2.elementConstructor(math.clamp(cfg2.elementToNumber(A[i]), lo, hi)) end
			return out
		elseif node._argElems ~= nil then
			local B: {Elem} = expandTo(node.shape, node._argElems, node._arg)
			local fn = resolveBin(flow, name, A[1], B[1])
			local out: {Elem} = CREATE(#A)
			for i = 1, #A do out[i] = fn(A[i], B[i]) end
			return out
		elseif node._argElem ~= nil then
			local fn = resolveBin(flow, name, A[1], node._argElem)
			local out: {Elem} = CREATE(#A)
			for i = 1, #A do out[i] = fn(A[i], node._argElem) end
			return out
		else
			local fn = resolveUn(flow, name, A[1])
			local out: {Elem} = CREATE(#A)
			for i = 1, #A do out[i] = fn(A[i]) end
			return out
		end
	elseif kind == "matmul" then
		local A = node.parents[1]
		local B = node.parents[2]
		return matmulElems(flow, A.shape[1], A.shape[2], B.shape[2], E[1], E[2])
	elseif kind == "select" then
		local A = E[1]
		local B = if node.parents[2] ~= nil then E[2] else node._argElems
		local out: {Elem} = CREATE(#A)
		for i = 1, #A do out[i] = if node._mask[i] then A[i] else B[i] end
		return out
	elseif kind == "reduction" then
		local cfg = flow.config
		local src = E[1]
		if #src == 0 then return { cfg.elementConstructor(0) } end
		local add = resolveBin(flow, "add", src[1], src[1])
		local acc = src[1]
		for i = 2, #src do acc = add(acc, src[i]) end
		if node._op == "mean" then acc = cfg.elementConstructor(cfg.elementToNumber(acc) / #src) end
		return { acc }
	end
	error("FlowTensor: cannot replay op " .. tostring(node._op))
end

local function finiteDiff(node: Node, gElems: {Elem}): {{Elem}}
	-- Coverage hook (task 728): when `_G.__lewaTorchFlowFD` is a table, count which
	-- ops still need finite differences, so the probe can list them.
	local tally = rawget(_G, "__lewaTorchFlowFD") :: {[string]: number}?
	if tally ~= nil then tally[node._op] = (tally[node._op] or 0) + 1 end
	local flow = node._flow
	local cfg = flow.config
	local h = 1e-3
	local parents = node.parents
	local PE: {{Elem}} = CREATE(#parents)
	for i = 1, #parents do PE[i] = parents[i].elements end
	local gN: {number} = CREATE(#gElems)
	for i = 1, #gElems do gN[i] = cfg.elementToNumber(gElems[i]) end
	local outs: {{Elem}} = {}
	for pi = 1, #PE do
		local src = PE[pi]
		local outArr: {Elem} = CREATE(#src)
		for e = 1, #src do
			local Ep: {{Elem}} = CREATE(#PE)
			local Em: {{Elem}} = CREATE(#PE)
			for q = 1, #PE do
				Ep[q] = CLONE(PE[q])
				Em[q] = CLONE(PE[q])
			end
			local base = cfg.elementToNumber(Ep[pi][e])
			Ep[pi][e] = cfg.elementConstructor(base + h)
			Em[pi][e] = cfg.elementConstructor(base - h)
			local fp = replay(node, Ep)
			local fm = replay(node, Em)
			local acc = 0
			if #fp == #gN then
				for j = 1, #fp do
					acc += gN[j] * (cfg.elementToNumber(fp[j]) - cfg.elementToNumber(fm[j])) / (2 * h)
				end
			else
				acc = (cfg.elementToNumber(fp[1]) - cfg.elementToNumber(fm[1])) / (2 * h) * (gN[1] or 1)
			end
			outArr[e] = cfg.elementConstructor(acc)
		end
		outs[pi] = outArr
	end
	return outs
end

-- Sum a broadcast gradient back to `inShape` (the operand's own shape).
local function reduceTo(flow: Flow, outShape: Types.Shape, gElems: {Elem}, inShape: Types.Shape): {Elem}
	local nd, m = #outShape, #inShape
	if nd == m then
		local same = true
		for d = 1, nd do
			if outShape[d] ~= inShape[d] then same = false break end
		end
		if same then return gElems end
	end
	local cfg = flow.config
	local n = numelOf(inShape)
	local nums: {number} = CREATE(n, 0)
	local fs = contigStrides(inShape)
	local strides: {number} = CREATE(nd, 0)
	for d = 1, m do
		local od = nd - m + d
		if inShape[d] ~= 1 then strides[od] = fs[d] end
	end
	local idx: {number} = CREATE(nd, 1)
	local off = 0
	for li = 1, #gElems do
		nums[off + 1] += cfg.elementToNumber(gElems[li])
		for d = nd, 1, -1 do
			idx[d] += 1
			off += strides[d]
			if idx[d] <= outShape[d] then break end
			off -= strides[d] * outShape[d]
			idx[d] = 1
		end
	end
	local out: {Elem} = CREATE(n)
	for i = 1, n do out[i] = cfg.elementConstructor(nums[i]) end
	return out
end

local function elementwiseBackward(node: Node, g: {Elem}): {{Elem}}
	local flow = node._flow
	local cfg = flow.config
	local name = node._op
	local parents = node.parents
	local A: {Elem} = parents[1].elements
	local outShape = node.shape
	local AShape = parents[1].shape
	local ga: {Elem}
	local gb: {Elem}? = nil
	if name == "add" then
		ga = g
		if parents[2] ~= nil then gb = g end
	elseif name == "sub" then
		ga = g
		if parents[2] ~= nil then
			local neg = resolveUn(flow, "neg", g[1])
			local out: {Elem} = CREATE(#g)
			for i = 1, #g do out[i] = neg(g[i]) end
			gb = out
		end
	elseif name == "mul" then
		if parents[2] ~= nil then
			local B: {Elem} = parents[2].elements
			local AA = expandTo(outShape, A, AShape)
			local BB = expandTo(outShape, B, parents[2].shape)
			local fn = resolveBin(flow, "mul", g[1], BB[1])
			local oa: {Elem} = CREATE(#g)
			local ob: {Elem} = CREATE(#g)
			for i = 1, #g do
				oa[i] = fn(g[i], BB[i])
				ob[i] = fn(g[i], AA[i])
			end
			ga, gb = oa, ob
		elseif node._argElems ~= nil then
			local BB: {Elem} = expandTo(outShape, node._argElems, node._arg)
			local fn = resolveBin(flow, "mul", g[1], BB[1])
			local out: {Elem} = CREATE(#g)
			for i = 1, #g do out[i] = fn(g[i], BB[i]) end
			ga = out
		else
			local s = node._argElem
			local fn = resolveBin(flow, "mul", g[1], s)
			local out: {Elem} = CREATE(#g)
			for i = 1, #g do out[i] = fn(g[i], s) end
			ga = out
		end
	elseif name == "div" then
		if parents[2] ~= nil then
			local B: {Elem} = parents[2].elements
			local BB = expandTo(outShape, B, parents[2].shape)
			local AA = expandTo(outShape, A, AShape)
			local div = resolveBin(flow, "div", g[1], BB[1])
			local mul = resolveBin(flow, "mul", g[1], AA[1])
			local oa: {Elem} = CREATE(#g)
			local ob: {Elem} = CREATE(#g)
			for i = 1, #g do
				oa[i] = div(g[i], BB[i])
				local bv = cfg.elementToNumber(BB[i])
				local av = cfg.elementToNumber(AA[i])
				local gv = cfg.elementToNumber(g[i])
				ob[i] = cfg.elementConstructor(-gv * av / (bv * bv))
			end
			ga, gb = oa, ob
		elseif node._argElems ~= nil then
			local BB: {Elem} = expandTo(outShape, node._argElems, node._arg)
			local fn = resolveBin(flow, "div", g[1], BB[1])
			local out: {Elem} = CREATE(#g)
			for i = 1, #g do out[i] = fn(g[i], BB[i]) end
			ga = out
		else
			local s = node._argElem
			local sv = cfg.elementToNumber(s)
			local out: {Elem} = CREATE(#g)
			for i = 1, #g do out[i] = cfg.elementConstructor(cfg.elementToNumber(g[i]) / sv) end
			ga = out
		end
	elseif name == "pow" then
		local e = node._arg
		local out: {Elem} = CREATE(#A)
		for i = 1, #A do
			local av = cfg.elementToNumber(A[i])
			local gv = cfg.elementToNumber(g[i])
			out[i] = cfg.elementConstructor(gv * e * av ^ (e - 1))
		end
		ga = out
	elseif name == "neg" then
		local neg = resolveUn(flow, "neg", g[1])
		local out: {Elem} = CREATE(#g)
		for i = 1, #g do out[i] = neg(g[i]) end
		ga = out
	else
		-- unary numeric rule
		local out: {Elem} = CREATE(#g)
		for i = 1, #g do
			local av = cfg.elementToNumber(A[i])
			local gv = cfg.elementToNumber(g[i])
			local d: number
			if name == "abs" then
				d = if av > 0 then 1 elseif av < 0 then -1 else 0
			elseif name == "sqrt" then
				d = if av > 0 then 0.5 / msqrt(av) else 0
			elseif name == "exp" then
				d = mexp(av)
			elseif name == "log" then
				d = 1 / av
			elseif name == "tanh" then
				local t = math.tanh(av)
				d = 1 - t * t
			elseif name == "sin" then
				d = math.cos(av)
			elseif name == "cos" then
				d = -math.sin(av)
			elseif name == "sigmoid" then
				local s = 1 / (1 + mexp(-av))
				d = s * (1 - s)
			elseif name == "relu" then
				d = if av > 0 then 1 else 0
			elseif name == "clamp" then
				local lo, hi = node._arg[1], node._arg[2]
				d = if av >= lo and av <= hi then 1 else 0
			elseif name == "sign" or name == "floor" or name == "ceil" or name == "round" then
				d = 0
			elseif name == "square" then
				d = 2 * av
			elseif name == "reciprocal" then
				d = -1 / (av * av)
			else
				error("FlowTensor: no backward rule for " .. tostring(name))
			end
			out[i] = cfg.elementConstructor(gv * d)
		end
		ga = out
	end
	local result: {Elem} = { reduceTo(flow, outShape, ga, AShape) }
	if gb ~= nil and parents[2] ~= nil then
		result[2] = reduceTo(flow, outShape, gb, parents[2].shape)
	end
	return result
end

local function matmulBackward(node: Node, g: {Elem}): {{Elem}}
	local flow = node._flow
	local cfg = flow.config
	local A = node.parents[1]
	local B = node.parents[2]
	local AShape, BShape = A.shape, B.shape
	local n, m, p = AShape[1], AShape[2], BShape[2]
	local aE: {Elem} = A.elements
	local bE: {Elem} = B.elements
	local mul = resolveBin(flow, "mul", aE[1], bE[1])
	local add = resolveBin(flow, "add", g[1], g[1])
	local ga: {Elem} = CREATE(n * m)
	local gb: {Elem} = CREATE(m * p)
	for i = 1, n do
		for k = 1, m do
			local acc: Elem = nil
			for j = 1, p do
				local prod = mul(g[(i - 1) * p + j], bE[(k - 1) * p + j])
				acc = if acc == nil then prod else add(acc, prod)
			end
			ga[(i - 1) * m + k] = if acc ~= nil then acc else cfg.elementConstructor(0)
		end
	end
	for k = 1, m do
		for j = 1, p do
			local acc: Elem = nil
			for i = 1, n do
				local prod = mul(aE[(i - 1) * m + k], g[(i - 1) * p + j])
				acc = if acc == nil then prod else add(acc, prod)
			end
			gb[(k - 1) * p + j] = if acc ~= nil then acc else cfg.elementConstructor(0)
		end
	end
	return { ga, gb }
end

local function backwardNode(node: Node, g: {Elem}): {{Elem}}
	local flow = node._flow
	local cfg = flow.config
	local parents = node.parents
	if node._kind == "matmul" then return matmulBackward(node, g) end

	local custom = cfg.autograd
	local rule: Elem = nil
	if custom ~= nil then
		local tableOps = custom :: {[string]: Elem}
		local r = tableOps[node._op]
		if typeof(r) == "function" then rule = r end
		if rule == nil and node._op == "add" and typeof(tableOps.backwardAdd) == "function" then
			rule = tableOps.backwardAdd
		end
	end
	if rule ~= nil then
		local A: {Elem}? = if parents[1] ~= nil then parents[1].elements else nil
		local B: {Elem}? = if parents[2] ~= nil then parents[2].elements else nil
		if parents[2] ~= nil and A ~= nil and B ~= nil and #A == #g and #B == #g then
			local ga: {Elem} = CREATE(#g)
			local gb: {Elem} = CREATE(#g)
			for i = 1, #g do
				local r1, r2 = rule(g[i], A[i], B[i])
				ga[i] = r1
				gb[i] = r2
			end
			return { ga, gb }
		elseif parents[2] == nil and (node._op == "neg" or node._unary == true) and parents[1] ~= nil and #parents[1].elements == #g then
			local A2: {Elem} = parents[1].elements
			local ga: {Elem} = CREATE(#g)
			for i = 1, #g do ga[i] = rule(g[i], A2[i]) end
			return { ga }
		end
	end

	if node._kind == "select" then
		local n = parents[1].numel
		local zero = cfg.elementConstructor(0)
		local ga: {Elem} = CREATE(n)
		for i = 1, n do ga[i] = if node._mask[i] then g[i] else zero end
		if parents[2] == nil then return { ga } end
		local gb: {Elem} = CREATE(n)
		for i = 1, n do gb[i] = if node._mask[i] then zero else g[i] end
		return { ga, gb }
	end

	if node._kind == "reduction" then
		local src = parents[1]
		local n = src.numel
		if node._argIndex ~= nil then
			local zero = cfg.elementConstructor(0)
			local out: {Elem} = CREATE(n, zero)
			local add = resolveBin(flow, "add", g[1], g[1])
			for c = 1, #node._argIndex do
				local at = node._argIndex[c]
				out[at] = add(out[at], g[c])
			end
			return { out }
		end
		if node._dims ~= nil then
			local shape = src.shape
			local _, mst, count = dimMapMany(shape, node._dims, node._keep)
			local denom = if count > 0 then count else 1
			local out: {Elem} = CREATE(n)
			local idx: {number} = CREATE(#shape, 1)
			local off = 0
			for li = 1, n do
				local gv = g[off + 1]
				if node._op == "mean" then
					gv = cfg.elementConstructor(cfg.elementToNumber(gv) / denom)
				end
				out[li] = gv
				for q = #shape, 1, -1 do
					idx[q] += 1
					off += mst[q]
					if idx[q] <= shape[q] then break end
					off -= mst[q] * shape[q]
					idx[q] = 1
				end
			end
			return { out }
		end
		if node._index ~= nil then
			local zero = cfg.elementConstructor(0)
			local out: {Elem} = CREATE(n, zero)
			out[node._index] = g[1]
			return { out }
		end
		local e: Elem
		if node._op == "mean" then
			e = cfg.elementConstructor(cfg.elementToNumber(g[1]) / n)
		else
			-- Sum passes the element through unchanged: projecting a non-numeric
			-- element through elementToNumber would rescale it (e.g. Vector2's
			-- magnitude of (1,1) is not 1).
			e = g[1]
		end
		local out: {Elem} = CREATE(n)
		for i = 1, n do out[i] = e end
		return { out }
	elseif node._kind == "elementwise" then
		return elementwiseBackward(node, g)
	elseif node._kind == "scan" then
		local sc = node._scan
		local src = parents[1].elements
		local out: {Elem} = CREATE(#g)
		local cfg2 = flow.config
		local add2 = if cfg2.operations ~= nil then cfg2.operations.add else nil
		local zero = cfg2.elementConstructor(0)
		local function plus2(a: Elem, b: Elem): Elem
			if add2 ~= nil then return add2(a, b) end
			return cfg2.elementConstructor(cfg2.elementToNumber(a) + cfg2.elementToNumber(b))
		end
		-- reverse scan of g: dL/dx[i] = sum of g[i..n-1] along the scan dim
		for o = 0, sc.outer - 1 do
			for k = 0, sc.inner - 1 do
				local acc = zero
				for i = sc.n - 1, 0, -1 do
					local idx = (o * sc.n + i) * sc.inner + k + 1
					acc = plus2(acc, g[idx])
					out[idx] = acc
				end
			end
		end
		return { out }
	elseif node._kind == "general" then
		-- Measurement switch (task 728b): force the old finite-difference path so the
		-- analytic shape backward can be A/B measured against it in one clone.
		if rawget(_G, "__lewaTorchFlowForceFD") == true then
			return finiteDiff(node, g)
		end
		if node._shapeIdentity == true then
			return { g }
		end
		local map = node._map
		if map ~= nil then
			local n = parents[1].numel
			local zero = cfg.elementConstructor(0)
			local out: {Elem} = CREATE(n)
			for i = 1, n do out[i] = zero end
			local add = if cfg.operations ~= nil then cfg.operations.add else nil
			for i = 1, #g do
				local j = map[i]
				out[j] = if add ~= nil then add(out[j], g[i])
					else cfg.elementConstructor(cfg.elementToNumber(out[j]) + cfg.elementToNumber(g[i]))
			end
			return { out }
		end
	end
	return finiteDiff(node, g)
end

local function accumulate(flow: Flow, x: {Elem}, y: {Elem}): {Elem}
	local add = resolveBin(flow, "add", x[1], y[1])
	local out: {Elem} = CREATE(#x)
	for i = 1, #x do out[i] = add(x[i], y[i]) end
	return out
end

--////////////////////////////////////////////////////////////////////
-- Public API
--////////////////////////////////////////////////////////////////////
function FlowTensor.fromElements(flow: Flow, shape: Types.Shape, elems: {Elem}, requires_grad: boolean): Node
	assert(#elems == numelOf(shape), "FlowTensor: element count must match shape numel")
	return newNode(flow, shape, elems, requires_grad)
end

function FlowTensor.new(flow: Flow, tensor: Types.Tensor): Node
	assert(tensor:is_contiguous(), "FlowTensor v1 needs contiguous tensors")
	local flat = flatNums(tensor)
	local els: {Elem} = CREATE(#flat)
	for i = 1, #flat do
		local v = flat[i]
		assert(typeof(v) == "number", "FlowTensor.new needs numeric storage; use wrap() for custom elements")
		els[i] = v
	end
	local node: Node = newNode(flow, CLONE(tensor.shape), els, false)
	rawset(node, "_cache", tensor)
	return node
end

function FlowTensor.wrap(flow: Flow, elems: {Elem}, shape: Types.Shape): Node
	local n = numelOf(shape)
	assert(#elems == n, "FlowTensor.wrap: element count must match shape numel")
	local cfg = flow.config
	local numeric = typeof(cfg.elementConstructor(0)) == "number"
	local vals: {Elem} = CREATE(n)
	for i = 1, n do
		local ev = elems[i]
		vals[i] = if (not numeric) and typeof(ev) == "number" then cfg.elementConstructor(ev) else ev
	end
	return newNode(flow, CLONE(shape), vals, false)
end

-- Interop's constructor: keeps the already-built numeric tensor as the cache.
function FlowTensor.spawn(flow: Flow, op: string, parents: {FT}, outT: Types.Tensor, elems: {Elem}, kind: string, forward: Replay?): Node
	local node: Node = newNode(flow, CLONE(outT.shape), elems, false)
	node.parents = parents
	node._kind = kind or "general"
	node._op = op
	node._fwd = forward
	rawset(node, "_cache", outT)
	for i = 1, #parents do
		if parents[i].requires_grad then
			node.requires_grad = true
			break
		end
	end
	if flow.config.differentiable == false then node.requires_grad = false end
	return node
end

-- Element access -----------------------------------------------------
function FlowTensor.at(self: Node, index: number): Elem
	return self.elements[index]
end

function FlowTensor.get(self: Node, indices: {number}): Elem
	local s = self
	assert(#indices == s.ndim, "FlowTensor.get needs one index per dimension")
	local li = 0
	for d = 1, s.ndim do
		local i = indices[d]
		assert(i >= 1 and i <= s.shape[d] and i == mfloor(i), "FlowTensor.get index out of range")
		li += (i - 1) * s.strides[d]
	end
	return s.elements[li + 1]
end

function FlowTensor.item(self: Node): Elem
	local s = self
	assert(s.numel == 1, "FlowTensor.item needs numel == 1")
	return s.elements[1]
end

function FlowTensor.set_(self: Node, indices: {number}, value: Elem | number): ()
	local s = self
	assert(#indices == s.ndim, "FlowTensor.set_ needs one index per dimension")
	local cfg = s._flow.config
	local v = value
	if typeof(v) == "number" then
		v = cfg.elementConstructor(v)
	elseif typeof(v) == "table" then
		v = copyValue(v)
	end
	local li = 0
	for d = 1, s.ndim do
		local i = indices[d]
		assert(i >= 1 and i <= s.shape[d] and i == mfloor(i), "FlowTensor.set_ index out of range")
		li += (i - 1) * s.strides[d]
	end
	s.elements[li + 1] = v
	rawset(s, "_cache", nil)
end

function FlowTensor.fill_(self: Node, value: Elem | number): Node
	local s = self
	local cfg = s._flow.config
	local v = if typeof(value) == "number" then cfg.elementConstructor(value) else value
	for i = 1, s.numel do
		s.elements[i] = if typeof(v) == "table" then copyValue(v) else v
	end
	rawset(s, "_cache", nil)
	return self
end

function FlowTensor.zero_(self: Node): Node
	local s = self
	local cfg = s._flow.config
	local v = if cfg.zero ~= nil and typeof(cfg.zero) == "table" then copyValue(cfg.zero) else (cfg.zero or cfg.elementConstructor(0))
	for i = 1, s.numel do
		s.elements[i] = if typeof(v) == "table" then copyValue(v) else v
	end
	rawset(s, "_cache", nil)
	return self
end

function FlowTensor.to_table(self: Node): {number}
	return numbersOf(self)
end

function FlowTensor.to_tensor(self: Node): Types.Tensor
	return project(self)
end

function FlowTensor.clone(self: Node): Node
	local s = self
	local els: {Elem} = CREATE(#s.elements)
	for i = 1, #s.elements do els[i] = copyValue(s.elements[i]) end
	local c: Node = newNode(s._flow, CLONE(s.shape), els, s.requires_grad)
	c.requires_grad = s.requires_grad
	return c
end

function FlowTensor.copy_(self: Node, src: FT | Types.Tensor): Node
	local s = self
	local oE: {Elem}
	if isFT(src) then
		local of = src :: Node
		assert(of._flow == s._flow, "FlowTensor: flow mismatch")
		assert(of.numel == s.numel, "FlowTensor.copy_: numel mismatch")
		oE = of.elements
	elseif isTensorLike(src) then
		assert((src :: TensorLike).numel == s.numel, "FlowTensor.copy_: numel mismatch")
		oE = boxTensorNums(s._flow, src :: Types.Tensor)
	else
		error("FlowTensor.copy_ needs a tensor source, got " .. typeof(src), 2)
	end
	for i = 1, s.numel do s.elements[i] = copyValue(oE[i]) end
	rawset(s, "_cache", nil)
	return self
end

function FlowTensor.detach(self: Node): Node
	local s = self
	local els: {Elem} = CREATE(#s.elements)
	for i = 1, #s.elements do els[i] = s.elements[i] end
	return newNode(s._flow, CLONE(s.shape), els, false)
end

function FlowTensor.shape_of(self: Node): Types.Shape
	return self.shape
end

-- Flags --------------------------------------------------------------
function FlowTensor.requires_grad_(self: Node, flag2: boolean): Node
	local s = self
	s.requires_grad = flag2 and s._flow.config.differentiable ~= false
	return self
end

function FlowTensor.zero_grad(self: Node): ()
	self.grad = nil
end

function FlowTensor.retain_grad(self: Node): Node
	return self
end

-- Arithmetic ---------------------------------------------------------
function FlowTensor.add(self: Node, other: Operand): Node
	return binaryForward(self, "add", other)
end
function FlowTensor.sub(self: Node, other: Operand): Node
	return binaryForward(self, "sub", other)
end
function FlowTensor.mul(self: Node, other: Operand): Node
	return binaryForward(self, "mul", other)
end
function FlowTensor.div(self: Node, other: Operand): Node
	return binaryForward(self, "div", other)
end

function FlowTensor.neg(self: Node): Node
	return unaryForward(self, "neg", nil)
end
function FlowTensor.abs(self: Node): Node
	return unaryForward(self, "abs", nil)
end
function FlowTensor.sqrt(self: Node): Node
	return unaryForward(self, "sqrt", nil)
end
function FlowTensor.exp(self: Node): Node
	return unaryForward(self, "exp", nil)
end
function FlowTensor.log(self: Node): Node
	return unaryForward(self, "log", nil)
end
function FlowTensor.tanh(self: Node): Node
	return unaryForward(self, "tanh", nil)
end
function FlowTensor.sin(self: Node): Node
	return unaryForward(self, "sin", nil)
end
function FlowTensor.cos(self: Node): Node
	return unaryForward(self, "cos", nil)
end
function FlowTensor.sigmoid(self: Node): Node
	return unaryForward(self, "sigmoid", nil)
end
function FlowTensor.relu(self: Node): Node
	return unaryForward(self, "relu", nil)
end
function FlowTensor.sign(self: Node): Node
	return unaryForward(self, "sign", nil)
end
function FlowTensor.floor(self: Node): Node
	return unaryForward(self, "floor", nil)
end
function FlowTensor.ceil(self: Node): Node
	return unaryForward(self, "ceil", nil)
end
function FlowTensor.round(self: Node): Node
	return unaryForward(self, "round", nil)
end
function FlowTensor.square(self: Node): Node
	return unaryForward(self, "square", nil)
end
function FlowTensor.reciprocal(self: Node): Node
	return unaryForward(self, "reciprocal", nil)
end
function FlowTensor.pow(self: Node, exponent: number): Node
	return unaryForward(self, "pow", exponent)
end
function FlowTensor.clamp(self: Node, lo: number, hi: number): Node
	return unaryForward(self, "clamp", { lo, hi })
end

-- Select family (numeric masks, 0 = false): `where` keeps self where the
-- mask is non-zero, `masked_fill` replaces self there by a value.
local function selectMask(flow: Flow, mask: FT | Types.Tensor): {boolean}
	local els: {Elem}
	if isFT(mask) then
		local m = mask :: Node
		if m._flow ~= flow then error("FlowTensor: mask flow mismatch", 3) end
		els = m.elements
	elseif isTensorLike(mask) then
		els = boxTensorNums(flow, mask :: Types.Tensor)
	else
		error("FlowTensor: mask must be a FlowTensor or a Tensor", 3)
	end
	local cfg = flow.config
	local out: {boolean} = CREATE(#els)
	for i = 1, #els do out[i] = cfg.elementToNumber(els[i]) ~= 0 end
	return out
end

local function selectForward(self: Node, name: string, takeSelf: {boolean}, other: Operand): Node
	local flow = self._flow
	local n = self.numel
	assert(#takeSelf == n, "FlowTensor." .. name .. ": mask numel mismatch")
	local oE: {Elem}
	local oParent: FT? = nil
	if typeof(other) == "number" then
		local v = flow.config.elementConstructor(other)
		oE = CREATE(n, v)
	elseif isFT(other) then
		local of = other :: Node
		if of._flow ~= flow then error("FlowTensor: flow mismatch", 3) end
		assert(of.numel == n, "FlowTensor." .. name .. ": operand numel mismatch")
		oE = of.elements
		oParent = of
	elseif isTensorLike(other) then
		local ot = other :: TensorLike
		oE = boxTensorNums(flow, ot :: Types.Tensor)
		assert(#oE == n, "FlowTensor." .. name .. ": operand numel mismatch")
	else
		oE = CREATE(n, copyValue(other))
	end
	local aE = self.elements
	local out: {Elem} = CREATE(n)
	for i = 1, n do out[i] = if takeSelf[i] then aE[i] else oE[i] end
	local parents: {FT} = { self }
	if oParent ~= nil then parents[2] = oParent end
	local node = makeNode(flow, CLONE(self.shape), out, parents, "select", name, nil, nil)
	node._mask = takeSelf
	node._argElems = if oParent == nil then oE else nil
	return node
end

function FlowTensor.where(self: Node, cond: FT | Types.Tensor, other: Operand): Node
	return selectForward(self, "where", selectMask(self._flow, cond), other)
end

function FlowTensor.masked_fill(self: Node, mask: FT | Types.Tensor, value: Elem | number): Node
	local s = self
	local m = selectMask(s._flow, mask)
	local takeSelf: {boolean} = CREATE(#m)
	for i = 1, #m do takeSelf[i] = not m[i] end
	return selectForward(s, "masked_fill", takeSelf, value)
end

function FlowTensor.op(self: Node, name: string, ...: Elem): Node
	local s = self
	local flow = s._flow
	local ops = flow.config.operations
	local fn = if ops ~= nil then (ops :: {[string]: Elem})[name] else nil
	assert(typeof(fn) == "function", "Flow: operation '" .. tostring(name) .. "' is not defined")
	local n = select("#", ...)
	local cfg = flow.config
	if n == 0 then
		local out: {Elem} = CREATE(#s.elements)
		for i = 1, #s.elements do out[i] = fn(s.elements[i]) end
		local node = makeNode(flow, CLONE(s.shape), out, { s }, "general", name, nil, nil)
		;node._unary = true
		;node._fwd = function(E: {{Elem}}): {Elem}
			local r: {Elem} = CREATE(#E[1])
			for i = 1, #E[1] do r[i] = fn(E[1][i]) end
			return r
		end
		return node
	end
	local other: Elem = ...
	local otherFT: FT? = nil
	local bE: {Elem}
	local bShape: Types.Shape
	if isFT(other) then
		local of = other :: Node
		if of._flow ~= flow then error("FlowTensor: flow mismatch", 3) end
		otherFT = of
		bE = of.elements
		bShape = of.shape
	elseif isTensorLike(other) then
		local ot = other :: TensorLike
		bE = boxTensorNums(flow, ot :: Types.Tensor)
		bShape = ot.shape
	elseif typeof(other) == "number" then
		local val = cfg.elementConstructor(other)
		local out: {Elem} = CREATE(#s.elements)
		for i = 1, #s.elements do out[i] = fn(s.elements[i], val) end
		local node = makeNode(flow, CLONE(s.shape), out, { s }, "general", name, nil, val)
		;node._fwd = function(E: {{Elem}}): {Elem}
			local r: {Elem} = CREATE(#E[1])
			for i = 1, #E[1] do r[i] = fn(E[1][i], val) end
			return r
		end
		return node
	else
		local val = copyValue(other)
		local out: {Elem} = CREATE(#s.elements)
		for i = 1, #s.elements do out[i] = fn(s.elements[i], val) end
		local node = makeNode(flow, CLONE(s.shape), out, { s }, "general", name, nil, val)
		;node._fwd = function(E: {{Elem}}): {Elem}
			local r: {Elem} = CREATE(#E[1])
			for i = 1, #E[1] do r[i] = fn(E[1][i], val) end
			return r
		end
		return node
	end
	local outShape = bcastShape(s.shape, bShape)
	assert(outShape ~= nil, "FlowTensor: operand shapes are not broadcastable")
	local A = expandTo(outShape :: Types.Shape, s.elements, s.shape)
	local B = expandTo(outShape :: Types.Shape, bE, bShape)
	local out: {Elem} = CREATE(#A)
	for i = 1, #A do out[i] = fn(A[i], B[i]) end
	local parents: {FT} = { s }
	if otherFT ~= nil then parents[2] = otherFT end
	local node = makeNode(flow, outShape :: Types.Shape, out, parents, "general", name, nil, nil)
	;node._fwd = function(E: {{Elem}}): {Elem}
		local AA = expandTo(outShape :: Types.Shape, E[1], s.shape)
		local BB = if otherFT ~= nil then expandTo(outShape :: Types.Shape, E[2], bShape) else B
		local r: {Elem} = CREATE(#AA)
		for i = 1, #AA do r[i] = fn(AA[i], BB[i]) end
		return r
	end
	return node
end

-- In-place -----------------------------------------------------------
local function inplaceArith(self: Node, name: string, other: Operand): Node
	assert(not self.requires_grad, name .. "_: in-place is not allowed on a requires_grad tensor")
	assert(#self.parents == 0, name .. "_: in-place is only allowed on a leaf tensor")
	local oE: {Elem}
	local scalar: Elem = nil
	if typeof(other) == "number" then
		scalar = self._flow.config.elementConstructor(other)
	elseif isFT(other) then
		local of = other :: Node
		assert(of._flow == self._flow, "FlowTensor: flow mismatch")
		assert(of.numel == self.numel, "FlowTensor: in-place operand numel mismatch")
		oE = of.elements
	elseif isTensorLike(other) then
		assert((other :: TensorLike).numel == self.numel, "FlowTensor: in-place operand numel mismatch")
		oE = boxTensorNums(self._flow, other :: Types.Tensor)
	else
		error("FlowTensor: unsupported in-place operand " .. typeof(other), 3)
	end
	local els = self.elements
	if scalar ~= nil then
		local fn = resolveBin(self._flow, name, els[1], scalar)
		for i = 1, #els do els[i] = fn(els[i], scalar) end
	else
		local src = oE :: {Elem}
		local fn = resolveBin(self._flow, name, els[1], src[1])
		for i = 1, #els do els[i] = fn(els[i], src[i]) end
	end
	rawset(self, "_cache", nil)
	return self
end

function FlowTensor.add_(self: Node, other: Operand): Node
	return inplaceArith(self, "add", other)
end
function FlowTensor.sub_(self: Node, other: Operand): Node
	return inplaceArith(self, "sub", other)
end
function FlowTensor.mul_(self: Node, other: Operand): Node
	return inplaceArith(self, "mul", other)
end
function FlowTensor.div_(self: Node, other: Operand): Node
	return inplaceArith(self, "div", other)
end

-- Shapes -------------------------------------------------------------
local function inferReshape(shape: Types.Shape, numel: number): Types.Shape
	local out: Types.Shape = CLONE(shape)
	local known, wild = 1, nil
	for i = 1, #out do
		if out[i] == -1 then
			assert(wild == nil, "FlowTensor.reshape: more than one -1")
			wild = i
		else
			assert(out[i] > 0, "FlowTensor.reshape: dims must be positive or -1")
			known *= out[i]
		end
	end
	if wild ~= nil then
		assert(numel % known == 0, "FlowTensor.reshape: cannot infer dim")
		out[wild] = numel // known
	end
	assert(numelOf(out) == numel, "FlowTensor.reshape numel mismatch")
	return out
end

function FlowTensor.reshape(self: Node, shape: Types.Shape): Node
	local s = self
	local outShape = inferReshape(shape, s.numel)
	local els: {Elem} = CREATE(s.numel)
	for i = 1, s.numel do els[i] = s.elements[i] end
	local node = makeNode(s._flow, outShape, els, { s }, "general", "reshape", nil, nil)
	-- Task 728: a reshape is a bijection on elements, so the gradient passes through
	-- unchanged. Before this it fell back to finite differences (2n extra forwards).
	;node._shapeIdentity = true
	;node._fwd = function(E: {{Elem}}): {Elem}
		return E[1]
	end
	return node
end

function FlowTensor.transpose(self: Node, d1: number, d2: number): Node
	local s = self
	local nd = s.ndim
	assert(d1 >= 1 and d1 <= nd and d2 >= 1 and d2 <= nd and d1 ~= d2, "FlowTensor.transpose: bad dims")
	local outShape = CLONE(s.shape)
	outShape[d1], outShape[d2] = outShape[d2], outShape[d1]
	-- permute elements
	local inSt = s.strides
	local idx: {number} = CREATE(nd, 1)
	local out: {Elem} = CREATE(s.numel)
	local order: {number} = CREATE(s.numel)
	for li = 0, s.numel - 1 do
		idx[d1], idx[d2] = idx[d2], idx[d1]
		local off = 0
		for d = 1, nd do off += (idx[d] - 1) * inSt[d] end
		idx[d1], idx[d2] = idx[d2], idx[d1]
		out[li + 1] = s.elements[off + 1]
		order[li + 1] = off + 1
		for d = nd, 1, -1 do
			idx[d] += 1
			if idx[d] <= outShape[d] then break end
			idx[d] = 1
		end
	end
	local node = makeNode(s._flow, outShape, out, { s }, "general", "transpose", nil, nil)
	-- Task 728: the same scatter-add map, so transpose no longer uses finite differences.
	;node._map = order
	;node._fwd = function(E: {{Elem}}): {Elem}
		local src = E[1]
		local r: {Elem} = CREATE(#order)
		for i = 1, #order do r[i] = src[order[i]] end
		return r
	end
	return node
end

function FlowTensor.t(self: Node): Node
	local s = self
	assert(s.ndim == 2, "FlowTensor.t needs a 2D tensor")
	return FlowTensor.transpose(self, 1, 2)
end

-- Shape moves -------------------------------------------------------
local function gatherNode(self: Node, outShape: Types.Shape, map: {number}, opName: string): Node
	local out: {Elem} = CREATE(#map)
	for i = 1, #map do out[i] = self.elements[map[i]] end
	local node = makeNode(self._flow, outShape, out, { self }, "general", opName, nil, nil)
	-- Task 728: the gather is linear, so its backward is a scatter-add of g into a
	-- zero array at the same map. Keeping the map makes that exact and cheap.
	;node._map = map
	;node._fwd = function(E: {{Elem}}): {Elem}
		local src = E[1]
		local r: {Elem} = CREATE(#map)
		for i = 1, #map do r[i] = src[map[i]] end
		return r
	end
	return node
end

function FlowTensor.permute(self: Node, order: Types.Shape): Node
	local s = self
	local nd = s.ndim
	assert(#order == nd, "FlowTensor.permute: order length mismatch")
	local seen: {[number]: boolean} = {}
	local outShape: Types.Shape = CREATE(nd)
	for i = 1, nd do
		local d = order[i]
		assert(d >= 1 and d <= nd and not seen[d], "FlowTensor.permute: order must be a permutation of 1..ndim")
		seen[d] = true
		outShape[i] = s.shape[d]
	end
	local inSt = s.strides
	local idx: {number} = CREATE(nd, 1)
	local map: {number} = CREATE(s.numel)
	for li = 1, s.numel do
		local off = 0
		for d = 1, nd do off += (idx[d] - 1) * inSt[order[d]] end
		map[li] = off + 1
		for d = nd, 1, -1 do
			idx[d] += 1
			if idx[d] <= outShape[d] then break end
			idx[d] = 1
		end
	end
	return gatherNode(self, outShape, map, "permute")
end

function FlowTensor.narrow(self: Node, dim: number, start: number, length: number): Node
	local s = self
	local d = if dim < 0 then s.ndim + dim + 1 else dim
	assert(d >= 1 and d <= s.ndim, "FlowTensor.narrow: bad dim")
	assert(start >= 1 and length >= 0 and start + length - 1 <= s.shape[d], "FlowTensor.narrow: range out of bounds")
	local outShape = CLONE(s.shape)
	outShape[d] = length
	local inSt = s.strides
	local idx: {number} = CREATE(s.ndim, 1)
	local n = numelOf(outShape)
	local map: {number} = CREATE(n)
	for li = 1, n do
		local off = 0
		for q = 1, s.ndim do
			local c = if q == d then idx[q] + start - 1 else idx[q]
			off += (c - 1) * inSt[q]
		end
		map[li] = off + 1
		for q = s.ndim, 1, -1 do
			idx[q] += 1
			if idx[q] <= outShape[q] then break end
			idx[q] = 1
		end
	end
	return gatherNode(self, outShape, map, "narrow")
end

function FlowTensor.squeeze(self: Node, dim: number?): Node
	local s = self
	local shape = s.shape
	local outShape: Types.Shape = {}
	for i = 1, #shape do
		local drop = false
		if dim == nil then
			drop = shape[i] == 1
		else
			local d = if dim < 0 then #shape + dim + 1 else dim
			drop = i == d and shape[i] == 1
		end
		if not drop then table.insert(outShape, shape[i]) end
	end
	return FlowTensor.reshape(self, outShape)
end

function FlowTensor.unsqueeze(self: Node, dim: number): Node
	local s = self
	local nd = s.ndim + 1
	local d = if dim < 0 then nd + dim + 1 else dim
	assert(d >= 1 and d <= nd, "FlowTensor.unsqueeze: bad dim")
	local outShape: Types.Shape = {}
	local k = 0
	for i = 1, nd do
		if i == d then
			table.insert(outShape, 1)
		else
			k += 1
			table.insert(outShape, s.shape[k])
		end
	end
	return FlowTensor.reshape(self, outShape)
end

function FlowTensor.flatten(self: Node, startDim: number?, endDim: number?): Node
	local s = self
	local start = startDim or 1
	local finish = endDim or s.ndim
	if start < 0 then start = s.ndim + start + 1 end
	if finish < 0 then finish = s.ndim + finish + 1 end
	assert(start >= 1 and finish <= s.ndim and start <= finish, "FlowTensor.flatten: bad dims")
	local outShape: Types.Shape = {}
	for i = 1, start - 1 do table.insert(outShape, s.shape[i]) end
	local flat = 1
	for i = start, finish do flat *= s.shape[i] end
	table.insert(outShape, flat)
	for i = finish + 1, s.ndim do table.insert(outShape, s.shape[i]) end
	return FlowTensor.reshape(self, outShape)
end

-- Reductions ---------------------------------------------------------
function FlowTensor.sum(self: Node, dim: number | {number}?, keepdim: boolean?): Node
	if dim == nil then return reduceForward(self, "sum") end
	local s = self
	return reduceDimForward(s, "sum", normalizeDims(s.ndim, dim), keepdim == true)
end

function FlowTensor.mean(self: Node, dim: number | {number}?, keepdim: boolean?): Node
	if dim == nil then return reduceForward(self, "mean") end
	local s = self
	return reduceDimForward(s, "mean", normalizeDims(s.ndim, dim), keepdim == true)
end

local function extremumForward(self: Node, name: string): Node
	local flow = self._flow
	local cfg = flow.config
	local aE = self.elements
	assert(#aE > 0, "FlowTensor." .. name .. " needs at least one element")
	local best, bi = aE[1], 1
	local bestN = cfg.elementToNumber(best)
	for i = 2, #aE do
		local v = cfg.elementToNumber(aE[i])
		if (name == "max" and v > bestN) or (name == "min" and v < bestN) then
			best, bi, bestN = aE[i], i, v
		end
	end
	local node = makeNode(flow, { 1 }, { best }, { self }, "reduction", name, nil, nil)
	node._index = bi
	return node
end

-- Extremum over one or more dims: one value and one source index per output
-- cell. The index lets backward route the whole gradient to that cell.
local function extremumDimForward(self: Node, name: string, dims: {number}, keep: boolean): Node
	local flow = self._flow
	local cfg = flow.config
	local shape = self.shape
	local elems = self.elements
	local outShape, mst, _ = dimMapMany(shape, dims, keep)
	local outNumel = numelOf(outShape)
	local best: {Elem} = CREATE(outNumel)
	local bestN: {number} = CREATE(outNumel, 0)
	local bestIdx: {number} = CREATE(outNumel, 0)
	local seen: {boolean} = CREATE(outNumel, false)
	assert(#elems > 0, "FlowTensor." .. name .. " needs at least one element")
	local idx: {number} = CREATE(#shape, 1)
	local off = 0
	for li = 1, #elems do
		local v = cfg.elementToNumber(elems[li])
		if not seen[off + 1] then
			seen[off + 1] = true
			best[off + 1] = elems[li]
			bestN[off + 1] = v
			bestIdx[off + 1] = li
		elseif (name == "max" and v > bestN[off + 1]) or (name == "min" and v < bestN[off + 1]) then
			best[off + 1] = elems[li]
			bestN[off + 1] = v
			bestIdx[off + 1] = li
		end
		for q = #shape, 1, -1 do
			idx[q] += 1
			off += mst[q]
			if idx[q] <= shape[q] then break end
			off -= mst[q] * shape[q]
			idx[q] = 1
		end
	end
	local node = makeNode(flow, outShape, best, { self }, "reduction", name, nil, nil)
	node._dims = dims
	node._keep = keep
	node._argIndex = bestIdx
	return node
end

function FlowTensor.max(self: Node, dim: number | {number}?, keepdim: boolean?): Node
	if dim == nil then return extremumForward(self, "max") end
	local s = self
	return extremumDimForward(s, "max", normalizeDims(s.ndim, dim), keepdim == true)
end

function FlowTensor.min(self: Node, dim: number | {number}?, keepdim: boolean?): Node
	if dim == nil then return extremumForward(self, "min") end
	local s = self
	return extremumDimForward(s, "min", normalizeDims(s.ndim, dim), keepdim == true)
end

-- argmax/argmin over one dim: the source index that max/min already records,
-- mapped back to its coordinate along that dim. The result is a leaf (no grad).
local function argExtremum(self: Node, name: string, dim: number | {number}, keepdim: boolean?): Node
	assert(dim ~= nil, "FlowTensor." .. name .. " needs a dim")
	local dims = normalizeDims(self.ndim, dim)
	assert(#dims == 1, "FlowTensor." .. name .. " takes one dim")
	local d = dims[1]
	local node = extremumDimForward(self, if name == "argmax" then "max" else "min", dims, keepdim == true)
	local cfg = self._flow.config
	local shape = self.shape
	local st = contigStrides(shape)
	local out: {Elem} = CREATE(#node._argIndex)
	for c = 1, #node._argIndex do
		local li = node._argIndex[c] - 1
		local coord = (li // st[d]) % shape[d] + 1
		out[c] = cfg.elementConstructor(coord)
	end
	return FlowTensor.fromElements(self._flow, CLONE(node.shape), out, false)
end

function FlowTensor.argmax(self: Node, dim: number | {number}?, keepdim: boolean?): Node
	return argExtremum(self, "argmax", dim, keepdim)
end

function FlowTensor.argmin(self: Node, dim: number | {number}?, keepdim: boolean?): Node
	return argExtremum(self, "argmin", dim, keepdim)
end

-- Composite reductions (task 729) ------------------------------------
-- These are written as graphs over ops that already have analytic rules, so
-- their backward is exact and stays in the native set with no new node kind.
-- Gather by index (task 732) ------------------------------------------
-- Both are gather nodes, so the analytic scatter-add backward below applies:
-- repeated indices accumulate, which is what a selection gradient must do.
local function indexList(flow: Flow, index: FT | Types.Tensor): {number}
	local els: {Elem}
	if isFT(index) then
		local of = index :: Node
		els = of.elements
	elseif isTensorLike(index) then
		els = boxTensorNums(flow, index :: Types.Tensor)
	else
		error("FlowTensor.index_select: index must be a FlowTensor or a Tensor", 3)
	end
	local cfg = flow.config
	local out: {number} = CREATE(#els)
	for i = 1, #els do out[i] = cfg.elementToNumber(els[i]) end
	return out
end

function FlowTensor.index_select(self: Node, dim: number, index: FT | Types.Tensor): Node
	local s = self
	local d = if dim < 0 then s.ndim + dim + 1 else dim
	assert(d >= 1 and d <= s.ndim, "FlowTensor.index_select: bad dim")
	local idxArr = indexList(s._flow, index)
	for i = 1, #idxArr do
		assert(idxArr[i] >= 1 and idxArr[i] <= s.shape[d], "FlowTensor.index_select: index out of range")
	end
	local outShape = CLONE(s.shape)
	outShape[d] = #idxArr
	local n = numelOf(outShape)
	local map: {number} = CREATE(n)
	local coord: {number} = CREATE(s.ndim, 1)
	for li = 1, n do
		local off = 0
		for q = 1, s.ndim do
			local c = if q == d then idxArr[coord[q]] else coord[q]
			off += (c - 1) * s.strides[q]
		end
		map[li] = off + 1
		for q = s.ndim, 1, -1 do
			coord[q] += 1
			if coord[q] <= outShape[q] then break end
			coord[q] = 1
		end
	end
	return gatherNode(s, outShape, map, "index_select")
end

function FlowTensor.masked_select(self: Node, mask: FT | Types.Tensor): Node
	local s = self
	local keep = selectMask(s._flow, mask)
	assert(#keep == s.numel, "FlowTensor.masked_select: mask numel mismatch")
	local map: {number} = {}
	for i = 1, #keep do
		if keep[i] then table.insert(map, i) end
	end
	return gatherNode(s, { #map }, map, "masked_select")
end

-- Scan (task 745) ----------------------------------------------------
-- cumsum along one dim. The backward of a scan is a reverse scan of the incoming
-- gradient over the same layout, which is exact and needs no map.
function FlowTensor.cumsum(self: Node, dim: number?): Node
	local s = self
	local d = if dim == nil then s.ndim else (if dim < 0 then s.ndim + dim + 1 else dim)
	assert(d >= 1 and d <= s.ndim, "FlowTensor.cumsum: bad dim")
	local shape = s.shape
	local outer, n, inner = 1, shape[d], 1
	for q = 1, d - 1 do outer *= shape[q] end
	for q = d + 1, s.ndim do inner *= shape[q] end
	local src = s.elements
	local out: {Elem} = CREATE(s.numel)
	local cfg = s._flow.config
	local add = if cfg.operations ~= nil then cfg.operations.add else nil
	local function plus(a: Elem, b: Elem): Elem
		if add ~= nil then return add(a, b) end
		return cfg.elementConstructor(cfg.elementToNumber(a) + cfg.elementToNumber(b))
	end
	for o = 0, outer - 1 do
		for k = 0, inner - 1 do
			local acc = nil
			for i = 0, n - 1 do
				local idx = (o * n + i) * inner + k + 1
				acc = if acc == nil then src[idx] else plus(acc, src[idx])
				out[idx] = acc
			end
		end
	end
	local node = makeNode(s._flow, CLONE(shape), out, { s }, "scan", "cumsum", nil, nil)
	;node._scan = { dim = d, outer = outer, n = n, inner = inner }
	return node
end

-- Boolean reductions (task 745b): a numeric 0/1 leaf with no parents, so no
-- gradient exists to ask for. Asking is an error, not a silent zero.
local function boolReduce(self: Node, name: string, wantAll: boolean): Node
	if self.requires_grad then
		error("FlowTensor." .. name .. ": a boolean reduction has no gradient", 3)
	end
	local cfg = self._flow.config
	local hit = false
	for i = 1, self.numel do
		local nonzero = cfg.elementToNumber(self.elements[i]) ~= 0
		if wantAll and not nonzero then
			hit = false
			break
		end
		if not wantAll and nonzero then
			hit = true
			break
		end
		hit = wantAll
	end
	local v = cfg.elementConstructor(if hit then 1 else 0)
	return newNode(self._flow, { 1 }, { v }, false)
end

function FlowTensor.all(self: Node): Node
	return boolReduce(self, "all", true)
end

function FlowTensor.any(self: Node): Node
	return boolReduce(self, "any", false)
end

function FlowTensor.logsumexp(self: Node, dim: number | {number}?, keepdim: boolean?): Node
	local s = self
	local d = dim or s.ndim
	local mv = s:max(d, true)
	local shifted = (s - mv):exp()
	local total = shifted:sum(d, true)
	local out = total:log() + mv
	if keepdim ~= true then out = out:squeeze(d) end
	return out
end

function FlowTensor.softmax(self: Node, dim: number | {number}?): Node
	local s = self
	local d = dim or s.ndim
	local mv = s:max(d, true)
	local e = (s - mv):exp()
	return e / e:sum(d, true)
end

function FlowTensor.var(self: Node, dim: number | {number}?, keepdim: boolean?, unbiased: boolean?): Node
	local s = self
	local shape = s.shape
	local n = 1
	if dim == nil then
		n = s.numel
	else
		local ds = typeof(dim) == "table" and dim or { dim }
		for _, d0 in ipairs(ds) do
			local d = if d0 < 0 then s.ndim + d0 + 1 else d0
			n *= shape[d]
		end
	end
	local centre = if dim == nil then s - s:mean() else s - s:mean(dim, true)
	local sq = centre * centre
	local total = if dim == nil then sq:sum() else sq:sum(dim, true)
	local denom = if unbiased == true and n > 1 then n - 1 else n
	local out = total / denom
	if dim ~= nil and keepdim ~= true then out = out:squeeze(dim) end
	return out
end

function FlowTensor.std(self: Node, dim: number | {number}?, keepdim: boolean?, unbiased: boolean?): Node
	return self:var(dim, keepdim, unbiased):sqrt()
end

function FlowTensor.dot(self: Node, other: Operand): Node
	return (binaryForward(self, "mul", other)):sum()
end

function FlowTensor.norm(self: Node): Node
	return binaryForward(self, "mul", self):sum():sqrt()
end

-- Matmul -------------------------------------------------------------
function FlowTensor.matmul(self: Node, other: Operand): Node
	return matmulForward(self, other)
end

-- Backward -----------------------------------------------------------
function FlowTensor.backward(self: Node): ()
	local s = self
	local flow = s._flow
	local cfg = flow.config
	local order: {Node} = {}
	local seen: {[Node]: boolean} = {}
	local function visit(n: Node)
		if seen[n] then return end
		seen[n] = true
		local ps = n.parents
		for i = 1, #ps do visit(ps[i]) end
		order[#order + 1] = n
	end
	visit(s)
	local grads: {[Node]: {Elem}} = {}
	local oneE = if cfg.one ~= nil then cfg.one else cfg.elementConstructor(1)
	local g0: {Elem} = CREATE(s.numel)
	for i = 1, s.numel do g0[i] = oneE end
	grads[s] = g0
	for i = #order, 1, -1 do
		local node = order[i]
		local g = grads[node]
		if g ~= nil and #node.parents > 0 then
			local produced = backwardNode(node, g)
			for k, p in ipairs(node.parents) do
				local pg = produced[k]
				if pg ~= nil then
					grads[p] = if grads[p] ~= nil then accumulate(flow, grads[p], pg) else pg
				end
			end
		end
	end
	for node, g in pairs(grads) do
		if node.requires_grad then
			node.grad = newNode(flow, CLONE(node.shape), g, false)
		end
	end
	if s.requires_grad and s.grad == nil then
		s.grad = newNode(flow, CLONE(s.shape), g0, false)
	end
end

-- Metamethods --------------------------------------------------------
FlowTensor.__add = function(a: Node | number, b: Node | number): Node
	if typeof(a) == "number" then return binaryForward(b :: Node, "add", a) end
	return binaryForward(a :: Node, "add", b)
end
FlowTensor.__sub = function(a: Node | number, b: Node | number): Node
	if typeof(a) == "number" then return binaryForward(unaryForward(b :: Node, "neg", nil), "add", a) end
	return binaryForward(a :: Node, "sub", b)
end
FlowTensor.__mul = function(a: Node | number, b: Node | number): Node
	if typeof(a) == "number" then return binaryForward(b :: Node, "mul", a) end
	return binaryForward(a :: Node, "mul", b)
end
FlowTensor.__div = function(a: Node | number, b: Node | number): Node
	if typeof(a) == "number" then
		return binaryForward(unaryForward(b :: Node, "reciprocal", nil), "mul", a)
	end
	return binaryForward(a :: Node, "div", b)
end
FlowTensor.__unm = function(a: Node): Node
	return unaryForward(a, "neg", nil)
end
FlowTensor.__pow = function(a: Node | number, b: number): Node
	assert(typeof(a) ~= "number", "FlowTensor pow needs a tensor base")
	return unaryForward(a :: Node, "pow", b)
end
FlowTensor.__len = function(a: Node): number
	return a.numel
end
FlowTensor.__tostring = function(a: Node): string
	return project(a):toString()
end

--////////////////////////////////////////////////////////////////////
-- Index: raw fields, the lazy numeric tensor, native methods, then the
-- Tensor-method delegate (with finite-difference backward).
--////////////////////////////////////////////////////////////////////
local DENY: {[string]: boolean} = {
	destroy = true,
	backward_async = true,
	set_config = true,
	get_config = true,
	compile = true,
	in_place = true,
	scatter_ = true,
	map_ = true,
	log_ = true,
	log2_ = true,
	log10_ = true,
	log1p_ = true,
}

FlowTensor.__index = function(self: Node, key: string): Elem
	local raw = rawget(self, key)
	if raw ~= nil then return raw end
	if key == "tensor" then return project(self) end
	if key == "grad" then return nil end
	-- Internal fields read as nil must stay nil: a generated delegate here
	-- would be a function where callers expect nil (_arg, _argElems, _fwd).
	if string.sub(key, 1, 1) == "_" then return nil end
	local m = rawget(FlowTensor, key)
	if m ~= nil then return m end
	if DENY[key] then
		return function()
			error("FlowTensor." .. tostring(key) .. " is not supported; operate on .tensor explicitly")
		end
	end
	local gen = function(target: Node, ...: Elem): Elem
		local Interop = require(script.Parent.Interop)
		local res = Interop.DelegateMethod(FlowTensor, target, key, table.pack(...))
		-- A no-argument method is a unary op, so an autograd rule for its name
		-- can replace the finite-difference fallback (task 716).
		if typeof(res) == "table" and getmetatable(res) == FlowTensor and select("#", ...) == 0 then
			(res :: Node)._unary = true
		end
		return res
	end
	rawset(FlowTensor, key, gen)
	return gen
end

return FlowTensor
