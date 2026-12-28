--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Topk  sort / argsort / topk along one dimension
--
-- Tensor-side op: the multi-output case (values AND indices) does not fit
-- the single-output Router contract, so the work happens here. Autograd (task
-- 190): `values` carries the graph when the input requires grad; `indices`
-- NEVER carries a graph (task 332 decision, torch semantics: indices are Int64
-- integers, so `idx.requires_grad == false and idx._op == nil` always — a
-- future differentiable-indices change must be a deliberate edit, pinned in
-- VerificationExtra5). Detached inputs build no graph at all.
--
-- Tie-break, pinned by task 153: equal values order by LOWEST index first,
-- i.e. the comparison uses the index as its final key, so the result is
-- deterministic and matches a stable sort.
--
-- Returns two values (values, indices), like torch:
--   local v, idx = x:topk(5)        -- last dim, largest first, sorted
--   local v, idx = x:sort(1, true)  -- dim 1, descending
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Enums = Types.Enums
local TensorMod = require(script.Parent.Parent.Tensor)
local StrideMod = require(script.Parent.Parent.Stride)
local Codec = require(script.Parent.Parent.Parent.DType.Codec)
local DTypeDescriptor = require(script.Parent.Parent.Parent.DType.Descriptor)

type Tensor = Types.Tensor

local Topk = {}

-- Task 528: the A/B switch used to be read straight out of the global table, so a value set once outlived the session
-- and silently reordered results for every later caller. It is module-local now, and only `Topk.SetSelectMode` writes it.
local selectMode: string? = nil

-- Decode a 0-based linear index into 1-based coordinates of `shape`.
local function decode(li: number, shape: {number}, strides: {number}): {number}
	local coords = table.create(#shape, 0)
	local r = li
	for d = 1, #shape do
		local c = math.floor(r / strides[d])
		r -= c * strides[d]
		coords[d] = c + 1
	end
	return coords
end

local function contigStrides(shape: {number}): {number}
	local st = table.create(#shape, 1)
	local acc = 1
	for d = #shape, 1, -1 do
		st[d] = acc
		acc *= shape[d]
	end
	return st
end

-- Sequential writer over a tensor's storage span. The outputs this module
-- allocates are always contiguous, and rows are visited in row-major order
-- when sorting the last dim, so writes can skip the per-element `set_` path
-- (which was 1.8x slower than the pure-Lua loop it replaces).
local function makeWriter(t: Tensor)
	local bytes = DTypeDescriptor.ByteSize(t.dtype)
	local total = t.numel
	if total == 0 then
		return function(_: number, _: number) end
	end
	local sp = t._storageHandle.storage:GetSpans(t.offset, total * bytes)
	local count = #sp
	local starts = table.create(count)
	local bufs = table.create(count)
	local offs = table.create(count)
	local lens = table.create(count)
	local acc = 0
	for i = 1, count do
		starts[i] = acc
		bufs[i] = sp[i].buffer
		offs[i] = sp[i].offset
		lens[i] = sp[i].length
		acc += sp[i].length
	end
	local isF32 = t.dtype == Enums.DType.Float32
	-- Task 193: POSITIONAL, not sequential. The old writer assumed rows arrive in row-major order, which is only true
	-- when sorting the last dim; sorting dim = 1 therefore went through `set_` per element (32,000 calls on 1000x32,
	-- 187.5 ms against 33.3 ms for the same work on the last dim). Storage is nearly always one span, so the scan
	-- below costs one comparison per write.
	return function(flat1: number, v: number)
		local target = (flat1 - 1) * bytes
		local i = 1
		while i < count and target >= starts[i] + lens[i] do
			i += 1
		end
		local at = offs[i] + (target - starts[i])
		-- Task 526: outputs are freshly allocated and contiguous, so this is one span and the seek above is a single
		-- comparison. That assumption is now checked rather than trusted: an index outside the storage raises by name
		-- instead of writing at a byte offset the buffer does not own.
		if target < starts[i] or target >= starts[i] + lens[i] then
			error(
				string.format(
					'topk writer: flat index %d (byte %d) is outside span %d of %d (ends at %d)',
					flat1,
					target,
					i,
					count,
					starts[i] + lens[i]
				)
			)
		end
		if isF32 then
			buffer.writef32(bufs[i], at, v)
		else
			Codec.Write(t.dtype, bufs[i], at, v)
		end
	end
end
type Ordered = {number}

-- 1-based indices of vals[1..n] in value order; ties broken by lower index.
local function order(vals: {number}, n: number, descending: boolean): Ordered
	local perm = table.create(n)
	for i = 1, n do perm[i] = i end
	if descending then
		table.sort(perm, function(a, b)
			local va, vb = vals[a], vals[b]
			if va == vb then return a < b end
			return va > vb
		end)
	else
		table.sort(perm, function(a, b)
			local va, vb = vals[a], vals[b]
			if va == vb then return a < b end
			return va < vb
		end)
	end
	return perm
end
-- Task 191: bounded-heap partial select. Returns up to `keep` source indices
-- WITHOUT ordering all `n` values past position `keep`. The root of the
-- returned array is the WORST kept index (rank `keep`), which is exactly what
-- `kthvalue` needs.
-- Task 336: measured crossover (LOGBOOK session 7e). Heap wins consistently up to
-- keep ~ n/3: at n = 4096 the heap/order ratio is 0.10 (k=1), 0.36 (k=8), 0.53
-- (k=n/10), 0.69 (n/8), 0.81 (n/6), 0.53 (n/3). Past n/3 the two paths are within
-- noise of each other (0.6-1.4, absolute times under 7 ms), so the gate stops there.
local TOPK_HEAP_RATIO = 3

local function heapSelect(vals: {number}, n: number, keep: number, descending: boolean): {number}
	local heap = table.create(keep)
	local size = 0
	-- `worse(a, b)`: a sits above b in this min-heap (a ranks lower). Equal
	-- values break towards the LOWER index, matching `order` (task 153).
	local function worse(a: number, b: number): boolean
		local va, vb = vals[a], vals[b]
		if va == vb then
			return a > b
		end
		return if descending then va < vb else va > vb
	end
	local function siftUp(i: number)
		while i > 1 do
			local p = i // 2
			if not worse(heap[i], heap[p]) then
				break
			end
			heap[i], heap[p] = heap[p], heap[i]
			i = p
		end
	end
	local function siftDown(i: number)
		while true do
			local l, r = i * 2, i * 2 + 1
			local low = i
			if l <= size and worse(heap[l], heap[low]) then
				low = l
			end
			if r <= size and worse(heap[r], heap[low]) then
				low = r
			end
			if low == i then
				break
			end
			heap[i], heap[low] = heap[low], heap[i]
			i = low
		end
	end
	for i = 1, n do
		if size < keep then
			size += 1
			heap[size] = i
			siftUp(size)
		elseif worse(heap[1], i) then
			heap[1] = i
			siftDown(1)
		end
	end
	return heap
end

-- Which source positions the outputs take, in output order.
--   offset > 0      -> one rank (`kthvalue`/`median`): root of an offset+1 heap
--   sorted == false -> heap order only, nothing ordered past k (task 191)
--   otherwise       -> full stable order, then slice
local function pick(vals: {number}, n: number, keep: number, descending: boolean, sorted: boolean, offset: number): {number}
	assert(offset == 0 or keep == 1, "partial select: offset needs keep == 1")
	if offset > 0 then
		local heap = heapSelect(vals, n, offset + 1, descending)
		return { heap[1] }
	end
	-- Task 336/528: forces a path so the two can be A/B'd on the same data; nil means the measured gate.
	local mode = selectMode
	local useHeap
	if mode == "heap" then
		useHeap = true
	elseif mode == "order" then
		useHeap = false
	else
		useHeap = not sorted and keep * TOPK_HEAP_RATIO <= n
	end
	if useHeap then
		return heapSelect(vals, n, keep, descending)
	end
	local perm = order(vals, n, descending)
	local out = table.create(keep)
	for i = 1, keep do
		out[i] = perm[i]
	end
	return out
end

local function validate(x: Tensor, dim: number?, k: number?): number
	local ndim = x.ndim
	local d = dim or ndim
	assert(type(d) == "number" and d == d and d == math.floor(d), "sort/topk dim must be an integer, got " .. tostring(dim))
	assert(d >= 1 and d <= ndim, "sort/topk dim out of range for shape [" .. table.concat(x.shape, "x") .. "]")
	if k ~= nil then
		assert(type(k) == "number" and k == k and k ~= math.huge and k ~= -math.huge and k == math.floor(k), "topk needs k to be an integer >= 1, got " .. tostring(k))
		assert(k >= 1, "topk needs k >= 1")
		assert(
			k <= x.shape[d],
			"topk: k (" .. tostring(k) .. ") > size (" .. tostring(x.shape[d]) .. ") along dim " .. tostring(d)
		)
	end
	return d
end

-- Shared core: order every row along `d`, keep the first `keep` entries.
local function run(x: Tensor, d: number, keep: number, descending: boolean, sorted: boolean, offset: number): (Tensor, Tensor)
	local shape = x.shape
	local ndim = #shape
	local dimLen = shape[d]
	local outShape = table.clone(shape)
	outShape[d] = keep
	local values = TensorMod.new(outShape, { dtype = x.dtype })
	local indices = TensorMod.new(outShape, { dtype = Enums.DType.Int64 })
	local rshape, rstrides = {}, {}
	for i = 1, ndim do
		if i ~= d then
			rshape[#rshape + 1] = shape[i]
			rstrides[#rstrides + 1] = x.strides[i]
		end
	end
	local rows = 1
	for _, s in ipairs(rshape) do rows *= s end
	local contigF32 = x.dtype == Enums.DType.Float32 and StrideMod.IsContiguous(shape, x.strides)
	local flat
	if contigF32 then
		-- One pass over the storage span: read every value once, then slice rows.
		local total = x.numel
		local sp = x._storageHandle.storage:GetSpans(x.offset, total * 4)
		flat = table.create(total)
		local buf, off, rem = sp[1].buffer, sp[1].offset, sp[1].length
		local si = 1
		for i = 1, total do
			if rem < 4 then
				si += 1
				local s = sp[si]
				buf, off, rem = s.buffer, s.offset, s.length
			end
			flat[i] = buffer.readf32(buf, off)
			off += 4
			rem -= 4
		end
	end
	local cstrides = contigStrides(shape)
	local dimStride = cstrides[d]
	-- Row indices are enumerated in the REDUCED shape's own row-major order, so
	-- decode with its contiguous strides, not the tensor's (a tensor stride there
	-- made every row decode to row 1).
	local rcontig = contigStrides(rshape)
	local bulkVal, bulkIdx = makeWriter(values), makeWriter(indices)
	local outStrides = contigStrides(outShape)
	local outDimStride = outStrides[d]
	local vals = table.create(dimLen)
	local coords = table.create(ndim, 1)
	for r = 0, rows - 1 do
		local rc = decode(r, rshape, rcontig)
		local k = 1
		local base = 0
		local outBase = 0
		for i = 1, ndim do
			if i == d then
				coords[i] = 1
			else
				coords[i] = rc[k]
				base += (rc[k] - 1) * x.strides[i]
				outBase += (rc[k] - 1) * outStrides[i]
				k += 1
			end
		end
		if flat ~= nil then
			for j = 1, dimLen do vals[j] = flat[base + (j - 1) * dimStride + 1] end
		else
			for j = 1, dimLen do
				coords[d] = j
				vals[j] = x:get(coords)
			end
		end
		local perm = pick(vals, dimLen, keep, descending, sorted, offset)
		-- Task 193: every dim writes in bulk now; the output offset is computed rather than assumed.
		for out = 1, keep do
			local src = perm[out]
			local at = outBase + (out - 1) * outDimStride + 1
			bulkVal(at, vals[src])
			bulkIdx(at, src)
		end
	end
	-- Autograd (task 190): `values` is differentiable, `indices` is not (torch
	-- semantics). The gradient scatters back to the SOURCE position of each
	-- winner; ties follow the module's stable-sort rule (lowest index wins),
	-- which is already what `order` produces, so the backward needs no extra
	-- tie logic. No graph is built unless the input requires grad.
	if x.requires_grad then
		values.requires_grad = true
		values._op = "topk"
		values._children = { x }
		values._backward = function(_self: Types.Tensor, grad: Types.Tensor): { Types.Tensor? }
			local g = x:clone()
			g:requires_grad_(false)
			g:zero_()
			local vshape = values.shape
			local c = table.create(#vshape, 1)
			for _ = 1, values.numel do
				local gv = grad:get(c)
				if gv ~= 0 then
					local target = table.clone(c)
					target[d] = indices:get(c)
					g:set_(target, g:get(target) + gv)
				end
				local d2 = #vshape
				while d2 >= 1 do
					c[d2] += 1
					if c[d2] <= vshape[d2] then break end
					c[d2] = 1
					d2 -= 1
				end
			end
			return { g }
		end
	end
	return values, indices
end

function Topk.Topk(x: Tensor, k: number, dim: number?, largest: boolean?, sorted: boolean?): (Tensor, Tensor)
	local d = validate(x, dim, k)
	local desc = if largest == nil then true else largest
	-- Task 191: `sorted = false` is now honoured (heap select, no full order).
	return run(x, d, k, desc, sorted ~= false, 0)
end

-- Task 191: k-th smallest along `dim` (1-based), torch `kthvalue` semantics.
function Topk.Kthvalue(x: Tensor, k: number, dim: number?): (Tensor, Tensor)
	local d = validate(x, dim, k)
	return run(x, d, 1, false, true, k - 1)
end

-- Task 191: torch `median` — the LOWER middle for an even-length dim. With no
-- `dim` the input is flattened first; this library has no 0-d tensors, so that
-- form returns [1] tensors rather than scalars.
function Topk.Median(x: Tensor, dim: number?): (Tensor, Tensor)
	if dim == nil then
		local flat = x:reshape({ x.numel })
		return Topk.Kthvalue(flat, math.max(1, math.ceil(flat.numel / 2)), 1)
	end
	local d = validate(x, dim, nil)
	return Topk.Kthvalue(x, math.max(1, math.ceil(x.shape[d] / 2)), d)
end

function Topk.Sort(x: Tensor, dim: number?, descending: boolean?): (Tensor, Tensor)
	local d = validate(x, dim, nil)
	return run(x, d, x.shape[d], descending == true, true, 0)
end

function Topk.Argsort(x: Tensor, dim: number?, descending: boolean?): Tensor
	local v, idx = Topk.Sort(x, dim, descending)
	return idx
end

-- Task 528: the only way to force a select path

-- Task 532: exposed ONLY so the writer's range guard can be exercised from a pin. It cannot fire through the public
-- API, because every output this module writes is freshly allocated and therefore single-span; an unreachable guard
-- nobody has ever seen fire is not protection. Not part of the supported surface.
Topk._testMakeWriter = makeWriter
-- Task 528: the only way to force a select path (a debugging/timing knob, not a user-facing option). An unrecognised
-- mode RAISES and names the value: before this, an unknown mode was ignored outright, which reads as "the two paths are
-- equivalent" when in fact the measured gate silently took over.
function Topk.SetSelectMode(mode: string?): ()
	assert(
		mode == nil or mode == "heap" or mode == "order",
		string.format('topk select mode must be nil, "heap" or "order", got %s', tostring(mode))
	)
	selectMode = mode
end

return Topk
