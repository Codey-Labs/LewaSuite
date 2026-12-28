--!strict
--////////////////////////////////////////////////////////////////////
-- Kernels.Store - shared bulk output write
--////////////////////////////////////////////////////////////////////
-- Task 598: this started inside Kernels.LinearAlgebra (task 592) because kron/cdist/pdist were the first kernels that needed
-- it, but Convolution, Pooling and Loss had the same per-element :set_ problem. A kernel that computes its whole result
-- into a flat Lua array should end with one storeFlat call: one GetSpans for the destination, one buffer write per element.
--
-- Measured: element-at-a-time out:set_ costs ~2 us (index-table allocation plus dispatch); this costs ~95 ns.
-- Note element size comes from logical_bytes() // numel because DType exposes no size accessor.
local Types = require(script.Parent.Parent.Types)
local Enums = Types.Enums
local Codec = require(script.Parent.Parent.Core.DType.Codec)
local Access = require(script.Parent.Parent.Core.Storage.Access)
local StrideMod = require(script.Parent.Parent.Core.Tensor.Stride)

local Store = {}

function Store.elemSize(t: Types.Tensor): number
	return t:logical_bytes() // t.numel
end

-- Task 606: "write a flat table into a tensor" had two conventions behind one optional argument, and the default suited
-- exactly one half of the callers. That ambiguity is what caused task 601, where pooling's 1-based per-chunk table was read as if
-- it were keyed absolutely and every chunk after the first read nil holes. They are now two named functions over one writer:
--
--   storeFlat  - src is keyed by ABSOLUTE element index, so it reads src[fromElem+1 .. fromElem+count]. kron, cdist, pdist, conv.
--   storeSlice - src is keyed from 1, so it reads src[1 .. count]. Every pooling kernel, which builds a table per chunk.
local function writeFrom(out: Types.Tensor, fromElem: number, count: number, src: {number}, srcFirst: number, label: string)

	if count <= 0 then return end

	local es = out:logical_bytes() // out.numel

	local writeFn = if out.dtype == Enums.DType.Float32 then buffer.writef32
		elseif out.dtype == Enums.DType.Float64 then buffer.writef64
		else Codec.Get(out.dtype).Write

	local reads = if label == "storeFlat"
		then "absolute keys: it reads src[fromElem+1 .. fromElem+count]"
		else "1-based keys: it reads src[1 .. count]"

	local oi = srcFirst

	for _, ssp in ipairs(out._storageHandle.storage:GetSpans(out.offset + fromElem * es, count * es)) do

		local buf, off = ssp.buffer, ssp.offset

		local cnt = ssp.length // es

		for _ = 1, cnt do

			local v = src[oi]

			-- Task 596b: this was an assert(v ~= nil, string.format(...)), and Lua evaluates the message argument whether or
			-- not the assertion holds, so every written element paid for formatting a string that was discarded. Measured:
			-- 301 ns/element before, and the guard fires once at most, so it only needs to build the message on failure.
			if v == nil then
				error(string.format(
					"%s: src[%d] is nil. %s uses %s, so a table built for the other convention leaves holes.",
					label, oi, label, reads), 2)
			end

			writeFn(buf, off, v)

			oi += 1

			off += es

		end

	end

end

-- src keyed by absolute element index: reads src[fromElem+1 .. fromElem+count].
function Store.storeFlat(out: Types.Tensor, fromElem: number, count: number, src: {number})

	writeFrom(out, fromElem, count, src, fromElem + 1, "storeFlat")

end

-- src keyed from 1: reads src[1 .. count]. Use this when the table is a per-chunk buffer, not a whole-tensor image.
function Store.storeSlice(out: Types.Tensor, fromElem: number, count: number, src: {number})

	writeFrom(out, fromElem, count, src, 1, "storeSlice")

end

--////////////////////////////////////////////////////////////////////
-- Accumulation (task 616)
--////////////////////////////////////////////////////////////////////
-- A backward kernel scatters into a destination several times: max_pool adds one gradient to the argmax, avg_pool adds grad/area to
-- every cell of a window, conv accumulates dWeight once per output element, and cdist/pdist add into both operand gradients. The
-- pattern in Router was `dst:set_(idx, dst:get(idx) + v)` - two full tensor round trips per contribution, ~4 us each.
--
-- Contract, and it is deliberately narrow:
--   * `Store.accumulator(t)` returns a handle holding a flat copy of t's CURRENT logical values, so a destination that was not zero
--     keeps its contents.
--   * `Store.accumAdd(acc, index, value)` adds to a 1-based FLAT logical element index. Several adds to the same index sum, exactly
--     as repeated set_/get pairs would.
--   * `Store.accumFlush(acc)` writes the whole tensor once. Nothing else may write `t` between accumulator() and accumFlush().
--   * Reads through the tensor (`t:get`) between those calls will NOT see pending adds - the accumulator owns the values, and mixing
--     the two views is the bug this contract forbids.
-- It trades one flat read of the destination for removing two tensor round trips per contribution; for a kernel that contributes more
-- than once (all of the above), that is the whole cost of the loop.
function Store.accumulator(t: Types.Tensor)

	-- The flush goes through storeFlat, which writes logical elements into the destination's storage spans - correct for a
	-- contiguous tensor, silently wrong for a strided view, where logical order is not memory order. A pin written before any
	-- kernel used this caught exactly that, so the contract is enforced instead of documented: backward kernels allocate their
	-- gradients fresh and contiguous, which is the only shape this needs.
	assert(StrideMod.IsContiguous(t.shape, t.strides),
		"Store.accumulator: destination must be contiguous (a fresh gradient, not a view); flush writes in logical order")

	local flat = Store.readFlat(t)

	return { target = t, flat = flat }

end

export type Accumulator = { target: Types.Tensor, flat: {number} }

function Store.accumAdd(acc: Accumulator, index: number, value: number)

	acc.flat[index] += value

end

function Store.accumFlush(acc: Accumulator)

	Store.storeFlat(acc.target, 0, acc.target.numel, acc.flat)

end

-- Read a contiguous tensor's logical elements into one flat Lua array: one GetSpans, one read per element.
-- The twin of storeFlat, so a kernel never needs :get in an element loop. Callers must pass a contiguous tensor.
function Store.readFlat(t: Types.Tensor): {number}

	local values = table.create(t.numel)

	Store.readFlatInto(t, values)

	return values

end

-- The one span-read primitive (task 603: this, flattenF32 and flatSeq were three copies of the same loop, and the fourth
-- would have been written wrong). Reads `total` elements of size `bs` starting at byte `base` into `out`, using `read`.
function Store.readRangeInto(stor, base: number, total: number, bs: number, read, out: {number})

	if total <= 0 then return end

	local sp = stor:GetSpans(base, total * bs)

	local si = 1

	local buf, off, rem = sp[1].buffer, sp[1].offset, sp[1].length

	local done = 0
	if read == buffer.readf32 then
		while done < total do
			local m = rem // 4
			assert(m >= 1, "readRangeInto: span holds no whole element")
			local base = done
			for q = 1, m do out[base + q] = buffer.readf32(buf, off) off += 4 end
			done += m
			rem -= m * 4
			if done < total and rem == 0 then si += 1 local ssp = sp[si] buf, off, rem = ssp.buffer, ssp.offset, ssp.length end
		end
		return
	end
	while done < total do
		local m = rem // bs
		assert(m >= 1, "readRangeInto: span holds no whole element")
		for q = 1, m do out[done + q] = read(buf, off) off += bs end
		done += m
		rem -= m * bs
		if done < total and rem == 0 then si += 1 local ssp = sp[si] buf, off, rem = ssp.buffer, ssp.offset, ssp.length end
	end
end

-- Read a whole tensor into a caller-provided table, normalising a strided input first. Returns the tensor actually read
-- (the contiguous source), because callers need its offset for follow-up arithmetic.
function Store.readFlatInto(t: Types.Tensor, out: {number}): Types.Tensor

	local src = t

	if not StrideMod.IsContiguous(t.shape, t.strides) then

		src = t:contiguous()

	end

	local es = src:logical_bytes() // src.numel

	local readFn = if src.dtype == Enums.DType.Float32 then buffer.readf32
		elseif src.dtype == Enums.DType.Float64 then buffer.readf64
		else Access.NumberReader(src.dtype)

	Store.readRangeInto(src._storageHandle.storage, src.offset, src.numel, es, readFn, out)

	return src

end

return Store