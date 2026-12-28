--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.Losses
--
-- Loss functions. Single source; Functional re-exports.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type Shape = Types.Shape
type ExecutionContext = Types.ExecutionContext
type CrossEntropyOptions = {
	label_smoothing: number?,
	ignore_index: number?,
	reduction: string?,
	shift: boolean?,
	weight: Tensor?,
}
type NLLLossOptions = {
	reduction: string?,
	ignore_index: number?,
}
type TensorAutograd = Tensor & {
	_op: string?,
	_children: {Tensor}?,
	_backward: ((Tensor, Tensor) -> {Tensor?})?,
}

local Shared = require(script.Parent.Shared)
local requirePositive = Shared.requirePositive
local validateDimension = Shared.validateDimension
local EPSILON = Shared.EPSILON
local Losses = {}

local function shapeText(shape: { number }): string
	local parts = table.create(#shape)
	for i = 1, #shape do
		parts[i] = tostring(shape[i])
	end
	return "{" .. table.concat(parts, ", ") .. "}"
end

local function sameShape(a: { number }, b: { number }): boolean
	if #a ~= #b then return false end
	for i = 1, #a do
		if a[i] ~= b[i] then return false end
	end
	return true
end

local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)

local function requireTensor(op: string, value: Tensor, name: string): ()
	if typeof(value) ~= "table" or value.shape == nil then
		error(op .. ": " .. name .. " must be a Tensor, got " .. typeof(value), 2)
	end
end

local function requireSameShape(op: string, input: Tensor, other: Tensor, otherName: string): ()
	requireTensor(op, input, "input")
	requireTensor(op, other, otherName)
	if not sameShape(input.shape, other.shape) then
		error(op .. ": " .. otherName .. " shape mismatch of " .. shapeText(other.shape) .. ", expected " .. shapeText(input.shape), 2)
	end
end

-- Class-index targets for nll_loss/cross_entropy use the leading dims of the input
-- ([N] for [N,C], [B,T] for [B,T,C]), or the explicit flat [N*...] / trailing-1 forms
-- the fused kernel already canonicalizes.
local function requireTargetShape(op: string, input: Tensor, target: Tensor): ()
	requireTensor(op, input, "input")
	requireTensor(op, target, "target")
	if input.ndim < 2 then
		error(op .. ": input must have at least 2 dimensions [N, C], got " .. shapeText(input.shape), 2)
	end
	local inputShape = input.shape
	local targetShape = target.shape
	local nd = #inputShape
	local rows = 1
	for i = 1, nd - 1 do rows *= inputShape[i] end
	local ok = false
	if #targetShape == 0 then
		ok = rows == 1
	elseif #targetShape == 1 and targetShape[1] == rows then
		ok = true
	elseif #targetShape == nd - 1 then
		ok = true
		for i = 1, #targetShape do
			if targetShape[i] ~= inputShape[i] then ok = false break end
		end
	elseif #targetShape == nd and targetShape[nd] == 1 then
		ok = true
		for i = 1, nd - 1 do
			if targetShape[i] ~= inputShape[i] then ok = false break end
		end
	end
	if not ok then
		local expected = table.create(nd - 1)
		for i = 1, nd - 1 do expected[i] = inputShape[i] end
		error(op .. ": target shape mismatch of " .. shapeText(targetShape) .. ", expected " .. shapeText(expected) .. " (leading dims of input " .. shapeText(inputShape) .. ")", 2)
	end
end

-- Target validation helpers. One streaming pass over dense Float32/Float64 spans:
-- single-span tensors resolve via GetSpanAt without a span table; chunk-crossing
-- tensors walk GetSpans; other dtypes/layouts fall back to to_table().
-- MODE_UNIT = finite range [0, 1] with min/max, MODE_FINITE = finite only,
-- MODE_NONNEG = finite and >= 0. Returns (badKind, badValue, lo, hi):
-- badKind 0 = ok, 1 = non-finite, 2 = negative.
local MODE_UNIT = 1
local MODE_FINITE = 2
local MODE_NONNEG = 3

local function scanSpan(
	read: (buffer, number) -> number,
	buf: buffer,
	off: number,
	count: number,
	es: number,
	mode: number,
	lo: number,
	hi: number
): (number, number, number, number)
	for _ = 1, count do
		local v = read(buf, off)
		if v ~= v or v == math.huge or v == -math.huge then return 1, v, lo, hi end
		if mode == MODE_UNIT then
			if v < lo then lo = v end
			if v > hi then hi = v end
		elseif mode == MODE_NONNEG and v < 0 then
			return 2, v, lo, hi
		end
		off += es
	end
	return 0, 0, lo, hi
end

local function denseFloatScan(t: Tensor, mode: number): (number, number, number, number)
	local total = t.numel
	if total == 0 then return 0, 0, math.huge, -math.huge end
	local dt = t.dtype
	local es = if dt == Types.Enums.DType.Float32 then 4 elseif dt == Types.Enums.DType.Float64 then 8 else 0
	if es ~= 0 then
		local shape, strides = t.shape, t.strides
		local dense = true
		local acc = 1
		for i = #shape, 1, -1 do
			if shape[i] ~= 1 and strides[i] ~= acc then dense = false break end
			acc *= shape[i]
		end
		if dense then
			local storage = t._storageHandle.storage
			local totalBytes = total * es
			local read = if es == 4 then buffer.readf32 else buffer.readf64
			local lo, hi = math.huge, -math.huge
			local getAt = storage.GetSpanAt
			local buf, start = nil, nil
			if getAt ~= nil then
				buf, start = getAt(storage, t.offset, totalBytes)
			end
			if buf ~= nil and start ~= nil then
				return scanSpan(read, buf, start, total, es, mode, lo, hi)
			end
			local spans = storage:GetSpans(t.offset, totalBytes)
			local nread = 0
			for _, sp in ipairs(spans) do
				local count = math.floor(sp.length / es)
				if count > 0 then
					local kind, bad, nlo, nhi = scanSpan(read, sp.buffer, sp.offset, count, es, mode, lo, hi)
					if kind ~= 0 then return kind, bad, nlo, nhi end
					lo, hi = nlo, nhi
					nread += count
				end
			end
			if nread == total then return 0, 0, lo, hi end
		end
	end
	local lo, hi = math.huge, -math.huge
	for _, v in ipairs(t:to_table()) do
		if v ~= v or v == math.huge or v == -math.huge then return 1, v, lo, hi end
		if mode == MODE_UNIT then
			if v < lo then lo = v end
			if v > hi then hi = v end
		elseif mode == MODE_NONNEG and v < 0 then
			return 2, v, lo, hi
		end
	end
	return 0, 0, lo, hi
end

local function requireUnitRange(op: string, target: Tensor): ()
	if target.numel == 0 then return end
	local kind, bad, lo, hi = denseFloatScan(target, MODE_UNIT)
	if kind == 1 then
		error(op .. ": target values must be in [0, 1], got non-finite value " .. tostring(bad), 2)
	end
	if lo < 0 or hi > 1 then
		error(op .. ": target values must be in [0, 1], got min=" .. tostring(lo) .. ", max=" .. tostring(hi), 2)
	end
end

local function requireFiniteTarget(op: string, target: Tensor): ()
	if DTypeDescriptor.IsFloating(target.dtype) and target.numel > 0 then
		local okScan, kind, bad = pcall(denseFloatScan, target, MODE_FINITE)
		if not okScan then return end
		if kind == 1 then
			error(op .. ": target contains non-finite value " .. tostring(bad) .. "; class indices must be finite integers", 2)
		end
	end
end

local Activations = require(script.Parent.Activations)
local StorageAccess = require(script.Parent.Parent.Core.Storage.Access)

-- Task 282: read a contiguous f32 tensor once through its storage spans instead of one
-- Tensor:get per element. Returns nil when the layout or dtype is not supported, so the
-- caller falls back to element-wise reads (slower, never wrong).
-- Task 286/283: one shared span walk (Core.Storage.Access.ReadFlat) instead of a private copy.
-- Float32 and Int64 are the dtypes callers actually pass; anything else, or any non-contiguous
-- layout, returns nil so the caller keeps element-wise reads (slower, never wrong).
local READABLE_DTYPES = {
	[Types.Enums.DType.Float32] = true,
	[Types.Enums.DType.Int64] = true,
}

local function ceFlatNote(code: string)
	-- Task 288: record *why* the span read declined, so a silent fallback is observable.
	rawset(_G, "__lewaTorchCEFlatLast", code)
	local counts = rawget(_G, "__lewaTorchCEFlatReasons")
	if type(counts) ~= "table" then
		counts = {}
		rawset(_G, "__lewaTorchCEFlatReasons", counts)
	end
	counts[code] = (counts[code] or 0) + 1
end

local function readFlat(tt: Tensor): { number }?
	local total = tt.numel
	if total == 0 then
		ceFlatNote("empty")
		return {}
	end
	if rawget(_G, "__lewaTorchCEFlatReadOff") then
		ceFlatNote("switch")
		return nil
	end
	if not READABLE_DTYPES[tt.dtype] then
		ceFlatNote("dtype")
		return nil
	end
	local shape, strides = tt.shape, tt.strides
	local acc = 1
	for i = #shape, 1, -1 do
		if strides[i] ~= acc then
			ceFlatNote("strided")
			return nil
		end
		acc *= shape[i]
	end
	local ok, vals = pcall(function()
		return StorageAccess.ReadFlat(tt._storageHandle.storage, tt.dtype, tt.offset, total)
	end)
	if not ok then
		rawset(_G, "__lewaTorchCEFlatErr", tostring(vals))
		ceFlatNote("error")
		return nil
	end
	if vals == nil then
		ceFlatNote("span-nil")
		return nil
	end
	ceFlatNote("ok")
	return vals
end

function Losses.mse_loss(
	prediction: Tensor,
	target: Tensor
): Tensor
	requireTensor("mse_loss", prediction, "input")
	requireTensor("mse_loss", target, "target")
	return prediction
		:sub(target)
		:pow(2)
		:mean()
end
function Losses.l1_loss(
	prediction: Tensor,
	target: Tensor
): Tensor
	requireTensor("l1_loss", prediction, "input")
	requireTensor("l1_loss", target, "target")
	return prediction
		:sub(target)
		:abs()
		:mean()
end
function Losses.smooth_l1_loss(
	prediction: Tensor,
	target: Tensor,
	beta: number?
): Tensor
	requireTensor("smooth_l1_loss", prediction, "input")
	requireTensor("smooth_l1_loss", target, "target")
	local b = beta or 1

	requirePositive(b, "SmoothL1 beta")

	local difference = prediction
		:sub(target)
		:abs()

	return difference:map(function(v: number): number
		if v < b then
			return 0.5 * v * v / b
		end

		return v - 0.5 * b
	end, function(v: number): number
		return if v < b then v / b else 1
	end):mean()
end
function Losses.huber_loss(
	prediction: Tensor,
	target: Tensor,
	delta: number?
): Tensor
	requireTensor("huber_loss", prediction, "input")
	requireTensor("huber_loss", target, "target")
	local d = delta or 1

	requirePositive(d, "Huber delta")

	local difference = prediction
		:sub(target)
		:abs()

	return difference:map(function(v: number): number
		if v <= d then
			return 0.5 * v * v
		end

		return d * (v - 0.5 * d)
	end, function(v: number): number
		return if v <= d then v else d
	end):mean()
end
function Losses.binary_cross_entropy(
	prediction: Tensor,
	target: Tensor
): Tensor
	requireSameShape("binary_cross_entropy", prediction, target, "target")
	requireUnitRange("binary_cross_entropy", target)
	local p = prediction:map(function(v: number): number
		return math.clamp(
			v,
			EPSILON,
			1 - EPSILON
		)
	end, function(v: number): number
		return if v > EPSILON and v < 1 - EPSILON then 1 else 0
	end)

	-- Detached constant: cloning p made this track grad through fill_, which corrupted
	-- the BCE backward (task 174fg sweep). Keep the constant out of the graph.
	local one = p:detach():clone():fill_(1)

	local positive = target:mul(
		p:log()
	)

	local negative = one
		:sub(target)
		:mul(
			one:sub(p):log()
		)

	return positive
		:add(negative)
		:neg()
		:mean()
end
function Losses.binary_cross_entropy_with_logits(
	logits: Tensor,
	target: Tensor
): Tensor
	requireSameShape("binary_cross_entropy_with_logits", logits, target, "target")
	requireUnitRange("binary_cross_entropy_with_logits", target)
	local loss = logits:map2(
		target,
		function(
			x: number,
			y: number
		): number
			local maxValue = math.max(x, 0)

			return maxValue
			- x * y
				+ math.log(
					1 + math.exp(-math.abs(x))
				)
		end
	)

	return loss:mean()
end
-- Task 160/166/167/168: fused cross_entropy. One pass over contiguous f32 logits
-- computes the mean (optionally label-smoothed) cross entropy over all rows, masks
-- ignore_index rows out of both loss and grad, and uses a one-pass analytic
-- backward (p - q) * grad / validRows. Logits [N, C] with targets [N], or
-- [B, T, C] with targets [B, T] (the sequence case GPTBlock trains on).
local function strideFastCrossEntropy(input: Tensor, target: Tensor, opts: CrossEntropyOptions?): Tensor?
	local t: Tensor = input
	-- Task 294/295: clear any stale reason BEFORE any early return, so even a call that declines here
	-- (capture builder, kill switch) or never reaches the span read reports not-called.
	rawset(_G, "__lewaTorchCEFlatLast", "not-called")
	if rawget(_G, "__LewaTorchCaptureBuilder") ~= nil then
		return nil
	end
	if rawget(_G, "__lewaTorchCrossEntropySlow") == true then
		return nil
	end
	local eps: number = 0
	local ignore: number? = nil
	local shift = false
	if opts ~= nil then
		eps = opts.label_smoothing or 0
		ignore = opts.ignore_index
		shift = opts.shift == true
	end
	if type(eps) ~= "number" or eps < 0 or eps >= 1 then
		return nil
	end
	local shiftOff = if shift then 1 else 0
	local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
	local Enums = require(script.Parent.Parent.Types).Enums
	-- Task 649: the fused path used to be f32-only through four hard-coded 4s. Nothing in it needs f32: the row table is doubles either
	-- way, so only the decode changes. Float64 now takes the same pass - same order, same math.exp, so the f64 loss is the double result of
	-- exactly this algorithm rather than a different one (measured 63.3x slower before, 29.992 ms against 0.470 on 64x100).
	local dt = t.dtype
	local isF32 = dt == Enums.DType.Float32
	if not (isF32 or dt == Enums.DType.Float64) then
		return nil
	end	local es = if isF32 then 4 else 8
	local read = if isF32 then buffer.readf32 else buffer.readf64
	local write = if isF32 then buffer.writef32 else buffer.writef64
	local ndim = #t.shape
	if ndim ~= 2 and ndim ~= 3 then
		return nil
	end
	local acc = 1
	for i = ndim, 1, -1 do
		if t.strides[i] ~= acc then
			return nil
		end
		acc *= t.shape[i]
	end
	local B, T, N
	if ndim == 2 then
		B, T, N = t.shape[1], 1, t.shape[2]
	else
		B, T, N = t.shape[1], t.shape[2], t.shape[3]
	end
	local rows = B * T
	if B < 1 or T < 1 or N < 2 then
		return nil
	end
	if shift and (ndim ~= 3 or T < 2) then
		return nil
	end
	local tgt: Tensor = target
	if tgt.numel ~= rows then
		return nil
	end
	local t3 = ndim == 3
	local S = if shift then T - 1 else T
	local function targetAt(b: number, tt: number): number
		if not t3 then
			if #tgt.shape == 1 then
				return target:get({ b })
			end
			return target:get({ b, 1 })
		end
		if #tgt.shape == 3 then
			return target:get({ b, tt, 1 })
		end
		if #tgt.shape == 2 then
			return target:get({ b, tt })
		end
		return target:get({ (b - 1) * T + tt })
	end
	-- 693: targetAt cost one full tensor `get` per row (2.85 us each, 182 us of a 285 us call at 64x10).
	-- One span walk up front replaces all of them; the per-row lookup becomes a table index.
	local tgtFlat = readFlat(target)
	local targetAtRaw = targetAt
	local function tv(b: number, tt: number): number
		if tgtFlat ~= nil then
			if not t3 then
				return tgtFlat[b]
			end
			return tgtFlat[(b - 1) * T + tt + shiftOff]
		end
		return targetAtRaw(b, tt + shiftOff)
	end
	local valid = 0
	for b = 1, B do
		for tt = 1, S do
			local ti = tv(b, tt)
			if ignore == nil or ti ~= ignore then
				if ti ~= ti or ti < 1 or ti > N or ti ~= math.floor(ti) then
					return nil
				end
				valid += 1
			end
		end
	end
	if valid < 1 then
		return nil
	end
	local sp = t._storageHandle.storage:GetSpans(t.offset, rows * N * es)
	local si = 1
	local buf, off, rem = sp[1].buffer, sp[1].offset, sp[1].length
	local row = table.create(N)
	-- 713: optionally keep the softmax the forward just computed. It costs one input-sized f32/f64 buffer
	-- held for the graph's lifetime, so it is behind a size limit; below it the backward skips both the
	-- max rescan and the whole exp pass (703: 2.68-2.79x on that pass in isolation).
	local probBuf = nil
	local probW = write
	local probR = read
	local PROB_LIMIT = 8 * 1024 * 1024
	if t.requires_grad and rows * N * es <= PROB_LIMIT then
		probBuf = buffer.create(rows * N * es)
	end
	local mxRow = if t.requires_grad then table.create(rows, 0) else nil
	local rowIdx = 0
	local total = 0
	for b = 1, B do
		for tt = 1, T do
			local active = tt <= S
			local ti = if active then tv(b, tt) else 0
			local masked = (not active) or (ignore ~= nil and ti == ignore)
			local mx, sumx = -math.huge, 0
			for j = 1, N do
				if rem < es then
					si += 1
					local s = sp[si]
					buf, off, rem = s.buffer, s.offset, s.length
				end
				local v = read(buf, off)
				off += es
				-- es, not 4: an f64 element is 8 bytes, so a hard-coded 4 left the span counter too high and a row
				-- that straddled two spans read past the end of the first one.
				rem -= es
				row[j] = v
				sumx += v
				if v > mx then mx = v end
			end
			if mxRow ~= nil then
				rowIdx += 1
				mxRow[rowIdx] = mx
			end
			if active then
				local selected = row[ti]
				local ssum = 0
				for j = 1, N do
					local e = math.exp(row[j] - mx)
					row[j] = e
					ssum += e
				end
				if probBuf ~= nil then
					local pbase = (rowIdx - 1) * N * es
					local inv0 = 1 / ssum
					for j = 1, N do
						probW(probBuf, pbase + (j - 1) * es, row[j] * inv0)
					end
				end
				if not masked then
					local lse = mx + math.log(ssum)
					if eps > 0 then
						total += (1 - eps) * (lse - selected) + eps * (lse - sumx / N)
					else
						total += lse - selected
					end
				end
			end
		end
	end
	local out = TensorMod.new({ 1 }, { dtype = t.dtype }) :: TensorAutograd
	out:set_({ 1 }, total / valid)
	if t.requires_grad then
		out.requires_grad = true
		out._op = "cross_entropy"
		out._children = { input }
		out._backward = function(_self: Types.Tensor, grad: Types.Tensor): { Types.Tensor? }
			-- Task 166: one read pass, one write pass, one tensor allocated.
			local gshape = table.create(ndim)
			for i = 1, ndim do gshape[i] = t.shape[i] end
			local g: Tensor = TensorMod.new(gshape, { dtype = t.dtype })
			local scale = grad:item() / valid
			local base = eps / N * scale
			local wsp = g._storageHandle.storage:GetSpans(g.offset, rows * N * es)
			local wi = 1
			local wbuf, woff, wrem = wsp[1].buffer, wsp[1].offset, wsp[1].length
			local rsp = t._storageHandle.storage:GetSpans(t.offset, rows * N * es)
			local ri = 1
			local rbuf, roff, rrem = rsp[1].buffer, rsp[1].offset, rsp[1].length
			local rrow = table.create(N)
			local bIdx = 0
			local function put(v: number)
				if wrem < es then
					wi += 1
					local s = wsp[wi]
					wbuf, woff, wrem = s.buffer, s.offset, s.length
				end
				write(wbuf, woff, v)
				woff += es
				wrem -= es
			end
			for b = 1, B do
				for tt = 1, T do
					local active = tt <= S
					local ti = if active then tv(b, tt) else 0
					local masked = (not active) or (ignore ~= nil and ti == ignore)
					bIdx += 1
					local ssum = 1
					if probBuf ~= nil then
						local pbase = (bIdx - 1) * N * es
						for j = 1, N do
							rrow[j] = probR(probBuf, pbase + (j - 1) * es)
						end
					else
						local mx = mxRow[bIdx]
						for j = 1, N do
							if rrem < es then
								ri += 1
								local s = rsp[ri]
								rbuf, roff, rrem = s.buffer, s.offset, s.length
							end
							local v = read(rbuf, roff)
							roff += es
							rrem -= es
							rrow[j] = v
						end
						ssum = 0
						for j = 1, N do
							local e = math.exp(rrow[j] - mx)
							rrow[j] = e
							ssum += e
						end
					end
					if masked then
						for j = 1, N do put(0) end
					else
						local inv = scale / ssum
						for j = 1, N do
							local gv = rrow[j] * inv - base
							if j == ti then gv -= scale * (1 - eps) end
							put(gv)
						end
					end
				end
			end
			return { g }
		end
	end
	rawset(_G, "__lewaTorchCrossEntropy", (rawget(_G, "__lewaTorchCrossEntropy") or 0) + 1)
	return out
end
-- Task 176: fused nll_loss. Reads only the `rows` selected logits (never the full row
-- set), skips log_softmax entirely, and builds one gradient tensor with `rows` writes
-- instead of gather -> neg -> mean chaining three nodes. Any dtype, any strides: it
-- indexes through get(), so non-contiguous logits work (the CE fast path rejects those
-- and falls back here). `_G.__lewaTorchNLLLossSlow = true` restores the composed path.
local function strideFastNLLLoss(input: Tensor, target: Tensor): Tensor?
	if rawget(_G, "__LewaTorchCaptureBuilder") ~= nil then
		return nil
	end
	if rawget(_G, "__lewaTorchNLLLossSlow") == true then
		return nil
	end
	local t: Tensor = input
	local ndim = #t.shape
	if ndim < 1 then
		return nil
	end
	local N = t.shape[ndim]
	local rows = 1
	for i = 1, ndim - 1 do
		rows *= t.shape[i]
	end
	if N < 1 or rows < 1 or target.numel ~= rows then
		return nil
	end
	local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
	local Enums = require(script.Parent.Parent.Types).Enums
	local dt = target.dtype
	if dt ~= Enums.DType.Int64 and (Enums.DType.Int32 == nil or dt ~= Enums.DType.Int32) then
		return nil
	end
	local leadN = ndim - 1
	local tgtShape = target.shape
	local tgtN = #tgtShape
	local function advance(idx: { number }, shape: { number }, n: number): boolean
		local d = n
		while d >= 1 do
			idx[d] += 1
			if idx[d] <= shape[d] then
				return true
			end
			idx[d] = 1
			d -= 1
		end
		return false
	end
	-- 698: the row select read one target:get per row and one input:get per row. The target is the cheap
	-- half to flatten (rows values, no extra data), so read it once and keep the single logit get.
	local total, cnt = 0.0, 0
	local flatTarget = nil
	if rawget(_G, "__lewaTorchNLLLossPerRow") == nil then
		local vals = readFlat(target)
		if vals ~= nil and #vals >= rows then
			flatTarget = vals
		end
	end
	if flatTarget ~= nil then
		local lead = table.create(math.max(1, leadN), 1)
		local coords = table.create(ndim, 1)
		for r = 1, rows do
			local cls = flatTarget[r]
			if cls ~= cls or cls < 1 or cls > N or cls ~= math.floor(cls) then
				return nil
			end
			for i = 1, leadN do
				coords[i] = lead[i]
			end
			coords[ndim] = cls
			total += t:get(coords)
			cnt += 1
			if leadN > 0 then
				advance(lead, t.shape, leadN)
			end
		end
	else
		local lead = table.create(math.max(1, leadN), 1)
		local ti = table.create(math.max(1, tgtN), 1)
		local coords = table.create(ndim, 1)
		for _ = 1, rows do
			local cls = target:get(ti)
			if cls ~= cls or cls < 1 or cls > N or cls ~= math.floor(cls) then
				return nil
			end
			for i = 1, leadN do
				coords[i] = lead[i]
			end
			coords[ndim] = cls
			total += t:get(coords)
			cnt += 1
			if not advance(ti, tgtShape, tgtN) then
				break
			end
			if leadN > 0 then
				advance(lead, t.shape, leadN)
			end
		end
	end
	if cnt ~= rows then
		return nil
	end
	local out = TensorMod.new({ 1 }, { dtype = t.dtype }) :: TensorAutograd
	out:set_({ 1 }, -total / cnt)
	if t.requires_grad then
		out.requires_grad = true
		out._op = "nll_loss"
		out._children = { input }
		out._backward = function(_self: Types.Tensor, grad: Types.Tensor): { Types.Tensor? }
			local g: Tensor = TensorMod.new(t.shape, { dtype = t.dtype })
						local memsetDone = false
			if rawget(_G, "__lewaTorchNLLLossMemset") ~= false and rawget(_G, "__lewaTorchZeroMemset") ~= false
				and tostring(t.dtype):find("Float32", 1, true) ~= nil then
				local okSpans, spans = pcall(function()
					return g._storageHandle.storage:GetSpans(g.offset, g.numel * 4)
				end)
				if okSpans and spans ~= nil and #spans > 0 then
					memsetDone = true
					for _, sp in ipairs(spans) do
						buffer.fill(sp.buffer, sp.offset, 0, sp.length)
					end
				end
			end
			if not memsetDone then
				g:zero_()
			end
			local scale = -grad:item() / cnt
			-- 701: the backward repeated the forward's two per-row calls - a target:get to find the
			-- class, then a g:set_ with a coordinate table. The gradient was just zeroed, so the
			-- selected slots are written in flat order: the target array the forward already read,
			-- one span walk, no coordinate tables.
			local isF32 = tostring(t.dtype):find("Float32", 1, true) ~= nil
			local esz = if isF32 then 4 else 8
			local wfn = if isF32 then buffer.writef32 else buffer.writef64
			local wrote = false
			if flatTarget ~= nil then
				local okS, sp = pcall(function()
					return g._storageHandle.storage:GetSpans(g.offset, g.numel * esz)
				end)
				if okS and sp ~= nil and #sp > 0 then
					local si = 1
					local wbuf, woff, wrem = sp[1].buffer, sp[1].offset, sp[1].length
					local pos = 0
					local okAll = true
					for r = 1, rows do
						local need = ((r - 1) * N + flatTarget[r] - 1) - pos
						while need > 0 do
							if wrem < esz then
								si += 1
								if sp[si] == nil then
									okAll = false
									break
								end
								local s = sp[si]
								wbuf, woff, wrem = s.buffer, s.offset, s.length
							end
							local take = math.min(need, math.floor(wrem / esz))
							woff += take * esz
							wrem -= take * esz
							pos += take
							need -= take
						end
						if not okAll then
							break
						end
						if wrem < esz then
							si += 1
							if sp[si] == nil then
								okAll = false
								break
							end
							local s = sp[si]
							wbuf, woff, wrem = s.buffer, s.offset, s.length
						end
						wfn(wbuf, woff, scale)
						woff += esz
						wrem -= esz
						pos += 1
					end
					wrote = okAll
					if okAll then
						_G.__s701rows = (rawget(_G, '__s701rows') or 0) + rows
					end
				else
					_G.__s701err = tostring(sp)
				end
			else
				_G.__s701err = 'flatTarget nil'
			end
			if wrote then
				rawset(_G, "__lewaTorchNLLSpanWrites", (rawget(_G, "__lewaTorchNLLSpanWrites") or 0) + 1)
			end
			if not wrote then
				local l2 = table.create(math.max(1, leadN), 1)
				local t2 = table.create(math.max(1, tgtN), 1)
				local c2 = table.create(ndim, 1)
				for _ = 1, rows do
					local cls = target:get(t2)
					for i = 1, leadN do
						c2[i] = l2[i]
					end
					c2[ndim] = cls
					g:set_(c2, scale)
					if not advance(t2, tgtShape, tgtN) then
						break
					end
					if leadN > 0 then
						advance(l2, t.shape, leadN)
					end
				end
			end
			return { g }
		end
	end
	rawset(_G, "__lewaTorchNLLLoss", (rawget(_G, "__lewaTorchNLLLoss") or 0) + 1)
	return out
end

function Losses.nll_loss(
	input: Tensor,
	target: Tensor,
	opts: NLLLossOptions?
): Tensor
	-- target: class indices, either [N] for [N, C] input or full gather-style index.
	-- Must be an integer dtype (gather requirement) with 1-based values.
	-- Task 267: `reduction = "mean" | "sum" | "none"` (default "mean"). The fused path only
	-- computes the mean; "sum" and "none" use the composed gather -> neg path so autograd covers
	-- them. An unknown mode raises instead of silently returning the mean.
	local reduction = "mean"
	local ignore: number? = nil
	if opts ~= nil then
		if type(opts) ~= "table" then
			error('nll_loss: opts must be a table, e.g. { reduction = "sum" }')
		end
		if opts.reduction ~= nil then
			reduction = opts.reduction
		end
		if opts.ignore_index ~= nil then
			if type(opts.ignore_index) ~= "number" then
				error("nll_loss: ignore_index must be a number, got " .. type(opts.ignore_index), 2)
			end
			ignore = opts.ignore_index
		end
	end
	if reduction ~= "mean" and reduction ~= "sum" and reduction ~= "none" then
		error('nll_loss: reduction must be "mean", "sum" or "none", got ' .. tostring(reduction))
	end
	requireTargetShape("nll_loss", input, target)
	if reduction == "mean" and ignore == nil then
		do
			local fastLoss = strideFastNLLLoss(input, target)
			if fastLoss ~= nil then
				return fastLoss
			end
		end
	end
	requireFiniteTarget("nll_loss", target)
	local idx = target
	local keepMask: Tensor? = nil
	if ignore ~= nil then
		local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
		local Enums = Types.Enums
		local targetVals = target:to_table()
		local safeFlat = TensorMod.new({ #targetVals }, { dtype = Enums.DType.Int64 })
		local maskFlat = TensorMod.new({ #targetVals }, { dtype = Enums.DType.Float32 })
		for i, tv in ipairs(targetVals) do
			if tv == ignore then
				safeFlat:set_({ i }, 1)
				maskFlat:set_({ i }, 0)
			else
				safeFlat:set_({ i }, tv)
				maskFlat:set_({ i }, 1)
			end
		end
		idx = safeFlat:reshape(target.shape)
		keepMask = maskFlat:reshape(target.shape)
	end
	local unsqueezed = false
	if target.ndim == input.ndim - 1 then
		idx = idx:unsqueeze(input.ndim)
		unsqueezed = true
	end
	local okG, selectedOrErr = pcall(function() return input:gather(input.ndim, idx) end)
	if not okG then
		error("nll_loss: " .. tostring(selectedOrErr), 2)
	end
	local selected: Tensor = selectedOrErr
	local negSelected = selected:neg()
	if keepMask ~= nil then
		local maskForMul = if unsqueezed then keepMask:unsqueeze(input.ndim) else keepMask
		negSelected = negSelected:mul(maskForMul)
	end
	if reduction == "mean" then
		if keepMask ~= nil then
			local count = keepMask:sum():item()
			if count <= 0 then return negSelected:sum():mul(0) end
			return negSelected:sum():div(count)
		end
		return negSelected:mean()
	end
	if reduction == "sum" then
		return negSelected:sum()
	end
	local row = negSelected
	if unsqueezed then
		row = row:squeeze(input.ndim)
	end
	return row
end
-- Task 174: the `sum` and `none` reductions, built from differentiable primitives so autograd covers them.
-- Returns [rows] for "none" and a scalar for "sum". `mean` stays on the old path untouched, so nothing that
-- already worked changes value.
local function rowShapeOf(input: Tensor): { number }
	local shape = table.create(input.ndim - 1)
	for i = 1, input.ndim - 1 do
		shape[i] = input.shape[i]
	end
	return shape
end

local function rowShapeMatches(t: Tensor, shape: { number }): boolean
	if t.ndim ~= #shape then return false end
	for i = 1, #shape do
		if t.shape[i] ~= shape[i] then return false end
	end
	return true
end

local function ceReduced(input: Tensor, target: Tensor, eps: number, ignore: number?, reduction: string): Tensor
	local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
	local Enums = require(script.Parent.Parent.Types).Enums
	local dim = input.ndim
	local n = target.numel
	local rowShape = rowShapeOf(input)
	-- Task 180/audit: gather needs the target in the leading row shape ([N] for 2-D, [B,T] for 3-D);
	-- flat rows and trailing-1 targets ([N,1], [B,T,1]) are canonicalized even when ignore_index is nil.
	local flatTarget = nil
	local function getFlat(): Tensor
		if flatTarget == nil then
			flatTarget = target:contiguous():reshape({ n })
		end
		return flatTarget
	end
	local gatherTarget = target
	local keepMask: Tensor? = nil
	if ignore ~= nil then
		-- `gather` cannot read an ignore_index outside [1, classes], so ignored rows point at class 1 and are
		-- multiplied by zero afterwards. Same shape and dtype as the target, so the gather stays valid.
		local ft: Tensor = getFlat()
		local safe = TensorMod.new({ n }, { dtype = Enums.DType.Int64 })
		keepMask = TensorMod.new({ n }, { dtype = Enums.DType.Float32 })
		for i = 1, n do
			local v = ft:get({ i })
			local keep = if v == ignore then 0 else 1
			keepMask:set_({ i }, keep)
			safe:set_({ i }, if keep == 1 then v else 1)
		end
		gatherTarget = safe:reshape(rowShape)
	elseif not rowShapeMatches(target, rowShape) then
		gatherTarget = getFlat():reshape(rowShape)
	end
	local neglog = Activations.log_softmax(input, dim):neg()
	local idx = gatherTarget
	if gatherTarget.ndim == dim - 1 then
		idx = gatherTarget:unsqueeze(dim)
	end
	local okG, rowOrErr = pcall(function() return neglog:gather(dim, idx):squeeze(dim) end)
	if not okG then
		error("cross_entropy: " .. tostring(rowOrErr), 2)
	end
	local row: Tensor = rowOrErr
	if eps > 0 then
		-- mean(dim) already removes the class axis, so the result has the same shape as row.
		local uniform = neglog:mean(dim)
		row = row:mul(1 - eps):add(uniform:mul(eps))
	end
	if keepMask ~= nil then
		row = row:mul(keepMask:reshape(row.shape))
	end
	if reduction == "sum" then
		return row:sum()
	end
	return row
end

function Losses.cross_entropy(
	input: Tensor,
	target: Tensor,
	opts: CrossEntropyOptions?
): Tensor
	local eps, ignore = 0, nil
	local shift = false

	if opts ~= nil and type(opts) ~= "table" then
		error("cross_entropy: opts must be a table, e.g. { reduction = \"sum\" }", 2)
	end
	if opts ~= nil and opts.weight ~= nil then
		error("cross_entropy: the weight option is not supported by functional cross_entropy; use Modules.CrossEntropyLoss", 2)
	end

	if opts ~= nil then
		eps = opts.label_smoothing or 0
		ignore = opts.ignore_index
		if opts.shift ~= nil then
			if type(opts.shift) ~= "boolean" then
				error("cross_entropy: shift must be a boolean")
			end
			shift = opts.shift
		end
	end

	-- Task 277: the fused kernel REJECTS an invalid label_smoothing by declining, so the
	-- slow path must reject it too (it would otherwise silently compute with eps >= 1).
	if type(eps) ~= "number" or eps < 0 or eps >= 1 then
		error("cross_entropy: label_smoothing must be a number in [0, 1)")
	end

	if ignore ~= nil and type(ignore) ~= "number" then
		error("cross_entropy: ignore_index must be a number")
	end

	requireTargetShape("cross_entropy", input, target)

	-- Task 178: shift = true is teacher forcing: logits [B,T,C] predict tokens[:, 2..T].
	-- The row kernel reads the same buffer with a one-token target offset and zeroes the
	-- dropped last logit row; the composed fallback uses narrow views (no full-size copy).
	if shift then
		if input.ndim ~= 3 then
			error("cross_entropy: shift needs 3-D [B,T,C] logits")
		end
		local B, T = input.shape[1], input.shape[2]
		if T < 2 then
			error("cross_entropy: shift needs T >= 2")
		end
		if target.ndim ~= 2 and not (target.ndim == 3 and target.shape[3] == 1) then
			error("cross_entropy: shift target must be [B,T] or [B,T,1]")
		end
		if target.shape[1] ~= B or target.shape[2] ~= T then
			error("cross_entropy: shift target must match logits [B,T]")
		end
	end

	-- Task 174: `reduction` was accepted and ignored, so `reduction = "sum"` returned the mean. A train loop
	-- would scale the loss wrongly and never see an error. Only the three named modes exist now, and any other
	-- value raises with the list.
	local reduction = "mean"
	if opts ~= nil and opts.reduction ~= nil then
		reduction = opts.reduction
	end
	if reduction ~= "mean" and reduction ~= "sum" and reduction ~= "none" then
		error('cross_entropy: reduction must be "mean", "sum" or "none", got ' .. tostring(reduction))
	end
	if reduction ~= "mean" then
		requireFiniteTarget("cross_entropy", target)
		if shift then
			local t2 = input.shape[2] - 1
			return ceReduced(input:narrow(2, 1, t2), target:narrow(2, 2, t2), eps, ignore, reduction)
		end
		return ceReduced(input, target, eps, ignore, reduction)
	end

	do
		local fastLoss = strideFastCrossEntropy(input, target, opts)

		if fastLoss ~= nil then
			return fastLoss
		end
	end
	requireFiniteTarget("cross_entropy", target)

	if shift then
		local t2 = input.shape[2] - 1
		input = input:narrow(2, 1, t2)
		target = target:narrow(2, 2, t2)
	end

	-- Task 180/audit: the fused kernel accepts flat rows and trailing-1 target shapes ([N,1], [B,T,1], [B*T]);
	-- normalize them to the row shape the composed fallback's nll_loss/mask path expects so both paths
	-- agree on every fused-accepted target shape.
	if input.ndim == 2 or input.ndim == 3 then
		local rowShape = rowShapeOf(input)
		local rows = 1
		for i = 1, #rowShape do rows *= rowShape[i] end
		if target.numel == rows and not rowShapeMatches(target, rowShape) then
			target = target:contiguous():reshape(rowShape)
		end
	end

	local logProbabilities =
		Activations.log_softmax(
			input,
			input.ndim
		)

	if eps == 0 and ignore == nil then
		return Losses.nll_loss(
			logProbabilities,
			target
		)
	end

	-- Task 276: the fused kernel declines non-contiguous (and >3-D) logits, and the
	-- plain fallback cannot express label_smoothing/ignore_index. This row-wise path
	-- honours both, built from differentiable primitives so autograd still works.
	local dim = input.ndim
	local classes = input.shape[dim]
	local idx = target
	local mask: Tensor? = nil
	local valid = 0

	if ignore ~= nil then
		-- The gather below cannot read an ignore_index that is outside [1, classes]
		-- (the usual case: 99 or -100), so ignored positions are redirected to class 1
		-- and zeroed afterwards. Out-of-range targets that are NOT ignore_index are
		-- left alone on purpose, so they still raise.
		local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
		local Enums = require(script.Parent.Parent.Types).Enums
		local tgtShape = target.shape
		local nd = #tgtShape
		local safe = TensorMod.new(tgtShape, { dtype = Enums.DType.Int64 })

		mask = TensorMod.new(tgtShape, { dtype = Enums.DType.Float32 })

		ceFlatNote("not-called")
		local flatTarget = readFlat(target)
		if flatTarget ~= nil then
			local hits = rawget(_G, "__lewaTorchCEFlatRead")
			rawset(_G, "__lewaTorchCEFlatRead", (if typeof(hits) == "number" then hits else 0) + 1)
		end
		local flatAt = 0
		local function mark(coord: { number }): ()
			local v
			if flatTarget ~= nil then
				flatAt += 1
				v = flatTarget[flatAt]
			else
				v = target:get(coord)
			end
			if v == ignore then
				mask:set_(coord, 0)
				safe:set_(coord, 1)
			else
				mask:set_(coord, 1)
				safe:set_(coord, v)
				valid += 1
			end
		end

		if nd == 0 then
			mark({})
		else
			local coord = table.create(nd, 1)

			local function walk(level: number): ()
				if level > nd then
					mark(coord)
					return
				end

				for i = 1, tgtShape[level] do
					coord[level] = i
					walk(level + 1)
				end
			end

			walk(1)
		end

		idx = safe
	end

	if target.ndim == dim - 1 then
		idx = idx:unsqueeze(dim)
	end

	local selected = logProbabilities:gather(
		dim,
		idx
	)

	local perRow = selected
		:squeeze(dim)
		:neg()

	if eps > 0 then
		local meanLog = logProbabilities:mean(dim)

		perRow = perRow
			:mul(1 - eps)
			:add(
				meanLog
					:neg()
					:mul(eps)
			)
	end

	if mask ~= nil then
		perRow = perRow:mul(mask)

		if valid <= 0 then
			return perRow
				:sum()
				:mul(0)
		end

		return perRow
			:sum()
			:mul(1 / valid)
	end

	return perRow:mean()
end

function Losses.kl_div(
	input: Tensor,
	target: Tensor
): Tensor
	-- input: log-probabilities
	-- target: probabilities
	requireTensor("kl_div", input, "input")
	requireTensor("kl_div", target, "target")
	local kind, bad = denseFloatScan(target, MODE_NONNEG)
	if kind == 1 then
		error("kl_div: target contains non-finite value " .. tostring(bad) .. "; target probabilities must be finite and >= 0", 2)
	elseif kind == 2 then
		error("kl_div: target probabilities must be >= 0, got " .. tostring(bad), 2)
	end
	local positive = target:gt(0)
	local safe = target:where(positive, target:detach():clone():fill_(1))

	return target
		:mul(
			safe:log():sub(input)
		)
		:mean()
end
function Losses.margin_ranking_loss(
	input1: Tensor,
	input2: Tensor,
	target: Tensor,
	margin: number?
): Tensor
	requireTensor("margin_ranking_loss", input1, "input1")
	requireTensor("margin_ranking_loss", input2, "input2")
	requireTensor("margin_ranking_loss", target, "target")
	local m = margin or 0

	local loss = input1
		:sub(input2)
		:mul(target)
		:neg()
		:add(m)
		:map(function(v: number): number
			return math.max(0, v)
		end, function(v: number): number
			return if v > 0 then 1 else 0
		end)

	return loss:mean()
end
function Losses.hinge_embedding_loss(
	input: Tensor,
	target: Tensor,
	margin: number?
): Tensor
	requireTensor("hinge_embedding_loss", input, "input")
	requireTensor("hinge_embedding_loss", target, "target")
	local m = margin or 1

	local positive = target:map2(
		input,
		function(
			t: number,
			v: number
		): number
			if t > 0 then
				return v
			end

			return 0
		end
	)

	local negative = target:map2(
		input,
		function(
			t: number,
			v: number
		): number
			if t < 0 then
				return math.max(0, m - v)
			end

			return 0
		end
	)

	return positive
		:add(negative)
		:mean()
end
function Losses.triplet_margin_loss(
	anchor: Tensor,
	positive: Tensor,
	negative: Tensor,
	margin: number?,
	p: number?
): Tensor
	requireTensor("triplet_margin_loss", anchor, "anchor")
	requireTensor("triplet_margin_loss", positive, "positive")
	requireTensor("triplet_margin_loss", negative, "negative")
	local m = margin or 1
	local norm = p or 2

	requirePositive(m, "Triplet margin")
	requirePositive(norm, "Triplet p")

	local positiveDistance =
		Losses.pairwise_distance(
			anchor,
			positive,
			norm
		)

	local negativeDistance =
		Losses.pairwise_distance(
			anchor,
			negative,
			norm
		)

	return positiveDistance
		:sub(negativeDistance)
		:add(m)
		:map(function(v: number): number
			return math.max(v, 0)
		end, function(v: number): number
			return if v > 0 then 1 else 0
		end)
		:mean()
end
function Losses.cosine_embedding_loss(
	x1: Tensor,
	x2: Tensor,
	target: Tensor,
	margin: number?
): Tensor
	requireTensor("cosine_embedding_loss", x1, "x1")
	requireTensor("cosine_embedding_loss", x2, "x2")
	requireTensor("cosine_embedding_loss", target, "target")
	local m = margin or 0

	local similarity =
		Losses.cosine_similarity(
			x1,
			x2
		)

	local loss = target:map2(
		similarity,
		function(
			t: number,
			s: number
		): number
			if t > 0 then
				return 1 - s
			end

			return math.max(0, s - m)
		end
	)

	return loss:mean()
end
function Losses.poisson_nll_loss(
	input: Tensor,
	target: Tensor,
	logInput: boolean?,
	full: boolean?,
	eps: number?
): Tensor
	requireTensor("poisson_nll_loss", input, "input")
	requireTensor("poisson_nll_loss", target, "target")
	if logInput ~= nil and type(logInput) ~= "boolean" then
		error("poisson_nll_loss: log_input must be a boolean, got " .. type(logInput), 2)
	end
	if full ~= nil and type(full) ~= "boolean" then
		error("poisson_nll_loss: full must be a boolean, got " .. type(full), 2)
	end
	local epsilon = eps or 1e-8
	requirePositive(epsilon, "Poisson NLL eps")
	local useLog = if logInput == nil then true else logInput
	local losses: Tensor
	if useLog then
		-- loss = exp(input) - target*input (+ Stirling term if full)
		losses = input:exp():sub(target:mul(input))
		if full ~= nil and full then
			-- Stirling depends on the target only: plain constants, no graph.
			local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
			local flat = target:to_table()
			local st = Tensor.new(target.shape, {dtype = input.dtype})
			local strides: {number} = {}
			local s = 1
			for dd = target.ndim, 1, -1 do strides[dd] = s; s *= target.shape[dd] end
			for li = 0, target.numel - 1 do
				local rem = li
				local idx: {number} = table.create(target.ndim, 1)
				for dd = 1, target.ndim do
					local c = math.floor(rem / strides[dd])
					rem -= c * strides[dd]
					idx[dd] = c + 1
				end
				local tv = flat[li + 1]
				local term = 0
				if tv > 1 then
					term = tv * math.log(tv) - tv + 0.5 * math.log(2 * math.pi * tv)
				end
				st:set_(idx, term)
			end
			losses = losses:add(st)
		end
	else
		-- loss = input - target*log(input + eps)
		losses = input:sub(target:mul(input:add(epsilon):log()))
	end
	return losses:mean()
end
function Losses.gaussian_nll_loss(
	input: Tensor,
	target: Tensor,
	variance: Tensor,
	full: boolean?,
	eps: number?
): Tensor
	requireTensor("gaussian_nll_loss", input, "input")
	requireTensor("gaussian_nll_loss", target, "target")
	requireTensor("gaussian_nll_loss", variance, "variance")
	if full ~= nil and type(full) ~= "boolean" then
		error("gaussian_nll_loss: full must be a boolean, got " .. type(full), 2)
	end
	local epsilon = eps or 1e-6
	requirePositive(epsilon, "Gaussian NLL eps")
	-- Clamp variance through where (keeps grad flowing to variance).
	local epsT = variance:clone()
	epsT:requires_grad_(false)
	epsT:fill_(epsilon)
	local denom = variance:where(variance:gt(epsilon), epsT)
	local diff = input:sub(target)
	local losses = diff:pow(2):div(denom):div(2):add(denom:log():div(2))
	if full ~= nil and full then
		losses = losses:add(0.5 * math.log(2 * math.pi))
	end
	return losses:mean()
end
function Losses.ctc_loss(
	logProbabilities: Tensor,
	targets: Tensor,
	inputLengths: Tensor,
	targetLengths: Tensor,
	blank: number?,
	reduction: string?
): Tensor
	-- Labels and blank are 1-based class ids (blank defaults to 1).
	-- log_probs is [T, N, C]: T time steps, N batch items, C classes (including blank).
	-- lengths must hold N values. A [N], [N,1] or [1,N] tensor is accepted; the old
	-- check only compared lengths.numel with N, so a [N,1] tensor passed validation
	-- and then failed inside get({n}) with a dimensionality error.
	local function shapeText(t: Tensor?): string
		if t == nil or type(t) ~= "table" or t.shape == nil then return "<not a tensor>" end
		return "[" .. table.concat(t.shape, "x") .. "]"
	end
	local function lengthVector(value: Tensor, name: string, batch: number, lpShape: Shape): Tensor
		assert(type(value) == "table" and value.shape ~= nil, "ctc_loss: " .. name .. " must be a Tensor")
		local t: Tensor = value
		if t.ndim ~= 1 and t.numel == batch then
			-- [N,1] column vector or [1,N] row vector: normalize to 1-D [N].
			t = t:reshape({batch})
		end
		assert(
			t.ndim == 1 and t.shape[1] == batch,
			string.format(
				"ctc_loss: %s must have %d value(s) for batch size N=%d; log_probs has shape %s = [T,N,C], so N is dimension 2. Got %s %s",
				name, batch, batch, table.concat(lpShape, "x"), name, shapeText(value)
			)
		)
		return t
	end
	assert(
		type(logProbabilities) == "table" and logProbabilities.ndim == 3,
		"ctc_loss: log_probs must be a 3D tensor [T,N,C], got " .. shapeText(logProbabilities)
	)
	local T, N, C = logProbabilities.shape[1], logProbabilities.shape[2], logProbabilities.shape[3]
	assert(T >= 1 and N >= 1 and C >= 1, string.format(
		"ctc_loss: log_probs needs T>=1, N>=1, C>=1, got %s", shapeText(logProbabilities)))
	local inLens = lengthVector(inputLengths, "input_lengths", N, logProbabilities.shape)
	local tarLens = lengthVector(targetLengths, "target_lengths", N, logProbabilities.shape)
	local blankId = blank or 1
	assert(
		type(blankId) == "number" and blankId == math.floor(blankId) and blankId >= 1 and blankId <= C,
		string.format("ctc_loss: blank must be an integer class id in 1..%d, got %s", C, tostring(blankId))
	)
	local tg = targets
	assert(type(tg) == "table" and tg.shape ~= nil, "ctc_loss: targets must be a Tensor")
	if tg.ndim == 1 then
		if N == 1 then
			-- One sequence: a 1-D label list is [1, S].
			tg = tg:reshape({1, tg.shape[1]})
		else
			-- Concatenated labels for several sequences: split by target_lengths and
			-- blank-pad rows to [N, max_target_length].
			local values = tg:to_table()
			local lens = {}
			local maxS, total = 0, 0
			for n = 1, N do
				local v = tarLens:get({ n })
				assert(type(v) == "number" and v == math.floor(v) and v >= 0, string.format(
					"ctc_loss: target_lengths[%d] must be a non-negative integer, got %s", n, tostring(v)))
				lens[n] = v
				total += v
				if v > maxS then maxS = v end
			end
			assert(total == tg.numel, string.format(
				"ctc_loss: 1-D targets has %d value(s) but target_lengths sums to %d", tg.numel, total))
			local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
			local padded = Tensor.new({ N, maxS }, { dtype = tg.dtype })
			if maxS > 0 and N > 0 then padded:fill_(blankId) end
			local offset = 0
			for n = 1, N do
				for i = 1, lens[n] do
					padded:set_({ n, i }, values[offset + i])
				end
				offset += lens[n]
			end
			tg = padded
		end
	else
		assert(
			tg.ndim == 2,
			string.format("ctc_loss: targets must be 2D [N,S] or 1-D concatenated labels, got %s", shapeText(tg))
		)
		assert(
			tg.shape[1] == N,
			string.format("ctc_loss: targets must have N=%d row(s) [N,S], got %s", N, shapeText(tg))
		)
	end
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local ctx: ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Enabled,
		device = logProbabilities.device,
		dtype = logProbabilities.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		blank = blankId,
	}
	local out = Router.Execute("ctc", {logProbabilities, tg, inLens, tarLens}, ctx)
	if reduction == nil or reduction == "mean" then return out:mean() end
	if reduction == "none" then return out end
	if reduction == "sum" then return out:sum() end
	error("ctc_loss: reduction must be 'none', 'sum', or 'mean', got " .. tostring(reduction), 2)
end
function Losses.pairwise_distance(
	x1: Tensor,
	x2: Tensor,
	p: number?,
	eps: number?
): Tensor
	local norm = p or 2
	local epsilon = eps or 1e-6

	requirePositive(norm, "Distance p")

	local difference = x1:sub(x2)

	if norm == 2 then
		return difference
			:pow(2)
			:sum(difference.ndim)
			:add(epsilon)
			:sqrt()
	end

	return difference
		:abs()
		:pow(norm)
		:sum(difference.ndim)
		:add(epsilon)
		:pow(1 / norm)
end
function Losses.cosine_similarity(
	x1: Tensor,
	x2: Tensor,
	dim: number?,
	eps: number?
): Tensor

	assert(
		x1.ndim == x2.ndim,
		"cosine_similarity requires tensors with the same number of dimensions"
	)

	for i = 1, x1.ndim do

		assert(
			x1.shape[i] == x2.shape[i],
			"cosine_similarity requires tensors with the same shape"
		)
	end

	local d = validateDimension(
		x1,
		dim or x1.ndim
	)

	local epsilon = eps or 1e-8

	assert(
		epsilon > 0,
		"cosine_similarity epsilon must be > 0"
	)

	local numerator = x1
		:mul(x2)
		:sum(d)

	local norm1 = x1
		:pow(2)
		:sum(d)
		:sqrt()

	local norm2 = x2
		:pow(2)
		:sum(d)
		:sqrt()

	local denominator = norm1:mul(norm2)

	denominator = denominator:map(
		function(value: number): number
			return math.max(value, epsilon)
		end,
		function(value: number): number
			return if value > epsilon then 1 else 0
		end
	)

	return numerator:div(denominator)
end
-- Tensor <-> FlowTensor<T> bridge: every function below accepts flow
-- tensors (returning FlowTensor<T>) or plain tensors (unchanged).
require(script.Parent.Parent.Flow.Interop).WrapModule(Losses, require(script.Parent.Parent.Flow.FlowTensor))
return Losses