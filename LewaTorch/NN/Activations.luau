--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.Activations
--
-- Pointwise activations + softmax family. Single source; Functional re-exports.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type Shape = Types.Shape
local Shared = require(script.Parent.Shared)
local requirePositive = Shared.requirePositive
local splitTensor = Shared.splitTensor
local validateDimension = Shared.validateDimension
local GELU_COEFFICIENT = Shared.GELU_COEFFICIENT
local Activations = {}
local function requireActTensor(name: string, x: Tensor)
	if type(x) ~= "table" or (x :: Tensor).shape == nil or (x :: Tensor).ndim == nil then
		error(name .. ": input must be a Tensor, got " .. type(x), 3)
	end
end
local function optionalFiniteNumber(name: string, value: Types.RuntimeValue)
	if value ~= nil then
		local v = value :: number
		if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge then
			error(name .. " must be a finite number, got " .. tostring(value), 3)
		end
	end
end
function Activations.relu(x: Tensor): Tensor
	requireActTensor("relu", x)
	return x:map(function(v: number): number
		return if v > 0 then v else 0
	end, function(v: number): number
		return if v > 0 then 1 else 0
	end)
end
function Activations.relu6(x: Tensor): Tensor
	requireActTensor("relu6", x)
	return x:map(function(v: number): number
		return math.clamp(v, 0, 6)
	end, function(v: number): number
		return if v > 0 and v < 6 then 1 else 0
	end)
end
function Activations.leaky_relu(
	x: Tensor,
	negativeSlope: number?
): Tensor
	requireActTensor("leaky_relu", x)
	optionalFiniteNumber("leaky_relu negative_slope", negativeSlope)
	local slope = negativeSlope or 0.01
	return x:map(function(v: number): number
		if v >= 0 then
			return v
		end
		return slope * v
	end, function(v: number): number
		return if v >= 0 then 1 else slope
	end)
end
function Activations.prelu(
	x: Tensor,
	weight: Tensor
): Tensor
	-- PReLU is x >= 0 ? x : weight * x. The old x:map2(weight, ...) required both
	-- arguments to have the same shape and read the weight linearly, so a one-element
	-- weight or one slope per channel walked past the weight's storage
	-- ("Storage range exceeds allocation"). Build it from broadcast ops instead:
	-- ge returns a Bool mask, mul broadcasts the weight, and where picks the branch.
	-- Autograd reduces the broadcast weight gradient back to the weight's own shape.
	assert(
		type(x) == "table" and type(weight) == "table"
			and x.shape ~= nil and weight.shape ~= nil,
		"prelu needs input and weight tensors"
	)
	local w = weight
	-- A 1-D weight on a 3-D or higher input is one slope per channel (channel dim 2 for
	-- [N,C,L] / [N,C,H,W]). Reshape it so right-aligned broadcast lands on the channel dim.
	if weight.ndim == 1 and x.ndim >= 3 and weight.shape[1] == x.shape[2] then
		local shape: Shape = table.create(x.ndim, 1)
		shape[2] = weight.shape[1]
		w = weight:reshape(shape)
	end
	return x:where(x:ge(0), x:mul(w))
end
function Activations.rrelu(
	x: Tensor,
	lower: number?,
	upper: number?,
	training: boolean?
): Tensor
	local lo = lower or 1 / 8
	local hi = upper or 1 / 3
	local isTraining = if training == nil then true else training
	assert(lo >= 0, "RReLU lower must be >= 0")
	assert(hi >= lo, "RReLU upper must be >= lower")
	local slope = if isTraining
		then nil
		else (lo + hi) / 2
	if isTraining then
		-- Training RReLU draws one slope per element. The map fallback would re-draw
		-- slopes during its backward finite difference, so materialize the forward
		-- slopes once and let where/mul use the same values in backward.
		local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
		local slopes = TensorMod.new(x.shape, { dtype = x.dtype })
		local flat = x:flatten()
		for i = 1, x.numel do
			if flat:get({ i }) < 0 then
				slopes:set_flat_(i, lo + math.random() * (hi - lo))
			else
				slopes:set_flat_(i, 1)
			end
		end
		return x:where(x:ge(0), x:mul(slopes))
	end
	return x:map(function(v: number): number
		if v >= 0 then
			return v
		end
		return slope * v
	end, function(v: number): number
		return if v >= 0 then 1 else slope
	end)
end
function Activations.elu(
	x: Tensor,
	alpha: number?
): Tensor
	requireActTensor("elu", x)
	optionalFiniteNumber("elu alpha", alpha)
	local a = alpha or 1
	return x:map(function(v: number): number
		if v >= 0 then
			return v
		end
		return a * (math.exp(v) - 1)
	end, function(v: number): number
		return if v >= 0 then 1 else a * math.exp(v)
	end)
end
function Activations.celu(
	x: Tensor,
	alpha: number?
): Tensor
	local a = alpha or 1
	requirePositive(a, "CELU alpha")
	return x:map(function(v: number): number
		if v >= 0 then
			return v
		end
		return a * (math.exp(v / a) - 1)
	end, function(v: number): number
		return if v >= 0 then 1 else math.exp(v / a)
	end)
end
function Activations.selu(x: Tensor): Tensor
	local alpha = 1.6732632423543772
	local scale = 1.0507009873554805
	return x:map(function(v: number): number
		if v >= 0 then
			return scale * v
		end
		return scale * alpha * (math.exp(v) - 1)
	end, function(v: number): number
		return if v >= 0 then scale else scale * alpha * math.exp(v)
	end)
end
function Activations.sigmoid(x: Tensor): Tensor
	requireActTensor("sigmoid", x)
	-- sigmoid analytic derivative: s * (1 - s), so the backward is one pass.
	return x:map(function(v: number): number
		if v >= 0 then
			local e = math.exp(-v)
			return 1 / (1 + e)
		end
		local e = math.exp(v)
		return e / (1 + e)
	end, function(v: number): number
		local s
		if v >= 0 then
			s = 1 / (1 + math.exp(-v))
		else
			local e = math.exp(v)
			s = e / (1 + e)
		end
		return s * (1 - s)
	end)
end
function Activations.tanh(x: Tensor): Tensor
	requireActTensor("tanh", x)
	-- tanh analytic derivative: 1 - tanh^2, one backward pass.
	return x:map(function(v: number): number
		return math.tanh(v)
	end, function(v: number): number
		local t = math.tanh(v)
		return 1 - t * t
	end)
end
function Activations.hardtanh(
	x: Tensor,
	minValue: number?,
	maxValue: number?
): Tensor
	local minV = minValue or -1
	local maxV = maxValue or 1
	assert(
		minV <= maxV,
		"hardtanh minValue must be <= maxValue"
	)
	return x:map(function(v: number): number
		return math.clamp(v, minV, maxV)
	end, function(v: number): number
		return if v > minV and v < maxV then 1 else 0
	end)
end
function Activations.hardsigmoid(x: Tensor): Tensor
	return x:map(function(v: number): number
		return math.clamp(v + 3, 0, 6) / 6
	end, function(v: number): number
		return if v > -3 and v < 3 then 1 / 6 else 0
	end)
end
function Activations.hardswish(x: Tensor): Tensor
	return x:map(function(v: number): number
		return v * math.clamp(v + 3, 0, 6) / 6
	end, function(v: number): number
		if v <= -3 then
			return 0
		elseif v >= 3 then
			return 1
		end
		return (2 * v + 3) / 6
	end)
end
function Activations.gelu(x: Tensor): Tensor
	requireActTensor("gelu", x)
	-- gelu analytic derivative: the exact derivative of the tanh approximation,
	-- so map backward is one mul pass instead of five finite-difference passes.
	return x:map(function(v: number): number
		local v2 = v * v
		local inner = GELU_COEFFICIENT
			* (v + 0.044715 * v2 * v)
		return 0.5 * v * (1 + math.tanh(inner))
	end, function(v: number): number
		local v2 = v * v
		local inner = GELU_COEFFICIENT
			* (v + 0.044715 * v2 * v)
		local t = math.tanh(inner)
		local du = GELU_COEFFICIENT * (1 + 3 * 0.044715 * v2)
		return 0.5 * (1 + t) + 0.5 * v * (1 - t * t) * du
	end)
end
function Activations.gelu_exact(x: Tensor): Tensor
	-- Roblox Luau currently has no math.erf.
	--
	-- Keep this as a distinct API so a true erf implementation can
	-- replace this approximation later.
	return Activations.gelu(x)
end
function Activations.silu(x: Tensor): Tensor
	return x:map(function(v: number): number
		if v >= 0 then
			return v / (1 + math.exp(-v))
		end
		local e = math.exp(v)
		return v * e / (1 + e)
	end, function(v: number): number
		local s
		if v >= 0 then
			s = 1 / (1 + math.exp(-v))
		else
			local e = math.exp(v)
			s = e / (1 + e)
		end
		return s * (1 + v * (1 - s))
	end)
end
function Activations.mish(x: Tensor): Tensor
	return x:map(function(v: number): number
		local softplus: number
		if v > 20 then
			softplus = v
		elseif v < -20 then
			softplus = math.exp(v)
		else
			softplus = math.log(1 + math.exp(v))
		end
		return v * math.tanh(softplus)
	end, function(v: number): number
		local softplus: number
		if v > 20 then
			softplus = v
		elseif v < -20 then
			softplus = math.exp(v)
		else
			softplus = math.log(1 + math.exp(v))
		end
		local t = math.tanh(softplus)
		local s
		if v >= 0 then
			s = 1 / (1 + math.exp(-v))
		else
			local e = math.exp(v)
			s = e / (1 + e)
		end
		return t + v * (1 - t * t) * s
	end)
end
function Activations.softplus(
	x: Tensor,
	beta: number?,
	threshold: number?
): Tensor
	requireActTensor("softplus", x)
	optionalFiniteNumber("softplus threshold", threshold)
	local b = beta or 1
	local t = threshold or 20
	requirePositive(b, "Softplus beta")
	return x:map(function(v: number): number
		local bx = b * v
		if bx > t then
			return v
		end
		if bx < -t then
			return math.exp(bx) / b
		end
		return math.log(1 + math.exp(bx)) / b
	end, function(v: number): number
		local bx = b * v
		if bx >= 0 then
			return 1 / (1 + math.exp(-bx))
		end
		local e = math.exp(bx)
		return e / (1 + e)
	end)
end
function Activations.softsign(x: Tensor): Tensor
	return x:map(function(v: number): number
		return v / (1 + math.abs(v))
	end, function(v: number): number
		local d = 1 + math.abs(v)
		return 1 / (d * d)
	end)
end
function Activations.logsigmoid(x: Tensor): Tensor
	return x:map(function(v: number): number
		if v >= 0 then
			return -math.log(1 + math.exp(-v))
		end
		return v - math.log(1 + math.exp(v))
	end, function(v: number): number
		if v >= 0 then
			local e = math.exp(-v)
			return e / (1 + e)
		end
		return 1 / (1 + math.exp(v))
	end)
end
function Activations.glu(
	x: Tensor,
	dim: number?
): Tensor
	local d = validateDimension(
		x,
		dim or x.ndim
	)
	local a, b = splitTensor(x, d)
	return a:mul(
		Activations.sigmoid(b)
	)
end
function Activations.reglu(
	x: Tensor,
	dim: number?
): Tensor
	local d = validateDimension(
		x,
		dim or x.ndim
	)
	local a, b = splitTensor(x, d)
	return Activations.relu(a):mul(b)
end
function Activations.geglu(
	x: Tensor,
	dim: number?
): Tensor
	local d = validateDimension(
		x,
		dim or x.ndim
	)
	local a, b = splitTensor(x, d)
	return Activations.gelu(a):mul(b)
end
function Activations.swiglu(
	x: Tensor,
	dim: number?
): Tensor
	local d = validateDimension(
		x,
		dim or x.ndim
	)
	local a, b = splitTensor(x, d)
	-- Tensor <-> FlowTensor<T> bridge: every function below accepts flow
-- tensors (returning FlowTensor<T>) or plain tensors (unchanged).
require(script.Parent.Parent.Flow.Interop).WrapModule(Activations, require(script.Parent.Parent.Flow.FlowTensor))
return Activations.silu(a):mul(b)
end
function Activations.softmax(
	x: Tensor,
	dim: number?
): Tensor
	local d = validateDimension(
		x,
		dim or x.ndim
	)
	do
		local fastResult: Tensor? = strideFastSoftmaxLastDim(x, d)
		if fastResult ~= nil then
			return fastResult
		end
	end
	local maxValue = x:max(d, true)
	local shifted = x:sub(
		maxValue:expand(x.shape)
	)
	local exponent = shifted:exp()
	local denominator = exponent:sum(
		d,
		true
	)
	return exponent:div(
		denominator:expand(x.shape)
	)
end
-- Tasks 139/147: fused last-dim softmax family. One row-buffered pass reads the
-- slice, finds max, sums exp(v - max), then writes either (v - lse) for
-- log_softmax or exp(v - lse) for softmax. Backward stays analytic in both.
local function strideRowContiguous(shape: {number}, strides: {number}): boolean
	local acc = 1
	for i = #shape, 1, -1 do
		if strides[i] ~= acc then
			return false
		end
		acc *= shape[i]
	end
	return true
end

local function strideFastRowSoftmax(x: Tensor, d: number, asLog: boolean): Tensor?
	local t: Tensor = x
	if rawget(_G, "__LewaTorchCaptureBuilder") ~= nil then
		return nil
	end
	local slowFlag = if asLog then "__lewaTorchLogSoftmaxSlow" else "__lewaTorchSoftmaxSlow"
	local hitKey = if asLog then "__lewaTorchLogSoftmax" else "__lewaTorchSoftmax"
	if t.dtype ~= Types.Enums.DType.Float32 then
		return nil
	end
	if rawget(_G, slowFlag) == true then
		return nil
	end
	local rank = #t.shape
	if d < 1 or d > rank or not strideRowContiguous(t.shape, t.strides) then
		return nil
	end
	local N = t.shape[d]
	local total = t.numel
	if N < 2 or total < N * 2 then
		return nil
	end
	local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
	local out: Tensor = TensorMod.new(t.shape, { dtype = t.dtype })
	local spS = t._storageHandle.storage:GetSpans(t.offset, total * 4)
	local spD = out._storageHandle.storage:GetSpans(0, total * 4)
	local row = table.create(N)
	local tick = 0
	if d == rank then
		local si, di = 1, 1
		local sbuf, soff, srem = spS[1].buffer, spS[1].offset, spS[1].length
		local dbuf, doff, drem = spD[1].buffer, spD[1].offset, spD[1].length
		local rows = total // N
		for _ = 1, rows do
			local mx = -math.huge
			for j = 1, N do
				if srem < 4 then
					si += 1
					local sp = spS[si]
					sbuf, soff, srem = sp.buffer, sp.offset, sp.length
				end
				local v = buffer.readf32(sbuf, soff)
				soff += 4 srem -= 4
				row[j] = v
				if v > mx then mx = v end
			end
			local acc = 0
			for j = 1, N do acc += math.exp(row[j] - mx) end
			local lse = mx + math.log(acc)
			for j = 1, N do
				if drem < 4 then
					di += 1
					local sp = spD[di]
					dbuf, doff, drem = sp.buffer, sp.offset, sp.length
				end
				if asLog then
					buffer.writef32(dbuf, doff, row[j] - lse)
				else
					buffer.writef32(dbuf, doff, math.exp(row[j] - lse))
				end
				doff += 4 drem -= 4
			end
			tick += 1
			if tick >= 1048576 then
				tick = 0
				if coroutine.isyieldable() then task.wait() end
			end
		end
	else
		-- Tasks 162: non-last dims walk strided slices (inner > 1) over the same spans.
		local inner = 1
		for i = d + 1, rank do inner *= t.shape[i] end
		local outer = total // (N * inner)
		local stepBytes = inner * 4
		local sN, dN = #spS, #spD
		local sBuf, sOff, sEnd = table.create(sN), table.create(sN), table.create(sN)
		local dBuf, dOff, dEnd = table.create(dN), table.create(dN), table.create(dN)
		local pos = 0
		for i = 1, sN do
			local sp = spS[i]
			sBuf[i] = sp.buffer
			sOff[i] = sp.offset - pos
			pos += sp.length
			sEnd[i] = pos
		end
		pos = 0
		for i = 1, dN do
			local sp = spD[i]
			dBuf[i] = sp.buffer
			dOff[i] = sp.offset - pos
			pos += sp.length
			dEnd[i] = pos
		end
		for o = 0, outer - 1 do
			local rowBase = o * N * inner
			for inn = 0, inner - 1 do
				local startByte = (rowBase + inn) * 4
				local lo, hi = 1, sN
				while lo < hi do
					local mid = (lo + hi) // 2
					if startByte < sEnd[mid] then hi = mid else lo = mid + 1 end
				end
				local si = lo
				local byte = startByte
				local mx = -math.huge
				for j = 1, N do
					while byte >= sEnd[si] do si += 1 end
					local v = buffer.readf32(sBuf[si], sOff[si] + byte)
					row[j] = v
					if v > mx then mx = v end
					byte += stepBytes
				end
				local acc = 0
				for j = 1, N do acc += math.exp(row[j] - mx) end
				local lse = mx + math.log(acc)
				lo, hi = 1, dN
				while lo < hi do
					local mid = (lo + hi) // 2
					if startByte < dEnd[mid] then hi = mid else lo = mid + 1 end
				end
				local di = lo
				byte = startByte
				for j = 1, N do
					while byte >= dEnd[di] do di += 1 end
					if asLog then
						buffer.writef32(dBuf[di], dOff[di] + byte, row[j] - lse)
					else
						buffer.writef32(dBuf[di], dOff[di] + byte, math.exp(row[j] - lse))
					end
					byte += stepBytes
				end
				tick += N
				if tick >= 1048576 then
					tick = 0
					if coroutine.isyieldable() then task.wait() end
				end
			end
		end
	end
	if t.requires_grad then
		out.requires_grad = true
		out._op = if asLog then "log_softmax" else "softmax"
		out._children = { x }
		out._backward = function(_self: Types.Tensor, grad: Types.Tensor): { Types.Tensor? }
			local soft: Tensor = out:detach()
			if asLog then
				soft = soft:exp()
				return { grad:sub(soft:mul(grad:sum(d, true):expand(t.shape))) }
			end
			local gy = grad:mul(soft)
			return { soft:mul(grad:sub(gy:sum(d, true):expand(t.shape))) }
		end
	end
	rawset(_G, hitKey, (rawget(_G, hitKey) or 0) + 1)
	return out
end

function strideFastLogSoftmaxLastDim(x: Tensor, d: number): Tensor?
	return strideFastRowSoftmax(x, d, true)
end

function strideFastSoftmaxLastDim(x: Tensor, d: number): Tensor?
	return strideFastRowSoftmax(x, d, false)
end
function Activations.log_softmax(
	x: Tensor,
	dim: number?
): Tensor
	local d = validateDimension(
		x,
		dim or x.ndim
	)
	do
		local fastResult: Tensor? = strideFastLogSoftmaxLastDim(x, d)
		if fastResult ~= nil then
			return fastResult
		end
	end
	local maxValue = x:max(d, true)
	local shifted = x:sub(
		maxValue:expand(x.shape)
	)
	local logSumExp = shifted
		:exp()
		:sum(d, true)
		:log()
	return shifted:sub(
		logSumExp:expand(x.shape)
	)
end
return Activations