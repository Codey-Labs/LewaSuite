--!strict
--!optimize 2
-- LewaTorch.NN.Functional
--
-- Stateless neural-network functional API.
--
-- Functional contains NN-specific, stateless operations.
-- Generic tensor operations remain Tensor methods.
--
-- Examples:
--
--     Functional.linear(x, weight, bias)
--     Functional.gelu(x)
--     Functional.softmax(x, -1)
--     Functional.layer_norm(x, normalizedShape, weight, bias)
--     Functional.conv2d(x, weight, bias, ...)
--
-- Kernels/Operations are intentionally not implemented here yet.
-- This layer is the public functional surface and can initially
-- compose existing Tensor primitives. More specialized functions
-- can later delegate directly to Operations without changing callers.

local Types = require(script.Parent.Parent.Types)
local RNG = require(script.Parent.Parent.Core.RNG)
local ConfigMod = require(script.Parent.Parent.Core.Config.Config)

type Tensor = Types.Tensor
type Shape = Types.Shape
type ExtraFn = (...Types.RuntimeValue) -> Types.RuntimeValue
type ExtraModule = { [string]: ExtraFn }
type AvgPoolContext = Types.ExecutionContext & { count_include_pad: boolean }
local Activations = require(script.Parent.Activations)
local Norm = require(script.Parent.Norm)
local Losses = require(script.Parent.Losses)
local Shared = require(script.Parent.Shared)
local toPair = Shared.toPair
local requirePositive = Shared.requirePositive
local validateProbability = Shared.validateProbability
local validateDimension = Shared.validateDimension
local EPSILON = Shared.EPSILON

local Functional = {}

local function requireTensorInput(name: string, x: Types.RuntimeValue)
	if type(x) ~= "table" or (x :: Tensor).shape == nil or (x :: Tensor).ndim == nil then
		error(name .. ": input must be a Tensor, got " .. type(x), 3)
	end
end
local function validatePoolScalar(opName: string, field: string, value: Types.RuntimeValue, allowZero: boolean)
	local v = value :: number
	if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge or v ~= math.floor(v) or (if allowZero then v < 0 else v < 1) then
		error(opName .. ": " .. field .. " must be a " .. (if allowZero then "non-negative" else "positive") .. " integer, got " .. tostring(value), 3)
	end
end
local function validatePoolVector(opName: string, field: string, vec: {number}, allowZero: boolean)
	for i = 1, #vec do
		validatePoolScalar(opName, field .. "[" .. i .. "]", vec[i], allowZero)
	end
end



--////////////////////////////////////////////////////////////////////
-- INTERNAL HELPERS
--////////////////////////////////////////////////////////////////////















--////////////////////////////////////////////////////////////////////
-- ACTIVATIONS
--////////////////////////////////////////////////////////////////////

Functional.relu = Activations.relu

Functional.relu6 = Activations.relu6

Functional.leaky_relu = Activations.leaky_relu

Functional.prelu = Activations.prelu

Functional.rrelu = Activations.rrelu

Functional.elu = Activations.elu

Functional.celu = Activations.celu

Functional.selu = Activations.selu

Functional.sigmoid = Activations.sigmoid

Functional.tanh = Activations.tanh

Functional.hardtanh = Activations.hardtanh

Functional.hardsigmoid = Activations.hardsigmoid

Functional.hardswish = Activations.hardswish

Functional.gelu = Activations.gelu

Functional.gelu_exact = Activations.gelu_exact

Functional.silu = Activations.silu

Functional.mish = Activations.mish

Functional.softplus = Activations.softplus

Functional.softsign = Activations.softsign

Functional.logsigmoid = Activations.logsigmoid

--////////////////////////////////////////////////////////////////////
-- GATED ACTIVATIONS
--////////////////////////////////////////////////////////////////////

Functional.glu = Activations.glu

Functional.reglu = Activations.reglu

Functional.geglu = Activations.geglu

Functional.swiglu = Activations.swiglu

--////////////////////////////////////////////////////////////////////
-- SOFTMAX / PROBABILITY
--////////////////////////////////////////////////////////////////////

Functional.softmax = Activations.softmax

Functional.log_softmax = Activations.log_softmax

function Functional.logsumexp(
	x: Tensor,
	dim: number?,
	keepDim: boolean?
): Tensor
	local d = validateDimension(
		x,
		dim or x.ndim
	)

	local keep = if keepDim == nil
		then false
		else keepDim

	local maxValue = x:max(d, true)

	local shifted = x:sub(
		maxValue:expand(x.shape)
	)

	local result = shifted
		:exp()
		:sum(d, true)
		:log()
		:add(maxValue)

	if not keep then
		result = result:squeeze(d)
	end

	return result
end

--////////////////////////////////////////////////////////////////////
-- LINEAR / EMBEDDING
--////////////////////////////////////////////////////////////////////

function Functional.linear(
	x: Tensor,
	weight: Tensor,
	bias: Tensor?
): Tensor
	-- weight: [in_features, out_features] (DeepLuau convention: storage
	-- matches Layer init; NO transpose needed)
	-- x:     [..., in_features]
	-- result:[..., out_features]

	-- Leading dims are flattened to rows so every rank uses the same 2D
	-- kernel: addmm when a 1D bias folds into the same pass (no M*N temp,
	-- autograd via the addmm rule), matmul otherwise.
	local inFeatures: number = weight.shape[1]
	local outFeatures: number = weight.shape[2]

	local rows: number = 1
	for d = 1, x.ndim - 1 do
		rows *= x.shape[d]
	end

	local x2: Tensor = if x.ndim == 2 then x else x:contiguous():reshape({rows, inFeatures})
	local result: Tensor
	if bias ~= nil and bias.ndim == 1 and bias.shape[1] == outFeatures then
		local bExp: Tensor = bias:unsqueeze(1):expand({rows, outFeatures})
		result = bExp:addmm(x2, weight)
	else
		result = x2:matmul(weight)
		if bias ~= nil then
			result = result:add(bias)
		end
	end

	if x.ndim == 2 then
		return result
	end

	local outShape: {number} = {}
	for d = 1, x.ndim - 1 do
		outShape[d] = x.shape[d]
	end
	outShape[x.ndim] = outFeatures
	return result:reshape(outShape)
end

function Functional.embedding(
	weight: Tensor,
	indices: Tensor
): Tensor
	-- weight: [num_embeddings, embedding_dim]
	--
	-- Row lookup along dim 1; index_select carries the semantics.

	return weight:index_select(1, indices)
end

--////////////////////////////////////////////////////////////////////
-- DROPOUT
--////////////////////////////////////////////////////////////////////

function Functional.dropout(
	x: Tensor,
	p: number?,
	training: boolean?,
	rng: (() -> number)?
): Tensor
	requireTensorInput("dropout", x)
	if training ~= nil and type(training) ~= "boolean" then
		error("dropout: training must be a boolean, got " .. type(training), 2)
	end
	if rng ~= nil and type(rng) ~= "function" then
		error("dropout: rng must be a function, got " .. type(rng), 2)
	end
	local probability = p or 0.5
	local isTraining = if training == nil
		then true
		else training

	validateProbability(
		probability,
		"Dropout probability"
	)

	-- Identity returns x itself (not a clone): clone has no backward rule,
	-- so cloning here would silently sever the autograd graph.
	if not isTraining or probability == 0 then
		return x
	end

	if probability == 1 then
		return x:mul(0)
	end

	local keepProbability = 1 - probability
	-- Task 383: dropout took the process-wide math.random, so a training run could not
	-- be reproduced even with LewaTorch.seed unless nothing else drew in between.
	-- Task 208: use the explicit Core.RNG stream so Checkpoint can snapshot/restore it.
	local uniform = rng or RNG.uniform
	if rng ~= nil then
		assert(type(rng) == "function", "dropout rng must be a function returning a number in [0,1)")
	end

	-- The mask is independent of x: build it detached so it is a constant, not a
	-- map node whose finite-difference backward would re-draw randomness and add a
	-- spurious mask-gradient path (task 208). Then dx is simply grad * mask.
	-- Task 389: write the mask into its own storage spans instead of x:detach():map
	-- with a closure per element. A uniform tensor plus elementwise compare measured
	-- slower (52.3 ms vs 33.7 ms at 512x512), so draw the same uniforms in the same
	-- order directly. Float32/Float64 take the span path; map stays for other dtypes,
	-- tensors at or above map's 1,048,576-element yield threshold, capture, in-place
	-- redirect and tensors with a Parallel config override.
	local scale = 1 / keepProbability
	local mask: Tensor
	local fastDtype = x.dtype == Types.Enums.DType.Float32 or x.dtype == Types.Enums.DType.Float64
	local xPrivate = x :: Types.TensorPrivate
	local override = xPrivate._configOverride
	local useSpan = x.numel > 0 and x.numel < 1048576 and fastDtype
		and rawget(_G, "__LewaTorchCaptureBuilder") == nil
		and (override == nil or override.Parallel == nil)
		and ConfigMod.PeekInPlace() == nil
	if useSpan then
		local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
		mask = Tensor.new(x.shape, { dtype = x.dtype })
		local maskPrivate = mask :: Types.TensorPrivate
		local bytes = if x.dtype == Types.Enums.DType.Float32 then 4 else 8
		local spans = maskPrivate._storageHandle.storage:GetSpans(maskPrivate.offset, x.numel * bytes)
		if rng == nil then
			-- next_u32() / 2^32 < keepProbability is exactly
			-- next_u32() < keepProbability * 2^32; power-of-two scaling is exact.
			local threshold = keepProbability * 4294967296
			local nextU32 = RNG.next_u32
			for si = 1, #spans do
				local span = spans[si]
				local count = span.length // bytes
				local offset = span.offset
				local buf = span.buffer
				if bytes == 4 then
					for k = 0, count - 1 do
						buffer.writef32(buf, offset + k * 4, if nextU32() < threshold then scale else 0)
					end
				else
					for k = 0, count - 1 do
						buffer.writef64(buf, offset + k * 8, if nextU32() < threshold then scale else 0)
					end
				end
			end
		else
			for si = 1, #spans do
				local span = spans[si]
				local count = span.length // bytes
				local offset = span.offset
				local buf = span.buffer
				if bytes == 4 then
					for k = 0, count - 1 do
						buffer.writef32(buf, offset + k * 4, if uniform() < keepProbability then scale else 0)
					end
				else
					for k = 0, count - 1 do
						buffer.writef64(buf, offset + k * 8, if uniform() < keepProbability then scale else 0)
					end
				end
			end
		end
	else
		mask = x:detach():map(function(_: number): number
			if uniform() < keepProbability then
				return scale
			end

			return 0
		end)
	end

	return x:mul(mask)
end

function Functional.alpha_dropout(
	x: Tensor,
	p: number?,
	training: boolean?
): Tensor
	local probability = p or 0.5
	local isTraining = if training == nil
		then true
		else training

	validateProbability(
		probability,
		"Alpha dropout probability"
	)

	if not isTraining or probability == 0 then
		return x
	end

	if probability == 1 then
		return x:mul(0)
	end

	-- Task 391: SELU-preserving alpha dropout. alpha2 is the SELU negative
	-- saturation value; A = -alpha2 = -alpha * scale = 1.7580993408473766.
	-- For keep probability q = 1 - p and u ~ Bernoulli(q), the PyTorch affine
	-- mask is a = 1 / sqrt((A^2 * p + 1) * q), mask = u * a, bias = A * a * (u - q),
	-- output = x * mask + bias (keep: a*x + A*a*p; drop: alpha2*a*q). Mean and
	-- variance are preserved for zero-mean unit-variance input.
	local alpha = 1.6732632423543772
	local scale = 1.0507009873554805
	local alpha2 = -alpha * scale
	local alphaMag = -alpha2
	local keepProbability = 1 - probability
	local a = 1 / math.sqrt((alphaMag * alphaMag * probability + 1) * keepProbability)
	local noise = x:detach():map(function(_: number): number
		if RNG.uniform() < keepProbability then
			return 1
		end

		return 0
	end)
	local mask = noise:mul(a)
	local bias = noise:mul(alphaMag * a):add(alpha2 * a * keepProbability)

	return x:mul(mask):add(bias)
end

function Functional.feature_alpha_dropout(
	x: Tensor,
	p: number?,
	training: boolean?
): Tensor
	return Functional.alpha_dropout(
		x,
		p,
		training
	)
end

--////////////////////////////////////////////////////////////////////
-- NORMALIZATION
--////////////////////////////////////////////////////////////////////

Functional.layer_norm = Norm.layer_norm

Functional.rms_norm = Norm.rms_norm

Functional.group_norm = Norm.group_norm

--////////////////////////////////////////////////////////////////////
-- CONVOLUTION
--////////////////////////////////////////////////////////////////////

function Functional.conv1d(
	input: Tensor,
	weight: Tensor,
	bias: Tensor?,
	stride: number?,
	padding: number?,
	dilation: number?,
	groups: number?
): Tensor
	-- Expected:
	--
	-- input  = [N, C_in, L]
	-- weight = [C_out, C_in / groups, K]
	--
	-- Lowered to conv2d over a trailing singleton dimension:
	-- [N, C, L] -> [N, C, 1, L], kernel [K] -> [1, K].

	assert(input.ndim == 3, "conv1d input must be 3D [N,C_in,L]")
	assert(weight.ndim == 3, "conv1d weight must be 3D [C_out,C_in/groups,K]")
	local N = input.shape[1]
	local C_in = input.shape[2]
	local L = input.shape[3]
	local C_out = weight.shape[1]
	local K = weight.shape[3]
	local s = stride or 1
	local p = padding or 0
	local d = dilation or 1
	local inputC = if input:is_contiguous() then input else input:contiguous()
	local weightC = if weight:is_contiguous() then weight else weight:contiguous()
	local input4 = inputC:reshape({N, C_in, 1, L})
	local weight4 = weightC:reshape({C_out, weight.shape[2], 1, K})
	local out4 = Functional.conv2d(input4, weight4, bias, {1, s}, {0, p}, {1, d}, groups)
	return out4:reshape({N, C_out, out4.shape[4]})
end

function Functional.conv2d(
	input: Tensor,
	weight: Tensor,
	bias: Tensor?,
	stride: number | {number}?,
	padding: number | {number}?,
	dilation: number | {number}?,
	groups: number?
): Tensor
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Enabled, -- Router gates wiring on inputs' requires_grad; exact, see Router
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		stride = toPair(stride, 1),
		padding = toPair(padding, 0),
		dilation = toPair(dilation, 1),
		groups = groups or 1,
	}
	local inputs: {Tensor} = {input, weight}
	if bias ~= nil then table.insert(inputs, bias) end
	return Router.Execute("conv2d", inputs, ctx)
end

local function toTriple(
	value: number | {number}?,
	default: number
): {number}
	if value == nil then
		return {default, default, default}
	end

	if typeof(value) == "number" then
		return {value, value, value}
	end

	local t = value :: {number}

	return {t[1], t[2] or t[1], t[3] or t[1]}
end

function Functional.conv3d(
	input: Tensor,
	weight: Tensor,
	bias: Tensor?,
	stride: number | {number}?,
	padding: number | {number}?,
	dilation: number | {number}?,
	groups: number?
): Tensor
	assert(input.ndim == 5, "conv3d input must be 5D [N,C_in,D,H,W]")
	assert(weight.ndim == 5, "conv3d weight must be 5D [C_out,C_in/groups,KD,KH,KW]")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Enabled, -- task 216: Router has a conv3d backward rule
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		stride = toTriple(stride, 1),
		padding = toTriple(padding, 0),
		dilation = toTriple(dilation, 1),
		groups = groups or 1,
	}
	local inputs: {Tensor} = {input, weight}
	if bias ~= nil then table.insert(inputs, bias) end
	return Router.Execute("conv3d", inputs, ctx)
end

function Functional.conv_transpose1d(
	input: Tensor,
	weight: Tensor,
	bias: Tensor?,
	stride: number?,
	padding: number?,
	outputPadding: number?,
	groups: number?,
	dilation: number?
): Tensor
	-- Lowered to conv_transpose2d over a trailing singleton dimension.
	-- NOTE: weight layout is [C_in, C_out, K] (torch transpose convention).
	assert(input.ndim == 3, "conv_transpose1d input must be 3D [N,C_in,L]")
	assert(weight.ndim == 3, "conv_transpose1d weight must be 3D [C_in,C_out,K]")
	local N = input.shape[1]
	local C_in = input.shape[2]
	local L = input.shape[3]
	local C_out = weight.shape[2]
	local s = stride or 1
	local p = padding or 0
	local op = outputPadding or 0
	local d = dilation or 1
	local inputC = if input:is_contiguous() then input else input:contiguous()
	local weightC = if weight:is_contiguous() then weight else weight:contiguous()
	local input4 = inputC:reshape({N, C_in, 1, L})
	local weight4 = weightC:reshape({C_in, C_out, 1, weight.shape[3]})
	local out4 = Functional.conv_transpose2d(input4, weight4, bias, {1, s}, {0, p}, {0, op}, groups, {1, d})
	return out4:reshape({N, C_out, out4.shape[4]})
end

function Functional.conv_transpose2d(
	input: Tensor,
	weight: Tensor,
	bias: Tensor?,
	stride: number | {number}?,
	padding: number | {number}?,
	outputPadding: number | {number}?,
	groups: number?,
	dilation: number | {number}?
): Tensor
	-- NOTE: weight layout is [C_in, C_out, KH, KW] (torch transpose convention).
	-- outputPadding only extends the output size; positions it adds stay zero.
	assert(input.ndim == 4, "conv_transpose2d input must be 4D [N,C_in,H,W]")
	assert(weight.ndim == 4, "conv_transpose2d weight must be 4D [C_in,C_out,KH,KW]")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)

		local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Enabled,
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		stride = toPair(stride, 1),
		padding = toPair(padding, 0),
		outputPadding = toPair(outputPadding, 0),
		dilation = toPair(dilation, 1),
		groups = groups or 1,
	}
	local inputs: {Tensor} = {input, weight}
	if bias ~= nil then table.insert(inputs, bias) end
	return Router.Execute("conv_transpose2d", inputs, ctx)
end

function Functional.conv_transpose3d(
	input: Tensor,
	weight: Tensor,
	bias: Tensor?,
	stride: number | {number}?,
	padding: number | {number}?,
	outputPadding: number | {number}?,
	groups: number?,
	dilation: number | {number}?
): Tensor
	assert(input.ndim == 5, "conv_transpose3d input must be 5D [N,C_in,D,H,W]")
	assert(weight.ndim == 5, "conv_transpose3d weight must be 5D [C_in,C_out,KD,KH,KW]")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)

		local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Enabled,
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		stride = toTriple(stride, 1),
		padding = toTriple(padding, 0),
		outputPadding = toTriple(outputPadding, 0),
		dilation = toTriple(dilation, 1),
		groups = groups or 1,
	}
	local inputs: {Tensor} = {input, weight}
	if bias ~= nil then table.insert(inputs, bias) end
	return Router.Execute("conv_transpose3d", inputs, ctx)
end

--////////////////////////////////////////////////////////////////////
-- POOLING
--////////////////////////////////////////////////////////////////////

function Functional.max_pool1d(
	input: Tensor,
	kernelSize: number,
	stride: number?,
	padding: number?,
	dilation: number?,
	ceilMode: boolean?
): Tensor
	requireTensorInput("max_pool1d", input)
	assert(ceilMode == nil or type(ceilMode) == "boolean", "max_pool1d ceilMode must be a boolean")
	assert(ceilMode ~= true, "max_pool1d ceilMode not supported")
	assert(dilation == nil, "max_pool1d dilation not supported")
	assert(input.ndim == 3, "max_pool1d input must be 3D [N,C,L]")
	local N = input.shape[1]
	local C = input.shape[2]
	local L = input.shape[3]
	local k = kernelSize
	local s = stride or k
	local p = padding or 0
	validatePoolScalar("max_pool1d", "kernel_size", k, false)
	validatePoolScalar("max_pool1d", "stride", s, false)
	validatePoolScalar("max_pool1d", "padding", p, true)
	local inputC = if input:is_contiguous() then input else input:contiguous()
	local input4 = inputC:reshape({N, C, 1, L})
	local out4 = Functional.max_pool2d(input4, {1, k}, {1, s}, {0, p})
	return out4:reshape({N, C, out4.shape[4]})
end

function Functional.max_pool2d(
	input: Tensor,
	kernelSize: number | {number},
	stride: number | {number}?,
	padding: number | {number}?,
	dilation: number | {number}?,
	ceilMode: boolean?
): Tensor
	requireTensorInput("max_pool2d", input)
	assert(ceilMode == nil or type(ceilMode) == "boolean", "max_pool2d ceilMode must be a boolean")
	assert(ceilMode ~= true, "max_pool2d ceilMode not supported")
	assert(dilation == nil, "max_pool2d dilation not supported")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local kernel = toPair(kernelSize, 2)
	local stridePair = toPair(stride, kernel[1])
	local paddingPair = toPair(padding, 0)
	validatePoolVector("max_pool2d", "kernel_size", kernel, false)
	validatePoolVector("max_pool2d", "stride", stridePair, false)
	validatePoolVector("max_pool2d", "padding", paddingPair, true)
	local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Enabled, -- Router gates wiring on inputs' requires_grad (task 165),
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		kernel = kernel,
		stride = stridePair,
		padding = paddingPair,
	}
	return Router.Execute("max_pool2d", {input}, ctx)
end

function Functional.max_pool3d(
	input: Tensor,
	kernelSize: number | {number},
	stride: number | {number}?,
	padding: number | {number}?,
	dilation: number | {number}?,
	ceilMode: boolean?
): Tensor
	requireTensorInput("max_pool3d", input)
	assert(ceilMode == nil or type(ceilMode) == "boolean", "max_pool3d ceilMode must be a boolean")
	assert(ceilMode ~= true, "max_pool3d ceilMode not supported")
	assert(dilation == nil, "max_pool3d dilation not supported")
	assert(input.ndim == 5, "max_pool3d input must be 5D [N,C,D,H,W]")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local kernel = toTriple(kernelSize, 2)
	local strideTriple = toTriple(stride, kernel[1])
	local paddingTriple = toTriple(padding, 0)
	validatePoolVector("max_pool3d", "kernel_size", kernel, false)
	validatePoolVector("max_pool3d", "stride", strideTriple, false)
	validatePoolVector("max_pool3d", "padding", paddingTriple, true)
	local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Enabled, -- Router gates wiring on inputs' requires_grad (task 165),
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		kernel = kernel,
		stride = strideTriple,
		padding = paddingTriple,
	}
	return Router.Execute("max_pool3d", {input}, ctx)
end

function Functional.avg_pool1d(
	input: Tensor,
	kernelSize: number,
	stride: number?,
	padding: number?,
	ceilMode: boolean?,
	countIncludePad: boolean?
): Tensor
	requireTensorInput("avg_pool1d", input)
	assert(ceilMode == nil or type(ceilMode) == "boolean", "avg_pool1d ceilMode must be a boolean")
	assert(ceilMode ~= true, "avg_pool1d ceilMode not supported")
	assert(countIncludePad == nil or type(countIncludePad) == "boolean", "avg_pool1d countIncludePad must be a boolean")
	assert(input.ndim == 3, "avg_pool1d input must be 3D [N,C,L]")
	local N = input.shape[1]
	local C = input.shape[2]
	local L = input.shape[3]
	local k = kernelSize
	local s = stride or k
	local p = padding or 0
	validatePoolScalar("avg_pool1d", "kernel_size", k, false)
	validatePoolScalar("avg_pool1d", "stride", s, false)
	validatePoolScalar("avg_pool1d", "padding", p, true)
	local inputC = if input:is_contiguous() then input else input:contiguous()
	local input4 = inputC:reshape({N, C, 1, L})
	local out4 = Functional.avg_pool2d(input4, {1, k}, {1, s}, {0, p}, ceilMode, countIncludePad)
	return out4:reshape({N, C, out4.shape[4]})
end

function Functional.avg_pool2d(
	input: Tensor,
	kernelSize: number | {number},
	stride: number | {number}?,
	padding: number | {number}?,
	ceilMode: boolean?,
	countIncludePad: boolean?
): Tensor
	requireTensorInput("avg_pool2d", input)
	assert(ceilMode == nil or type(ceilMode) == "boolean", "avg_pool2d ceilMode must be a boolean")
	assert(ceilMode ~= true, "avg_pool2d ceilMode not supported")
	assert(countIncludePad == nil or type(countIncludePad) == "boolean", "avg_pool2d countIncludePad must be a boolean")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local kernel = toPair(kernelSize, 2)
	local stridePair = toPair(stride, kernel[1])
	local paddingPair = toPair(padding, 0)
	validatePoolVector("avg_pool2d", "kernel_size", kernel, false)
	validatePoolVector("avg_pool2d", "stride", stridePair, false)
	validatePoolVector("avg_pool2d", "padding", paddingPair, true)
	local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Enabled, -- Router gates wiring on inputs' requires_grad (task 165),
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		kernel = kernel,
		stride = stridePair,
		padding = paddingPair,
	}
	local poolCtx = ctx :: AvgPoolContext
	poolCtx.count_include_pad = countIncludePad ~= false
	return Router.Execute("avg_pool2d", {input}, ctx)
end

function Functional.avg_pool3d(
	input: Tensor,
	kernelSize: number | {number},
	stride: number | {number}?,
	padding: number | {number}?,
	ceilMode: boolean?,
	countIncludePad: boolean?
): Tensor
	requireTensorInput("avg_pool3d", input)
	assert(ceilMode == nil or type(ceilMode) == "boolean", "avg_pool3d ceilMode must be a boolean")
	assert(ceilMode ~= true, "avg_pool3d ceilMode not supported")
	assert(countIncludePad == nil or type(countIncludePad) == "boolean", "avg_pool3d countIncludePad must be a boolean")
	assert(input.ndim == 5, "avg_pool3d input must be 5D [N,C,D,H,W]")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local kernel = toTriple(kernelSize, 2)
	local strideTriple = toTriple(stride, kernel[1])
	local paddingTriple = toTriple(padding, 0)
	validatePoolVector("avg_pool3d", "kernel_size", kernel, false)
	validatePoolVector("avg_pool3d", "stride", strideTriple, false)
	validatePoolVector("avg_pool3d", "padding", paddingTriple, true)
	local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Enabled, -- Router gates wiring on inputs' requires_grad (task 165),
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		kernel = kernel,
		stride = strideTriple,
		padding = paddingTriple,
	}
	local poolCtx = ctx :: AvgPoolContext
	poolCtx.count_include_pad = countIncludePad ~= false
	return Router.Execute("avg_pool3d", {input}, ctx)
end

function Functional.adaptive_avg_pool1d(
	input: Tensor,
	outputSize: number
): Tensor
	assert(input.ndim == 3, "adaptive_avg_pool1d input must be 3D [N,C,L]")
	local N = input.shape[1]
	local C = input.shape[2]
	local L = input.shape[3]
	local inputC = if input:is_contiguous() then input else input:contiguous()
	local input4 = inputC:reshape({N, C, 1, L})
	local out4 = Functional.adaptive_avg_pool2d(input4, {1, outputSize})
	return out4:reshape({N, C, out4.shape[4]})
end

function Functional.adaptive_avg_pool2d(
	input: Tensor,
	outputSize: {number}
): Tensor
	assert(input.ndim == 4, "adaptive_avg_pool2d input must be 4D [N,C,H,W]")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Disabled,
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		outputSize = toPair(outputSize, 1),
	}
	return Router.Execute("adaptive_avg_pool2d", {input}, ctx)
end

function Functional.adaptive_avg_pool3d(
	input: Tensor,
	outputSize: {number}
): Tensor
	assert(input.ndim == 5, "adaptive_avg_pool3d input must be 5D [N,C,D,H,W]")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Disabled,
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		outputSize = toTriple(outputSize, 1),
	}
	return Router.Execute("adaptive_avg_pool3d", {input}, ctx)
end

function Functional.adaptive_max_pool1d(
	input: Tensor,
	outputSize: number
): Tensor
	assert(input.ndim == 3, "adaptive_max_pool1d input must be 3D [N,C,L]")
	local N = input.shape[1]
	local C = input.shape[2]
	local L = input.shape[3]
	local inputC = if input:is_contiguous() then input else input:contiguous()
	local input4 = inputC:reshape({N, C, 1, L})
	local out4 = Functional.adaptive_max_pool2d(input4, {1, outputSize})
	return out4:reshape({N, C, out4.shape[4]})
end

function Functional.adaptive_max_pool2d(
	input: Tensor,
	outputSize: {number}
): Tensor
	assert(input.ndim == 4, "adaptive_max_pool2d input must be 4D [N,C,H,W]")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Disabled,
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		outputSize = toPair(outputSize, 1),
	}
	return Router.Execute("adaptive_max_pool2d", {input}, ctx)
end

function Functional.adaptive_max_pool3d(
	input: Tensor,
	outputSize: {number}
): Tensor
	assert(input.ndim == 5, "adaptive_max_pool3d input must be 5D [N,C,D,H,W]")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Disabled,
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		outputSize = toTriple(outputSize, 1),
	}
	return Router.Execute("adaptive_max_pool3d", {input}, ctx)
end

--////////////////////////////////////////////////////////////////////
-- PADDING
--////////////////////////////////////////////////////////////////////

function Functional.pad(
	input: Tensor,
	padding: {number},
	mode: string?,
	value: number?
): Tensor
	-- padding lists {last_dim_left, last_dim_right, ...} like torch.
	local m = mode or "constant"
	assert(m == "constant" or m == "replicate" or m == "reflect" or m == "circular", "pad: unknown mode")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)

	-- Task 223: constant pad is differentiable, built from existing ops:
	-- narrow for negative padding, cat with filled constant border tensors for
	-- positive padding. Non-constant modes still refuse a grad-tracking input.
	local tracking = input.requires_grad and require(script.Parent.Parent.Core.Config.Config).IsGradEnabled()
	if tracking and m ~= "constant" then
		error("Functional.pad mode '" .. m .. "' has no autograd backward (task 223): only mode 'constant' is differentiable; detach the input")
	end
	if tracking then
		local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
		assert(#padding % 2 == 0, "pad: padding length must be even")
		assert(#padding / 2 <= input.ndim, "pad: padding covers more dims than input")
		local v = value or 0
		local cur = input
		for e = 0, #padding / 2 - 1 do
			local dim = input.ndim - e
			local l = padding[2 * e + 1]
			local r = padding[2 * e + 2]
			if l < 0 then
				local drop = -l
				assert(drop < cur.shape[dim], "pad: negative padding crops entire dimension")
				cur = cur:narrow(dim, drop + 1, cur.shape[dim] - drop)
				l = 0
			end
			if r < 0 then
				local drop = -r
				assert(drop < cur.shape[dim], "pad: negative padding crops entire dimension")
				cur = cur:narrow(dim, 1, cur.shape[dim] - drop)
				r = 0
			end
			if l > 0 or r > 0 then
				local parts = {}
				if l > 0 then
					local sh = table.clone(cur.shape)
					sh[dim] = l
					local b = Tensor.new(sh, { dtype = cur.dtype })
					b:fill_(v)
					table.insert(parts, b)
				end
				table.insert(parts, cur)
				if r > 0 then
					local sh = table.clone(cur.shape)
					sh[dim] = r
					local b = Tensor.new(sh, { dtype = cur.dtype })
					b:fill_(v)
					table.insert(parts, b)
				end
				local first = parts[1]
				local rest = {}
				for i = 2, #parts do rest[#rest + 1] = parts[i] end
				cur = first:cat(rest, dim)
			end
		end
		if cur == input then cur = input:cat({}, 1) end
		return cur
	end
	-- Pad stores its mode name in ctx.mode (the pad kernel reads it as a string).
	local ctx = {
		mode = m,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Disabled,
		device = input.device,
		dtype = input.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
		padding = padding,
		value = value or 0,
	} :: Types.ExecutionContext
	return Router.Execute("pad", {input}, ctx)
end

function Functional.constant_pad(
	input: Tensor,
	padding: {number},
	value: number
): Tensor
	return Functional.pad(
		input,
		padding,
		"constant",
		value
	)
end

function Functional.reflection_pad(
	input: Tensor,
	padding: {number}
): Tensor
	return Functional.pad(
		input,
		padding,
		"reflect"
	)
end

function Functional.replication_pad(
	input: Tensor,
	padding: {number}
): Tensor
	return Functional.pad(
		input,
		padding,
		"replicate"
	)
end

function Functional.circular_pad(
	input: Tensor,
	padding: {number}
): Tensor
	return Functional.pad(
		input,
		padding,
		"circular"
	)
end

--////////////////////////////////////////////////////////////////////
-- ATTENTION
--////////////////////////////////////////////////////////////////////

function Functional.scaled_dot_product_attention(
	query: Tensor,
	key: Tensor,
	value: Tensor,
	attnMask: Tensor?,
	dropoutP: number?,
	isCausal: boolean?
): Tensor
	local probability = dropoutP or 0
	local causal = if isCausal == nil
		then false
		else isCausal

	-- q @ k^T
	local keyT = key:transpose(
		key.ndim - 1,
		key.ndim
	)

	local scale = 1 / math.sqrt(
		key.shape[key.ndim]
	)

	local scores = query
		:matmul(keyT)
		:mul(scale)

	if causal then
		-- Future positions (col > row) score a large negative via a Bool mask
		-- built over the full scores shape, then masked_fill.
		local nd = scores.ndim
		local L = scores.shape[nd - 1]
		local S = scores.shape[nd]
		local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
		local mask = Tensor.new(scores.shape, {dtype = Types.Enums.DType.Bool})
		mask:zero_()
		local lead = 1
		for d = 1, nd - 2 do lead *= scores.shape[d] end
		for b = 0, lead - 1 do
			for i = 1, L do
				for j = i + 1, S do
					local idx: {number} = table.create(nd, 1)
					local tmp = b
					for d = nd - 2, 1, -1 do
						idx[d] = (tmp % scores.shape[d]) + 1
						tmp = math.floor(tmp / scores.shape[d])
					end
					idx[nd - 1] = i
					idx[nd] = j
					mask:set_(idx, 1)
				end
			end
		end
		scores = scores:masked_fill(mask, -1e30)
	end

	if attnMask ~= nil then
		scores = scores:add(attnMask)
	end

	local attention = Functional.softmax(
		scores,
		scores.ndim
	)

	if probability > 0 then
		attention = Functional.dropout(
			attention,
			probability,
			true
		)
	end

	return attention:matmul(value)
end

function Functional.multi_head_attention(
	query: Tensor,
	key: Tensor,
	value: Tensor,
	numHeads: number,
	inProjectionWeight: Tensor?,
	inProjectionBias: Tensor?,
	outProjectionWeight: Tensor?,
	outProjectionBias: Tensor?,
	dropout: number?,
	training: boolean?
): Tensor
	-- 2D [L, E] only; batched ND needs ND matmul (not yet available).
	assert(query.ndim == 2 and key.ndim == 2 and value.ndim == 2, "multi_head_attention needs 2D [L,E] inputs")
	local L = query.shape[1]
	local E = query.shape[2]
	assert(numHeads >= 1 and numHeads % 1 == 0, "multi_head_attention numHeads must be a positive integer")
	assert(E % numHeads == 0, "multi_head_attention embed dim must split across heads")
	assert(key.shape[2] == E and value.shape[2] == E, "multi_head_attention embed mismatch")
	local headDim = math.floor(E / numHeads)
	local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)

	local qP, kP, vP = query, key, value
	if inProjectionWeight ~= nil then
		assert(inProjectionWeight.ndim == 2, "multi_head_attention inProjectionWeight must be 2D [3E,E]")
		assert(inProjectionWeight.shape[1] == 3 * E and inProjectionWeight.shape[2] == E, "multi_head_attention in-proj shape mismatch")
		local bq, bk, bv = nil, nil, nil
		if inProjectionBias ~= nil then
			assert(inProjectionBias.numel == 3 * E, "multi_head_attention in-proj bias mismatch")
			bq = inProjectionBias:narrow(1, 1, E)
			bk = inProjectionBias:narrow(1, E + 1, E)
			bv = inProjectionBias:narrow(1, 2 * E + 1, E)
		end
		qP = Functional.linear(query, inProjectionWeight:narrow(1, 1, E), bq)
		kP = Functional.linear(key, inProjectionWeight:narrow(1, E + 1, E), bk)
		vP = Functional.linear(value, inProjectionWeight:narrow(1, 2 * E + 1, E), bv)
	end

	-- Per-head SDPA; heads assembled with plain reads/writes (no cat needed).
	local out = Tensor.new({L, E}, {dtype = query.dtype})
	out:zero_()
	for h = 0, numHeads - 1 do
		local off = h * headDim + 1
		local qh = qP:narrow(2, off, headDim)
		local kh = kP:narrow(2, off, headDim)
		local vh = vP:narrow(2, off, headDim)
		local ah = Functional.scaled_dot_product_attention(qh, kh, vh, nil, dropout, false)
		for i = 1, L do
			for j = 1, headDim do
				out:set_({i, off + j - 1}, ah:get({i, j}))
			end
		end
	end

	if outProjectionWeight ~= nil then
		return Functional.linear(out, outProjectionWeight, outProjectionBias)
	end
	return out
end

--////////////////////////////////////////////////////////////////////
-- POSITIONAL / EMBEDDING FUNCTIONS
--////////////////////////////////////////////////////////////////////

function Functional.one_hot(
	indices: Tensor,
	numClasses: number
): Tensor
	assert(
		numClasses > 0 and numClasses % 1 == 0,
		"numClasses must be a positive integer"
	)
	assert(indices.ndim >= 1, "one_hot indices must have at least 1 dim")

	-- Indices hold 1-based class labels; output [..., C] scatters 1s.
	-- Output keeps the indices dtype (torch returns int64; cast if needed).
	local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
	local outShape = table.clone(indices.shape)
	table.insert(outShape, numClasses)
	-- Task 350: write the single 1 per label directly. The old path built an
	-- Int64 index tensor and a ones tensor the size of the WHOLE output (12 bytes
	-- per output cell) and then scattered every cell, just to place one 1 per row.
	-- Writes are still a bijection onto output cells (see task 346), so this is
	-- the same result with one set_ per label instead of one per cell.
	local out = Tensor.new(outShape, { dtype = indices.dtype })
	out:zero_()
	local iStrides: { number } = {}
	local step = 1
	for d = indices.ndim, 1, -1 do
		iStrides[d] = step
		step *= indices.shape[d]
	end
	local lead: { number } = {}
	local outIdx: { number } = {}
	for d = 1, #outShape do
		outIdx[d] = 1
	end
	for d = 1, indices.ndim do
		lead[d] = 1
	end
	for li = 0, indices.numel - 1 do
		local r = li
		for d = 1, indices.ndim do
			local c = math.floor(r / iStrides[d])
			r -= c * iStrides[d]
			lead[d] = c + 1
			outIdx[d] = c + 1
		end
		local iv = indices:get(lead)
		local label: number = if typeof(iv) == "number" then iv else (iv :: Types.Int64Value).lo
		-- Task 349: a 0-based habit (or bincount's 0-based bins) must name the label.
		assert(
			label >= 1 and label <= numClasses,
			"one_hot: label " .. tostring(label) .. " out of range 1.." .. tostring(numClasses)
		)
		outIdx[#outShape] = label
		out:set_(outIdx, 1)
	end
	return out
end

function Functional.rotary_embedding(
	x: Tensor,
	sin: Tensor,
	cos: Tensor,
	dim: number?
): Tensor
	-- GPT-NeoX style pairwise rotation along dim (default last).
	-- x [..., D], sin/cos [..., D/2] with matching leading dims.
	local d = dim or x.ndim
	assert(d >= 1 and d <= x.ndim, "rotary_embedding dim out of range")
	assert(x.shape[d] % 2 == 0, "rotary_embedding dim must be even")
	assert(sin.ndim == x.ndim and cos.ndim == x.ndim, "rotary_embedding table ndim mismatch")
	for dd = 1, x.ndim do
		if dd == d then
			assert(sin.shape[dd] * 2 == x.shape[dd] and cos.shape[dd] * 2 == x.shape[dd], "rotary_embedding table dim mismatch")
		else
			assert(sin.shape[dd] == x.shape[dd] and cos.shape[dd] == x.shape[dd], "rotary_embedding leading mismatch")
		end
	end
	local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
	local out = Tensor.new(x.shape, {dtype = x.dtype})
	local strides: {number} = {}
	local s = 1
	for dd = x.ndim, 1, -1 do strides[dd] = s; s *= x.shape[dd] end
	for li = 0, x.numel - 1 do
		local rem = li
		local coords: {number} = table.create(x.ndim, 0)
		for dd = 1, x.ndim do
			local c = math.floor(rem / strides[dd])
			rem -= c * strides[dd]
			coords[dd] = c
		end
		if coords[d] % 2 == 0 then
			local c0: {number} = table.create(x.ndim, 1)
			local c1: {number} = table.create(x.ndim, 1)
			local sc: {number} = table.create(x.ndim, 1)
			for dd = 1, x.ndim do
				c0[dd] = coords[dd] + 1
				c1[dd] = coords[dd] + 1
				sc[dd] = coords[dd] + 1
			end
			c1[d] = coords[d] + 2
			sc[d] = math.floor(coords[d] / 2) + 1
			local a = x:get(c0)
			local b = x:get(c1)
			local sv = sin:get(sc)
			local cv = cos:get(sc)
			out:set_(c0, a * cv - b * sv)
			out:set_(c1, a * sv + b * cv)
		end
	end
	return out
end

function Functional.rope(
	x: Tensor,
	sin: Tensor,
	cos: Tensor,
	dim: number?
): Tensor
	return Functional.rotary_embedding(
		x,
		sin,
		cos,
		dim
	)
end

function Functional.alibi(
	attentionScores: Tensor,
	slopes: Tensor
): Tensor
	-- scores [..., H, L, S]; bias[h,i,j] = slope[h] * (j - i).
	assert(attentionScores.ndim >= 3, "alibi needs [...,H,L,S] scores")
	local nd = attentionScores.ndim
	local H = attentionScores.shape[nd - 2]
	assert(slopes.numel == H or slopes.numel == 1, "alibi slopes must match heads")
	local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
	local bias = Tensor.new(attentionScores.shape, {dtype = attentionScores.dtype})
	local strides: {number} = {}
	local s = 1
	for d = nd, 1, -1 do strides[d] = s; s *= attentionScores.shape[d] end
	for li = 0, bias.numel - 1 do
		local idx: {number} = {}
		local r = li
		for d = 1, nd do
			local c = math.floor(r / strides[d])
			r -= c * strides[d]
			idx[d] = c + 1
		end
		local h = idx[nd - 2]
		local slope: number = if slopes.numel == 1 then slopes:get({1}) else slopes:get({h})
		bias:set_(idx, slope * (idx[nd] - idx[nd - 1]))
	end
	return attentionScores:add(bias)
end

--////////////////////////////////////////////////////////////////////
-- DISTANCE / SIMILARITY
--////////////////////////////////////////////////////////////////////

Functional.cosine_similarity = Losses.cosine_similarity

Functional.pairwise_distance = Losses.pairwise_distance

function Functional.cdist(
	x1: Tensor,
	x2: Tensor,
	p: number?
): Tensor
	local norm = p or 2

	requirePositive(norm, "cdist p")

	return x1:cdist(x2, norm)
end

function Functional.pdist(
	x: Tensor,
	p: number?
): Tensor
	local norm = p or 2

	requirePositive(norm, "pdist p")

	return x:pdist(norm)
end

--////////////////////////////////////////////////////////////////////
-- LOSS FUNCTIONS
--////////////////////////////////////////////////////////////////////

Functional.mse_loss = Losses.mse_loss

Functional.l1_loss = Losses.l1_loss

Functional.smooth_l1_loss = Losses.smooth_l1_loss

Functional.huber_loss = Losses.huber_loss

Functional.binary_cross_entropy = Losses.binary_cross_entropy

Functional.binary_cross_entropy_with_logits = Losses.binary_cross_entropy_with_logits

Functional.nll_loss = Losses.nll_loss

Functional.cross_entropy = Losses.cross_entropy

Functional.kl_div = Losses.kl_div

Functional.margin_ranking_loss = Losses.margin_ranking_loss

Functional.hinge_embedding_loss = Losses.hinge_embedding_loss

Functional.triplet_margin_loss = Losses.triplet_margin_loss

Functional.cosine_embedding_loss = Losses.cosine_embedding_loss

Functional.poisson_nll_loss = Losses.poisson_nll_loss

Functional.gaussian_nll_loss = Losses.gaussian_nll_loss

Functional.ctc_loss = Losses.ctc_loss

--////////////////////////////////////////////////////////////////////
-- LINEAR ALGEBRA
--////////////////////////////////////////////////////////////////////

function Functional.matmul(
	input: Tensor,
	other: Tensor
): Tensor
	return input:matmul(other)
end

function Functional.mm(
	input: Tensor,
	other: Tensor
): Tensor
	return input:matmul(other)
end

function Functional.mv(
	input: Tensor,
	vector: Tensor
): Tensor
	-- Task 174gp: the nn.functional and torch root wrappers must work for their own
	-- ranks. matmul only handles 2-D (its kernel refuses 1-D/3-D), so mv and bmm
	-- forward to the tensor methods that use the mv/bmm kernels.
	return input:mv(vector)
end

function Functional.bmm(
	input: Tensor,
	other: Tensor
): Tensor
	return input:bmm(other)
end

function Functional.dot(
	input: Tensor,
	other: Tensor
): Tensor
	return input:mul(other):sum()
end

function Functional.vdot(
	input: Tensor,
	other: Tensor
): Tensor
	return input:mul(other):sum()
end

function Functional.outer(
	input: Tensor,
	other: Tensor
): Tensor
	return input:unsqueeze(2):matmul(
		other:unsqueeze(1)
	)
end

function Functional.hadamard(
	input: Tensor,
	other: Tensor
): Tensor
	return input:mul(other)
end

function Functional.addmm(
	input: Tensor,
	mat1: Tensor,
	mat2: Tensor,
	beta: number?,
	alpha: number?
): Tensor
	local b = beta or 1
	local a = alpha or 1

	return input
		:mul(b)
		:add(
			mat1:matmul(mat2):mul(a)
		)
end

function Functional.bilinear(
	input1: Tensor,
	input2: Tensor,
	weight: Tensor,
	bias: Tensor?
): Tensor
	assert(input1.ndim == 2 and input2.ndim == 2, "bilinear v1 expects 2D inputs")
	local Enums = Types.Enums
	local Router = require(script.Parent.Parent.Execution.Router)
	local ctx: Types.ExecutionContext = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Enabled,
		device = input1.device,
		dtype = input1.dtype,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
	}
	local inputs: {Tensor} = {input1, input2, weight}
	if bias ~= nil then table.insert(inputs, bias) end
	return Router.Execute("bilinear", inputs, ctx)
end

function Functional.diag(
	input: Tensor,
	offset: number?
): Tensor
	return input:diag(
		offset or 0
	)
end

function Functional.diagonal(
	input: Tensor,
	offset: number?,
	dim1: number?,
	dim2: number?
): Tensor
	-- Materialized diagonal (torch returns a view; aliasing is not preserved).
	local d1 = dim1 or 1
	local d2 = dim2 or 2
	assert(d1 ~= d2 and d1 >= 1 and d1 <= input.ndim and d2 >= 1 and d2 <= input.ndim, "diagonal dims invalid")
	local k = offset or 0
	local n1, n2 = input.shape[d1], input.shape[d2]
	local len = if k >= 0 then math.min(n1, n2 - k) else math.min(n1 + k, n2)
	assert(len >= 1, "diagonal empty")
	local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
	local outShape: {number} = {}
	for d = 1, input.ndim do
		if d ~= d1 and d ~= d2 then table.insert(outShape, input.shape[d]) end
	end
	table.insert(outShape, len)
	local out = Tensor.new(outShape, {dtype = input.dtype})
	local strides: {number} = {}
	local s = 1
	for d = #outShape, 1, -1 do strides[d] = s; s *= outShape[d] end
	for li = 0, out.numel - 1 do
		local rem = li
		local oc: {number} = table.create(#outShape, 0)
		for d = 1, #outShape do
			local c = math.floor(rem / strides[d])
			rem -= c * strides[d]
			oc[d] = c
		end
		local p = oc[#outShape]
		local idx: {number} = table.create(input.ndim, 1)
		local o = 1
		for d = 1, input.ndim do
			if d ~= d1 and d ~= d2 then
				idx[d] = oc[o] + 1
				o += 1
			end
		end
		idx[d1] = p + (if k < 0 then -k else 0) + 1
		idx[d2] = p + (if k > 0 then k else 0) + 1
		local oidx: {number} = table.create(#outShape, 1)
		for d = 1, #outShape do oidx[d] = oc[d] + 1 end
		out:set_(oidx, input:get(idx))
	end
	return out
end

function Functional.triu(
	input: Tensor,
	diagonal: number?
): Tensor
	return input:triu(
		diagonal or 0
	)
end

function Functional.tril(
	input: Tensor,
	diagonal: number?
): Tensor
	return input:tril(
		diagonal or 0
	)
end

function Functional.trace(
	input: Tensor
): Tensor
	return input:trace()
end

function Functional.cross(
	input: Tensor,
	other: Tensor,
	dim: number?
): Tensor
	return input:cross(
		other,
		dim
	)
end

function Functional.kron(
	input: Tensor,
	other: Tensor
): Tensor
	return input:kron(other)
end

--////////////////////////////////////////////////////////////////////
-- INITIALIZATION / RANDOM FUNCTIONAL HELPERS
--////////////////////////////////////////////////////////////////////

function Functional.bernoulli(
	input: Tensor,
	rng: (() -> number)?
): Tensor
	-- Task 383: same injectable uniform source as dropout/multinomial.
	local uniform = rng or math.random
	if rng ~= nil then
		assert(type(rng) == "function", "bernoulli rng must be a function returning a number in [0,1)")
	end

	return input:map(function(v: number): number
		return if uniform() < v then 1 else 0
	end)
end

function Functional.uniform(
	input: Tensor,
	from: number?,
	to: number?,
	rng: (() -> number)?
): Tensor
	local minimum = from or 0
	local maximum = to or 1

	assert(
		minimum <= maximum,
		"uniform from must be <= to"
	)

	local uniform = rng or math.random
	if rng ~= nil then
		assert(type(rng) == "function", "uniform rng must be a function returning a number in [0,1)")
	end

	return input:map(function(_: number): number
		return minimum
			+ uniform()
			* (maximum - minimum)
	end)
end

function Functional.normal(
	input: Tensor,
	mean: number?,
	std: number?,
	rng: (() -> number)?
): Tensor
	local mu = mean or 0
	local sigma = std or 1

	requirePositive(sigma, "normal std")

	local spare: number? = nil
	local uniform = rng or math.random
	if rng ~= nil then
		assert(type(rng) == "function", "normal rng must be a function returning a number in [0,1)")
	end

	return input:map(function(_: number): number
		if spare ~= nil then
			local result = spare :: number
			spare = nil

			return mu + sigma * result
		end

		local u1 = uniform()
		local u2 = uniform()

		u1 = math.max(u1, EPSILON)

		local radius = math.sqrt(
			-2 * math.log(u1)
		)

		local theta = 2 * math.pi * u2

		local z0 = radius * math.cos(theta)
		local z1 = radius * math.sin(theta)

		spare = z1

		return mu + sigma * z0
	end)
end

function Functional.multinomial(
	input: Tensor,
	numSamples: number,
	replacement: boolean?,
	rng: (() -> number)?
): Tensor
	assert(input.ndim == 1 or input.ndim == 2, "multinomial expects 1D or 2D weights")
	assert(
		numSamples >= 1 and numSamples % 1 == 0,
		string.format("multinomial numSamples must be a positive integer, got %s", tostring(numSamples))
	)
	local withReplacement = if replacement == nil then false else replacement
	-- Task 361: an optional uniform [0,1) source, so callers can sample reproducibly
	-- without mutating the process-wide math.random state.
	local uniform = rng or math.random
	if rng ~= nil then
		assert(type(rng) == "function", "multinomial rng must be a function returning a number in [0,1)")
	end
	local rows: number
	local cols: number
	local batched: boolean
	if input.ndim == 1 then
		rows = 1
		cols = input.shape[1]
		batched = false
	else
		rows = input.shape[1]
		cols = input.shape[2]
		batched = true
	end
	if not withReplacement then assert(numSamples <= cols, "multinomial needs replacement for numSamples > classes") end
	local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
	local outShape: {number} = if batched then {rows, numSamples} else {numSamples}
	local out = Tensor.new(outShape, {dtype = Types.Enums.DType.Int64})
	for b = 1, rows do
		local total = 0
		for j = 1, cols do
			local w = if batched then input:get({b, j}) else input:get({j})
			assert(w >= 0, "multinomial weights must be non-negative")
			total += w
		end
		assert(total > 0, "multinomial row total must be > 0")
		if withReplacement then
			-- Task 359: one cumulative pass per row, then a binary search per draw.
			-- Each draw used to re-read every weight and re-sum the row; it is O(log cols)
			-- now. Still one math.random() per sample, so seeded results are identical.
			local cum = table.create(cols)
			local run = 0
			for j = 1, cols do
				run += if batched then input:get({b, j}) else input:get({j})
				cum[j] = run
			end
			for _s = 1, numSamples do
				local r = uniform() * total
				local lo, hi = 1, cols
				while lo < hi do
					local mid = (lo + hi) // 2
					if cum[mid] > r then hi = mid else lo = mid + 1 end
				end
				if batched then out:set_({b, _s}, lo) else out:set_({_s}, lo) end
			end
		elseif numSamples >= 16 then
			-- Task 385: all draws come from ONE O(V) pass. Measured crossover at 32x1000:
			-- the per-draw rescan costs ~0.015 s per draw (0.22 s at 10, 1.55 s at 100), while
			-- this path is flat at ~0.23-0.33 s for every K (key pass 0.10 s + sort 0.12 s), so
			-- below 16 draws the old scan is still the cheaper one. Exponential keys
			-- (Efraimidis-Spirakis: key = -log(1-u)/w, keep the K smallest) give a
			-- no-replacement sample whose cost does not grow with numSamples, where the
			-- old rescan was O(numSamples * cols) (380 measured 1.55 s at 100 draws).
			local keys = table.create(cols)
			local positive = 0
			for j = 1, cols do
				local w = if batched then input:get({b, j}) else input:get({j})
				if w > 0 then
					positive += 1
					keys[j] = -math.log(1 - uniform()) / w
				else
					keys[j] = math.huge
				end
			end
			assert(
				positive >= numSamples,
				string.format(
					"multinomial: only %d non-zero weights, cannot draw %d without replacement",
					positive,
					numSamples
				)
			)
			local order = table.create(cols)
			for j = 1, cols do
				order[j] = j
			end
			table.sort(order, function(x, y)
				if keys[x] == keys[y] then
					return x < y
				end
				return keys[x] < keys[y]
			end)
			for _s = 1, numSamples do
				local pick = order[_s]
				if batched then out:set_({b, _s}, pick) else out:set_({_s}, pick) end
			end
		else
			local taken: {[number]: boolean} = {}
			for _s = 1, numSamples do
				assert(total > 0, "multinomial ran out of weight")
				local r = uniform() * total
				local acc = 0
				local pick
				for j = 1, cols do
					if not taken[j] then
						local w = if batched then input:get({b, j}) else input:get({j})
						acc += w
						if r < acc then pick = j; break end
					end
				end
				if pick == nil then
					-- Task 378: the scan can end without a hit when float rounding leaves `r`
					-- at or past the untaken total. The old `pick = cols` default then handed back
					-- an ALREADY TAKEN class, so a no-replacement draw could repeat a token.
					for j = cols, 1, -1 do
						if not taken[j] then
							pick = j
							break
						end
					end
				end
				assert(pick ~= nil, "multinomial: no class left to sample")
				taken[pick] = true
				local w = if batched then input:get({b, pick}) else input:get({pick})
				total -= w
				if batched then out:set_({b, _s}, pick) else out:set_({_s}, pick) end
			end
		end
	end
	return out
end

--////////////////////////////////////////////////////////////////////
-- SEQUENCE HELPERS
--////////////////////////////////////////////////////////////////////

function Functional.pad_sequence(
	sequences: {Tensor},
	batchFirst: boolean?,
	paddingValue: number?
): Tensor
	assert(#sequences >= 1, "pad_sequence needs at least one sequence")
	local value = paddingValue or 0
	local first = sequences[1]
	local maxLen = 0
	for _, s in ipairs(sequences) do
		assert(s.ndim == first.ndim, "pad_sequence rank mismatch")
		assert(s.dtype == first.dtype, "pad_sequence: mixed dtypes " .. tostring(first.dtype) .. " and " .. tostring(s.dtype) .. "; cast inputs to one dtype first")
		for d = 2, s.ndim do assert(s.shape[d] == first.shape[d], "pad_sequence trailing mismatch") end
		if s.shape[1] > maxLen then maxLen = s.shape[1] end
	end
	local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
	local StrideMod = require(script.Parent.Parent.Core.Tensor.Stride)
	local B = #sequences
	local outShape: {number}
	if batchFirst then
		outShape = {B, maxLen}
	else
		outShape = {maxLen, B}
	end
	for d = 2, first.ndim do table.insert(outShape, first.shape[d]) end
	local out = Tensor.new(outShape, {dtype = first.dtype})
	out:fill_(value)
	for s = 1, B do
		local seq = sequences[s]
		local sStrides = StrideMod.Contiguous(seq.shape)
		for li = 0, seq.numel - 1 do
			local rem = li
			local sc: {number} = table.create(seq.ndim, 0)
			for d = 1, seq.ndim do
				local c = math.floor(rem / sStrides[d])
				rem -= c * sStrides[d]
				sc[d] = c
			end
			local oc: {number} = table.create(#outShape, 1)
			if batchFirst then
				oc[1] = s
				oc[2] = sc[1] + 1
				for d = 3, #outShape do oc[d] = sc[d - 1] + 1 end
			else
				oc[1] = sc[1] + 1
				oc[2] = s
				for d = 3, #outShape do oc[d] = sc[d - 1] + 1 end
			end
			local sc1: {number} = table.create(seq.ndim, 1)
			for d = 1, seq.ndim do sc1[d] = sc[d] + 1 end
			out:set_(oc, seq:get(sc1))
		end
	end
	return out
end

function Functional.pack_padded_sequence(
	input: Tensor,
	lengths: Tensor,
	batchFirst: boolean?,
	enforceSorted: boolean?
): Tensor
	-- Returns packed data [total, ...] with batch sorted by length desc.
	-- (The stub signature carries no batch_sizes; see pad_packed_sequence.)
	assert(input.ndim >= 2, "pack_padded_sequence needs at least 2D input")
	local bf = if batchFirst == nil then false else batchFirst
	local T = if bf then input.shape[2] else input.shape[1]
	local B = if bf then input.shape[1] else input.shape[2]
	assert(lengths.numel == B, "pack_padded_sequence lengths mismatch")
	local lens: {number} = {}
	for b = 1, B do
		local lv = lengths:get({b})
		lens[b] = if typeof(lv) == "number" then lv else (lv :: Types.Int64Value).lo
	end
	local order: {number} = {}
	for b = 1, B do order[b] = b end
	if enforceSorted then
		for b = 2, B do assert(lens[b - 1] >= lens[b], "pack_padded_sequence expects sorted lengths") end
	else
		table.sort(order, function(x, y) return lens[x] > lens[y] end)
	end
	local total = 0
	for b = 1, B do total += lens[b] end
	local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
	local StrideMod = require(script.Parent.Parent.Core.Tensor.Stride)
	local packShape: {number} = {total}
	for d = 3, input.ndim do table.insert(packShape, input.shape[d]) end
	local out = Tensor.new(packShape, {dtype = input.dtype})
	local inStrides = StrideMod.Contiguous(input.shape)
	local row = 1
	for t = 1, T do
		for _, b in ipairs(order) do
			if lens[b] >= t then
			-- copy input[t,b,...] (or [b,t,...]) trailing slice into out[row,...]
			local trailing: {number} = {}
			for d = 3, input.ndim do table.insert(trailing, input.shape[d]) end
			local tStrides: {number} = {}
			local s = 1
			for d = #trailing, 1, -1 do tStrides[d] = s; s *= trailing[d] end
				local tNumel = 1
				for _, v in ipairs(trailing) do tNumel *= v end
				for li = 0, tNumel - 1 do
					local rem = li
					local tc: {number} = {}
					for d = 1, #trailing do
						local c = math.floor(rem / tStrides[d])
						rem -= c * tStrides[d]
						table.insert(tc, c + 1)
					end
					local ic: {number}
					local oc: {number} = {row}
					if bf then
						ic = {b, t}
					else
						ic = {t, b}
					end
					for _, c in ipairs(tc) do table.insert(ic, c); table.insert(oc, c) end
					out:set_(oc, input:get(ic))
				end
				row += 1
			end
		end
	end
	return out
end

function Functional.pad_packed_sequence(
	input: Tensor,
	batchFirst: boolean?,
	paddingValue: number?
): Tensor
	-- The stub signature carries no lengths/batch_sizes, so a true packed
	-- inverse is unrepresentable here; dense input passes through unchanged.
	return input
end

-- Task 800: extra functional surface (interpolation, grid_sample, norms, dropout,
-- pooling, embedding_bag, extra losses), merged before Flow wrapping.
do
    local _extraFns: { ExtraModule } = {
        require(script.Parent.FunctionalInterp) :: ExtraModule,
        require(script.Parent.FunctionalVisionMisc) :: ExtraModule,
        require(script.Parent.FunctionalLossExtra) :: ExtraModule,
    }
    local F: ExtraModule = Functional :: ExtraModule
    for _, mod in ipairs(_extraFns) do
        for name, fn in pairs(mod) do
            assert(F[name] == nil, "Functional: duplicate function '" .. tostring(name) .. "'")
            F[name] = fn
        end
    end
end

--////////////////////////////////////////////////////////////////////
-- FLOW INTEROP (Tensor <-> FlowTensor<T>)
--////////////////////////////////////////////////////////////////////
-- Every function above accepts flow tensors (returning FlowTensor<T>)
-- or plain tensors (behavior unchanged). Wrapping is idempotent.
require(script.Parent.Parent.Flow.Interop).WrapModule(Functional, require(script.Parent.Parent.Flow.FlowTensor))

--////////////////////////////////////////////////////////////////////
-- END
--////////////////////////////////////////////////////////////////////

return Functional