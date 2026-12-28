--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.Metrics  classification / regression metrics
--
-- Predictions are LOGITS [N, C] (or bare 1-based class indices [N]) and
-- targets are 1-based class indices [N], matching nll_loss / cross_entropy.
-- Everything returns plain Lua numbers or tables, never tensors that need
-- grad, so metrics can be computed inside a training loop freely.
--////////////////////////////////////////////////////////////////////
-- Argmax tie-break: on equal logits the LOWEST class index wins, because LewaTorch's
-- argmax keeps the first maximum (verified: (1,1,0) -> 1, (0,2,2) -> 2). Accuracy,
-- top-k and the confusion matrix are therefore deterministic on ties.
-- Empty batches return 0 (never NaN) from every scalar metric.
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor

local Metrics = {}

local ConfigMod = require(script.Parent.Parent.Core.Config.Config)
local Store = require(script.Parent.Parent.Kernels.Store)
-- Task 188: metric bodies only read tensors and never need a graph. Running them with grad
-- disabled means a requires_grad input gets no `_op`/`_backward` nodes from argmax, topk, max,
-- sub, pow, mean or abs; outputs like mean_squared_error stay plain tensors and callers cannot
-- accidentally hold a graph alive through a metric.
local function noGrad<T...>(fn: () -> T...): T...
	return ConfigMod.DoWithGrad(false, fn)
end

-- Empty-batch guard: metrics on an empty batch return 0, never NaN.
local function emptyScalar(): Tensor
	local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
	local t = TensorMod.new({ 1 })
	t:zero_()
	return t
end

local function classIndices(pred: Tensor, target: Tensor): Tensor
	assert(target.ndim == 1, "metrics: target must be 1-D class indices")
	if pred.ndim == 1 then
		assert(pred.shape[1] == target.shape[1], "metrics: prediction/target length mismatch")
		return pred
	end
	assert(pred.ndim == 2, "metrics: predictions must be [N, C] logits or [N] indices")
	assert(pred.shape[1] == target.shape[1], "metrics: prediction/target length mismatch")
	return pred:argmax(2)
end

-- Perplexity from a mean cross-entropy (natural log). The inverse of a
-- uniform distribution over `exp(meanCE)` classes, so perplexity(ln 8) == 8.
function Metrics.perplexity(meanCE: number): number
	assert(meanCE == meanCE, "perplexity: NaN input")
	return math.exp(meanCE)
end

-- Fraction of rows whose argmax equals the target class.
function Metrics.accuracy(pred: Tensor, target: Tensor): number
	return noGrad(function()
		local idx = classIndices(pred, target)
		local n = target.shape[1]
		if n == 0 then return 0 end
		local hit = 0
		for r = 1, n do
			if idx:get({ r }) == target:get({ r }) then hit += 1 end
		end
		return hit / n
	end)
end

-- Fraction of rows whose target is within the top-k logits of that row.
function Metrics.topk_accuracy(pred: Tensor, target: Tensor, k: number?): number
	return noGrad(function()
		local kk = k or 5
		assert(pred.ndim == 2, "topk_accuracy needs [N, C] logits")
		assert(target.ndim == 1 and target.shape[1] == pred.shape[1], "topk_accuracy: target mismatch")
		local n, C = pred.shape[1], pred.shape[2]
		assert(kk >= 1 and kk <= C, "topk_accuracy needs 1 <= k <= numClasses")
		if n == 0 then return 0 end
		-- Task 153: read the row once through Tensor.topk instead of sorting in Lua.
		local _, idx = pred:topk(kk, 2, true)
		local hit = 0
		for r = 1, n do
			local t = target:get({ r })
			for j = 1, kk do
				if idx:get({ r, j }) == t then
					hit += 1
					break
				end
			end
		end
		return hit / n
	end)
end
-- Fraction of elements where (pred > threshold) matches (target > 0.5).
function Metrics.binary_accuracy(pred: Tensor, target: Tensor, threshold: number?): number
	return noGrad(function()
		local thr = threshold or 0.5
		assert(pred.numel == target.numel, "binary_accuracy: shape mismatch")
		local n = pred.numel
		if n == 0 then return 0 end
		local hit = 0
		local pf, tf = pred:flatten(), target:flatten()
		for i = 1, n do
			if (pf:get({ i }) > thr) == (tf:get({ i }) > 0.5) then hit += 1 end
		end
		return hit / n
	end)
end

-- [numClasses, numClasses] matrix, rows = true class, columns = predicted.
function Metrics.confusion_matrix(pred: Tensor, target: Tensor, numClasses: number?): Tensor
	return noGrad(function()
		local idx = classIndices(pred, target)
		local n = target.shape[1]
		local C = numClasses or (idx:max():item())
		assert(C >= 1, "confusion_matrix needs numClasses >= 1")
		local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
		local m = TensorMod.new({ C, C })
		m:zero_()
		for r = 1, n do
			local t = target:get({ r })
			local p = idx:get({ r })
			assert(t >= 1 and t <= C and p >= 1 and p <= C, "confusion_matrix: class out of range")
			m:set_({ t, p }, m:get({ t, p }) + 1)
		end
		return m
	end)
end

-- Per-class precision / recall / f1 from the confusion matrix.
function Metrics.precision_recall_f1(pred: Tensor, target: Tensor, numClasses: number?): { precision: { number }, recall: { number }, f1: { number } }
	return noGrad(function()
		local m = Metrics.confusion_matrix(pred, target, numClasses)
		local C = m.shape[1]
		local precision, recall, f1 = table.create(C), table.create(C), table.create(C)
		for c = 1, C do
			local tp, fp, fn = m:get({ c, c }), 0, 0
			for j = 1, C do
				if j ~= c then
					fp += m:get({ j, c })
					fn += m:get({ c, j })
				end
			end
			local p = if tp + fp > 0 then tp / (tp + fp) else 0
			local r = if tp + fn > 0 then tp / (tp + fn) else 0
			precision[c] = p
			recall[c] = r
			f1[c] = if p + r > 0 then 2 * p * r / (p + r) else 0
		end
		return { precision = precision, recall = recall, f1 = f1 }
	end)
end

-- Elementwise regression errors; returned as 0-d-ish [1] tensors so they can
-- be logged or summed with other losses.
function Metrics.mean_squared_error(pred: Tensor, target: Tensor): Tensor
	return noGrad(function()
		assert(pred.numel == target.numel, "mean_squared_error: shape mismatch")
		if pred.numel == 0 then return emptyScalar() end
		return pred:sub(target):pow(2):mean()
	end)
end
function Metrics.mean_absolute_error(pred: Tensor, target: Tensor): Tensor
	return noGrad(function()
		assert(pred.numel == target.numel, "mean_absolute_error: shape mismatch")
		if pred.numel == 0 then return emptyScalar() end
		return pred:sub(target):abs():mean()
	end)
end

-- Task 156: diagnostic histogram over a tensor's values, in the Metrics table so
-- it is reachable as both `NN.Metrics.histogram` and `Diagnostics.Metrics.histogram`.
--
-- Boundary rule: with w = (max-min)/bins, bin i covers [min+i*w, min+(i+1)*w), EXCEPT
-- the last bin which is closed at the top: [min+(bins-1)*w, max]. An exact interior
-- edge therefore falls in the bin it starts, not the one it ends.
-- Values outside [min, max] are clamped into the first/last bin, so the counts always
-- sum to numel. (PyTorch's histogram drops out-of-range values instead; the sum
-- identity is the useful invariant for a diagnostic and dropping would be silent.)
function Metrics.histogram(values: Tensor, bins: number?, minValue: number?, maxValue: number?): Tensor
	return noGrad(function()
		local b = bins or 10
		assert(b >= 1 and b % 1 == 0, "histogram needs a positive integer bin count")
		local n = values.numel
		local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
		local counts = TensorMod.new({ b })
		counts:zero_()
		if n == 0 then return counts end
		-- Task 202: one span read instead of n per-element Tensor:get calls (non-contiguous inputs
		-- are copied to contiguous by Store.readFlatInto first, matching flatten() order).
		local flat = table.create(n)
		Store.readFlatInto(values, flat)
		local lo, hi = minValue, maxValue
		if lo == nil or hi == nil then
			local mn, mx = math.huge, -math.huge
			for i = 1, n do
				local v = flat[i]
				if v < mn then mn = v end
				if v > mx then mx = v end
			end
			lo = lo or mn
			hi = hi or mx
		end
		assert(lo <= hi, "histogram needs min <= max")
		local width = (hi - lo) / b
		local tally = table.create(b, 0)
		for i = 1, n do
			local v = flat[i]
			local idx
			if width == 0 then
				idx = 1
			else
				idx = math.floor((v - lo) / width) + 1
				if idx < 1 then idx = 1 end
				if idx > b then idx = b end
			end
			tally[idx] += 1
		end
		for i = 1, b do counts:set_({ i }, tally[i]) end
		return counts
	end)
end

-- Task 203: distribution summaries for Diagnostics. `quantiles` uses the
-- nearest-rank order statistic (no interpolation): sorted ascending, rank =
-- ceil(p * n) clamped to 1..n. For values 1..100: p=0.5 -> rank 50 -> 50 and
-- p=0.9 -> rank 90 -> 90. `sparsity` is the fraction of values exactly == 0.
function Metrics.quantiles(values: Tensor, ps: number | {number}): number | {number}
	return noGrad(function()
		local n = values.numel
		assert(n > 0, "quantiles needs at least one value")
		local flat = table.create(n)
		Store.readFlatInto(values, flat)
		table.sort(flat)
		local function one(p: number): number
			assert(type(p) == "number" and p >= 0 and p <= 1, "quantiles: p must be in [0, 1]")
			local rank = math.ceil(p * n)
			if rank < 1 then rank = 1 end
			if rank > n then rank = n end
			return flat[rank :: number]
		end
		if type(ps) == "number" then return one(ps) end
		assert(type(ps) == "table", "quantiles: ps must be a number or a table of probabilities")
		local psList = ps :: {number}
		local out = table.create(#psList)
		for i = 1, #psList do out[i] = one(psList[i]) end
		return out
	end)
end

function Metrics.sparsity(values: Tensor): number
	return noGrad(function()
		local n = values.numel
		if n == 0 then return 0 end
		local flat = table.create(n)
		Store.readFlatInto(values, flat)
		local zeros = 0
		for i = 1, n do
			if flat[i] == 0 then zeros += 1 end
		end
		return zeros / n
	end)
end
return Metrics
