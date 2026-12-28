--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.NanoGPT
--
-- Minimal autoregressive transformer (Karpathy nanoGPT shape):
-- token + position embeddings, N causal GPTBlocks, final LayerNorm,
-- and a linear head whose weight is tied to the token embedding.
-- Token ids are 1-based numbers in any numeric dtype (Embedding
-- reads them via get()). forward returns {logits, loss}; loss is
-- present only when targets are supplied.
--////////////////////////////////////////////////////////////////////

-- Batch padding: set `model.ignore_index = <pad token id>` and cross-entropy
-- skips every target row equal to that id, so padded rows contribute exactly
-- zero loss and zero grad. Nil by default (every row counts).
--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.NanoGPT
--
-- Minimal autoregressive transformer (Karpathy nanoGPT shape):
-- token + position embeddings, N causal GPTBlocks, final LayerNorm,
-- and a linear head whose weight is tied to the token embedding.
-- Token ids are 1-based numbers in any numeric dtype (Embedding
-- reads them via get()). forward returns {logits, loss}; loss is
-- present only when targets are supplied.
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Parent.Parent.Modules.Module)
type Module = ModuleBase.Module
local Embedding = require(script.Parent.Parent.Parent.Modules.Embedding)
local Dropout = require(script.Parent.Parent.Parent.Modules.Dropout)
local LayerNorm = require(script.Parent.Parent.Parent.Modules.LayerNorm)
local Linear = require(script.Parent.Parent.Parent.Modules.Linear)
local Linear3d = require(script.Parent.Parent.Parent.Modules.Linear3d)
local GPTBlock = require(script.Parent.Parent.Parent.Modules.GPTBlock)
local Functional = require(script.Parent.Parent.Parent.NN.Functional)
local TensorMod = require(script.Parent.Parent.Parent.Core.Tensor.Tensor)
local Optimizers = require(script.Parent.Parent.Parent.NN.Optimizers)
local Metrics = require(script.Parent.Parent.Parent.NN.Metrics)
local Config = require(script.Parent.Parent.Parent.Core.Config.Config)
local Checkpoint = require(script.Parent.Parent.Parent.NN.Checkpoint)

local NanoGPT = {}
NanoGPT.__index = NanoGPT
setmetatable(NanoGPT, {__index = ModuleBase})

export type GPTOutput = {
    logits: Tensor,
    loss: Tensor?,
}
export type GenerateOptions = {
    temperature: number?,
    topK: number?,
    topP: number?,
    rng: (() -> number)?,
    stopId: number?,
    useCache: boolean?,
    rollingWindow: number?,
    cacheFingerprint: boolean?,
    padId: number?,
}
export type EvalBatch = { inputs: Tensor, targets: Tensor }
export type EvalIterator = () -> EvalBatch?
export type EvalLoader = EvalIterator | { batches: (self: EvalLoader) -> EvalIterator }
export type LearningRateSource = { get_lr: (self: LearningRateSource) -> number }
export type OptimizerLike = LearningRateSource & {
    zero_grad: (self: OptimizerLike) -> (),
    step: (self: OptimizerLike) -> (),
}
export type SchedulerLike = { step: (self: SchedulerLike) -> () }

export type NanoGPT = typeof(setmetatable({} :: {
    vocab_size: number,
    block_size: number,
    n_layer: number,
    n_head: number,
    n_embd: number,
    _blocks: { Module },
    wte: Module,
    wpe: Module,
    drop: Module,
    ln_f: Module,
    lm_head: Module,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
    ignore_index: number?,
    checkpoint_every: number,
},  NanoGPT)) & Module

export type KVCacheLayer = { k: Tensor, v: Tensor, len: number, maxLen: number }
export type KVCache = {
    len: number,
    layers: { KVCacheLayer },
    batch: number,
    model: NanoGPT,
    fingerprintBudget: number?,
    _fingerprintBudget: number?,
    fingerprint: number?,
}
export type KVCacheOptions = { fingerprint: boolean?, fingerprintPerTensor: number? }

function NanoGPT.new(vocab_size: number, block_size: number, n_layer: number, n_head: number, n_embd: number, dropout: number?, useBias: boolean?, checkpointEvery: number?, rng: (() -> number)?): NanoGPT
    assert(vocab_size >= 1 and vocab_size % 1 == 0, "NanoGPT vocab_size must be a positive integer")
    assert(block_size >= 1 and block_size % 1 == 0, "NanoGPT block_size must be a positive integer")
    assert(n_layer >= 1 and n_layer % 1 == 0, "NanoGPT n_layer must be a positive integer")
    assert(n_head >= 1 and n_head % 1 == 0, "NanoGPT n_head must be a positive integer")
    assert(n_embd >= 1 and n_embd % 1 == 0, "NanoGPT n_embd must be a positive integer")
    assert(n_embd % n_head == 0, "NanoGPT n_embd must split evenly across n_head")
    local p = dropout or 0.0
    assert(p >= 0 and p < 1, "NanoGPT dropout must be in [0, 1)")
    local bias = useBias
    if bias == nil then bias = false end
    local ckEvery = checkpointEvery
    if ckEvery == nil then ckEvery = 2 end
    assert(type(ckEvery) == "number" and ckEvery >= 0 and ckEvery == math.floor(ckEvery),
        "NanoGPT checkpointEvery must be a non-negative integer")
    -- Task 382: an optional rng builds this model from an independent stream (weights and dropout).
    rng = ModuleBase.ValidateRng(rng, "NanoGPT")
    local self: NanoGPT = setmetatable(ModuleBase.new("NanoGPT"), NanoGPT) :: NanoGPT
    ;self.vocab_size = vocab_size
    ;self.block_size = block_size
    ;self.n_layer = n_layer
    ;self.n_head = n_head
    ;self.n_embd = n_embd
    ;self.ignore_index = nil
    ;self.checkpoint_every = ckEvery
    self:register_module("wte", Embedding.new(vocab_size, n_embd, rng))
    self:register_module("wpe", Embedding.new(block_size, n_embd, rng))
    self:register_module("drop", Dropout.new(p, rng))
    ;self._blocks = {}
    for i = 1, n_layer do
        local b = GPTBlock.new(n_embd, n_head, 4 * n_embd, p, nil, rng)
        self:register_module("block" .. i, b)
        table.insert(self._blocks, b)
    end
    self:register_module("ln_f", LayerNorm.new({n_embd}))
    self:register_module("lm_head", Linear.new(n_embd, vocab_size, bias, rng))
    -- Weight tying: the output head shares the token embedding matrix.
    local wteMod: Module = self.wte
    local headMod: Module = self.lm_head
    local tied: Tensor = wteMod._parameters["weight"]
    headMod._parameters["weight"] = tied
    rawset(headMod, "weight", tied)
    return self
end

function NanoGPT:forward(idx: Tensor, targets: Tensor?, cache: KVCache?): GPTOutput
    if type(idx) ~= "table" or idx.shape == nil then
        error("NanoGPT: idx must be a Tensor, got " .. type(idx), 2)
    end
    if targets ~= nil and (type(targets) ~= "table" or targets.shape == nil) then
        error("NanoGPT: targets must be a Tensor, got " .. type(targets), 2)
    end
    assert(idx.ndim == 2, "NanoGPT needs 2D [B,T] idx, got ndim " .. tostring(idx.ndim))
    local B = idx.shape[1]
    local T = idx.shape[2]
    local base = if cache ~= nil then cache.len else 0
    assert(T >= 1 and base + T <= self.block_size, "NanoGPT sequence length exceeds block_size")
    local layerCaches = if cache ~= nil then cache.layers else nil
    local blockList = self._blocks
    if cache ~= nil then
        assert(
            cache.batch == nil or cache.batch == B,
            string.format('NanoGPT cache batch mismatch: cache was built for B=%s, input has B=%d', tostring(cache.batch), B)
        )
        assert(cache.model == nil or cache.model == self, 'NanoGPT cache belongs to a different model')
        -- Task 453: batch and model identity do not catch a cache built for a different
        -- architecture on the same model object. A manual layer insert left the new block
        -- with a nil cache and silently mixed old K/V (0.1779 max diff), and a wrong
        -- per-layer buffer shape was accepted silently (0.7066 max diff). Check the layer
        -- count, each layer's K/V shape and maxLen before touching any buffer.
        local nLayers = #layerCaches
        local nBlocks = #blockList
        if nLayers ~= nBlocks then
            error(string.format(
                'NanoGPT cache layer count mismatch: cache has %d layer(s), model has %d block(s); caches are per-build, rebuild after architecture changes',
                nLayers, nBlocks
            ), 0)
        end
        local BH = B * self.n_head
        local D = self.n_embd // self.n_head
        local BS = self.block_size
        for i = 1, nBlocks do
            local lc = layerCaches[i]
            if type(lc) ~= 'table' or type(lc.k) ~= 'table' or type(lc.v) ~= 'table'
                or type(lc.k.shape) ~= 'table' or type(lc.v.shape) ~= 'table' then
                error(string.format(
                    'NanoGPT cache layer %d is malformed; caches are per-build, rebuild after architecture changes',
                    i
                ), 0)
            end
            local ks = lc.k.shape
            if #ks ~= 3 or ks[1] ~= BH or ks[2] ~= BS or ks[3] ~= D then
                error(string.format(
                    'NanoGPT cache layer %d key shape mismatch: expected [%d, %d, %d], got [%s]; caches are per-build, rebuild after architecture changes',
                    i, BH, BS, D, table.concat(ks, ', ')
                ), 0)
            end
            local vs = lc.v.shape
            if #vs ~= 3 or vs[1] ~= BH or vs[2] ~= BS or vs[3] ~= D then
                error(string.format(
                    'NanoGPT cache layer %d value shape mismatch: expected [%d, %d, %d], got [%s]; caches are per-build, rebuild after architecture changes',
                    i, BH, BS, D, table.concat(vs, ', ')
                ), 0)
            end
            if lc.maxLen ~= BS then
                error(string.format(
                    'NanoGPT cache layer %d maxLen mismatch: expected %d, got %s; caches are per-build, rebuild after architecture changes',
                    i, BS, tostring(lc.maxLen)
                ), 0)
            end
        end
        if cache.fingerprint ~= nil then
            assert(
                math.abs(self:fingerprint(cache._fingerprintBudget or 8) - cache.fingerprint) <= 1e-9,
                'NanoGPT cache is stale: parameters or buffers changed since it was primed' 
            )
        end
    end
    if cache ~= nil then
        for i = 1, #layerCaches do layerCaches[i].len = base end
    end
    local wte: Module = self.wte
    local wpe: Module = self.wpe
    local drop: Module = self.drop
    local lnF: Module = self.ln_f
    local head: Module = self.lm_head
    local tok = wte:forward(idx)
    -- With a cache the new tokens sit at positions base+1..base+T, so the positional
    -- embedding index continues from the cached length instead of restarting at 1.
    local posIdx = TensorMod.new({T})
    for i = 1, T do posIdx:set_({i}, base + i) end
    local pos = wpe:forward(posIdx:unsqueeze(1))
    local x = drop:forward(tok:add(pos))
    local ckEvery = self.checkpoint_every or 0
    assert(type(ckEvery) == "number" and ckEvery >= 0 and ckEvery == math.floor(ckEvery),
        "NanoGPT checkpoint_every must be a non-negative integer")
    local useCp = ckEvery > 0 and cache == nil and Config.IsGradEnabled()
    for i, b in ipairs(blockList) do
        if useCp and i % ckEvery == 0 then
            x = Checkpoint.checkpoint(b, x)
        else
            x = (b :: Module):forward(x, layerCaches and layerCaches[i])
        end
    end
    if cache ~= nil then cache.len = base + T end
    x = lnF:forward(x)
    local logits = Linear3d.Apply(head, x)
    local out: GPTOutput = {logits = logits, loss = nil}
    if targets ~= nil then
        assert(targets.ndim == 2 and targets.shape[1] == B and targets.shape[2] == T, "NanoGPT targets must match idx shape")
        local V = self.vocab_size
        local ign = self.ignore_index
        local ceOpts = nil
        if ign ~= nil then
            ceOpts = {ignore_index = ign}
        end
        out.loss = Functional.cross_entropy(logits:reshape({B * T, V}), targets:reshape({B * T}), ceOpts)
    end
    return out
end

NanoGPT.__call = ModuleBase.__call

-- Task 187: evaluation path. Computes the model's mean CE loss under no-grad,
-- plus token accuracy and perplexity from NN.Metrics. `evaluate` reports one
-- batch; `eval_epoch` walks a DataLoader (or a batch-iterator function) and
-- aggregates loss/accuracy weighted by valid tokens, then prints one line.
local function computeEval(model: NanoGPT, idx: Tensor, targets: Tensor): { loss: number, accuracy: number, correct: number, weight: number }
    local B, T = idx.shape[1], idx.shape[2]
    local V = model.vocab_size
    local flatTargets = targets:reshape({ B * T })
    local ign = model.ignore_index
    local valid = B * T
    local rows: { number }? = nil
    if ign ~= nil then
        valid = 0
        rows = {}
        for i = 1, B * T do
            if flatTargets:get({ i }) ~= ign then
                valid += 1
                table.insert(rows :: { number }, i)
            end
        end
    end
    if valid == 0 then
        return { loss = 0, accuracy = 0, correct = 0, weight = 0 }
    end
    local out = Config.DoWithGrad(false, function()
        return model:forward(idx, targets)
    end)
    assert(out.loss ~= nil, 'NanoGPT evaluation needs targets')
    local loss = out.loss:item()
    local logits2d = out.logits:reshape({ B * T, V })
    local acc: number
    if rows == nil then
        acc = Metrics.accuracy(logits2d, flatTargets)
    else
        local idxT = TensorMod.new({ #(rows :: { number }) }, { dtype = Types.Enums.DType.Int64 })
        for k, row in ipairs(rows :: { number }) do idxT:set_({ k }, row) end
        local selLogits = logits2d:index_select(1, idxT)
        local selTargets = flatTargets:index_select(1, idxT)
        acc = Metrics.accuracy(selLogits, selTargets)
    end
    return { loss = loss, accuracy = acc, correct = acc * valid, weight = valid }
end

function NanoGPT:evaluate(idx: Tensor, targets: Tensor): { loss: number, accuracy: number, perplexity: number, report: string }
    assert(targets ~= nil, 'NanoGPT:evaluate needs targets')
    local wasTraining = self:is_training()
    self:eval()
    local ok, res = pcall(function()
        local st = computeEval(self, idx, targets)
        local perceptual = Metrics.perplexity(st.loss)
        local report = string.format('[NanoGPT] eval loss=%.6f accuracy=%.4f perplexity=%.6f', st.loss, st.accuracy, perceptual)
        return { loss = st.loss, accuracy = st.accuracy, perplexity = perceptual, report = report }
    end)
    self:train(wasTraining)
    if not ok then error(res) end
    print(res.report)
    return res
end

function NanoGPT:eval_epoch(loader: EvalLoader): { loss: number, accuracy: number, perplexity: number, batches: number, report: string }
    local iter: EvalIterator
    if type(loader) == 'function' then
        iter = loader :: EvalIterator
    else
        assert(type(loader) == 'table' and type(loader.batches) == 'function',
            'NanoGPT:eval_epoch needs a DataLoader or a batch-iterator function')
        iter = (loader :: { batches: (self: EvalLoader) -> EvalIterator }):batches()
    end
    local wasTraining = self:is_training()
    self:eval()
    local ok, res = pcall(function()
        local sumLoss, sumCorrect, sumWeight, batches = 0, 0, 0, 0
        while true do
            local batch = iter()
            if batch == nil then break end
            assert(type(batch) == 'table' and batch.inputs ~= nil and batch.targets ~= nil,
                'NanoGPT:eval_epoch batch needs inputs and targets')
            local st = computeEval(self, batch.inputs, batch.targets)
            if st.weight > 0 then
                sumLoss += st.loss * st.weight
                sumCorrect += st.correct
                sumWeight += st.weight
            end
            batches += 1
        end
        assert(sumWeight > 0, 'NanoGPT:eval_epoch found no non-ignored targets')
        local loss = sumLoss / sumWeight
        local perceptual = Metrics.perplexity(loss)
        local report = string.format('[NanoGPT] eval epoch batches=%d loss=%.6f accuracy=%.4f perplexity=%.6f', batches, loss, sumCorrect / sumWeight, perceptual)
        return {
            loss = loss,
            accuracy = sumCorrect / sumWeight,
            perplexity = perceptual,
            batches = batches,
            report = report,
        }
    end)
    self:train(wasTraining)
    if not ok then error(res) end
    print(res.report)
    return res
end

-- Task 182: first-class training helpers. `training_scheduler` builds a WarmupCosineLR
-- with warmup = 5% of total_steps (nearest integer, at least 1) and a cosine floor of
-- 10% of the peak lr captured from the optimizer. `train_step` does zero_grad -> forward
-- -> backward -> optimizer:step -> scheduler:step, so a training loop cannot forget to
-- advance the schedule.
function NanoGPT:training_scheduler(optimizer: LearningRateSource, totalSteps: number): SchedulerLike
    assert(
        type(optimizer) == 'table' and type(optimizer.get_lr) == 'function',
        'NanoGPT:training_scheduler needs an optimizer with get_lr'
    )
    assert(
        type(totalSteps) == 'number' and totalSteps >= 1 and totalSteps % 1 == 0,
        'NanoGPT:training_scheduler needs total_steps as a positive integer'
    )
    local warmup = math.max(1, math.floor(totalSteps * 0.05 + 0.5))
    if warmup > totalSteps then warmup = totalSteps end
    local base = optimizer:get_lr()
    return Optimizers.WarmupCosineLR(optimizer, {
        warmup_steps = warmup,
        total_steps = totalSteps,
        eta_min = base * 0.1,
    })
end

function NanoGPT:train_step(idx: Tensor, targets: Tensor, optimizer: OptimizerLike, scheduler: SchedulerLike): GPTOutput
    assert(
        type(optimizer) == 'table' and type(optimizer.zero_grad) == 'function' and type(optimizer.step) == 'function',
        'NanoGPT:train_step needs an optimizer with zero_grad and step'
    )
    assert(
        type(scheduler) == 'table' and type(scheduler.step) == 'function',
        'NanoGPT:train_step needs a scheduler with step (use training_scheduler or pass one); stepping it here keeps the lr schedule from being forgotten'
    )
    optimizer:zero_grad()
    local out = self:forward(idx, targets)
    assert(out.loss ~= nil, 'NanoGPT:train_step needs targets (forward returned no loss)')
    out.loss:backward()
    optimizer:step()
    scheduler:step()
    return out
end

-- Tasks 192/337: autoregressive sampling. The top-k filter uses
-- `topk(k, 2, true, false)` — sorted = false takes the heap partial-select (task 191,
-- 4.39x faster than a full sort at 32x1000/k=10), and an unsorted top-k is all a
-- threshold needs: the smallest of the k returned values is the cut.
--
-- Temperature is applied before the softmax because `multinomial` needs
-- non-negative weights with a positive row total.
--
-- Sampling does not need gradients: each step's logits are read once and thrown
-- away, and the growing sequence is always a fresh tensor.
local function generateImpl(
	self: NanoGPT,
	idx: Tensor, -- [B, T] 1-based token ids, like the rest of LewaTorch
	maxNew: number,
	opts: GenerateOptions?
): (Tensor, {number}?)
	local selfT = self
	local Functional = require(script.Parent.Parent.Parent.NN.Functional)
	assert(idx.ndim == 2, 'generate expects a [batch, seq] or [seq] token tensor')
	assert(idx.shape[2] >= 1, 'generate needs at least one prompt token')
	assert(maxNew >= 0 and maxNew % 1 == 0, 'generate maxNew must be a non-negative integer')
	local o = opts or {}
	-- Task 373: one place that names what is accepted. A typo like `topk = 4` used to
	-- be ignored silently, which changes the sampling distribution without a warning.
	if opts ~= nil then
		local allowed = { temperature = true, topK = true, topP = true, rng = true, stopId = true, useCache = true, rollingWindow = true, cacheFingerprint = true, padId = true }
		for k in pairs(opts) do
			assert(
				allowed[k] == true,
				string.format("generate: unknown option '%s' (allowed: temperature, topK, topP, rng, stopId, useCache, rollingWindow, cacheFingerprint, padId)", tostring(k))
			)
		end
	end
	local temperature = o.temperature or 1
	assert(temperature > 0, 'generate temperature must be > 0')
	local rng = o.rng
	if rng ~= nil then
		assert(type(rng) == 'function', 'generate rng must be a function returning a number in [0,1)')
	end
	local stopId = o.stopId
	if stopId ~= nil then
		assert(stopId >= 1 and stopId % 1 == 0, 'generate stopId must be a positive token id')
	end
	-- Task 375: padId marks unused prompt cells on a ragged batch. Leading and trailing
	-- padId values in a row are stripped, the remaining real tokens start at position 1,
	-- and pads never enter the model or the stop logic.
	local padId = o.padId
	if padId ~= nil then
		assert(type(padId) == 'number' and padId % 1 == 0, 'generate padId must be an integer')
	end
	-- Task 362: nucleus (top-p) sampling. Opt-in, because it needs a full sort of the row
	-- rather than the O(B*topK) path below; with topK also set, the nucleus is chosen
	-- inside the top-k candidates, matching torch's combined top-k/top-p behavior.
	local topP = o.topP
	if topP ~= nil then
		assert(
			type(topP) == 'number' and topP > 0 and topP <= 1,
			string.format('generate topP must be in (0, 1], got %s', tostring(topP))
		)
	end
	local lengths: {number}? = if stopId ~= nil or padId ~= nil then {} else nil
	local finished: {boolean}? = if stopId ~= nil then {} else nil
	local V = selfT.vocab_size
	local blockSize = selfT.block_size
	assert(type(V) == 'number' and type(blockSize) == 'number', 'generate needs a built model (vocab_size/block_size)')
	local topK = o.topK
	if topK ~= nil then
		assert(topK >= 1 and topK % 1 == 0, 'generate topK must be a positive integer')
		topK = math.min(topK, V)
	end
	local B = idx.shape[1]
	-- Task 371: one preallocated [B, prefix + maxNew] token buffer written in place.
	-- Each step rewrites only its new token instead of allocating a fresh [B, T+1]
	-- and copying the whole history (task 364's copy); forward reads narrow views of
	-- the filled prefix. The result is narrowed to the tokens actually produced.
	-- Task 375: with padId, each row's leading/trailing padId tokens are stripped and
	-- the real prompt is copied to start at position 1, so a ragged padded batch sees
	-- the same positions as each row generated alone.
	local rawPrefix = idx.shape[2]
	local rowStart: {number}? = nil
	local rowLens: {number}? = nil
	local prefix = rawPrefix
	local uneven = false
	if padId ~= nil then
		rowStart = table.create(B, 1)
		rowLens = table.create(B, 0)
		prefix = 0
		for b = 1, B do
			local first, last = 1, rawPrefix
			while first <= rawPrefix and idx:get({ b, first }) == padId do first += 1 end
			while last >= first and idx:get({ b, last }) == padId do last -= 1 end
			local L = last - first + 1
			assert(L >= 1, string.format('generate padId: row %d has no real prompt token', b))
			rowStart[b] = first
			rowLens[b] = L
			if L > prefix then prefix = L end
		end
		for b = 2, B do
			if rowLens[b] ~= rowLens[1] then uneven = true end
		end
	end
	local capacity = prefix + maxNew
	local buf = TensorMod.new({ B, capacity }, { dtype = idx.dtype })
	local rowFirst: {number}? = nil
	if padId == nil then
		for b = 1, B do
			for t = 1, prefix do buf:set_({ b, t }, idx:get({ b, t })) end
		end
	else
		rowFirst = table.create(B, 0)
		for b = 1, B do
			local start = rowStart[b]
			local L = rowLens[b]
			local firstTok = idx:get({ b, start })
			rowFirst[b] = firstTok
			for t = 1, L do buf:set_({ b, t }, idx:get({ b, start + t - 1 })) end
			-- Filler cells after a short row's real tokens are never read at that row's
			-- own logits column (causal attention ignores later columns), but the batch
			-- forward still embeds them, so keep a valid in-vocab token there.
			for t = L + 1, capacity do buf:set_({ b, t }, firstTok) end
		end
	end
	local rowCur: {number}? = nil
	if uneven then
		rowCur = table.create(B, 0)
		for b = 1, B do rowCur[b] = rowLens[b] end
	end
	local seqLen = prefix
	-- Task 363: opt-in cache. Priming with everything but the last prompt token means
	-- each iteration feeds exactly one token, at positions that continue from cache.len.
	-- Once the window is full there is nothing left to reuse, so the loop drops back to
	-- the full-recompute path (which also crops), keeping the result identical.
	local useCache = o.useCache
	if useCache ~= nil then
		assert(type(useCache) == 'boolean', 'generate useCache must be a boolean')
	end
	-- Task 449: approximate rolling window. Re-priming restarts positions at 1, so the
	-- retained K/V carry different position embeddings than a true sliding window;
	-- the output therefore differs from plain generation and this is opt-in only.
	local rollingWindow = o.rollingWindow
	if rollingWindow ~= nil then
		assert(
			rollingWindow >= 1 and rollingWindow % 1 == 0 and rollingWindow <= blockSize - 1,
			string.format('generate rollingWindow must be an integer in [1, block_size - 1], got %s', tostring(rollingWindow))
		)
		assert(useCache == true, 'generate rollingWindow requires useCache = true')
	end
	local cache: KVCache? = nil
	-- Task 443: maxNew = 0 returns the prompt immediately, so priming a cache here was a
	-- whole wasted prompt pass (0.485 s at 128 tokens against 0.001 s without it).
	if useCache == true and maxNew > 0 then
		assert(not uneven, 'generate padId with useCache needs equal true prompt lengths across rows')
		assert(prefix <= blockSize, 'generate useCache needs a prompt within block_size')
		-- Task 470: buy the freshness guard for a generation run. Measured at ~1 ms per step on a
		-- 3696-value model, so it is opt-in; a bulk weight change then raises instead of drifting.
		if o.cacheFingerprint == true then
			cache = self:newKVCache(B, nil, { fingerprint = true })
		else
			cache = self:newKVCache(B)
		end
		if prefix > 1 then
			self:forward(buf:narrow(2, 1, prefix - 1), nil, cache)
		end
	end
	-- Task 375: ragged batches need a per-row logits column and, past block_size, a
	-- per-row cropped window. These buffers are allocated once when the batch is uneven.
	local raggedVis: Tensor? = nil
	local raggedLast: Tensor? = nil
	local rowCol: {number}? = nil
	if uneven and maxNew > 0 then
		raggedLast = TensorMod.new({ B, V })
		rowCol = table.create(B, 0)
		if prefix + maxNew > blockSize then
			raggedVis = TensorMod.new({ B, blockSize }, { dtype = idx.dtype })
			for b = 1, B do
				for t = 1, blockSize do raggedVis:set_({ b, t }, rowFirst[b]) end
			end
		end
	end
	for step = 1, maxNew do
		local T = seqLen
		local seq = buf:narrow(2, 1, T)
		local visible = seq
		local Tf = T
		local stepCache = nil
		if cache ~= nil then
			if cache.len < blockSize then
				stepCache = cache
				visible = seq:narrow(2, T, 1)
				Tf = 1
			elseif rollingWindow ~= nil then
				-- keep = block_size - rollingWindow tokens re-primed, so rollingWindow more fit
				-- before the window is full again.
				local keep = blockSize - rollingWindow
				self:resetKVCache(cache)
				self:forward(seq:narrow(2, T - keep, keep), nil, cache)
				stepCache = cache
				visible = seq:narrow(2, T, 1)
				Tf = 1
			else
				cache = nil
			end
		end
		local maxCur = T
		if uneven then
			-- Every row advances one column per step, so the longest row is prefix + step - 1.
			maxCur = prefix + step - 1
			if maxCur > blockSize then
				local vis = raggedVis :: Tensor
				for b = 1, B do
					local L = rowCur[b]
					local take = if L > blockSize then blockSize else L
					local start = L - take + 1
					for t = 1, take do vis:set_({ b, t }, buf:get({ b, start + t - 1 })) end
					rowCol[b] = take
				end
				visible = vis
				Tf = blockSize
			else
				visible = buf:narrow(2, 1, maxCur)
				for b = 1, B do rowCol[b] = rowCur[b] end
				Tf = maxCur
			end
		elseif stepCache == nil and T > blockSize then
			visible = buf:narrow(2, T - blockSize + 1, blockSize)
			Tf = blockSize
		end
		local out = self:forward(visible, nil, stepCache)
		local logits = out.logits
		local last
		if uneven then
			local gather = raggedLast :: Tensor
			for b = 1, B do
				gather:narrow(1, b, 1):copy_(logits:select(2, rowCol[b]):narrow(1, b, 1))
			end
			last = gather
		else
			last = logits:select(2, Tf) -- [B, V] view of the final position
		end
		local tok
		if topP ~= nil then
			local kmax = topK or V
			local sampler = rng or math.random
			tok = TensorMod.new({ B, 1 }, { dtype = idx.dtype })
			for b = 1, B do
				local vals = {}
				local order = {}
				for v = 1, V do
					vals[v] = last:get({ b, v })
					order[v] = v
				end
				table.sort(order, function(x, y)
					return vals[x] > vals[y]
				end)
				local rowMax = vals[order[1]] / temperature
				local exps = {}
				local total = 0
				for r = 1, kmax do
					local e = math.exp(vals[order[r]] / temperature - rowMax)
					exps[r] = e
					total += e
				end
				assert(total > 0, 'generate: softmax row total is 0')
				-- smallest prefix whose mass reaches topP (always at least one token)
				local cum = 0
				local keep = kmax
				for r = 1, kmax do
					cum += exps[r] / total
					if cum >= topP then
						keep = r
						break
					end
				end
				local keptTotal = 0
				for r = 1, keep do
					keptTotal += exps[r]
				end
				local u = sampler() * keptTotal
				local acc = 0
				local chosen = order[keep]
				for r = 1, keep do
					acc += exps[r]
					if u <= acc then
						chosen = order[r]
						break
					end
				end
				tok:set_({ b, 1 }, chosen)
			end
		elseif topK ~= nil and topK < V then
			-- Sample INSIDE the top-k set, not across the whole vocab. The k candidates
			-- are all that can be drawn, so a [B, k] softmax is the whole distribution:
			-- this makes the step O(B*k) instead of the O(B*V) mask-then-draw loop,
			-- which measured 0.37 s/step at 32x1000 versus 0.01 s here.
			local topVals, topIdx = last:topk(topK, 2, true, false)
			local kp = TensorMod.new({ B, topK })
			for b = 1, B do
				local rowMax = -math.huge
				for j = 1, topK do
					local z = topVals:get({ b, j }) / temperature
					if z > rowMax then rowMax = z end
				end
				local total = 0
				for j = 1, topK do
					local e = math.exp(topVals:get({ b, j }) / temperature - rowMax)
					kp:set_({ b, j }, e)
					total += e
				end
				assert(total > 0, 'generate: softmax row total is 0')
				for j = 1, topK do kp:set_({ b, j }, kp:get({ b, j }) / total) end
			end
			local pick = Functional.multinomial(kp, 1, true, rng) -- 1..k, one per row
			tok = TensorMod.new({ B, 1 }) -- [B, 1] to match multinomial's shape
			for b = 1, B do
				tok:set_({ b, 1 }, topIdx:get({ b, pick:get({ b, 1 }) }))
			end
		else
			-- No top-k: softmax the whole row. This path is O(B*V) by nature; prefer topK.
			local probs = TensorMod.new({ B, V })
			for b = 1, B do
				local rowMax = -math.huge
				for v = 1, V do
					local z = last:get({ b, v }) / temperature
					if z > rowMax then rowMax = z end
				end
				local total = 0
				for v = 1, V do
					local e = math.exp(last:get({ b, v }) / temperature - rowMax)
					probs:set_({ b, v }, e)
					total += e
				end
				assert(total > 0, 'generate: softmax row total is 0')
				for v = 1, V do probs:set_({ b, v }, probs:get({ b, v }) / total) end
			end
			tok = Functional.multinomial(probs, 1, true, rng)
		end
		if stopId ~= nil then
			local allDone = true
			for b = 1, B do
				if finished[b] then
					tok:set_({ b, 1 }, stopId)
				else
					allDone = false
					if tok:get({ b, 1 }) == stopId then
						finished[b] = true
						lengths[b] = (if uneven then rowCur[b] else T) + 1
					end
				end
			end
			if allDone then
				break
			end
		end
		if uneven then
			for b = 1, B do
				rowCur[b] += 1
				buf:set_({ b, rowCur[b] }, tok:get({ b, 1 }))
			end
			seqLen = maxCur + 1
		else
			for b = 1, B do
				buf:set_({ b, T + 1 }, tok:get({ b, 1 }))
			end
			seqLen = T + 1
		end
	end
	local finalWidth = seqLen
	if uneven then
		finalWidth = 0
		for b = 1, B do
			lengths[b] = lengths[b] or rowCur[b]
			if lengths[b] > finalWidth then finalWidth = lengths[b] end
		end
	end
	local finalSeq = buf:narrow(2, 1, finalWidth):contiguous()
	if uneven then
		-- Pad the tail of each shorter row with padId; pads never enter the model
		-- and are outside the row's true length.
		for b = 1, B do
			for t = rowCur[b] + 1, finalWidth do
				finalSeq:set_({ b, t }, padId)
			end
		end
	end
	if lengths ~= nil then
		for b = 1, B do
			lengths[b] = lengths[b] or finalWidth
		end
		return finalSeq, lengths
	end
	return finalSeq
end

-- Task 454: capture every module's _training flag so a model with mixed child modes
-- (for example one block left in eval) comes out of generate exactly as it went in.
local function captureTrainingModes(root: Module): { [Module]: boolean }
	local modes: { [Module]: boolean } = {}
	local function walk(m: Module): ()
		if modes[m] ~= nil then return end
		modes[m] = m:is_training()
		local children = m._modules
		if children ~= nil then
			for _, child in pairs(children) do walk(child) end
		end
	end
	walk(root)
	return modes
end

local function restoreTrainingModes(modes: { [Module]: boolean })
	for m, flag in pairs(modes) do
		m._training = flag
	end
end

-- Tasks 454 and 370: the public generate wrapper. Task 454 puts the model in eval mode
-- for the whole generation run (dropout > 0 in the default training mode made two
-- identical calls draw different masks, so tokens were not reproducible) and always
-- restores the exact previous mode state, even when generation raises. Task 370 accepts
-- a 1-D [T] prompt and returns a 1-D [T + maxNew] sequence (with padId, the stripped true
-- length + maxNew; with stopId or padId, still seq + lengths).
function NanoGPT:generate(
	idx: Tensor,
	maxNew: number,
	opts: GenerateOptions?
): (Tensor, {number}?)
	assert(idx.ndim == 1 or idx.ndim == 2, 'generate expects a [batch, seq] or [seq] token tensor')
	local squeezeOut = idx.ndim == 1
	local input = if squeezeOut then idx:unsqueeze(1) else idx
	local modes = captureTrainingModes(self)
	self:eval()
	local results = table.pack(pcall(generateImpl, self, input, maxNew, opts))
	restoreTrainingModes(modes)
	if not results[1] then
		error(results[2], 0)
	end
	if squeezeOut then
		local seq = results[2]:squeeze(1)
		if results.n >= 3 then
			return seq, results[3]
		end
		return seq
	end
	return table.unpack(results, 2, results.n)
end

-- Task 463: a bounded sample of every parameter and buffer, used to notice a stale cache.
-- This is a heuristic guard, not an exact version: it samples at most `perTensor` elements
-- per tensor (default 8), which measured 1.05 ms on a 3696-value model.
function NanoGPT:fingerprint(perTensor: number?): number
	local budget = perTensor or 8
	local total = 0
	local count = 0
	for _, tensor in pairs(self:state_dict()) do
		local size = tensor.numel
		if size > 0 then
			local stride = math.max(1, math.floor(size / budget))
			local flat = tensor:reshape({ size })
			local i = 1
			while i <= size do
				total += flat:get({ i })
				count += 1
				i += stride
			end
		end
	end
	return total + count * 1e-9
end

-- Task 363: build a reusable K/V cache for this model. One entry per block, each with
-- preallocated [B*H, block_size, head_dim] key/value buffers; `len` is the number of
-- positions cached so far and is copied into the layers on entry to forward.
function NanoGPT:newKVCache(batch: number?, maxBytes: number?, opts: KVCacheOptions?): KVCache
	local selfT = self
	local B = batch or 1
	assert(B >= 1 and B % 1 == 0, 'newKVCache batch must be a positive integer')
	local H = selfT.n_head
	local D = selfT.n_embd // H
	-- Task 453: allocate one cache layer per live block (not the construction-time
	-- n_layer field), so a rebuilt cache after a manual layer insert matches forward.
	local nBlocks = #selfT._blocks
	assert(nBlocks >= 1, 'newKVCache needs at least one block')
-- Task 450: allocation is eager and 2*B*n_embd*block*n_layer floats can be gigabytes.
	-- Refuse an oversized request before touching memory; maxBytes overrides the 1 GiB default.
	local bytes = 2 * B * selfT.n_embd * selfT.block_size * nBlocks * 4
	local limit = maxBytes or (1024 * 1024 * 1024)
	assert(
		bytes <= limit,
		string.format('newKVCache would need %.1f MB, over the %d MB limit; pass maxBytes to override', bytes / 1048576, limit / 1048576)
	)
	-- Task 446/448: remember what this cache was built for, so forward can name a
	-- mismatched cache instead of failing inside a copy.
	local cache: KVCache = { len = 0, layers = {}, batch = B, model = self }
	-- Task 463: an optional cheap freshness stamp. A bounded sample of the parameters and
	-- buffers costs 1.05 ms at a 3696-value model (34% of a 3.07 ms cached step), so it is
	-- opt-in rather than always on: newKVCache(B, nil, { fingerprint = true }).
	if opts ~= nil and opts.fingerprint == true then
		-- Task 473: the sampling budget is exposed, because the sweep showed the trade:
		-- 8 -> 0.575 ms / 23 of 100 single edits, 128 -> 4.0 ms / 83, 512 -> 7.4 ms / 97.
		cache.fingerprintBudget = opts.fingerprintPerTensor or 8
		-- Task 481: private copy. A caller (or a deserialised cache) can set the public field; the
		-- check must keep using the budget that produced the stamp, or it raises stale on a clean model.
		cache._fingerprintBudget = cache.fingerprintBudget
		cache.fingerprint = self:fingerprint(cache.fingerprintBudget)
	end
	for i = 1, nBlocks do
		cache.layers[i] = {
			k = TensorMod.new({ B * H, selfT.block_size, D }),
			v = TensorMod.new({ B * H, selfT.block_size, D }),
			len = 0,
			maxLen = selfT.block_size,
		}
	end
	return cache
end
-- Task 435: put a cache back to empty so it can be reused for a new sequence. The
-- buffers stay allocated; only the lengths reset, which is what forward reads.
function NanoGPT:resetKVCache(cache: KVCache): KVCache
	assert(type(cache) == 'table' and cache.layers ~= nil, 'resetKVCache expects a cache from newKVCache')
	cache.len = 0
	for i = 1, #cache.layers do
		cache.layers[i].len = 0
	end
	return cache
end

-- Greedy convenience wrapper: topK = 1 makes the sampler exact argmax.
function NanoGPT:greedyTokens(idx: Tensor, maxNew: number): Tensor
	return self:generate(idx, maxNew, { temperature = 1, topK = 1 })
end
return NanoGPT
