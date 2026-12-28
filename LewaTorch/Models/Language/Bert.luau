--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.Language.Bert
--
-- Minimal bidirectional encoder (BERT shape): token + position
-- embeddings, TransformerEncoderLayer blocks, final LayerNorm, and
-- a masked-LM head tied to the token embedding. Unlike NanoGPT the
-- attention is NOT causal. forward returns {logits, loss}; loss is
-- present only when targets are supplied (full-sequence CE).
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
local TransformerEncoderLayer = require(script.Parent.Parent.Parent.Modules.TransformerEncoderLayer)
local Functional = require(script.Parent.Parent.Parent.NN.Functional)
local TensorMod = require(script.Parent.Parent.Parent.Core.Tensor.Tensor)
local Metrics = require(script.Parent.Parent.Parent.NN.Metrics)
local Config = require(script.Parent.Parent.Parent.Core.Config.Config)

local Bert = {}
Bert.__index = Bert
setmetatable(Bert, {__index = ModuleBase})

export type BertOutput = {
    logits: Tensor,
    loss: Tensor?,
}
export type BertEvalBatch = { inputs: Tensor, targets: Tensor }
export type BertBatchIterator = () -> BertEvalBatch?
export type BertEvalLoader = BertBatchIterator | { batches: (self: BertEvalLoader) -> BertBatchIterator }

export type Bert = typeof(setmetatable({} :: {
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
    mlm_head: Module,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, Bert)) & Module

function Bert.new(vocab_size: number, block_size: number, n_layer: number, n_head: number, n_embd: number, dropout: number?, useBias: boolean?): Bert
    assert(vocab_size >= 1 and vocab_size % 1 == 0, "Bert vocab_size must be a positive integer")
    assert(block_size >= 1 and block_size % 1 == 0, "Bert block_size must be a positive integer")
    assert(n_layer >= 1 and n_layer % 1 == 0, "Bert n_layer must be a positive integer")
    assert(n_head >= 1 and n_head % 1 == 0, "Bert n_head must be a positive integer")
    assert(n_embd >= 1 and n_embd % 1 == 0, "Bert n_embd must be a positive integer")
    assert(n_embd % n_head == 0, "Bert n_embd must split evenly across n_head")
    local p = dropout or 0.0
    assert(p >= 0 and p < 1, "Bert dropout must be in [0, 1)")
    local bias = useBias
    if bias == nil then bias = false end
    local self: Bert = setmetatable(ModuleBase.new("Bert"), Bert) :: Bert
    ;self.vocab_size = vocab_size
    ;self.block_size = block_size
    ;self.n_layer = n_layer
    ;self.n_head = n_head
    ;self.n_embd = n_embd
    self:register_module("wte", Embedding.new(vocab_size, n_embd))
    self:register_module("wpe", Embedding.new(block_size, n_embd))
    self:register_module("drop", Dropout.new(p))
    ;self._blocks = {}
    for i = 1, n_layer do
        local b = TransformerEncoderLayer.new(n_embd, n_head, 4 * n_embd, p, "gelu")
        self:register_module("block" .. i, b)
        table.insert(self._blocks, b)
    end
    self:register_module("ln_f", LayerNorm.new({n_embd}))
    self:register_module("mlm_head", Linear.new(n_embd, vocab_size, bias))
    local wteMod: Module = self.wte
    local headMod: Module = self.mlm_head
    local tied: Tensor = wteMod._parameters["weight"]
    headMod._parameters["weight"] = tied
    rawset(headMod, "weight", tied)
    return self
end

function Bert:forward(idx: Tensor, targets: Tensor?): BertOutput
    assert(idx.ndim == 2, "Bert needs 2D [B,T] idx")
    local B = idx.shape[1]
    local T = idx.shape[2]
    assert(T >= 1 and T <= self.block_size, "Bert sequence length exceeds block_size")
    local wte: Module = self.wte
    local wpe: Module = self.wpe
    local drop: Module = self.drop
    local lnF: Module = self.ln_f
    local head: Module = self.mlm_head
    local tok = wte:forward(idx)
    local posIdx = TensorMod.new({T})
    for i = 1, T do posIdx:set_({i}, i) end
    local pos = wpe:forward(posIdx:unsqueeze(1))
    local x = drop:forward(tok:add(pos))
    for _, b in ipairs(self._blocks) do
        x = (b :: Module):forward(x)
    end
    x = lnF:forward(x)
    local logits = Linear3d.Apply(head, x)
    local out: BertOutput = {logits = logits, loss = nil}
    if targets ~= nil then
        assert(targets.ndim == 2 and targets.shape[1] == B and targets.shape[2] == T, "Bert targets must match idx shape")
        local V = self.vocab_size
        out.loss = Functional.cross_entropy(logits:reshape({B * T, V}), targets:reshape({B * T}))
    end
    return out
end

Bert.__call = ModuleBase.__call

-- Task 187: evaluation path. Computes no-grad mean CE loss plus accuracy and
-- perplexity from NN.Metrics; `evaluate` reports one batch and `eval_epoch`
-- aggregates over a DataLoader (or batch-iterator function) and prints one line.
local function computeEval(model: Bert, idx: Tensor, targets: Tensor): { loss: number, accuracy: number, correct: number, weight: number }
    local B, T = idx.shape[1], idx.shape[2]
    local out = Config.DoWithGrad(false, function()
        return model:forward(idx, targets)
    end)
    assert(out.loss ~= nil, 'Bert evaluation needs targets')
    local V = model.vocab_size
    local loss = out.loss:item()
    local acc = Metrics.accuracy(out.logits:reshape({ B * T, V }), targets:reshape({ B * T }))
    return { loss = loss, accuracy = acc, correct = acc * B * T, weight = B * T }
end

function Bert:evaluate(idx: Tensor, targets: Tensor): { loss: number, accuracy: number, perplexity: number, report: string }
    assert(targets ~= nil, 'Bert:evaluate needs targets')
    local wasTraining = self:is_training()
    self:eval()
    local ok, res = pcall(function()
        local st = computeEval(self, idx, targets)
        local perceptual = Metrics.perplexity(st.loss)
        local report = string.format('[Bert] eval loss=%.6f accuracy=%.4f perplexity=%.6f', st.loss, st.accuracy, perceptual)
        return { loss = st.loss, accuracy = st.accuracy, perplexity = perceptual, report = report }
    end)
    self:train(wasTraining)
    if not ok then error(res) end
    print(res.report)
    return res
end

function Bert:eval_epoch(loader: BertEvalLoader): { loss: number, accuracy: number, perplexity: number, batches: number, report: string }
    local iter: BertBatchIterator
    if type(loader) == 'function' then
        iter = loader :: BertBatchIterator
    else
        assert(type(loader) == 'table' and type(loader.batches) == 'function',
            'Bert:eval_epoch needs a DataLoader or a batch-iterator function')
        iter = (loader :: { batches: (self: BertEvalLoader) -> BertBatchIterator }):batches()
    end
    local wasTraining = self:is_training()
    self:eval()
    local ok, res = pcall(function()
        local sumLoss, sumCorrect, sumWeight, batches = 0, 0, 0, 0
        while true do
            local batch = iter()
            if batch == nil then break end
            assert(type(batch) == 'table' and batch.inputs ~= nil and batch.targets ~= nil,
                'Bert:eval_epoch batch needs inputs and targets')
            local st = computeEval(self, batch.inputs, batch.targets)
            sumLoss += st.loss * st.weight
            sumCorrect += st.correct
            sumWeight += st.weight
            batches += 1
        end
        assert(sumWeight > 0, 'Bert:eval_epoch found no targets')
        local loss = sumLoss / sumWeight
        local perceptual = Metrics.perplexity(loss)
        local report = string.format('[Bert] eval epoch batches=%d loss=%.6f accuracy=%.4f perplexity=%.6f', batches, loss, sumCorrect / sumWeight, perceptual)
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

return Bert
