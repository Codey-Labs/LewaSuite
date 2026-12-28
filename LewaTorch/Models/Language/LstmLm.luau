--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.Language.LstmLm
--
-- Autoregressive LSTM language model: token embedding, stacked LSTM
-- layers with inter-layer dropout, and a linear head tied to the
-- token embedding whenever embd == hidden. forward returns
-- {logits, loss}; loss is present only when targets are supplied.
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Parent.Parent.Modules.Module)
type Module = ModuleBase.Module
local Embedding = require(script.Parent.Parent.Parent.Modules.Embedding)
local Dropout = require(script.Parent.Parent.Parent.Modules.Dropout)
local Linear = require(script.Parent.Parent.Parent.Modules.Linear)
local Linear3d = require(script.Parent.Parent.Parent.Modules.Linear3d)
local LSTM = require(script.Parent.Parent.Parent.Modules.LSTM)
local Functional = require(script.Parent.Parent.Parent.NN.Functional)
local TensorMod = require(script.Parent.Parent.Parent.Core.Tensor.Tensor)

local LstmLm = {}
LstmLm.__index = LstmLm
setmetatable(LstmLm, {__index = ModuleBase})

export type LstmLmOutput = {
    logits: Tensor,
    loss: Tensor?,
}
export type LstmLayerModule = Module & {
    forward: (self: LstmLayerModule, input: Tensor, state: { h: Tensor, c: Tensor }?) -> { output: Tensor, h: Tensor, c: Tensor },
}

export type LstmLm = typeof(setmetatable({} :: {
    vocab_size: number,
    n_embd: number,
    n_hidden: number,
    n_layer: number,
    _lstms: { Module },
    wte: Module,
    drop: Module,
    lm_head: Module,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, LstmLm)) & Module

function LstmLm.new(vocab_size: number, n_embd: number, n_hidden: number, n_layer: number?, dropout: number?): LstmLm
    assert(vocab_size >= 1 and vocab_size % 1 == 0, "LstmLm vocab_size must be a positive integer")
    assert(n_embd >= 1 and n_embd % 1 == 0, "LstmLm n_embd must be a positive integer")
    assert(n_hidden >= 1 and n_hidden % 1 == 0, "LstmLm n_hidden must be a positive integer")
    local nl = n_layer or 1
    assert(nl >= 1 and nl % 1 == 0, "LstmLm n_layer must be a positive integer")
    local p = dropout or 0.0
    assert(p >= 0 and p < 1, "LstmLm dropout must be in [0, 1)")
    local self: LstmLm = setmetatable(ModuleBase.new("LstmLm"), LstmLm) :: LstmLm
    ;self.vocab_size = vocab_size
    ;self.n_embd = n_embd
    ;self.n_hidden = n_hidden
    ;self.n_layer = nl
    self:register_module("wte", Embedding.new(vocab_size, n_embd))
    self:register_module("drop", Dropout.new(p))
    ;self._lstms = {}
    for i = 1, nl do
        local layer = LSTM.new(if i == 1 then n_embd else n_hidden, n_hidden, true)
        self:register_module("lstm" .. i, layer)
        table.insert(self._lstms, layer)
    end
    self:register_module("lm_head", Linear.new(n_hidden, vocab_size, false))
    if n_embd == n_hidden then
        local wteMod: Module = self.wte
        local headMod: Module = self.lm_head
        local tied: Tensor = wteMod._parameters["weight"]
        headMod._parameters["weight"] = tied
        rawset(headMod, "weight", tied)
    end
    return self
end

function LstmLm:forward(idx: Tensor, targets: Tensor?): LstmLmOutput
    assert(idx.ndim == 2, "LstmLm needs 2D [B,T] idx")
    local B = idx.shape[1]
    local T = idx.shape[2]
    assert(T >= 1, "LstmLm needs non-empty sequences")
    local wte: Module = self.wte
    local drop: Module = self.drop
    local head: Module = self.lm_head
    local x = drop:forward(wte:forward(idx))
    for _, l in ipairs(self._lstms) do
        x = drop:forward(((l :: Module):forward(x)).output)
    end
    local logits = Linear3d.Apply(head, x)
    local out: LstmLmOutput = {logits = logits, loss = nil}
    if targets ~= nil then
        assert(targets.ndim == 2 and targets.shape[1] == B and targets.shape[2] == T, "LstmLm targets must match idx shape")
        local V = self.vocab_size
        out.loss = Functional.cross_entropy(logits:reshape({B * T, V}), targets:reshape({B * T}))
    end
    return out
end

-- Tasks 174ek: autoregressive sampling with hidden/cell state carried token by token.
 -- The prompt is fed one token at a time; each LSTM layer receives the previous step's
 -- {h, c}, so the logits after the prompt match the last position of forward(prompt).
 -- Options mirror NanoGPT: temperature, topK, topP, rng, stopId; unknown keys raise.
export type LstmLmGenerateOpts = {
    temperature: number?,
    topK: number?,
    topP: number?,
    rng: (() -> number)?,
    stopId: number?,
}

function LstmLm:generate(idx: Tensor, maxNew: number, opts: LstmLmGenerateOpts?): Tensor
    assert(idx.ndim == 2, "generate expects a [batch, seq] token tensor")
    local B, T = idx.shape[1], idx.shape[2]
    assert(T >= 1, "generate needs at least one prompt token")
    assert(maxNew >= 0 and maxNew % 1 == 0, "generate maxNew must be a non-negative integer")
    local o: LstmLmGenerateOpts = opts or {}
    if opts ~= nil then
        local allowed = { temperature = true, topK = true, topP = true, rng = true, stopId = true }
        for k in pairs(opts) do
            assert(allowed[k] == true,
                string.format("generate: unknown option '%s' (allowed: temperature, topK, topP, rng, stopId)", tostring(k)))
        end
    end
    local temperature = o.temperature or 1
    assert(temperature > 0, "generate temperature must be > 0")
    local rng = o.rng
    if rng ~= nil then
        assert(type(rng) == "function", "generate rng must be a function returning a number in [0,1)")
    end
    local topK = o.topK
    local V = self.vocab_size
    if topK ~= nil then
        assert(topK >= 1 and topK % 1 == 0, "generate topK must be a positive integer")
        topK = math.min(topK, V)
    end
    local topP = o.topP
    if topP ~= nil then
        assert(type(topP) == "number" and topP > 0 and topP <= 1,
            string.format("generate topP must be in (0, 1], got %s", tostring(topP)))
    end
    local stopId = o.stopId
    if stopId ~= nil then
        assert(stopId >= 1 and stopId % 1 == 0 and stopId <= V, "generate stopId must be a positive token id")
    end
    local sampler = rng or math.random
    local H = self.n_hidden
    local lstms: { Module } = self._lstms
    local wte: Module = self.wte
    local drop: Module = self.drop
    local head: Module = self.lm_head
    local Linear3d = require(script.Parent.Parent.Parent.Modules.Linear3d)
    local states: { { h: Tensor, c: Tensor } } = {}
    for i = 1, #lstms do
        states[i] = { h = TensorMod.new({ B, H }), c = TensorMod.new({ B, H }) }
    end
    local function step(token: Tensor): Tensor
        local x = drop:forward(wte:forward(token))
        for i, layer in ipairs(lstms) do
            local out = (layer :: LstmLayerModule):forward(x, states[i])
            states[i] = { h = out.h, c = out.c }
            x = drop:forward(out.output)
        end
        return Linear3d.Apply(head, x) -- [B, 1, V]
    end
    local rows: {{number}} = {}
    for b = 1, B do
        local row: {number} = {}
        for t = 1, T do row[t] = idx:get({ b, t }) end
        rows[b] = row
    end
    local last: Tensor
    for t = 1, T do
        last = step(idx:narrow(2, t, 1))
    end
    local lengths: {number}? = if stopId ~= nil then {} else nil
    local finished: {boolean}? = if stopId ~= nil then {} else nil
    local gen = 0
    for _ = 1, maxNew do
        local nextTok = TensorMod.new({ B, 1 }, { dtype = idx.dtype })
        for b = 1, B do
            local chosen = 1
            if topK == 1 then
                local best = -math.huge
                for v = 1, V do
                    local z = last:get({ b, 1, v })
                    if z > best then best = z; chosen = v end
                end
            else
                local vals: {number} = {}
                local order: {number} = {}
                for v = 1, V do vals[v] = last:get({ b, 1, v }); order[v] = v end
                table.sort(order, function(x: number, y: number)
                    if vals[x] == vals[y] then return x < y end
                    return vals[x] > vals[y]
                end)
                local kmax = topK or V
                local rowMax = vals[order[1]] / temperature
                local exps: {number} = {}
                local total = 0
                for r = 1, kmax do
                    local e = math.exp(vals[order[r]] / temperature - rowMax)
                    exps[r] = e
                    total += e
                end
                assert(total > 0, "generate: softmax row total is 0")
                local keep = kmax
                if topP ~= nil then
                    local cum = 0
                    for r = 1, kmax do
                        cum += exps[r] / total
                        if cum >= topP then keep = r; break end
                    end
                end
                if keep == 1 then
                    chosen = order[1]
                else
                    local keptTotal = 0
                    for r = 1, keep do keptTotal += exps[r] end
                    local u = sampler() * keptTotal
                    local acc = 0
                    chosen = order[keep]
                    for r = 1, keep do
                        acc += exps[r]
                        if u <= acc then chosen = order[r]; break end
                    end
                end
            end
            if finished ~= nil and finished[b] then
                chosen = stopId
            elseif finished ~= nil and chosen == stopId then
                finished[b] = true
                lengths[b] = T + gen + 1
            end
            nextTok:set_({ b, 1 }, chosen)
            rows[b][T + gen + 1] = chosen
        end
        gen += 1
        if finished ~= nil then
            local allDone = true
            for b = 1, B do
                if not finished[b] then allDone = false end
            end
            if allDone then break end
        end
        if gen < maxNew then last = step(nextTok) end
    end
    local seq = TensorMod.new({ B, T + gen }, { dtype = idx.dtype })
    for b = 1, B do
        for t = 1, T + gen do seq:set_({ b, t }, rows[b][t]) end
    end
    if lengths ~= nil then
        for b = 1, B do lengths[b] = lengths[b] or (T + gen) end
        return seq, lengths
    end
    return seq
end

function LstmLm:greedyTokens(idx: Tensor, maxNew: number): Tensor
    local seq = self:generate(idx, maxNew, { topK = 1 })
    return seq :: Tensor
end

LstmLm.__call = ModuleBase.__call

return LstmLm
