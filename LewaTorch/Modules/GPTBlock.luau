--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.GPTBlock
--
-- Pre-norm causal decoder block for autoregressive models:
-- x + drop(attn(ln1(x))) then x + drop(ffn(ln2(x))), with the
-- attention masked so position t only sees positions <= t.
-- Feedforward activation is GELU (nanoGPT convention).
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local MultiheadAttention = require(script.Parent.MultiheadAttention)
local Linear = require(script.Parent.Linear)
local Linear3d = require(script.Parent.Linear3d)
local LayerNorm = require(script.Parent.LayerNorm)
local RMSNorm = require(script.Parent.RMSNorm)
local Dropout = require(script.Parent.Dropout)
local Gelu = require(script.Parent.Gelu)

local GPTBlock = {}
GPTBlock.__index = GPTBlock
setmetatable(GPTBlock, {__index = ModuleBase})

export type GPTBlock = typeof(setmetatable({} :: {
    d_model: number,
    self_attn: MultiheadAttention.MultiheadAttention,
    linear1: Linear.Linear,
    linear2: Linear.Linear,
    norm: string,
    norm1: Module,
    norm2: Module,
    dropout1: Dropout.Dropout,
    dropout2: Dropout.Dropout,
    activation: Module,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
},  GPTBlock)) & Module

function GPTBlock.new(d_model: number, nhead: number, dim_feedforward: number?, dropout: number?, norm: string?, rng: (() -> number)?): GPTBlock
    assert(d_model >= 1 and d_model % 1 == 0, "GPTBlock d_model must be a positive integer")
    assert(nhead >= 1 and nhead % 1 == 0, "GPTBlock nhead must be a positive integer")
    assert(d_model % nhead == 0, "GPTBlock d_model must split evenly across nhead")
    local ff = dim_feedforward or 2048
    assert(ff >= 1 and ff % 1 == 0, "GPTBlock dim_feedforward must be a positive integer")
    local p = dropout or 0.0
    assert(p >= 0 and p < 1, "GPTBlock dropout must be in [0, 1)")
    local normKind = norm or "layer"
    assert(normKind == "layer" or normKind == "rms", 'GPTBlock norm must be "layer" or "rms", got ' .. tostring(normKind))
    rng = ModuleBase.ValidateRng(rng, "GPTBlock")
    local self: GPTBlock = setmetatable(ModuleBase.new("GPTBlock"), GPTBlock) :: GPTBlock
    self.d_model = d_model
    self.norm = normKind
    self:register_module("self_attn", MultiheadAttention.new(d_model, nhead, true, true, rng))
    self:register_module("linear1", Linear.new(d_model, ff, true, rng))
    self:register_module("linear2", Linear.new(ff, d_model, true, rng))
    if normKind == "rms" then
        self:register_module("norm1", RMSNorm.new({d_model}))
        self:register_module("norm2", RMSNorm.new({d_model}))
    else
        self:register_module("norm1", LayerNorm.new({d_model}))
        self:register_module("norm2", LayerNorm.new({d_model}))
    end
    self:register_module("dropout1", Dropout.new(p, rng))
    self:register_module("dropout2", Dropout.new(p, rng))
    self:register_module("activation", Gelu.new())
    return self
end

function GPTBlock:forward(input: Tensor, cache: MultiheadAttention.KVCache?): Tensor
    local s = self :: GPTBlock
    assert(input.ndim == 3, "GPTBlock needs 3D [B,T,E] input")
    assert(input.shape[3] == s.d_model, "GPTBlock d_model mismatch")
    local selfAttn = s.self_attn
    local linear1 = s.linear1
    local linear2 = s.linear2
    local norm1 = s.norm1
    local norm2 = s.norm2
    local drop1 = s.dropout1
    local drop2 = s.dropout2
    local actMod = s.activation
    local attnOut = selfAttn:forward(norm1:forward(input), cache)
    local x1 = input:add(drop1:forward(attnOut))
    local h = Linear3d.Apply(linear1, norm2:forward(x1))
    h = actMod:forward(h)
    h = Linear3d.Apply(linear2, h)
    return x1:add(drop2:forward(h))
end

GPTBlock.__call = ModuleBase.__call

return GPTBlock
