--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.TransformerEncoderLayer
--
-- Pre-norm encoder layer: x + drop(attn(ln1(x))) then
-- x + drop(ffn(ln2(x))). Non-causal self-attention.
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local MultiheadAttention = require(script.Parent.MultiheadAttention)
local Linear = require(script.Parent.Linear)
local Linear3d = require(script.Parent.Linear3d)
local LayerNorm = require(script.Parent.LayerNorm)
local Dropout = require(script.Parent.Dropout)
local Gelu = require(script.Parent.Gelu)
local ReLU = require(script.Parent.ReLU)

local TransformerEncoderLayer = {}
TransformerEncoderLayer.__index = TransformerEncoderLayer
setmetatable(TransformerEncoderLayer, {__index = ModuleBase})

export type TransformerEncoderLayer = typeof(setmetatable({} :: {
    d_model: number,
    self_attn: MultiheadAttention.MultiheadAttention,
    linear1: Linear.Linear,
    linear2: Linear.Linear,
    norm1: LayerNorm.LayerNorm,
    norm2: LayerNorm.LayerNorm,
    dropout1: Dropout.Dropout,
    dropout2: Dropout.Dropout,
    activation: Module,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
},  TransformerEncoderLayer)) & Module

function TransformerEncoderLayer.new(d_model: number, nhead: number, dim_feedforward: number?, dropout: number?, activation: string?): TransformerEncoderLayer
    assert(d_model >= 1 and d_model % 1 == 0, "TransformerEncoderLayer d_model must be a positive integer")
    assert(nhead >= 1 and nhead % 1 == 0, "TransformerEncoderLayer nhead must be a positive integer")
    assert(d_model % nhead == 0, "TransformerEncoderLayer d_model must split evenly across nhead")
    local ff = dim_feedforward or 2048
    assert(ff >= 1 and ff % 1 == 0, "TransformerEncoderLayer dim_feedforward must be a positive integer")
    local p = dropout or 0.0
    assert(p >= 0 and p < 1, "TransformerEncoderLayer dropout must be in [0, 1)")
    local act = activation or "gelu"
    local self: TransformerEncoderLayer = setmetatable(ModuleBase.new("TransformerEncoderLayer"), TransformerEncoderLayer) :: TransformerEncoderLayer
    self.d_model = d_model
    self:register_module("self_attn", MultiheadAttention.new(d_model, nhead, false, true))
    self:register_module("linear1", Linear.new(d_model, ff, true))
    self:register_module("linear2", Linear.new(ff, d_model, true))
    self:register_module("norm1", LayerNorm.new({d_model}))
    self:register_module("norm2", LayerNorm.new({d_model}))
    self:register_module("dropout1", Dropout.new(p))
    self:register_module("dropout2", Dropout.new(p))
    if act == "gelu" then
        self:register_module("activation", Gelu.new())
    elseif act == "relu" then
        self:register_module("activation", ReLU.new())
    else
        error("TransformerEncoderLayer activation must be 'gelu' or 'relu', got " .. tostring(act))
    end
    return self
end

function TransformerEncoderLayer:forward(input: Tensor): Tensor
    local s = self :: TransformerEncoderLayer
    assert(input.ndim == 3, "TransformerEncoderLayer needs 3D [B,T,E] input")
    assert(input.shape[3] == s.d_model, "TransformerEncoderLayer d_model mismatch")
    local selfAttn = s.self_attn
    local linear1 = s.linear1
    local linear2 = s.linear2
    local norm1 = s.norm1
    local norm2 = s.norm2
    local drop1 = s.dropout1
    local drop2 = s.dropout2
    local actMod = s.activation
    local attnOut = selfAttn:forward(norm1:forward(input))
    local x1 = input:add(drop1:forward(attnOut))
    local h = Linear3d.Apply(linear1, norm2:forward(x1))
    h = actMod:forward(h)
    h = Linear3d.Apply(linear2, h)
    return x1:add(drop2:forward(h))
end

TransformerEncoderLayer.__call = ModuleBase.__call

return TransformerEncoderLayer
