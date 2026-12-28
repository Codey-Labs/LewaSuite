--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Extra2Transformer  transformer, RNN cells and lazy modules
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type RuntimeValue = Types.RuntimeValue
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Functional = require(script.Parent.Parent.NN.Functional)
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
local Activations = require(script.Parent.Parent.NN.Activations)
local Linear = require(script.Parent.Linear)
local Linear3d = require(script.Parent.Linear3d)
local LayerNorm = require(script.Parent.LayerNorm)
local Dropout = require(script.Parent.Dropout)
local Gelu = require(script.Parent.Gelu)
local ReLU = require(script.Parent.ReLU)

local M = {}

export type NumberOrTable = number | { number }
export type LSTMCellState = { h: Tensor?, c: Tensor? } | { Tensor }
export type ClassLike = {
    __index: ClassLike?,
    __call: ((self: ClassLike, ...RuntimeValue) -> RuntimeValue)?,
}


local function newClass(name: string)
    local Cls = {}
    Cls.__index = Cls
    setmetatable(Cls, { __index = ModuleBase })
    Cls.__call = ModuleBase.__call
    return Cls
end

local function newOf(Cls: ClassLike, name: string): Module
    return setmetatable(ModuleBase.new(name), Cls) :: Module
end

local function fillRandom(weight: Tensor, bound: number)
    local shape = weight.shape
    local nd = #shape
    local st = table.create(nd)
    local acc = 1
    for d = nd, 1, -1 do
        st[d] = acc
        acc *= shape[d]
    end
    for i = 1, weight.numel do
        local rem = i - 1
        local coords = table.create(nd)
        for d = 1, nd do
            local c = math.floor(rem / st[d])
            rem -= c * st[d]
            coords[d] = c + 1
        end
        weight:set_(coords, (math.random() * 2 - 1) * bound)
    end
end

local function cloneModule(mod: Module): Module
    local cls = getmetatable(mod)
    assert(cls ~= nil, "cloneModule: module has no class metatable")
    local copy = setmetatable(ModuleBase.new(mod._name or "Module"), cls)
    for k, v in pairs(mod) do
        if k ~= "_parameters" and k ~= "_buffers" and k ~= "_modules" and k ~= "_training" then
            copy[k] = v
        end
    end
    for name, p in pairs(mod._parameters) do
        local c = p:detach():clone()
        c.requires_grad = p.requires_grad
        copy:register_parameter(name, c)
    end
    for name, b in pairs(mod._buffers) do
        copy:register_buffer(name, b:detach():clone())
    end
    for name, child in pairs(mod._modules) do
        copy:register_module(name, cloneModule(child))
    end
    copy._training = mod._training
    return copy
end

-- Cross attention (query from decoder, key/value from encoder memory) ----
local CrossAttention = newClass("CrossAttention")
function CrossAttention.new(embed_dim: number, num_heads: number): Module
    assert(embed_dim % num_heads == 0, "CrossAttention: embed_dim must divide by num_heads")
    local self = newOf(CrossAttention, "CrossAttention")
    self.embed_dim = embed_dim
    self.num_heads = num_heads
    self.head_dim = math.floor(embed_dim / num_heads)
    self:register_module("q_proj", Linear.new(embed_dim, embed_dim, true))
    self:register_module("k_proj", Linear.new(embed_dim, embed_dim, true))
    self:register_module("v_proj", Linear.new(embed_dim, embed_dim, true))
    self:register_module("out_proj", Linear.new(embed_dim, embed_dim, true))
    return self
end
function CrossAttention:forward(query: Tensor, memory: Tensor): Tensor
    assert(query.ndim == 3 and memory.ndim == 3, "CrossAttention needs 3-D [B,T,E] tensors")
    local B, Tq, E = query.shape[1], query.shape[2], query.shape[3]
    local S = memory.shape[2]
    assert(E == self.embed_dim and memory.shape[3] == E, "CrossAttention embed_dim mismatch")
    local H, D = self.num_heads, self.head_dim
    local q = Linear3d.Apply(self.q_proj, query)
    local k = Linear3d.Apply(self.k_proj, memory)
    local v = Linear3d.Apply(self.v_proj, memory)
    local qh = q:reshape({ B, Tq, H, D }):transpose(2, 3):reshape({ B * H, Tq, D })
    local kh = k:reshape({ B, S, H, D }):transpose(2, 3):reshape({ B * H, S, D })
    local vh = v:reshape({ B, S, H, D }):transpose(2, 3):reshape({ B * H, S, D })
    local scores = qh:matmul(kh:transpose(2, 3)):div(math.sqrt(D))
    local attn = Functional.softmax(scores, 3)
    local out = attn:matmul(vh):reshape({ B, H, Tq, D }):transpose(2, 3):reshape({ B, Tq, E })
    return Linear3d.Apply(self.out_proj, out)
end

-- TransformerDecoderLayer -------------------------------------------------
local TransformerDecoderLayer = newClass("TransformerDecoderLayer")
function TransformerDecoderLayer.new(d_model: number, nhead: number, dim_feedforward: number?, dropout: number?, activation: string?): Module
    assert(type(d_model) == "number" and d_model >= 1 and d_model % 1 == 0, "TransformerDecoderLayer d_model must be a positive integer")
    assert(type(nhead) == "number" and nhead >= 1 and nhead % 1 == 0, "TransformerDecoderLayer nhead must be a positive integer")
    assert(d_model % nhead == 0, "TransformerDecoderLayer d_model must split evenly across nhead")
    local ff = dim_feedforward or 2048
    assert(type(ff) == "number" and ff >= 1 and ff % 1 == 0, "TransformerDecoderLayer dim_feedforward must be a positive integer")
    local p = dropout or 0.0
    assert(p >= 0 and p < 1, "TransformerDecoderLayer dropout must be in [0, 1)")
    local act = activation or "gelu"
    local self = newOf(TransformerDecoderLayer, "TransformerDecoderLayer")
    self.d_model = d_model
    self:register_module("self_attn", require(script.Parent.MultiheadAttention).new(d_model, nhead, false, true))
    self:register_module("multihead_attn", CrossAttention.new(d_model, nhead))
    self:register_module("linear1", Linear.new(d_model, ff, true))
    self:register_module("linear2", Linear.new(ff, d_model, true))
    self:register_module("norm1", LayerNorm.new({ d_model }))
    self:register_module("norm2", LayerNorm.new({ d_model }))
    self:register_module("norm3", LayerNorm.new({ d_model }))
    self:register_module("dropout1", Dropout.new(p))
    self:register_module("dropout2", Dropout.new(p))
    self:register_module("dropout3", Dropout.new(p))
    if act == "gelu" then
        self:register_module("activation", Gelu.new())
    elseif act == "relu" then
        self:register_module("activation", ReLU.new())
    else
        error("TransformerDecoderLayer activation must be 'gelu' or 'relu', got " .. tostring(act))
    end
    return self
end
function TransformerDecoderLayer:forward(tgt: Tensor, memory: Tensor?): Tensor
    assert(tgt.ndim == 3, "TransformerDecoderLayer needs 3D [B,T,E] target input")
    assert(tgt.shape[3] == self.d_model, "TransformerDecoderLayer d_model mismatch")
    local mem = memory or tgt
    local s = self
    local attnOut = s.self_attn:forward(s.norm1:forward(tgt))
    local x1 = tgt:add(s.dropout1:forward(attnOut))
    local cross = s.multihead_attn:forward(s.norm2:forward(x1), mem)
    local x2 = x1:add(s.dropout2:forward(cross))
    local h = Linear3d.Apply(s.linear1, s.norm3:forward(x2))
    h = s.activation:forward(h)
    h = Linear3d.Apply(s.linear2, h)
    return x2:add(s.dropout3:forward(h))
end

-- TransformerEncoder / TransformerDecoder stacks --------------------------
local ModuleList = newClass("ModuleList")
function ModuleList.new(layers: {Module}): Module
    local self = newOf(ModuleList, "ModuleList")
    self._ordered = {}
    for i, layer in ipairs(layers) do
        self:register_module(tostring(i - 1), layer)
        self._ordered[i] = layer
    end
    return self
end
function ModuleList:forward(input: Tensor): Tensor
    local out = input
    for _, layer in ipairs(self._ordered) do out = layer:forward(out) end
    return out
end

local TransformerEncoder = newClass("TransformerEncoder")
function TransformerEncoder.new(encoder_layer: Module, num_layers: number, norm: Module?): Module
    assert(type(encoder_layer) == "table" and type(encoder_layer.forward) == "function",
        "TransformerEncoder: encoder_layer must be a Module instance")
    assert(type(num_layers) == "number" and num_layers >= 1 and num_layers % 1 == 0,
        "TransformerEncoder: num_layers must be a positive integer")
    local self = newOf(TransformerEncoder, "TransformerEncoder")
    self.num_layers = num_layers
    local layers = { encoder_layer }
    for i = 2, num_layers do layers[i] = cloneModule(encoder_layer) end
    self.layers = ModuleList.new(layers)
    self:register_module("layers", self.layers)
    if norm ~= nil then
        assert(type(norm) == "table" and type(norm.forward) == "function", "TransformerEncoder: norm must be a Module")
        self:register_module("norm", norm)
    end
    return self
end
function TransformerEncoder:forward(input: Tensor): Tensor
    local x = input
    for _, layer in ipairs(self.layers._ordered) do x = layer:forward(x) end
    if self._modules["norm"] ~= nil then x = self._modules["norm"]:forward(x) end
    return x
end
M.TransformerEncoderLayer = require(script.Parent.TransformerEncoderLayer)
M.TransformerEncoder = TransformerEncoder

local TransformerDecoder = newClass("TransformerDecoder")
function TransformerDecoder.new(decoder_layer: Module, num_layers: number, norm: Module?): Module
    assert(type(decoder_layer) == "table" and type(decoder_layer.forward) == "function",
        "TransformerDecoder: decoder_layer must be a Module instance")
    assert(type(num_layers) == "number" and num_layers >= 1 and num_layers % 1 == 0,
        "TransformerDecoder: num_layers must be a positive integer")
    local self = newOf(TransformerDecoder, "TransformerDecoder")
    self.num_layers = num_layers
    local layers = { decoder_layer }
    for i = 2, num_layers do layers[i] = cloneModule(decoder_layer) end
    self.layers = ModuleList.new(layers)
    self:register_module("layers", self.layers)
    if norm ~= nil then
        assert(type(norm) == "table" and type(norm.forward) == "function", "TransformerDecoder: norm must be a Module")
        self:register_module("norm", norm)
    end
    return self
end
function TransformerDecoder:forward(tgt: Tensor, memory: Tensor?): Tensor
    local x = tgt
    for _, layer in ipairs(self.layers._ordered) do x = layer:forward(x, memory) end
    if self._modules["norm"] ~= nil then x = self._modules["norm"]:forward(x) end
    return x
end
M.TransformerDecoderLayer = TransformerDecoderLayer
M.TransformerDecoder = TransformerDecoder

-- RNNCell / LSTMCell / GRUCell -------------------------------------------
local function cellParams(self: Module, gates: number, input_size: number, hidden_size: number): ()
    local bound = 1 / math.sqrt(hidden_size)
    local wIH = TensorMod.new({ gates * hidden_size, input_size })
    fillRandom(wIH, bound)
    wIH.requires_grad = true
    self:register_parameter("weight_ih", wIH)
    local wHH = TensorMod.new({ gates * hidden_size, hidden_size })
    fillRandom(wHH, bound)
    wHH.requires_grad = true
    self:register_parameter("weight_hh", wHH)
    if self.bias then
        local bIH = TensorMod.new({ gates * hidden_size }); bIH:zero_(); bIH.requires_grad = true
        self:register_parameter("bias_ih", bIH)
        local bHH = TensorMod.new({ gates * hidden_size }); bHH:zero_(); bHH.requires_grad = true
        self:register_parameter("bias_hh", bHH)
    end
end

local function prepInput(self: Module, input: Tensor, name: string): (Tensor, boolean)
    assert(type(input) == "table" and input.shape ~= nil, name .. ": input must be a Tensor")
    assert(input.ndim == 1 or input.ndim == 2, name .. ": input must be 1-D or 2-D")
    local was1d = input.ndim == 1
    local x = if was1d then input:unsqueeze(1) else input
    assert(x.shape[2] == self.input_size, name .. ": input_size mismatch")
    return x, was1d
end

local function prepState(x: Tensor, h: Tensor, hidden: number, name: string): Tensor
    assert(type(h) == "table" and h.shape ~= nil, name .. ": hidden state must be a Tensor, got " .. type(h))
    local v = h
    if v.ndim == 1 then v = v:unsqueeze(1) end
    assert(v.ndim == 2 and v.shape[1] == x.shape[1] and v.shape[2] == hidden, name .. ": hidden state shape mismatch")
    return v
end

local RNNCell = newClass("RNNCell")
function RNNCell.new(input_size: number, hidden_size: number, bias: boolean?, nonlinearity: string?): Module
    assert(type(input_size) == "number" and input_size >= 1 and input_size % 1 == 0, "RNNCell: input_size must be a positive integer")
    assert(type(hidden_size) == "number" and hidden_size >= 1 and hidden_size % 1 == 0, "RNNCell: hidden_size must be a positive integer")
    if bias ~= nil then assert(type(bias) == "boolean", "RNNCell: bias must be a boolean, got " .. type(bias)) end
    local self = newOf(RNNCell, "RNNCell")
    self.input_size = input_size
    self.hidden_size = hidden_size
    self.bias = bias ~= false
    self.nonlinearity = nonlinearity or "tanh"
    assert(self.nonlinearity == "tanh" or self.nonlinearity == "relu", "RNNCell: nonlinearity must be 'tanh' or 'relu'")
    cellParams(self, 1, input_size, hidden_size)
    return self
end
function RNNCell:forward(input: Tensor, hx: Tensor?): Tensor
    local x, was1d = prepInput(self, input, "RNNCell")
    local B = x.shape[1]
    local h
    if hx == nil then
        h = TensorMod.new({ B, self.hidden_size }); h:zero_()
    else
        h = prepState(x, hx, self.hidden_size, "RNNCell")
    end
    local gates = Functional.linear(x, self._parameters["weight_ih"]:t(), self._parameters["bias_ih"])
    gates = gates:add(Functional.linear(h, self._parameters["weight_hh"]:t(), self._parameters["bias_hh"]))
    local out
    if self.nonlinearity == "relu" then out = gates:clamp(0, math.huge) else out = gates:tanh() end
    if was1d then out = out:squeeze(1) end
    return out
end
M.RNNCell = RNNCell

local LSTMCell = newClass("LSTMCell")
function LSTMCell.new(input_size: number, hidden_size: number, bias: boolean?): Module
    assert(type(input_size) == "number" and input_size >= 1 and input_size % 1 == 0, "LSTMCell: input_size must be a positive integer")
    assert(type(hidden_size) == "number" and hidden_size >= 1 and hidden_size % 1 == 0, "LSTMCell: hidden_size must be a positive integer")
    if bias ~= nil then assert(type(bias) == "boolean", "LSTMCell: bias must be a boolean, got " .. type(bias)) end
    local self = newOf(LSTMCell, "LSTMCell")
    self.input_size = input_size
    self.hidden_size = hidden_size
    self.bias = bias ~= false
    cellParams(self, 4, input_size, hidden_size)
    return self
end
function LSTMCell:forward(input: Tensor, state: LSTMCellState?): { h: Tensor, c: Tensor }
    local x, was1d = prepInput(self, input, "LSTMCell")
    local B, H = x.shape[1], self.hidden_size
    local h, c
    if state == nil then
        h = TensorMod.new({ B, H }); h:zero_()
        c = TensorMod.new({ B, H }); c:zero_()
    else
        assert(type(state) == "table", "LSTMCell: state must be a table {h=..., c=...} or {h, c}")
        local hh = state.h or state[1]
        local cc = state.c or state[2]
        assert(hh ~= nil and cc ~= nil, "LSTMCell: state must contain h and c")
        h = prepState(x, hh, H, "LSTMCell")
        c = prepState(x, cc, H, "LSTMCell")
    end
    local gates = Functional.linear(x, self._parameters["weight_ih"]:t(), self._parameters["bias_ih"])
    gates = gates:add(Functional.linear(h, self._parameters["weight_hh"]:t(), self._parameters["bias_hh"]))
    local ii = Activations.sigmoid(gates:narrow(2, 1, H))
    local ff = Activations.sigmoid(gates:narrow(2, H + 1, H))
    local gg = gates:narrow(2, 2 * H + 1, H):tanh()
    local oo = Activations.sigmoid(gates:narrow(2, 3 * H + 1, H))
    local cNew = ff:mul(c):add(ii:mul(gg))
    local hNew = oo:mul(cNew:tanh())
    if was1d then
        hNew = hNew:squeeze(1)
        cNew = cNew:squeeze(1)
    end
    return { h = hNew, c = cNew }
end
M.LSTMCell = LSTMCell

local GRUCell = newClass("GRUCell")
function GRUCell.new(input_size: number, hidden_size: number, bias: boolean?): Module
    assert(type(input_size) == "number" and input_size >= 1 and input_size % 1 == 0, "GRUCell: input_size must be a positive integer")
    assert(type(hidden_size) == "number" and hidden_size >= 1 and hidden_size % 1 == 0, "GRUCell: hidden_size must be a positive integer")
    local self = newOf(GRUCell, "GRUCell")
    self.input_size = input_size
    self.hidden_size = hidden_size
    self.bias = bias ~= false
    cellParams(self, 3, input_size, hidden_size)
    return self
end
function GRUCell:forward(input: Tensor, hx: Tensor?): Tensor
    local x, was1d = prepInput(self, input, "GRUCell")
    local B, H = x.shape[1], self.hidden_size
    local h
    if hx == nil then
        h = TensorMod.new({ B, H }); h:zero_()
    else
        h = prepState(x, hx, H, "GRUCell")
    end
    local gi = Functional.linear(x, self._parameters["weight_ih"]:t(), self._parameters["bias_ih"])
    local gh = Functional.linear(h, self._parameters["weight_hh"]:t(), self._parameters["bias_hh"])
    local r = Activations.sigmoid(gi:narrow(2, 1, H):add(gh:narrow(2, 1, H)))
    local z = Activations.sigmoid(gi:narrow(2, H + 1, H):add(gh:narrow(2, H + 1, H)))
    local n = gi:narrow(2, 2 * H + 1, H):add(r:mul(gh:narrow(2, 2 * H + 1, H))):tanh()
    local out = n:mul(z:neg():add(1)):add(h:mul(z))
    if was1d then out = out:squeeze(1) end
    return out
end
M.GRUCell = GRUCell

-- Lazy modules -----------------------------------------------------------
local LazyLinear = newClass("LazyLinear")
function LazyLinear.new(out_features: number, bias: boolean?): Module
    assert(type(out_features) == "number" and out_features >= 1 and out_features % 1 == 0, "LazyLinear: out_features must be a positive integer")
    local self = newOf(LazyLinear, "LazyLinear")
    self.out_features = out_features
    self.use_bias = bias ~= false
    self.in_features = nil
    return self
end
function LazyLinear:has_uninitialized_params(): boolean
    return self._parameters["weight"] == nil
end
function LazyLinear:forward(input: Tensor): Tensor
    local in_features = input.shape[input.ndim]
    if self._parameters["weight"] == nil then
        self.in_features = in_features
        local w = TensorMod.new({ self.out_features, in_features })
        fillRandom(w, 1 / math.sqrt(in_features))
        w.requires_grad = true
        self:register_parameter("weight", w)
        if self.use_bias then
            local b = TensorMod.new({ self.out_features }); b:zero_(); b.requires_grad = true
            self:register_parameter("bias", b)
        end
    end
    return Functional.linear(input, self._parameters["weight"]:t(), self._parameters["bias"])
end
M.LazyLinear = LazyLinear

local function makeLazyConvClass(name: string, dims: number)
    local Cls = newClass(name)
    function Cls.new(out_channels: number, kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, dilation: NumberOrTable?, groups: number?, bias: boolean?): Module
        assert(type(out_channels) == "number" and out_channels >= 1 and out_channels % 1 == 0,
            name .. ": out_channels must be a positive integer")
        local self = newOf(Cls, name)
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding or 0
        self.dilation = dilation or 1
        self.groups = groups or 1
        self.use_bias = bias ~= false
        self.in_channels = nil
        return self
    end
    function Cls:has_uninitialized_params(): boolean
        return self._parameters["weight"] == nil
    end
    function Cls:forward(input: Tensor): Tensor
        local expectedNdim = dims + 2
        assert(input.ndim == expectedNdim, name .. ": expected " .. expectedNdim .. "-D input")
        if self._parameters["weight"] == nil then
            local inCh = input.shape[2]
            assert(inCh % self.groups == 0, name .. ": input channels must be divisible by groups")
            self.in_channels = inCh
            local k = self.kernel_size
            local shape = { self.out_channels, math.floor(inCh / self.groups) }
            local kprod = 1
            if type(k) == "table" then
                for i = 1, dims do
                    local v = k[i] or k[1]
                    shape[#shape + 1] = v
                    kprod *= v
                end
            else
                for i = 1, dims do shape[#shape + 1] = k end
                kprod = k ^ dims
            end
            local w = TensorMod.new(shape)
            fillRandom(w, 1 / math.sqrt(math.floor(inCh / self.groups) * kprod))
            w.requires_grad = true
            self:register_parameter("weight", w)
            if self.use_bias then
                local b = TensorMod.new({ self.out_channels }); b:zero_(); b.requires_grad = true
                self:register_parameter("bias", b)
            end
        end
        local fn = if dims == 1 then Functional.conv1d elseif dims == 2 then Functional.conv2d else Functional.conv3d
        return fn(input, self._parameters["weight"], self._parameters["bias"], self.stride, self.padding, self.dilation, self.groups)
    end
    return Cls
end
M.LazyConv1d = makeLazyConvClass("LazyConv1d", 1)
M.LazyConv2d = makeLazyConvClass("LazyConv2d", 2)
M.LazyConv3d = makeLazyConvClass("LazyConv3d", 3)

return M
