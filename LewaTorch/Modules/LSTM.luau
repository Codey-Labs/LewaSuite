--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.LSTM
--
-- Single-layer long short-term memory, unrolled as an explicit Luau
-- loop (demo-scale; large T wants a fused kernel). Gates come from
-- one input projection (with bias) plus one hidden projection
-- (bias folded in). forward returns {output, h, c}.
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Linear = require(script.Parent.Linear)
local Activations = require(script.Parent.Parent.NN.Activations)
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)

local LSTM = {}
LSTM.__index = LSTM
setmetatable(LSTM, {__index = ModuleBase})

export type LSTMState = {
    output: Tensor,
    h: Tensor,
    c: Tensor,
}

export type LSTM = typeof(setmetatable({} :: {
    input_size: number,
    hidden_size: number,
    w_ih: Linear.Linear,
    w_hh: Linear.Linear,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, LSTM)) & Module

function LSTM.new(input_size: number, hidden_size: number, useBias: boolean?): LSTM
    assert(type(input_size) == "number" and input_size >= 1 and input_size % 1 == 0, "LSTM input_size must be a positive integer, got " .. tostring(input_size))
    assert(type(hidden_size) == "number" and hidden_size >= 1 and hidden_size % 1 == 0, "LSTM hidden_size must be a positive integer, got " .. tostring(hidden_size))
    if useBias ~= nil then assert(type(useBias) == "boolean", "LSTM useBias must be a boolean, got " .. type(useBias)) end
    local bias = useBias
    if bias == nil then bias = true end
    local self: LSTM = setmetatable(ModuleBase.new("LSTM"), LSTM) :: LSTM
    self.input_size = input_size
    self.hidden_size = hidden_size
    self:register_module("w_ih", Linear.new(input_size, 4 * hidden_size, bias))
    self:register_module("w_hh", Linear.new(hidden_size, 4 * hidden_size, false))
    return self
end

function LSTM:forward(input: Tensor, state: LSTMState?): LSTMState
    local s = self :: LSTM
    local E = s.input_size
    local H = s.hidden_size
    if type(input) ~= "table" or input.shape == nil then
        error("LSTM: input must be a Tensor, got " .. type(input), 2)
    end
    assert(input.ndim == 3, "LSTM needs 3D [B,T,E] input")
    local B = input.shape[1]
    local T = input.shape[2]
    assert(input.shape[3] == E, "LSTM input_size mismatch")
    local wIH = s.w_ih
    local wHH = s.w_hh
    local h: Tensor
    local c: Tensor
    if state ~= nil then
        if type(state) ~= "table" then
            error("LSTM: state must be a table {h=..., c=...}, got " .. type(state), 2)
        end
        if type(state.h) ~= "table" or state.h.shape == nil then
            error("LSTM: state.h must be a Tensor, got " .. type(state.h), 2)
        end
        if type(state.c) ~= "table" or state.c.shape == nil then
            error("LSTM: state.c must be a Tensor, got " .. type(state.c), 2)
        end
        assert(state.h.ndim == 2 and state.h.shape[1] == B and state.h.shape[2] == H, "LSTM h shape mismatch: expected [" .. B .. ", " .. H .. "]")
        assert(state.c.ndim == 2 and state.c.shape[1] == B and state.c.shape[2] == H, "LSTM c shape mismatch: expected [" .. B .. ", " .. H .. "]")
        h = state.h
        c = state.c
    else
        h = TensorMod.new({B, H})
        c = TensorMod.new({B, H})
    end
    local hs: {Tensor} = {}
    for t = 1, T do
        local xt = input:narrow(2, t, 1):squeeze(2)
        local gates = wIH:forward(xt):add(wHH:forward(h))
        local ii = Activations.sigmoid(gates:narrow(2, 1, H))
        local ff = Activations.sigmoid(gates:narrow(2, H + 1, H))
        local gg = Activations.tanh(gates:narrow(2, 2 * H + 1, H))
        local oo = Activations.sigmoid(gates:narrow(2, 3 * H + 1, H))
        c = ff:mul(c):add(ii:mul(gg))
        h = oo:mul(Activations.tanh(c))
        hs[t] = h:unsqueeze(2)
    end
    local rest: {Tensor} = {}
    for t = 2, T do rest[t - 1] = hs[t] end
    return {output = hs[1]:cat(rest, 2), h = h, c = c}
end

LSTM.__call = ModuleBase.__call

return LSTM
