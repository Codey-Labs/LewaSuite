--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Dropout
--
-- Identity in eval mode or p == 0; drops + rescales in training.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Functional = require(script.Parent.Parent.NN.Functional)
local Dropout = {}
Dropout.__index = Dropout
setmetatable(Dropout, {__index = ModuleBase})
export type Dropout = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
    p: number,
    _rng: (() -> number)?,
}, Dropout)) & Module
function Dropout.new(p: number?, rng: (() -> number)?): Dropout
    local self: Dropout = setmetatable(ModuleBase.new("Dropout"), Dropout) :: Dropout
    local probability = p or 0.5
    -- Task 174ba: p was stored unchecked; Dropout.new(-0.1) and Dropout.new(2) succeeded and only failed
    -- at forward (or never, in eval()).
    assert(type(probability) == "number" and probability == probability and probability >= 0 and probability <= 1,
        "Dropout p must be a number in [0, 1], got " .. tostring(probability))
    self.p = probability
    -- Task 392: carry the injectable uniform source through the module too, so a
    -- reproducible training step does not have to bypass the module API.
    if rng ~= nil then
        assert(type(rng) == "function", "Dropout rng must be a function returning a number in [0,1)")
    end
    self._rng = rng
    return self
end
function Dropout:forward(input: Tensor): Tensor
    local s = self :: Dropout
    return Functional.dropout(input, s.p, s:is_training(), s._rng)
end
Dropout.__call = ModuleBase.__call
return Dropout