--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Tanh
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Activations = require(script.Parent.Parent.NN.Activations)
local Tanh = {}
Tanh.__index = Tanh
setmetatable(Tanh, {__index = ModuleBase})
export type Tanh = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, Tanh)) & Module
function Tanh.new(): Tanh
    local self: Tanh = setmetatable(ModuleBase.new("Tanh"), Tanh) :: Tanh
    return self
end
function Tanh:forward(input: Tensor): Tensor
    return Activations.tanh(input)
end
Tanh.__call = ModuleBase.__call
return Tanh