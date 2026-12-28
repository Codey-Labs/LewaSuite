--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Sigmoid
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Activations = require(script.Parent.Parent.NN.Activations)
local Sigmoid = {}
Sigmoid.__index = Sigmoid
setmetatable(Sigmoid, {__index = ModuleBase})
export type Sigmoid = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, Sigmoid)) & Module
function Sigmoid.new(): Sigmoid
    local self: Sigmoid = setmetatable(ModuleBase.new("Sigmoid"), Sigmoid) :: Sigmoid
    return self
end
function Sigmoid:forward(input: Tensor): Tensor
    return Activations.sigmoid(input)
end
Sigmoid.__call = ModuleBase.__call
return Sigmoid