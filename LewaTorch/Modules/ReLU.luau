--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.ReLU
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Activations = require(script.Parent.Parent.NN.Activations)
local ReLU = {}
ReLU.__index = ReLU
setmetatable(ReLU, {__index = ModuleBase})
export type ReLU = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, ReLU)) & Module
function ReLU.new(): ReLU
    local self: ReLU = setmetatable(ModuleBase.new("ReLU"), ReLU) :: ReLU
    return self
end
function ReLU:forward(input: Tensor): Tensor
    return Activations.relu(input)
end
ReLU.__call = ModuleBase.__call
return ReLU