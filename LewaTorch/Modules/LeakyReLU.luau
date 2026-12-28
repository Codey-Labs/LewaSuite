--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.LeakyReLU
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Activations = require(script.Parent.Parent.NN.Activations)
local LeakyReLU = {}
LeakyReLU.__index = LeakyReLU
setmetatable(LeakyReLU, {__index = ModuleBase})
export type LeakyReLU = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
    negativeSlope: number,
}, LeakyReLU)) & Module
function LeakyReLU.new(negativeSlope: number?): LeakyReLU
    local self: LeakyReLU = setmetatable(ModuleBase.new("LeakyReLU"), LeakyReLU) :: LeakyReLU
    self.negativeSlope = negativeSlope or 0.01
    return self
end
function LeakyReLU:forward(input: Tensor): Tensor
    local s = self :: LeakyReLU
    return Activations.leaky_relu(input, s.negativeSlope)
end
LeakyReLU.__call = ModuleBase.__call
return LeakyReLU