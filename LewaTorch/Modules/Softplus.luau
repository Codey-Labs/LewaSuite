--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Softplus
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Activations = require(script.Parent.Parent.NN.Activations)
local Softplus = {}
Softplus.__index = Softplus
setmetatable(Softplus, {__index = ModuleBase})
export type Softplus = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
    beta: number,
    threshold: number,
}, Softplus)) & Module
function Softplus.new(beta: number?, threshold: number?): Softplus
    local self: Softplus = setmetatable(ModuleBase.new("Softplus"), Softplus) :: Softplus
    self.beta = beta or 1
    self.threshold = threshold or 20
    return self
end
function Softplus:forward(input: Tensor): Tensor
    local s = self :: Softplus
    return Activations.softplus(input, s.beta, s.threshold)
end
Softplus.__call = ModuleBase.__call
return Softplus