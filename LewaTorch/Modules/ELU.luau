--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.ELU
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Activations = require(script.Parent.Parent.NN.Activations)
local ELU = {}
ELU.__index = ELU
setmetatable(ELU, {__index = ModuleBase})
export type ELU = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
    alpha: number,
}, ELU)) & Module
function ELU.new(alpha: number?): ELU
    local self: ELU = setmetatable(ModuleBase.new("ELU"), ELU) :: ELU
    self.alpha = alpha or 1
    return self
end
function ELU:forward(input: Tensor): Tensor
    local s = self :: ELU
    return Activations.elu(input, s.alpha)
end
ELU.__call = ModuleBase.__call
return ELU