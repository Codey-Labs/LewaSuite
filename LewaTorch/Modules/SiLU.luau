--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.SiLU
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Activations = require(script.Parent.Parent.NN.Activations)
local SiLU = {}
SiLU.__index = SiLU
setmetatable(SiLU, {__index = ModuleBase})
export type SiLU = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, SiLU)) & Module
function SiLU.new(): SiLU
    local self: SiLU = setmetatable(ModuleBase.new("SiLU"), SiLU) :: SiLU
    return self
end
function SiLU:forward(input: Tensor): Tensor
    return Activations.silu(input)
end
SiLU.__call = ModuleBase.__call
return SiLU