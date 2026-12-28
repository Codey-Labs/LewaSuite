--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Gelu
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Activations = require(script.Parent.Parent.NN.Activations)
local Gelu = {}
Gelu.__index = Gelu
setmetatable(Gelu, {__index = ModuleBase})
export type Gelu = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, Gelu)) & Module
function Gelu.new(): Gelu
    local self: Gelu = setmetatable(ModuleBase.new("Gelu"), Gelu) :: Gelu
    return self
end
function Gelu:forward(input: Tensor): Tensor
    return Activations.gelu(input)
end
Gelu.__call = ModuleBase.__call
return Gelu