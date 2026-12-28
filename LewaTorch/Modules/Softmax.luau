--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Softmax
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Activations = require(script.Parent.Parent.NN.Activations)
local Softmax = {}
Softmax.__index = Softmax
setmetatable(Softmax, {__index = ModuleBase})
export type Softmax = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
    dim: number?,
}, Softmax)) & Module
function Softmax.new(dim: number?): Softmax
    if dim ~= nil and (type(dim) ~= "number" or dim ~= dim or dim ~= math.floor(dim) or dim == 0) then
        error("Softmax dim must be a non-zero integer or nil, got " .. tostring(dim) .. " (" .. typeof(dim) .. ")", 2)
    end
    local self: Softmax = setmetatable(ModuleBase.new("Softmax"), Softmax) :: Softmax
    self.dim = dim
    return self
end
function Softmax:forward(input: Tensor): Tensor
    local s = self :: Softmax
    return Activations.softmax(input, s.dim)
end
Softmax.__call = ModuleBase.__call
return Softmax