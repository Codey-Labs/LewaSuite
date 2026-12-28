--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.LayerNorm
--
-- Learnable weight (ones) + bias (zeros) over normalizedShape.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type Shape = Types.Shape
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local NormFns = require(script.Parent.Parent.NN.Norm)
local LayerNorm = {}
LayerNorm.__index = LayerNorm
setmetatable(LayerNorm, {__index = ModuleBase})
export type LayerNorm = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
    normalizedShape: Shape,
    eps: number,
}, LayerNorm)) & Module
function LayerNorm.new(normalizedShape: Shape | number, eps: number?): LayerNorm
    -- Task 395: accept the PyTorch-style scalar form too. `LayerNorm.new(4)` used to die
    -- inside table.clone with "invalid argument #1 to clone (table expected, got number)",
    -- which says nothing about the real mistake.
    if type(normalizedShape) == "number" then
        assert(
            normalizedShape >= 1 and normalizedShape % 1 == 0,
            string.format("LayerNorm normalized shape must be a positive integer, got %s", tostring(normalizedShape))
        )
        normalizedShape = { normalizedShape }
    elseif type(normalizedShape) ~= "table" or #normalizedShape == 0 then
        error("LayerNorm normalized shape must be a positive integer or a non-empty table of positive integers, got " .. type(normalizedShape), 2)
    else
        for i, d in ipairs(normalizedShape) do
            assert(type(d) == "number" and d >= 1 and d % 1 == 0 and d ~= math.huge,
                "LayerNorm normalized shape entry " .. i .. " must be a positive integer, got " .. tostring(d))
        end
    end
    if eps ~= nil then
        assert(type(eps) == "number" and eps == eps and eps >= 0 and eps ~= math.huge,
            "LayerNorm eps must be a finite non-negative number, got " .. tostring(eps))
    end
    local self: LayerNorm = setmetatable(ModuleBase.new("LayerNorm"), LayerNorm) :: LayerNorm
    self.normalizedShape = table.clone(normalizedShape)
    self.eps = eps or 1e-5
    local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
    local weight = TensorMod.new(normalizedShape)
    weight:fill_(1)
    weight.requires_grad = true
    self:register_parameter("weight", weight)
    local bias = TensorMod.new(normalizedShape)
    bias:zero_()
    bias.requires_grad = true
    self:register_parameter("bias", bias)
    return self
end
function LayerNorm:forward(input: Tensor): Tensor
    local s = self :: LayerNorm
    local w: Tensor = s._parameters["weight"]
    local b: Tensor? = s._parameters["bias"]
    return NormFns.layer_norm(input, s.normalizedShape, w, b, s.eps)
end
LayerNorm.__call = ModuleBase.__call
return LayerNorm