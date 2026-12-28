--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.RMSNorm
--
-- Learnable gain (ones) over normalizedShape. No mean subtraction, no bias:
-- y = x / sqrt(mean(x^2, dims) + eps) * gain, i.e. the GPT-style normalisation.
-- The maths lives in NN.Norm.rms_norm; this is only the parameter holder.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type Shape = Types.Shape

local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local NormFns = require(script.Parent.Parent.NN.Norm)

local RMSNorm = {}
RMSNorm.__index = RMSNorm
setmetatable(RMSNorm, {__index = ModuleBase})

export type RMSNorm = typeof(setmetatable({} :: {
	_name: string,
	_parameters: {[string]: Tensor},
	_buffers: {[string]: Tensor},
	_modules: {[string]: Module},
	_training: boolean,
	normalizedShape: Shape,
	eps: number,
}, RMSNorm)) & Module

function RMSNorm.new(normalizedShape: Shape | number, eps: number?): RMSNorm
    -- Task 398: same trap LayerNorm had - a scalar is the natural call. Accept both.
    if type(normalizedShape) == "number" then
        assert(
            normalizedShape >= 1 and normalizedShape % 1 == 0,
            string.format("RMSNorm normalized shape must be a positive integer, got %s", tostring(normalizedShape))
        )
        normalizedShape = { normalizedShape }
    end
	local self: RMSNorm = setmetatable(ModuleBase.new("RMSNorm"), RMSNorm) :: RMSNorm
	self.normalizedShape = table.clone(normalizedShape)
	self.eps = eps or 1e-5
	local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
	local weight = TensorMod.new(normalizedShape)
	weight:fill_(1)
	weight.requires_grad = true
	self:register_parameter("weight", weight)
	return self
end

function RMSNorm:forward(input: Tensor): Tensor
	local s = self :: RMSNorm
	local w: Tensor = s._parameters["weight"]
	return NormFns.rms_norm(input, s.normalizedShape, w, s.eps)
end

RMSNorm.__call = ModuleBase.__call
return RMSNorm
