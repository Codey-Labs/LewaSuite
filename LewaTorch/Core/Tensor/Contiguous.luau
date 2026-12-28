--!strict
--////////////////////////////////////////////////////////////////////
-- Tensor.Contiguous
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Types)
local StrideMod = require(script.Parent.Stride)
local ShapeMod = require(script.Parent.Shape)

local Contiguous = {}

function Contiguous.IsContiguous(tensor: Types.Tensor): boolean
    return StrideMod.IsContiguous(tensor.shape, tensor.strides)
end

return Contiguous
