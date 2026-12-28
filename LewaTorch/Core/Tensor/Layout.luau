--!strict
local StrideMod = require(script.Parent.Stride)
local Layout = {}
function Layout.IsContiguous(tensor) return StrideMod.IsContiguous(tensor.shape, tensor.strides) end
return Layout
