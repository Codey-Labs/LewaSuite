--!strict
local Tensor = require(script.Parent.Tensor)
local Access = {}
function Access.Get(tensor, indices) return tensor:get(indices) end
function Access.Set(tensor, indices, v) return tensor:set_(indices, v) end
return Access
