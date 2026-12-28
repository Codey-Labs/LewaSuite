--!strict
--////////////////////////////////////////////////////////////////////
-- Tensor.Version
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Types)
local Version = {}
function Version.Bump(tensor: Types.Tensor)
    tensor._version += 1
end
function Version.Get(tensor: Types.Tensor): number
    return tensor._version
end
return Version
