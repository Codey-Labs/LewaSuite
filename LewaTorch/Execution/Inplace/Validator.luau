--!strict
local Types = require(script.Parent.Parent.Parent.Types)
local Validator = {}
function Validator.ValidateInplace(tensor: Types.Tensor, out: Types.Tensor?): boolean
    if not out then return true end
    if tensor.shape ~= out.shape then return false end
    if tensor.dtype ~= out.dtype then return false end
    return true
end
return Validator
