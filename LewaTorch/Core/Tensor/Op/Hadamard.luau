--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Hadamard
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Op = {}
function Op.Execute(self: Types.Tensor, other: Types.Tensor): Types.Tensor
    -- Elementwise product: shares mul's kernel and backward rule.
    return self:mul(other)
end
return Op
