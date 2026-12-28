--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Norm
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Op = {}
function Op.Execute(self: Types.Tensor, p: number?, dim: number?, keepdim: boolean?): Types.Tensor
    local pExp = p or 2
    assert(pExp > 0, "norm requires p > 0")
    return self:pow(pExp):sum(dim, keepdim):pow(1 / pExp)
end
return Op
