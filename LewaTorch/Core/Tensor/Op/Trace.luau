--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Trace
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Op = {}
function Op.Execute(self: Types.Tensor): Types.Tensor
    return self:diag():sum()
end
return Op
