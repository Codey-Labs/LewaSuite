--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.AllClose
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Op = {}
function Op.Execute(self: Types.Tensor, other: Types.Tensor, rtol: number?, atol: number?): boolean
    local c = self:isclose(other, rtol, atol)
    for i = 1, c.numel do
        if c:get({i}) == 0 then
            return false
        end
    end
    return true
end
return Op
