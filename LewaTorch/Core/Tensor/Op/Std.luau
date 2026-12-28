--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Std
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Op = {}
function Op.Execute(self: Types.Tensor, dim: number?, keepdim: boolean?): Types.Tensor
    -- Sweep fix: sqrt(var) backwards as 1/(2*sqrt(var)); a singleton or constant slice has
    -- var == 0, and 0/0 made the whole gradient NaN. The analytic derivative of sqrt at 0
    -- is taken as 0 here because std is identically 0 along such a slice.
    return self:var(dim, keepdim):map(
        function(v: number): number return math.sqrt(v) end,
        function(v: number): number if v <= 0 then return 0 end return 1 / (2 * math.sqrt(v)) end)
end
return Op
