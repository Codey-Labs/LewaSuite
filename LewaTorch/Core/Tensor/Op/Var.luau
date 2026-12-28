--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Var
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Op = {}
function Op.Execute(self: Types.Tensor, dim: number?, keepdim: boolean?): Types.Tensor
    -- 745b: mean without keepdim drops the reduced dim, so expand(self.shape) cannot
    -- broadcast it back (dim 2 mismatch 16 vs 4 on a [16,4] tensor). Ask for keepdim here
    -- and let the final mean honour the caller's keepdim.
    local m=self:mean(dim, true)
    local diff=self:sub(m)
    local sq=diff:map(function(v) return v*v end, function(v) return 2*v end)
    local v=sq:mean(dim, keepdim)
    return v
end
return Op