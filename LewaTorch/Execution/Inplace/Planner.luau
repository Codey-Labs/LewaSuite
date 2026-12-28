--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Execution.Inplace.Planner
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Types)
type OutputMode = Types.OutputMode
local Enums = Types.Enums
local Planner = {}
function Planner.Plan(canInplace: boolean, hasOutput: boolean, aliasOk: boolean): OutputMode
    if hasOutput then return Enums.OutputMode.Explicit end
    if canInplace and aliasOk then return Enums.OutputMode.InplaceSelf end
    return Enums.OutputMode.Allocate
end
function Planner.CanInplace(tensor: Types.Tensor, op: string): boolean
    -- Conservative: only elementwise ops support inplace self
    local okOps = {add=true, sub=true, mul=true, div=true, neg=true, sqrt=true, exp=true, log=true}
    return okOps[op] == true and tensor:is_contiguous()
end
return Planner
