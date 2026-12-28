--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Execution.OutputPlanner  decides output allocation mode
--////////////////////////////////////////////////////////////////////
local Types=require(script.Parent.Parent.Types)
local Enums=Types.Enums
local Broadcast=require(script.Parent.Broadcast)
local InplacePlanner=require(script.Parent.Inplace.Planner)
local OutputPlanner={}
function OutputPlanner.Plan(opName: string, inputs: {Types.Tensor}, outputs: {Types.Tensor}?, ctx: Types.ExecutionContext): Types.InplacePlan
    local hasOutput = outputs and #outputs>0 and outputs[1]~=nil
    local canInplace=false
    local aliasOk=true
    if #inputs>0 then
        local okOps={add=true, sub=true, mul=true, div=true, scatter=true}
        canInplace = okOps[opName]==true
        if hasOutput and inputs[1] then
            aliasOk = (inputs[1].shape==outputs[1].shape)
        end
    end
    local mode = InplacePlanner.Plan(canInplace, hasOutput, aliasOk)
    return {mode=mode, canInplace=canInplace, aliasOk=aliasOk, reason=nil}
end
return OutputPlanner
