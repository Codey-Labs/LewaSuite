--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Compiler.Lowering  pass (no-op, preserves single source)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Memory = require(script.Parent.Memory)
local Fusion = require(script.Parent.Fusion)
local FusedKernel = require(script.Parent.FusedKernel)
local Mod = {}
function Mod.Lower(ir: Types.GraphIR, closures: Types.ClosureMap?): Types.ExecutionPlan
    -- Multi-member groups become ONE fused-kernel step (one pass, one
    -- allocation); closure nodes (map/map2/sum_expr) become Specialized
    -- replay-adapter steps; singletons replay through the canonical Router.
    local steps: {Types.ExecutionStep} = {}
    for _, g in ipairs(Fusion.Plan(ir)) do
        local members = g.members
        if #members > 1 then
            local ids: {number} = {}
            for _, n in ipairs(members) do table.insert(ids, n.id) end
            table.insert(steps, {nodes = ids, kind = Types.Enums.KernelKind.Fused, kernel = FusedKernel.Build(g)})
        else
            local node = members[1]
            local payload = if closures ~= nil then closures[node.id] else nil
            if payload ~= nil then
                table.insert(steps, {nodes = {node.id}, kind = Types.Enums.KernelKind.Specialized, kernel = FusedKernel.BuildMap(payload)})
            else
                table.insert(steps, {nodes = {node.id}, kind = Types.Enums.KernelKind.Generic})
            end
        end
    end
    return {
        steps = steps,
        memory = Memory.Plan(ir),
        inputs = ir.graph.inputs,
        outputs = ir.graph.outputs,
    }
end
function Mod.Run(ir: Types.GraphIR): Types.GraphIR
    return ir
end
function Mod.Optimize(ir: Types.GraphIR): Types.GraphIR
    return ir
end
return Mod
