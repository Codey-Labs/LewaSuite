--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Compiler.Memory  pass (no-op, preserves single source)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Size = require(script.Parent.Parent.Core.DType.Size)
local Mod = {}
function Mod.Plan(ir: Types.GraphIR): Types.MemoryPlan
    local lastUse: {[number]: number} = {}
    for idx, node in ipairs(ir.graph.nodes) do
        for _, inp in ipairs(node.inputs) do lastUse[inp] = idx end
        for _, out in ipairs(node.outputs) do
            if lastUse[out] == nil then lastUse[out] = idx end
        end
    end
    local allocations: {Types.MemoryAllocation} = {}
    local peak = 0
    for id, val in pairs(ir.values) do
        local bytes = 0
        if val.shape ~= nil and val.dtype ~= nil then
            local n = 1
            for _, d in ipairs(val.shape) do n *= d end
            bytes = n * Size.Of(val.dtype)
        end
        table.insert(allocations, {id = id, bytes = bytes, firstUse = 0, lastUse = lastUse[id] or #ir.graph.nodes})
        peak += bytes
    end
    return {allocations = allocations, peakBytes = peak}
end
function Mod.Run(ir: Types.GraphIR): Types.GraphIR
    return ir
end
function Mod.Optimize(ir: Types.GraphIR): Types.GraphIR
    return ir
end
return Mod
