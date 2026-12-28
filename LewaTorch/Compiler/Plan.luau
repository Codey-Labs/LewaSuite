--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Compiler.Plan  pass (no-op, preserves single source)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Lowering = require(script.Parent.Lowering)
local Mod = {}
function Mod.Build(ir: Types.GraphIR): Types.ExecutionPlan
    return Lowering.Lower(ir)
end
function Mod.Run(ir: Types.GraphIR): Types.GraphIR
    return ir
end
function Mod.Optimize(ir: Types.GraphIR): Types.GraphIR
    return ir
end
return Mod
