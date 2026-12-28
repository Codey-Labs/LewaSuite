--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Compiler.Validation  pass (no-op, preserves single source)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Mod = {}
function Mod.Validate(ir: Types.GraphIR): boolean
    return require(script.Parent.Parent.Graph.Validation).Validate(ir)
end
function Mod.Run(ir: Types.GraphIR): Types.GraphIR
    return ir
end
function Mod.Optimize(ir: Types.GraphIR): Types.GraphIR
    return ir
end
return Mod
