--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Compiler.KernelSelection  pass (no-op, preserves single source)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Mod = {}
function Mod.Run(ir: Types.GraphIR): Types.GraphIR
    return ir
end
function Mod.Optimize(ir: Types.GraphIR): Types.GraphIR
    return ir
end
return Mod
