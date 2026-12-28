--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Execution.OutputMode  enum re-export + helpers
--////////////////////////////////////////////////////////////////////
local Types=require(script.Parent.Parent.Types)
local Enums=Types.Enums
local OutputMode={}
OutputMode.Allocate=Enums.OutputMode.Allocate
OutputMode.Explicit=Enums.OutputMode.Explicit
OutputMode.InplaceSelf=Enums.OutputMode.InplaceSelf
OutputMode.Reuse=Enums.OutputMode.Reuse
function OutputMode.IsAllocate(m) return m==Enums.OutputMode.Allocate end
function OutputMode.IsInplace(m) return m==Enums.OutputMode.InplaceSelf end
return OutputMode
