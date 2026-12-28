--!strict
local Types = require(script.Parent.Parent.Types)
--////////////////////////////////////////////////////////////////////
-- Execution.Dispatcher  deterministic kernel selection
--////////////////////////////////////////////////////////////////////
local Registry = require(script.Parent.Parent.Kernels.Registry)

local Dispatcher = {}

function Dispatcher.Dispatch(opName: string, dtype: Types.DType, device: Types.Device, ctx: Types.ExecutionContext)
    local k = Registry.FindFor(opName, dtype, device)
    if k then return k end
    error("No kernel found for "..opName.." dtype "..tostring(dtype))
end

return Dispatcher
