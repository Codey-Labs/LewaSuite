--!strict
--////////////////////////////////////////////////////////////////////
-- Device
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Types)
type Device = Types.Device
local Enums = Types.Enums

local Device = {}

function Device.Default(): Device
    return Enums.Device.CPU
end

function Device.IsValid(d: Device): boolean
    return d == Enums.Device.CPU or d == Enums.Device.Auto or d == Enums.Device.CUDA
end

function Device.ToString(d: Device): string
    return tostring(d)
end

return Device
