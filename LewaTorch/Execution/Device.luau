--!strict
local Types = require(script.Parent.Parent.Types)
local Device = {}
function Device.Infer(a, b)
    return Types.Enums.Device.CPU
end
return Device
