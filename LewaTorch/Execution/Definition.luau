--!strict
local Definition = {}
function Definition.New(name, differentiable, fusible, validate, inferShape, inferDType, inferDevice)
    return {
        name = name,
        differentiable = differentiable,
        fusible = fusible,
        validate = validate or function() end,
        inferShape = inferShape or function() return {} end,
        inferDType = inferDType or function() return nil end,
        inferDevice = inferDevice or function() return nil end,
    }
end
return Definition
