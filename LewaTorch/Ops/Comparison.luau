--!strict
local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local ExecShape = require(script.Parent.Parent.Execution.Shape)
local Enums = Types.Enums

local function validateBinary(inputs, ctx) assert(#inputs>=2) end
local function inferShapeBinary(inputs)
    local a = inputs[1]; local b = inputs[2]
    local aShape = if type(a)=="number" then (b :: Types.Tensor).shape else (a :: Types.Tensor).shape
    local bShape = if type(b)=="number" then (a :: Types.Tensor).shape else (b :: Types.Tensor).shape
    if type(a)=="number" or type(b)=="number" then
        if type(a)=="number" then return (b :: Types.Tensor).shape end
        if type(b)=="number" then return (a :: Types.Tensor).shape end
    end
    return ExecShape.InferBinary((a :: Types.Tensor).shape, (b :: Types.Tensor).shape)
end
local ops = {"eq","ne","lt","le","gt","ge"}
for _,name in ipairs(ops) do
    Operation.Register({
        name=name,
        differentiable=false,
        fusible=false,
        validate=validateBinary,
        inferShape=inferShapeBinary,
        inferDType=function(inputs) return Enums.DType.Bool end,
        inferDevice=function() return Enums.Device.CPU end,
    })
end
return {}
