--!strict
--////////////////////////////////////////////////////////////////////
-- Ops.Arithmetic
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local ExecShape = require(script.Parent.Parent.Execution.Shape)
local ExecDType = require(script.Parent.Parent.Execution.DType)
local Enums = Types.Enums

local function validateBinary(inputs, ctx)
    assert(#inputs >=2, "Binary op needs 2 inputs")
end

local function inferShapeBinary(inputs)
    local a = inputs[1]
    local b = inputs[2]
    -- handle number scalar case? but we pass tensors only here
    if type(a) == "number" or type(b) == "number" then
        -- scalar broadcast: return shape of tensor
        if type(a) == "number" then return (b :: Types.Tensor).shape end
        if type(b) == "number" then return (a :: Types.Tensor).shape end
    end
    local aShape = (a :: Types.Tensor).shape
    local bShape = (b :: Types.Tensor).shape
    return ExecShape.InferBinary(aShape, bShape)
end

local function inferDTypeBinary(inputs)
    local a = inputs[1]
    local b = inputs[2]
    local aD = if type(a)=="number" then Enums.DType.Float32 else (a :: Types.Tensor).dtype
    local bD = if type(b)=="number" then Enums.DType.Float32 else (b :: Types.Tensor).dtype
    return ExecDType.InferBinary(aD, bD)
end

local function inferDeviceBinary(inputs)
    return Enums.Device.CPU
end

local defs = {
    { name="add", differentiable=true, fusible=true },
    { name="sub", differentiable=true, fusible=true },
    { name="mul", differentiable=true, fusible=true },
    { name="div", differentiable=true, fusible=true },
    { name="pow", differentiable=true, fusible=false },
    { name="neg", differentiable=true, fusible=true },
}

for _,d in ipairs(defs) do
    if d.name == "neg" or d.name == "pow" then
        Operation.Register({
            name=d.name,
            differentiable=d.differentiable,
            fusible=d.fusible,
            validate=function(inputs, ctx) assert(#inputs>=1) end,
            inferShape=function(inputs) return (inputs[1] :: Types.Tensor).shape end,
            inferDType=function(inputs) return (inputs[1] :: Types.Tensor).dtype end,
            inferDevice=function(inputs) return Enums.Device.CPU end,
        })
    else
        Operation.Register({
            name=d.name,
            differentiable=d.differentiable,
            fusible=d.fusible,
            validate=validateBinary,
            inferShape=inferShapeBinary,
            inferDType=inferDTypeBinary,
            inferDevice=inferDeviceBinary,
        })
    end
end

return {}
