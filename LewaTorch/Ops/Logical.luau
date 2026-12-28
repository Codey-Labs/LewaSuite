--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Ops.Logical
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local ExecShape = require(script.Parent.Parent.Execution.Shape)
local Enums = Types.Enums

local function validateBinary(ins, ctx)
    assert(#ins >= 2, "Binary logical needs 2 inputs")
end
local function inferShapeBinary(ins)
    local a, b = ins[1], ins[2]
    if type(a)=="number" or type(b)=="number" then
        if type(a)=="number" then return (b :: Types.Tensor).shape end
        return (a :: Types.Tensor).shape
    end
    return ExecShape.Broadcast((a :: Types.Tensor).shape, (b :: Types.Tensor).shape)
end
local ops = {"and_", "or_", "xor", "not"}
for _, name in ipairs(ops) do
    Operation.Register({
        name=name,
        differentiable=false,
        fusible=false,
        validate=if name=="not" then function(ins) assert(#ins>=1) end else validateBinary,
        inferShape=if name=="not" then function(ins) return (ins[1] :: Types.Tensor).shape end else inferShapeBinary,
        inferDType=function() return Enums.DType.Bool end,
        inferDevice=function() return Enums.Device.CPU end,
    })
end
for _, name in ipairs({"isnan", "isinf", "isfinite"}) do
    Operation.Register({
        name=name,
        differentiable=false,
        fusible=false,
        validate=function(ins) assert(#ins>=1) end,
        inferShape=function(ins) return (ins[1] :: Types.Tensor).shape end,
        inferDType=function() return Enums.DType.Bool end,
        inferDevice=function() return Enums.Device.CPU end,
    })
end
return {}
