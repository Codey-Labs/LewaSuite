--!strict
local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local Enums = Types.Enums

local function validate(inputs, ctx)
    assert(#inputs >= 1, "reduction needs input")
    local t = inputs[1] :: Types.Tensor
    local dim = ctx.dim
    if dim ~= nil then
        assert(type(dim) == "number" and dim == dim and dim ~= math.huge and dim ~= -math.huge and dim == math.floor(dim),
            "reduction dim must be an integer, got " .. tostring(dim))
        assert(dim >= 1 and dim <= t.ndim, "reduction dim out of range for shape [" .. table.concat(t.shape, "x") .. "]")
    end
end
local function validateArgmax(inputs, ctx)
    validate(inputs, ctx)
    local t = inputs[1] :: Types.Tensor
    local dim = ctx.dim
    if dim == nil then
        assert(t.numel > 0, "argmax/argmin: input tensor has no elements")
    else
        assert(t.shape[dim] >= 1, "argmax/argmin: reduction dim " .. tostring(dim) .. " has size 0")
    end
end

local function reducedShape(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
    local t = inputs[1] :: Types.Tensor
    local dim = ctx.dim
    local keepdim = ctx.keepdim
    -- Task 174fm: one 0D rule for every reduction. Removing all axes (or asking
    -- for a no-dim reduction) returns a 0D scalar tensor, shape {}.
    if dim == nil then return {} end
    local nd = (t :: Types.Tensor).ndim or #(t.shape)
    assert(dim >= 1 and dim <= nd, "Reduction dim out of range")
    if keepdim then
        local out = table.clone(t.shape)
        out[dim] = 1
        return out
    else
        local out: {number} = {}
        for i = 1, #t.shape do
            if i ~= dim then table.insert(out, t.shape[i]) end
        end
        return out
    end
end
for _,name in ipairs({"sum","mean","max","min","prod","var","std","norm"}) do
    Operation.Register({
        name=name,
        differentiable=true,
        fusible=false,
        validate=validate,
        inferShape=reducedShape,
        inferDType=function(inputs) return (inputs[1] :: Types.Tensor).dtype end,
        inferDevice=function() return Enums.Device.CPU end,
    })
end
Operation.Register({
    name="cumsum",
    differentiable=true,
    fusible=false,
    validate=validate,
    inferShape=function(inputs)
        local t = inputs[1] :: Types.Tensor
        return table.clone(t.shape)
    end,
    inferDType=function(inputs) return (inputs[1] :: Types.Tensor).dtype end,
    inferDevice=function() return Enums.Device.CPU end,
})
Operation.Register({
    name="cumprod",
    differentiable=true,
    fusible=false,
    validate=validate,
    inferShape=function(inputs)
        local t = inputs[1] :: Types.Tensor
        return table.clone(t.shape)
    end,
    inferDType=function(inputs) return (inputs[1] :: Types.Tensor).dtype end,
    inferDevice=function() return Enums.Device.CPU end,
})
for _, name in ipairs({"argmax", "argmin"}) do
    Operation.Register({
        name=name,
        differentiable=false,
        fusible=false,
        validate=validateArgmax,
        inferShape=reducedShape,
        inferDType=function(): Types.DType return Enums.DType.Int64 end,
        inferDevice=function() return Enums.Device.CPU end,
    })
end
for _, name in ipairs({"all", "any"}) do
    Operation.Register({
        name=name,
        differentiable=false,
        fusible=false,
        validate=validate,
        inferShape=reducedShape,
        inferDType=function(): Types.DType return Enums.DType.Bool end,
        inferDevice=function() return Enums.Device.CPU end,
    })
end
return {}
