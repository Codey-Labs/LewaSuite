--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Ops.Math  pointwise math unaries (first-class Router ops)
--
-- Promotes the map-based math library (sin/cos/...) to canonical
-- operations so graphs capture them, fusion composes them, Actors run
-- them, in_place redirects them, and Autograd differentiates them.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local Enums = Types.Enums
local function validateUnary(inputs, ctx) assert(#inputs >= 1) end
local function validateClamp(inputs, ctx)
    assert(#inputs >= 1)
    assert(ctx.minV ~= nil and ctx.maxV ~= nil, "clamp needs minV/maxV")
end
local function inferSelfShape(inputs) return (inputs[1] :: Types.Tensor).shape end
local function inferSelfDType(inputs) return (inputs[1] :: Types.Tensor).dtype end
local function inferCPU(inputs) return Enums.Device.CPU end
local diff = {"sin", "cos", "tan", "exp", "log", "sqrt", "abs", "square", "reciprocal", "log2", "log10", "log1p"}
local nodiff = {"sign", "floor", "ceil", "frac"}
for _, name in ipairs(diff) do
    Operation.Register({
        name = name,
        differentiable = true,
        fusible = true,
        validate = validateUnary,
        inferShape = inferSelfShape,
        inferDType = inferSelfDType,
        inferDevice = inferCPU,
    })
end
for _, name in ipairs(nodiff) do
    Operation.Register({
        name = name,
        differentiable = false,
        fusible = true,
        validate = validateUnary,
        inferShape = inferSelfShape,
        inferDType = inferSelfDType,
        inferDevice = inferCPU,
    })
end
-- Task 104: round carries ndigits and a tie mode in ctx, so it cannot be fused through the
-- parameterless scalar-function program; the Router still runs its kernel and captures params.
Operation.Register({
    name = "round",
    differentiable = false,
    fusible = false,
    validate = validateUnary,
    inferShape = inferSelfShape,
    inferDType = inferSelfDType,
    inferDevice = inferCPU,
})
Operation.Register({
    name = "clamp",
    differentiable = true,
    fusible = false,
    validate = validateClamp,
    inferShape = inferSelfShape,
    inferDType = inferSelfDType,
    inferDevice = inferCPU,
})
return {}