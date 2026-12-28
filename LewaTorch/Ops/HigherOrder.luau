--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Ops.HigherOrder  closure ops + the capture output marker
--
-- map/map2/sum_expr carry arbitrary Lua closures, so they execute
-- Tensor-side (never in kernels/Actors) and replay through adapters.
-- They still need Operation definitions: graph validation re-infers
-- every node's shape/dtype through its def. All non-differentiable
-- (closures wire no backward rules, matching eager). "output" is the
-- capture-emitted passthrough marker, defined here so it validates too.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local Enums = Types.Enums
local function validateUnary(inputs, ctx) assert(#inputs >= 1) end
local function validateBinary(inputs, ctx) assert(#inputs >= 2) end
local function inferSelfShape(inputs) return (inputs[1] :: Types.Tensor).shape end
local function inferSelfDType(inputs) return (inputs[1] :: Types.Tensor).dtype end
local function inferCPU(inputs) return Enums.Device.CPU end
local function inferSumExprShape(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
    local t = inputs[1] :: Types.Tensor
    local dim = ctx.dim
    -- Task 174fm: removing all axes yields a 0D scalar, shape {}.
    if dim == nil then return {} end
    local red: {[number]: boolean} = {}
    for _, d in ipairs(dim :: {number}) do red[d] = true end
    local out: Types.Shape = {}
    for d = 1, #t.shape do if not red[d] then table.insert(out, t.shape[d]) end end
    return out
end
for _, name in ipairs({"map", "map2", "sum_expr", "output"}) do
    Operation.Register({
        name = name,
        differentiable = false,
        fusible = false,
        validate = if name == "map2" then validateBinary else validateUnary,
        inferShape = if name == "sum_expr" then inferSumExprShape else inferSelfShape,
        inferDType = inferSelfDType,
        inferDevice = inferCPU,
    })
end
return {}