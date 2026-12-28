--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Ops.LinearAlgebra
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local Enums = Types.Enums

local function shapeStr(t: Types.Tensor): string
    return table.concat(t.shape, "x")
end
local function validateMatmul(ins, ctx)
    assert(#ins == 2, "matmul needs 2 inputs")
    local a, b = ins[1] :: Types.Tensor, ins[2] :: Types.Tensor
    assert(a.ndim >= 1 and b.ndim >= 1, "matmul needs at least 1D inputs")
    if a.ndim == 2 and b.ndim == 2 then
        assert(a.shape[2] == b.shape[1], "matmul: inner mismatch [" .. shapeStr(a) .. "] @ [" .. shapeStr(b) .. "]")
    elseif a.ndim == 2 and b.ndim == 1 then
        assert(a.shape[2] == b.shape[1], "matmul: inner mismatch [" .. shapeStr(a) .. "] @ [" .. shapeStr(b) .. "]")
    elseif a.ndim == 1 and b.ndim == 2 then
        assert(a.shape[1] == b.shape[1], "matmul: inner mismatch [" .. shapeStr(a) .. "] @ [" .. shapeStr(b) .. "]")
    elseif a.ndim == 1 and b.ndim == 1 then
        assert(a.shape[1] == b.shape[1], "matmul: inner mismatch [" .. shapeStr(a) .. "] @ [" .. shapeStr(b) .. "]")
    end
end
local function validateDot(ins, ctx)
    assert(#ins == 2, "dot needs 2 inputs")
    local a, b = ins[1] :: Types.Tensor, ins[2] :: Types.Tensor
    assert(a.ndim == 1 and b.ndim == 1, "dot needs 1D inputs")
    assert(a.shape[1] == b.shape[1], "dot length mismatch: [" .. shapeStr(a) .. "] @ [" .. shapeStr(b) .. "]")
end
local function validateOuter(ins, ctx)
    assert(#ins == 2, "outer needs 2 inputs")
    local a, b = ins[1] :: Types.Tensor, ins[2] :: Types.Tensor
    assert(a.ndim == 1 and b.ndim == 1, "outer needs 1D inputs (any lengths)")
end
local function validateBmm(ins, ctx)
    assert(#ins == 2, "bmm needs 2 inputs")
    local a, b = ins[1] :: Types.Tensor, ins[2] :: Types.Tensor
    assert(a.ndim == 3 and b.ndim == 3, "bmm needs 3D inputs")
    assert(a.shape[1] == b.shape[1], "bmm batch mismatch: [" .. shapeStr(a) .. "] @ [" .. shapeStr(b) .. "]")
    assert(a.shape[3] == b.shape[2], "bmm inner mismatch: [" .. shapeStr(a) .. "] @ [" .. shapeStr(b) .. "]")
end
local function inferShapeMatmul(ins)
    local a, b = ins[1] :: Types.Tensor, ins[2] :: Types.Tensor
    if a.ndim==1 and b.ndim==1 then return {1} end
    if a.ndim==2 and b.ndim==2 then assert(a.shape[2]==b.shape[1]); return {a.shape[1], b.shape[2]} end
    if a.ndim==2 and b.ndim==1 then assert(a.shape[2]==b.shape[1]); return {a.shape[1]} end
    if a.ndim==1 and b.ndim==2 then assert(a.shape[1]==b.shape[1]); return {b.shape[2]} end
    return a.shape -- fallback
end
local defs = {
    {name="matmul", validate=validateMatmul, inferShape=inferShapeMatmul},
    {name="dot", validate=validateDot, inferShape=function(ins) return {1} end},
    {name="outer", validate=validateOuter, inferShape=function(ins) local a,b=ins[1]::Types.Tensor,ins[2]::Types.Tensor; return {a.shape[1], b.shape[1]} end},
    {name="bmm", validate=validateBmm, inferShape=function(ins) local a,b=ins[1]::Types.Tensor,ins[2]::Types.Tensor; return {a.shape[1], a.shape[2], b.shape[3]} end},
}
for _, d in ipairs(defs) do
    Operation.Register({
        name=d.name, differentiable=true, fusible=false,
        validate=d.validate,
        inferShape=d.inferShape,
        inferDType=function(ins) return (ins[1] :: Types.Tensor).dtype end,
        inferDevice=function() return Enums.Device.CPU end,
    })
end

local function selfShape(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
    return (inputs[1] :: Types.Tensor).shape
end
local function selfDType(inputs: Types.OperationInputs): Types.DType
    return (inputs[1] :: Types.Tensor).dtype
end
local function cpu(): Types.Device
    return Enums.Device.CPU
end

Operation.Register({
    name = "mv", differentiable = true, fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 2, "mv needs matrix and vector")
        local a = inputs[1] :: Types.Tensor
        local v = inputs[2] :: Types.Tensor
        assert(a.ndim == 2 and v.ndim == 1, "mv expects 2D matrix and 1D vector")
        assert(a.shape[2] == v.shape[1], "mv inner dimension mismatch")
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        return {(inputs[1] :: Types.Tensor).shape[1]}
    end,
    inferDType = selfDType,
    inferDevice = cpu,
})

Operation.Register({
    name = "addmm", differentiable = true, fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 3, "addmm needs input, mat1 and mat2")
        local selfT = inputs[1] :: Types.Tensor
        local m1 = inputs[2] :: Types.Tensor
        local m2 = inputs[3] :: Types.Tensor
        assert(selfT.ndim == 2 and m1.ndim == 2 and m2.ndim == 2, "addmm expects 2D tensors")
        assert(m1.shape[2] == m2.shape[1], "addmm inner dimension mismatch")
        assert(selfT.shape[1] == m1.shape[1] and selfT.shape[2] == m2.shape[2], "addmm input shape mismatch")
    end,
    inferShape = selfShape,
    inferDType = selfDType,
    inferDevice = cpu,
})

Operation.Register({
    name = "diag", differentiable = true, fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs >= 1, "diag needs input")
        local t = inputs[1] :: Types.Tensor
        assert(t.ndim == 1 or t.ndim == 2, "diag expects 1D or 2D tensor")
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        local t = inputs[1] :: Types.Tensor
        local k = ctx.offset or 0
        if t.ndim == 2 then
            local n, m = t.shape[1], t.shape[2]
            if k >= 0 then return {math.min(n, m - k)} else return {math.min(n + k, m)} end
        else
            local n = t.shape[1] + math.abs(k)
            return {n, n}
        end
    end,
    inferDType = selfDType,
    inferDevice = cpu,
})

for _, triName in ipairs({"triu", "tril"}) do
    Operation.Register({
        name = triName, differentiable = true, fusible = false,
        validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
            assert(#inputs >= 1, triName .. " needs input")
            assert((inputs[1] :: Types.Tensor).ndim >= 2, triName .. " needs at least 2D tensor")
        end,
        inferShape = selfShape,
        inferDType = selfDType,
        inferDevice = cpu,
    })
end

Operation.Register({
    name = "cross", differentiable = true, fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 2, "cross needs 2 tensors")
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        assert(a.ndim == b.ndim, "cross shape mismatch")
        for i = 1, a.ndim do assert(a.shape[i] == b.shape[i], "cross shape mismatch") end
        assert(a.shape[a.ndim] == 3, "cross expects size-3 vectors")
    end,
    inferShape = selfShape,
    inferDType = selfDType,
    inferDevice = cpu,
})

Operation.Register({
    name = "kron", differentiable = true, fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 2, "kron needs 2 tensors")
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        assert(a.ndim == 2 and b.ndim == 2, "kron v1 expects 2D tensors")
        assert(a.dtype == b.dtype, "kron: dtype mismatch")
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        return {a.shape[1] * b.shape[1], a.shape[2] * b.shape[2]}
    end,
    inferDType = selfDType,
    inferDevice = cpu,
})

Operation.Register({
    name = "cdist", differentiable = true, fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 2, "cdist needs 2 tensors")
        local a = inputs[1] :: Types.Tensor
        local b = inputs[2] :: Types.Tensor
        assert(a.ndim == 2 and b.ndim == 2, "cdist v1 expects 2D tensors")
        assert(a.shape[2] == b.shape[2], "cdist feature mismatch")
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        return {(inputs[1] :: Types.Tensor).shape[1], (inputs[2] :: Types.Tensor).shape[1]}
    end,
    inferDType = selfDType,
    inferDevice = cpu,
})

Operation.Register({
    name = "pdist", differentiable = true, fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs >= 1, "pdist needs input")
        assert((inputs[1] :: Types.Tensor).ndim == 2, "pdist v1 expects a 2D tensor")
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        local n = (inputs[1] :: Types.Tensor).shape[1]
        return {(n * (n - 1)) / 2}
    end,
    inferDType = selfDType,
    inferDevice = cpu,
})

Operation.Register({
    name = "bilinear", differentiable = true, fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 3 or #inputs == 4, "bilinear needs x1, x2, weight and optional bias")
        local x1 = inputs[1] :: Types.Tensor
        local x2 = inputs[2] :: Types.Tensor
        local w = inputs[3] :: Types.Tensor
        assert(x1.ndim == 2 and x2.ndim == 2, "bilinear v1 expects 2D inputs")
        assert(x1.shape[1] == x2.shape[1], "bilinear batch mismatch")
        assert(w.ndim == 3, "bilinear weight must be 3D [O,I1,I2]")
        assert(w.shape[2] == x1.shape[2] and w.shape[3] == x2.shape[2], "bilinear feature mismatch")
        if #inputs == 4 and typeof(inputs[4]) == "table" then
            assert((inputs[4] :: Types.Tensor).numel == w.shape[1], "bilinear bias mismatch")
        end
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        return {(inputs[1] :: Types.Tensor).shape[1], (inputs[3] :: Types.Tensor).shape[1]}
    end,
    inferDType = selfDType,
    inferDevice = cpu,
})
return {}
