--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Ops.Indexing
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local ExecShape = require(script.Parent.Parent.Execution.Shape)
local Promote = require(script.Parent.Parent.Core.DType.Promote)
local Enums = Types.Enums

local function cpuDevice(): Types.Device
    return Enums.Device.CPU
end

Operation.Register({
    name = "where",
    differentiable = true,
    fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 3, "where needs condition, x, y")
        local c = inputs[1] :: Types.Tensor
        local x = inputs[2] :: Types.Tensor
        local y = inputs[3] :: Types.Tensor
        assert(c.shape ~= nil and x.shape ~= nil and y.shape ~= nil, "where needs 3 tensors")
        -- Task 736: a Float mask is a common mistake, so the message names the fix.
        assert(c.dtype == Enums.DType.Bool, "where: condition must be a Bool mask, build one with :gt/:lt/:eq (got " .. tostring(c.dtype) .. ")")
        local okB = pcall(function()
            ExecShape.InferBinary(ExecShape.InferBinary(c.shape, x.shape), y.shape)
        end)
        assert(okB, "where shapes not broadcast-compatible: cond[" .. table.concat(c.shape, "x") .. "] x[" .. table.concat(x.shape, "x") .. "] y[" .. table.concat(y.shape, "x") .. "]")
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        local c = inputs[1] :: Types.Tensor
        local x = inputs[2] :: Types.Tensor
        local y = inputs[3] :: Types.Tensor
        return ExecShape.InferBinary(ExecShape.InferBinary(c.shape, x.shape), y.shape)
    end,
    inferDType = function(inputs: Types.OperationInputs): Types.DType
        local x = inputs[2] :: Types.Tensor
        local y = inputs[3] :: Types.Tensor
        return Promote.Promote(x.dtype, y.dtype)
    end,
    inferDevice = cpuDevice,
})

Operation.Register({
    name = "masked_fill",
    differentiable = true,
    fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 2, "masked_fill needs input and mask")
        local t = inputs[1] :: Types.Tensor
        local m = inputs[2] :: Types.Tensor
        assert(t.numel == m.numel, "masked_fill: mask must have same numel as input")
        -- Task 736: same as where - say what to pass, not just what was wrong.
        assert(m.dtype == Enums.DType.Bool, "masked_fill: mask must be a Bool mask, build one with :gt/:lt/:eq (got " .. tostring(m.dtype) .. ")")
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        return (inputs[1] :: Types.Tensor).shape
    end,
    inferDType = function(inputs: Types.OperationInputs): Types.DType
        return (inputs[1] :: Types.Tensor).dtype
    end,
    inferDevice = cpuDevice,
})

Operation.Register({
    name = "index_select",
    differentiable = true,
    fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 2, "index_select needs input and indices")
        local t = inputs[1] :: Types.Tensor
        local idx = inputs[2] :: Types.Tensor
        local dim = ctx.dim
        assert(dim ~= nil and dim >= 1 and dim <= t.ndim, "index_select dim out of range")
        assert(idx.ndim == 1, "index_select indices must be 1D")
        local idt = idx.dtype
        local isInt = idt == Enums.DType.Int8 or idt == Enums.DType.Int16 or idt == Enums.DType.Int32 or idt == Enums.DType.Int64 or idt == Enums.DType.UInt8 or idt == Enums.DType.UInt16 or idt == Enums.DType.UInt32 or idt == Enums.DType.UInt64
        assert(isInt, "index_select indices must be integer dtype, got " .. tostring(idt))
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        local t = inputs[1] :: Types.Tensor
        local idx = inputs[2] :: Types.Tensor
        local dim = ctx.dim
        local out = table.clone(t.shape)
        out[dim] = idx.shape[1]
        return out
    end,
    inferDType = function(inputs: Types.OperationInputs): Types.DType
        return (inputs[1] :: Types.Tensor).dtype
    end,
    inferDevice = cpuDevice,
})

Operation.Register({
    name = "gather",
    differentiable = true,
    fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 2, "gather needs input and index")
        local t = inputs[1] :: Types.Tensor
        local idx = inputs[2] :: Types.Tensor
        local dim = ctx.dim
        assert(dim ~= nil and dim >= 1 and dim <= t.ndim, "gather dim out of range")
        assert(idx.ndim == t.ndim, "gather index must have same ndim as input")
        local idt = idx.dtype
        local isInt = idt == Enums.DType.Int8 or idt == Enums.DType.Int16 or idt == Enums.DType.Int32 or idt == Enums.DType.Int64 or idt == Enums.DType.UInt8 or idt == Enums.DType.UInt16 or idt == Enums.DType.UInt32 or idt == Enums.DType.UInt64
        if not isInt then
            -- LewaTorch has no integer dtype inference on new(), so a label/
            -- class-index tensor built from a plain table arrives as float.
            -- Accept float indices whose values are all integral rather than
            -- forcing callers to hunt for an int cast that does not exist.
            assert(idt == Enums.DType.Float32 or idt == Enums.DType.Float64 or idt == Enums.DType.Float16, "gather indices must be integer dtype, got " .. tostring(idt))
            local flat = idx:to_table()
            for fi = 1, #flat do
                local fv = flat[fi]
                assert(fv == math.floor(fv), "gather indices must be integral, got " .. tostring(fv))
            end
        end
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        return (inputs[2] :: Types.Tensor).shape
    end,
    inferDType = function(inputs: Types.OperationInputs): Types.DType
        return (inputs[1] :: Types.Tensor).dtype
    end,
    inferDevice = cpuDevice,
})

Operation.Register({
    name = "isclose",
    differentiable = false,
    fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 2, "isclose needs 2 tensors")
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        return ExecShape.InferBinary((inputs[1] :: Types.Tensor).shape, (inputs[2] :: Types.Tensor).shape)
    end,
    inferDType = function(inputs: Types.OperationInputs): Types.DType
        return Enums.DType.Bool
    end,
    inferDevice = cpuDevice,
})

Operation.Register({
    name = "masked_select",
    differentiable = false,
    fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 2, "masked_select needs input and mask")
        local t = inputs[1] :: Types.Tensor
        local m = inputs[2] :: Types.Tensor
        assert(t.numel == m.numel, "masked_select: mask must have same numel as input")
    end,
    -- Upper bound: kernel replaces the output with the exact {count} tensor.
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        return (inputs[1] :: Types.Tensor).shape
    end,
    inferDType = function(inputs: Types.OperationInputs): Types.DType
        return (inputs[1] :: Types.Tensor).dtype
    end,
    inferDevice = cpuDevice,
})

Operation.Register({
    name = "scatter",
    differentiable = false,
    fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 3, "scatter needs input, index and src")
        local t = inputs[1] :: Types.Tensor
        local idx = inputs[2] :: Types.Tensor
        local dim = ctx.dim
        assert(dim ~= nil and dim >= 1 and dim <= t.ndim, "scatter dim out of range")
        assert(idx.ndim == t.ndim, "scatter index must have same ndim as input")
        local sr = inputs[3] :: Types.Tensor
        assert(#sr.shape == #idx.shape, "scatter: src must have the same shape as index")
        for di = 1, #idx.shape do
            if sr.shape[di] ~= idx.shape[di] then
                error("scatter: src must have the same shape as index")
            end
        end
        local idt = idx.dtype
        local isInt = idt == Enums.DType.Int8 or idt == Enums.DType.Int16 or idt == Enums.DType.Int32 or idt == Enums.DType.Int64 or idt == Enums.DType.UInt8 or idt == Enums.DType.UInt16 or idt == Enums.DType.UInt32 or idt == Enums.DType.UInt64
        if not isInt then
            -- see gather: new() has no integer dtype inference, so accept floats
            -- that are all integral and reject fractional ones loudly
            assert(idt == Enums.DType.Float32 or idt == Enums.DType.Float64 or idt == Enums.DType.Float16, "scatter indices must be integer dtype, got " .. tostring(idt))
            local flat = idx:to_table()
            for fi = 1, #flat do
                local fv = flat[fi]
                assert(fv == math.floor(fv), "scatter indices must be integral, got " .. tostring(fv))
            end
        end
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        return (inputs[1] :: Types.Tensor).shape
    end,
    inferDType = function(inputs: Types.OperationInputs): Types.DType
        return (inputs[1] :: Types.Tensor).dtype
    end,
    inferDevice = cpuDevice,
})
return {}