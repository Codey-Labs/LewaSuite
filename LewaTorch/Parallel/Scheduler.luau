--!strict
--////////////////////////////////////////////////////////////////////
-- Parallel.Scheduler
--////////////////////////////////////////////////////////////////////

local Partition = require(script.Parent.Partition)
local Types = require(script.Parent.Parent.Types)
local Enums = Types.Enums
local Custom = require(script.Parent.Parent.Kernels.Custom)
local OperationMod = require(script.Parent.Parent.Execution.Operation)
local Scheduler = {}

function Scheduler.ClearQueues(): number
    -- Scheduler has no persistent queue; WorkerPool owns the only long-lived task state.
    return 0
end

function Scheduler.Execute(kernel: Types.Kernel, ctx: Types.KernelContext): ()
    local total
    local outShape
    local dtype
    local outDtype: Types.DType? = nil
    if ctx.outputs[1] then
        total = ctx.outputs[1].numel
        -- Correct pre-allocated shape for reductions/matmuls if wrong
        local a = ctx.inputs[1] :: Types.Tensor
        if a and (kernel.name=="sum" or kernel.name=="mean" or kernel.name=="max" or kernel.name=="min" or kernel.name=="prod" or kernel.name=="argmax" or kernel.name=="argmin" or kernel.name=="all" or kernel.name=="any") then
            local expected: {number}
            if ctx.execution and ctx.execution.dim then
                local dim = ctx.execution.dim
                local keepdim = ctx.execution.keepdim
                expected = {}
                if keepdim then expected = table.clone(a.shape); expected[dim]=1 else for i=1,#a.shape do if i~=dim then table.insert(expected, a.shape[i]) end end end
            else
                -- Task 174fm: a no-dim reduction, or one that removes every axis, is 0D (shape {}).
                expected = {}
            end
            if #expected ~= #ctx.outputs[1].shape or table.concat(expected,",") ~= table.concat(ctx.outputs[1].shape,",") then
                local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
                local expectedDtype = if kernel.name=="argmax" or kernel.name=="argmin" then Enums.DType.Int64 elseif kernel.name=="all" or kernel.name=="any" then Enums.DType.Bool else a.dtype
                local out = Tensor.new(expected, {dtype=expectedDtype})
                ctx.outputs[1]=out
                total = out.numel
            end
        elseif kernel.name=="conv_transpose2d" or kernel.name=="conv_transpose3d" or kernel.name=="adaptive_avg_pool2d" or kernel.name=="adaptive_max_pool2d" or kernel.name=="adaptive_avg_pool3d" or kernel.name=="adaptive_max_pool3d" or kernel.name=="pad" or kernel.name=="bilinear" or kernel.name=="ctc" or kernel.name=="conv2d" or kernel.name=="max_pool2d" or kernel.name=="avg_pool2d" or kernel.name=="conv3d" or kernel.name=="max_pool3d" or kernel.name=="avg_pool3d" or kernel.name=="kron" or kernel.name=="cdist" or kernel.name=="pdist" or kernel.name=="bilinear" or kernel.name=="ctc" or kernel.name=="where" or kernel.name=="masked_fill" or kernel.name=="index_select" or kernel.name=="gather" or kernel.name=="isclose" or kernel.name=="masked_select" or kernel.name=="eq" or kernel.name=="ne" or kernel.name=="lt" or kernel.name=="le" or kernel.name=="gt" or kernel.name=="ge" or kernel.name=="diag" or kernel.name=="triu" or kernel.name=="tril" or kernel.name=="cross" then
            local OperationMod = require(script.Parent.Parent.Execution.Operation)
            local def = OperationMod.Get(kernel.name)
            if def then
                local expected = def.inferShape(ctx.inputs, ctx.execution)
                if #expected ~= #ctx.outputs[1].shape or table.concat(expected,",") ~= table.concat(ctx.outputs[1].shape,",") then
                    local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
                    local out = Tensor.new(expected, {dtype=def.inferDType(ctx.inputs)})
                    ctx.outputs[1]=out
                    total = out.numel
                end
            end
        elseif kernel.name=="matmul" and a and ctx.inputs[2] then
            local b = ctx.inputs[2] :: Types.Tensor
            local expected = {a.shape[1], b.shape[2]}
            if #ctx.outputs[1].shape~=2 or ctx.outputs[1].shape[1]~=expected[1] or ctx.outputs[1].shape[2]~=expected[2] then
                local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
                local out = Tensor.new(expected, {dtype=a.dtype})
                ctx.outputs[1]=out
                total = out.numel
            end
        end
    else
        -- Need to infer output shape and allocate
        local a = ctx.inputs[1] :: Types.Tensor
        local b = ctx.inputs[2] :: Types.Tensor
        local ShapeMod = require(script.Parent.Parent.Core.Tensor.Shape)
        local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
        local ExecShape = require(script.Parent.Parent.Execution.Shape)
        local Promote = require(script.Parent.Parent.Core.DType.Promote)
        if kernel.name=="matmul" and b then
            outShape = {a.shape[1], b.shape[2]}
        elseif kernel.name=="outer" and b then
            outShape = {a.shape[1], b.shape[1]}
        elseif kernel.name=="mv" and b then
            outShape = {a.shape[1]}
        elseif kernel.name=="bmm" and b then
            outShape = {a.shape[1], a.shape[2], b.shape[3]}
        elseif kernel.name=="addmm" then
            outShape = table.clone(a.shape)
        elseif kernel.name=="dot" then
            outShape = {1}
        elseif (kernel.name=="sum" or kernel.name=="mean" or kernel.name=="max" or kernel.name=="min" or kernel.name=="prod" or kernel.name=="argmax" or kernel.name=="argmin" or kernel.name=="all" or kernel.name=="any") then
            if ctx.execution and ctx.execution.dim then
                local dim = ctx.execution.dim
                local keepdim = ctx.execution.keepdim
                if keepdim then outShape = table.clone(a.shape); outShape[dim]=1 else outShape={}; for i=1,#a.shape do if i~=dim then table.insert(outShape, a.shape[i]) end end end
            else
                -- Task 174fm: a no-dim reduction, or one that removes every axis, is 0D (shape {}).
                outShape = {}
            end
        elseif kernel.name=="conv2d" or kernel.name=="max_pool2d" or kernel.name=="avg_pool2d" or kernel.name=="conv3d" or kernel.name=="max_pool3d" or kernel.name=="avg_pool3d" or kernel.name=="conv_transpose2d" or kernel.name=="conv_transpose3d" or kernel.name=="adaptive_avg_pool2d" or kernel.name=="adaptive_max_pool2d" or kernel.name=="adaptive_avg_pool3d" or kernel.name=="adaptive_max_pool3d" or kernel.name=="pad" or kernel.name=="kron" or kernel.name=="cdist" or kernel.name=="pdist" or kernel.name=="bilinear" or kernel.name=="ctc" or kernel.name=="where" or kernel.name=="masked_fill" or kernel.name=="index_select" or kernel.name=="gather" or kernel.name=="isclose" or kernel.name=="masked_select" or kernel.name=="eq" or kernel.name=="ne" or kernel.name=="lt" or kernel.name=="le" or kernel.name=="gt" or kernel.name=="ge" or kernel.name=="diag" or kernel.name=="triu" or kernel.name=="tril" or kernel.name=="cross" then
            local OperationMod = require(script.Parent.Parent.Execution.Operation)
            local def2 = OperationMod.Get(kernel.name)
            if def2 then
                outShape = def2.inferShape(ctx.inputs, ctx.execution)
                outDtype = def2.inferDType(ctx.inputs)
            else
                outShape = a.shape
            end
        elseif Custom.IsCustom(kernel.name) then
            local cdef = OperationMod.Get(kernel.name)
            if cdef then
                outShape = cdef.inferShape(ctx.inputs, ctx.execution)
                outDtype = cdef.inferDType(ctx.inputs)
            end
        elseif b then
            outShape = ExecShape.Broadcast(a.shape, b.shape) or a.shape
            -- Task 174bp: binary elementwise output follows the wider dtype, not the left operand.
            outDtype = Promote.Promote(a.dtype, b.dtype)
        else
            outShape = a.shape
        end
        dtype = a.dtype
        if outDtype ~= nil then
            dtype = outDtype
        elseif kernel.name=="argmax" or kernel.name=="argmin" then
            dtype = Enums.DType.Int64
        elseif kernel.name=="all" or kernel.name=="any" or kernel.name=="isnan" or kernel.name=="isinf" or kernel.name=="isfinite" then
            dtype = Enums.DType.Bool
        end
        local out = Tensor.new(outShape, {dtype=dtype})
        ctx.outputs[1] = out
        total = out.numel
    end
    local workers = 0
    if ctx.execution and ctx.execution.Parallel and ctx.execution.Parallel.Workers then
        workers = ctx.execution.Parallel.Workers
    end
    if workers <= 0 then
        kernel:execute(ctx)
        return
    end
    -- Prefer real Actor workers; fall back to in-thread partitions.
    local ActorDispatch = require(script.Parent.ActorDispatch)
    if ActorDispatch.TryExecute(kernel, ctx, workers) then return end
    local ranges = Partition.ByWorkers(total, workers)
    for _,range in ipairs(ranges) do
        local subCtx = {
            execution = ctx.execution,
            inputs = ctx.inputs,
            outputs = ctx.outputs,
            workRange = range,
        }
        kernel:execute(subCtx)
    end
end

return Scheduler
