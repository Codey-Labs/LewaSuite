--!strict
--////////////////////////////////////////////////////////////////////
-- Parallel.ActorDispatch  run one kernel across Actors, or decline
--
-- Returns true when Actors executed the whole output. Returns false
-- (never errors) when Actors are unavailable or the tensors are
-- unsuitable, so the Scheduler falls back to in-thread partitions with
-- identical math. Per-task failures inside a dispatched run ARE loud.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Partition = require(script.Parent.Partition)
local Params = require(script.Parent.Parent.Execution.Params)
local Transport = require(script.Parent.Transport)
local WorkerPool = require(script.Parent.WorkerPool)
local ActorDispatch = {}
local warnedYield = false
function ActorDispatch.TryExecute(kernel: Types.Kernel, ctx: Types.KernelContext, workers: number): boolean
    -- Fast, silent declines (expected outside play / unsuitable tensors).
    -- Metamethods (__add/__mul/...) run on non-yieldable threads, as does a
    -- boot-fresh server thread before its first yield -- and Actor Submit
    -- must block-wait for worker results (busy-spinning would deadlock
    -- the response handlers), so those paths always use in-thread
    -- partitions with identical math. Method calls (:add/:mul) on a
    -- yieldable thread can use Actors. This decline is silent by default;
    -- the explicit-Workers warn below fires once per session.
    if not coroutine.isyieldable() then
        if not warnedYield then
            warnedYield = true
            warn("[LewaTorch] parallel skipped for '" .. kernel.name .. "' (Workers=" .. tostring(workers) .. "): current thread cannot yield (operator syntax, or a fresh boot thread before its first task.wait()); using in-thread math. Use method calls after task.wait() for Actor workers. (shown once)")
        end
        return false
    end
    local out1 = ctx.outputs[1]
    if out1 == nil then return false end
    if not out1:is_contiguous() then return false end
    if out1.numel == 0 then return true end
    -- Size gate (measured crossover): below ~1M output elements the
    -- dispatch + message fixed cost always exceeds in-thread math. Decline
    -- BEFORE Ensure so small ops never trigger a pool boot.
    -- (Big dense-linears take the DataParallel cached path instead.)
    if out1.numel < 1000000 then return false end
    -- Loud failures from here on (pool exists but broke mid-flight).
    local ok, ran = pcall(function(): boolean
        local total = out1.numel
        if not WorkerPool.Ensure(workers) then error("actor pool unavailable") end
        local ranges = Partition.ByWorkers(total, workers)
        local execParams = Params.Extract(ctx.execution)
        local inPayloads: {Types.TensorPayload} = {}
        for _, inp in ipairs(ctx.inputs) do
            table.insert(inPayloads, Transport.EncodeTensor(inp))
        end
        local tasks: {Types.ParallelTask} = {}
        for i, range in ipairs(ranges) do
            if range[2] > range[1] then
                table.insert(tasks, {
                    id = i,
                    kernel = kernel.name,
                    outShape = table.clone(out1.shape),
                    outDtypeName = tostring(out1.dtype),
                    inputs = inPayloads,
                    workRange = {range[1], range[2]},
                    params = execParams,
                } :: Types.ParallelTask)
            end
        end
        if #tasks == 0 then return true end
        local results = WorkerPool.Submit(tasks)
        for i, r in ipairs(results) do
            assert(r.ok, "actor task failed: " .. tostring(r.payload))
            Transport.WriteRange(out1, (tasks[i].workRange :: {number})[1], r.payload)
        end
        return true
    end)
    if not ok then
        local inner = WorkerPool.LastError()
        local detail = tostring(ran) .. (if inner ~= nil then "; pool: " .. inner else "")
        warn("[LewaTorch] actor dispatch unavailable (" .. detail .. "); using in-thread partitions")
        return false
    end
    return ran
end
return ActorDispatch
