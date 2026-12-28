--!strict
--////////////////////////////////////////////////////////////////////
-- Parallel.ActorRunner  executes one task descriptor inside a worker
--
-- The worker rebuilds real Tensors from payloads and runs the SAME
-- registered kernels the main thread uses (same-kernel principle) over
-- the task's workRange only. No Autograd graph is built here (gradients
-- stay on the main thread); no closures or tensors cross the boundary.
-- This module is also unit-testable in-process (no Actors needed).
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Enums = Types.Enums
local Registry = require(script.Parent.Parent.Kernels.Registry)
local Transport = require(script.Parent.Transport)
require(script.Parent.Parent.Kernels.Elementwise)
require(script.Parent.Parent.Kernels.Copy)
require(script.Parent.Parent.Kernels.Reduction)
require(script.Parent.Parent.Kernels.LinearAlgebra)
require(script.Parent.Parent.Kernels.Convolution)
require(script.Parent.Parent.Kernels.Pooling)
require(script.Parent.Parent.Kernels.Indexing)
require(script.Parent.Parent.Kernels.Shape)
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
Transport.SetTensorModule(TensorMod)
type ExecutionWithParams = Types.ExecutionContext & { [string]: Types.RuntimeValue }

local weightCache: {[string]: Types.Tensor} = {}
local weightCacheOrder: {string} = {}
local WEIGHT_CACHE_MAX = 16
local function cachePut(key: string, t: Types.Tensor)
if weightCache[key] ~= nil then weightCache[key] = t return end
weightCache[key] = t
table.insert(weightCacheOrder, key)
while #weightCacheOrder > WEIGHT_CACHE_MAX do
local old = table.remove(weightCacheOrder, 1)
weightCache[old] = nil
end
end
local Runner = {}
function Runner.ExecuteCached(task: Types.ActorTask): (boolean, string)
    local ok, result = pcall(function(): string
        local Tensor = TensorMod
        assert(task.bRef ~= nil, "ActorRunner: missing bRef")
        local bRef = task.bRef :: { key: string, uuid: number?, hver: number? }
        local key = bRef.key
        local B = weightCache[key]
        if B == nil then
        assert(task.bPayload ~= nil, "ActorRunner: cache-miss")
        B = Transport.DecodeTensor(task.bPayload :: Types.TensorPayload)
        cachePut(key, B :: Types.Tensor)
        end
        local Bt = B :: Types.Tensor
        local A = Transport.DecodeTensor(task.aPayload :: Types.TensorPayload)
        local outDtype = Transport.DecodeDType(task.outDtypeName :: string)
        local out = Tensor.new(task.outShape :: Types.Shape, {dtype = outDtype})
        local ex: ExecutionWithParams = {
        mode = Enums.ExecutionMode.Eager,
        training = Enums.TrainingMode.Train,
        autograd = Enums.AutogradMode.Disabled,
        device = Enums.Device.CPU,
        dtype = outDtype,
        Parallel = {Workers = 0},
        cacheMode = Enums.CacheMode.None,
        cachePath = false,
        }
        for k, v in pairs(task.params or {}) do ex[k] = v :: Types.RuntimeValue end
        if task.kind == "cached-addmm" then
        local Sbias = Transport.DecodeTensor(task.sPayload :: Types.TensorPayload)
        local kernel = Registry.Get("addmm")
        assert(kernel ~= nil, "ActorRunner: unknown kernel addmm")
        kernel:execute({execution = ex, inputs = {Sbias, A, Bt}, outputs = {out}})
        else
        local kernel = Registry.Get("matmul")
        assert(kernel ~= nil, "ActorRunner: unknown kernel matmul")
        kernel:execute({execution = ex, inputs = {A, Bt}, outputs = {out}})
        end
        return Transport.PackRange(out, 0, out.numel)
    end)
    if ok then
        return true, result
    else
        return false, tostring(result)
    end
end
function Runner.ExecuteTask(task: Types.ActorTask?): (boolean, string)
    if task ~= nil and task.kernel == "__ping" then
        return true, "pong"
    end
    if task ~= nil and (task.kind == "cached-mm" or task.kind == "cached-addmm") then
        return Runner.ExecuteCached(task)
    end
    local req = task :: Types.ActorTask
    local ok, result = pcall(function(): string
        local Tensor = TensorMod
        local kernel = Registry.Get(req.kernel :: string)
        assert(kernel ~= nil, "ActorRunner: unknown kernel " .. tostring(req.kernel))
        local ins: {Types.Tensor} = {}
        for _, p in ipairs(req.inputs :: {Types.TensorPayload}) do
            table.insert(ins, Transport.DecodeTensor(p))
        end
        local outDtype = Transport.DecodeDType(req.outDtypeName :: string)
        local out = Tensor.new(req.outShape :: Types.Shape, {dtype = outDtype})
        assert(out:is_contiguous(), "ActorRunner: output must be contiguous")
        local ex: ExecutionWithParams = {
            mode = Enums.ExecutionMode.Eager,
            training = Enums.TrainingMode.Train,
            autograd = Enums.AutogradMode.Disabled,
            device = Enums.Device.CPU,
            dtype = outDtype,
            Parallel = {Workers = 0},
            cacheMode = Enums.CacheMode.None,
            cachePath = false,
        }
        for k, v in pairs(req.params or {}) do ex[k] = v :: Types.RuntimeValue end
        local range = req.workRange :: {number}
        kernel:execute({
            execution = ex,
            inputs = ins,
            outputs = {out},
            workRange = {range[1], range[2]},
        })
        return Transport.PackRange(out, range[1], range[2])
    end)
    if ok then
        return true, result
    else
        return false, tostring(result)
    end
end
return Runner
