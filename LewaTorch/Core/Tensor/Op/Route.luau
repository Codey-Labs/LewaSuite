--!strict
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Route  injected bridge from Tensor Ops to Execution
--
-- Tensor owns logical meaning; Execution owns how work runs. To keep that
-- direction one-way, NO module under Core.Tensor requires Execution.
-- Execution (via LewaTorch init) injects its entry points once at startup:
--
--   Route.SetExecutor(Router.Execute, Router.ExecuteWithOutputs, OutputPlanner.Plan, Router.ExecuteMulti)
--
-- Op modules call Route.Execute / Route.ExecuteWithOutputs / Route.PlanInplace.
-- Calling any routed op without loading LewaTorch init first is a loud error;
-- require the LewaTorch main module, never deep Tensor paths, in tests and apps.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
type Tensor = Types.Tensor
type ExecutionContext = Types.ExecutionContext
type InplacePlan = Types.InplacePlan
type DenseViewTensor = Types.Tensor & { _denseFlatView: (self: Types.Tensor) -> Types.Tensor }
local Route = {}
-- Concrete functions live in Execution and are supplied at startup.
type ExecutorFn = (string, {Tensor}, ExecutionContext) -> Tensor
type OutputsExecutorFn = (string, {Tensor}, {Tensor}, ExecutionContext) -> Tensor
type PlanInplaceFn = (string, {Tensor}, {Tensor}?, ExecutionContext) -> InplacePlan
type ListExecutorFn = (string, {Tensor}, ExecutionContext) -> {Tensor}
local exec: ExecutorFn? = nil
local execOut: OutputsExecutorFn? = nil
local planInplace: PlanInplaceFn? = nil
local execList: ListExecutorFn? = nil
function Route.SetExecutor(e: ExecutorFn?, eo: OutputsExecutorFn?, pl: PlanInplaceFn?, el: ListExecutorFn?)
    exec = e
    execOut = eo
    planInplace = pl
    execList = el
end
function Route.Execute(opName: string, inputs: {Tensor}, ctx: ExecutionContext): Tensor
    assert(exec ~= nil, "Route: executor not injected (require the LewaTorch main module first)")
    return exec(opName, inputs, ctx)
end
function Route.ExecuteWithOutputs(opName: string, inputs: {Tensor}, outputs: {Tensor}, ctx: ExecutionContext): Tensor
    assert(execOut ~= nil, "Route: executor not injected (require the LewaTorch main module first)")
    return execOut(opName, inputs, outputs, ctx)
end
function Route.ExecuteList(opName: string, inputs: {Tensor}, ctx: ExecutionContext): {Tensor}
    assert(execList ~= nil, "Route: executor not injected (require the LewaTorch main module first)")
    return execList(opName, inputs, ctx)
end
function Route.PlanInplace(opName: string, inputs: {Tensor}, outputs: {Tensor}?, ctx: ExecutionContext): InplacePlan
    assert(planInplace ~= nil, "Route: planner not injected (require the LewaTorch main module first)")
    return planInplace(opName, inputs, outputs, ctx)
end
-- Graph capture for Tensor-side (non-Router) ops: map/map2/sum_expr.
-- Mirrors Router's capture hook (same _G contract: builder + id map);
-- closures ride to compiled replay via Capture's second return. No-op
-- outside capture. Single choke so Tensor-side capture stays in one place.
function Route.RecordCapture(opName: string, inputs: {Tensor}, out: Tensor, closure: Types.ClosurePayload?, params: {[string]: number | boolean | string | {number}}?)
    local builder = rawget(_G, "__LewaTorchCaptureBuilder") :: Types.CaptureBuilder?
    if builder == nil then return end
    local idMap = rawget(_G, "__LewaTorchTensorIds") :: { [Tensor]: number }?
    if idMap == nil then
        idMap = {}
        rawset(_G, "__LewaTorchTensorIds", idMap)
    end
    local inputIds: {number} = {}
    for _, inp in ipairs(inputs) do
        local id = idMap[inp]
        if id == nil then
            id = builder:AddInput("input", inp.shape, inp.dtype)
            idMap[inp] = id
        end
        table.insert(inputIds, id)
    end
    local operation: Types.Operation = { name = opName, differentiable = false, fusible = false }
    local outId = builder:AddNode(operation, inputIds, out.shape, out.dtype, params)
    idMap[out] = outId
    if closure ~= nil then
        builder:StashClosure(outId, closure)
    end
end
-- Task 97: scalar inplace op on a strided-but-dense view. The op is order-independent, so it
-- runs on a contiguous 1-D alias of the same bytes. The alias is released on BOTH success and
-- error: a kernel refusal (for example integer div_) must not pin the storage handle.
function Route.DenseScalarInplace(self: Tensor, opName: string, otherT: Tensor, ctx: ExecutionContext): Tensor
    local flat = (self :: DenseViewTensor):_denseFlatView()
    local ok, err = pcall(Route.ExecuteWithOutputs, opName, { flat, otherT }, { flat }, ctx)
    flat:destroy()
    if not ok then error(err, 0) end
    self._version += 1
    local sig = rawget(self, "_sigDataChange")
    if sig then (sig :: Types.Signal<Types.Tensor>):Fire(self) end
    return self
end

return Route
