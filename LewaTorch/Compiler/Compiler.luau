--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Compiler.Compiler  single IR, no duplicate semantics
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type GraphIR = Types.GraphIR
type CompiledKernel = Types.CompiledKernel
local Validation = require(script.Parent.Validation)
local Cache = require(script.Parent.Cache)
local Lowering = require(script.Parent.Lowering)
local Fusion = require(script.Parent.Fusion)
local ConfigMod = require(script.Parent.Parent.Core.Config.Config)
local ReplayTensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local ReplayRouter = require(script.Parent.Parent.Execution.Router)
local ReplayContext = require(script.Parent.Parent.Execution.Context)
local constSerialCounter = 0
local constSerials: {[Types.Tensor]: number} = setmetatable({}, {__mode = "k"})
-- Closed-over tensors are live references (training-safe: replay reads
-- current storage). Identity-keyed so structurally identical graphs with
-- different constants never share a cached artifact.
local function constSerial(t: Types.Tensor): number
local s = constSerials[t]
if s == nil then constSerialCounter += 1 s = constSerialCounter constSerials[t] = s end
return s
end
local function paramKey(params: {[string]: number | boolean | string | {number}}?): string
    if params == nil then return "" end
    local keys: {string} = {}
    for k in pairs(params) do table.insert(keys, tostring(k)) end
    table.sort(keys)
    local parts: {string} = {}
    for _, k in ipairs(keys) do
        local v = params[k]
        local tv = typeof(v)
        local s: string
        if tv == "number" then
            s = string.format("%.17g", v)
        elseif tv == "boolean" then
            s = if v then "true" else "false"
        elseif tv == "string" then
            s = string.format("%q", v)
        elseif tv == "table" then
            local xs: {string} = {}
            for i, x in ipairs(v :: {number}) do xs[i] = string.format("%.17g", x) end
            s = "[" .. table.concat(xs, ",") .. "]"
        else
            s = tostring(v)
        end
        table.insert(parts, k .. "=" .. s)
    end
    return table.concat(parts, "&")
end
local Compiler = {}
function Compiler.Compile(ir: GraphIR, config: Types.OptimizationConfig?, closures: Types.ClosureMap?): CompiledKernel
    Validation.Validate(ir)
    -- Check cache first (structural key: shapes + op names, separate from PathCache)
    local keyParts: {string} = {}
    for _, inp in ipairs(ir.graph.inputs) do
        table.insert(keyParts, "in:" .. table.concat(inp.shape or {}, "x") .. ":" .. tostring(inp.dtype))
    end
    for _, node in ipairs(ir.graph.nodes) do
        table.insert(keyParts, node.operation.name .. "(" .. table.concat(node.inputs, ",") .. "){" .. paramKey(node.params) .. "}")
    end
    local constIds: {number} = {}
    for cid, vv in pairs(ir.values) do
        if vv.constant then table.insert(constIds, cid) end
    end
    table.sort(constIds)
    for _, cid in ipairs(constIds) do
        local vv = ir.values[cid]
        table.insert(keyParts, "const" .. cid .. ":#" .. constSerial(vv.tensor))
    end
    local key = table.concat(keyParts, ";")
    -- Closure-carrying graphs (map/map2/sum_expr replay adapters) never
    -- touch the structural cache: closures differ per capture.
    local hasClosures = closures ~= nil and next(closures :: Types.ClosureMap) ~= nil
    local cached = if hasClosures then nil else Cache.Get(key)
    if cached then return cached end
    -- Lower once to a real ExecutionPlan. Singleton steps replay through
    -- the canonical Router; fused steps run one kernel (in-thread: worker
    -- Actors only know Registry kernels and closures cannot cross VMs).
    local plan = Lowering.Lower(ir, closures)
    local fusedSteps = 0
    local replayedSteps = 0
    for _, st in ipairs(plan.steps) do
        if st.kind == Types.Enums.KernelKind.Fused then fusedSteps += 1
        elseif st.kind == Types.Enums.KernelKind.Specialized then replayedSteps += 1 end
    end
    local compiled: CompiledKernel = {
        execute = function(self: CompiledKernel, ...: Types.Tensor): Types.Tensor
            -- Replay lowered steps with the same Operations/Kernels/DTypes/
            -- Storage as eager, so numerical equivalence holds by
            -- construction. Tensors remain Tensors.
            local args = {...}
            assert(#args >= #ir.graph.inputs, "CompiledKernel: missing inputs")
            local byId: {[number]: Types.Tensor} = {}
            for i, gin in ipairs(ir.graph.inputs) do
                byId[gin.id] = args[i]
            end
            for cid, vv in pairs(ir.values) do
                if vv.constant then
                    assert(vv.tensor ~= nil, "CompiledKernel: constant missing tensor")
                    byId[cid] = vv.tensor
                end
            end
            local nodeById: {[number]: Types.GraphNode} = {}
            for _, n in ipairs(ir.graph.nodes) do nodeById[n.id] = n end
            local function replayNode(node: Types.GraphNode): Types.Tensor
                if node.operation.name == "output" then
                    local src = byId[node.inputs[1]]
                    assert(src ~= nil, "CompiledKernel: missing output source")
                    return src
                end
                local ins: Types.OperationInputs = {}
                for _, iid in ipairs(node.inputs) do
                    local t = byId[iid]
                    assert(t ~= nil, "CompiledKernel: missing node input")
                    table.insert(ins, t)
                end
                local rctx = ReplayContext.Default() :: Types.ExecutionContext & { [string]: Types.RuntimeValue }
                if node.params ~= nil then
                    for k, v in pairs(node.params) do
                        rctx[k] = v :: Types.RuntimeValue
                    end
                end
                local out = ReplayRouter.Execute(node.operation.name, ins, rctx)
                for _, oid in ipairs(node.outputs) do
                    byId[oid] = out
                end
                return out
            end
            local last: Types.Tensor? = nil
            for _, step in ipairs(plan.steps) do
                if step.kernel ~= nil then
                    local members: {Types.GraphNode} = {}
                    for _, nid in ipairs(step.nodes) do
                        table.insert(members, nodeById[nid])
                    end
                    local inputIds, outputId = Fusion.GroupIO(members, ir)
                    local ins: {Types.Tensor} = {}
                    for _, iid in ipairs(inputIds) do
                        local t = byId[iid]
                        assert(t ~= nil, "CompiledKernel: missing fused input")
                        table.insert(ins, t)
                    end
                    -- Fused single-kernel path only when semantics allow:
                    -- no in_place target active, and no autograd involvement
                    -- (fused kernels wire no backward rules). Replay adapters
                    -- (map/map2/sum_expr) always go direct: they have no
                    -- Router form, wire no grads, and honor in_place via map.
                    local fusedOk = ConfigMod.PeekInPlace() == nil
                    if fusedOk and ConfigMod.IsGradEnabled() then
                        for _, t in ipairs(ins) do
                            if t.requires_grad then fusedOk = false; break end
                        end
                    end
                    local isReplay = step.kind == Types.Enums.KernelKind.Specialized
                    if fusedOk or isReplay then
                        local kctx: Types.KernelContext = {
                            execution = ReplayContext.Default(),
                            inputs = ins,
                            outputs = {},
                        }
                        if fusedOk and not isReplay then
                            local gv = ir.values[outputId]
                            assert(gv ~= nil and gv.shape ~= nil and gv.dtype ~= nil, "CompiledKernel: missing fused output value")
                            kctx.outputs = {ReplayTensor.new(table.clone((gv :: Types.GraphValue).shape :: Types.Shape), {dtype = (gv :: Types.GraphValue).dtype :: Types.DType})}
                        end
                        ;(step.kernel :: Types.Kernel):execute(kctx)
                        local out = kctx.outputs[1]
                        assert(out ~= nil, "CompiledKernel: kernel produced no output")
                        byId[outputId] = out
                        last = out
                    else
                        for _, m in ipairs(members) do
                            last = replayNode(m)
                        end
                    end
                else
                    last = replayNode(nodeById[step.nodes[1]])
                end
            end
            if #ir.graph.outputs > 0 then
                local o = byId[ir.graph.outputs[1].id]
                assert(o ~= nil, "CompiledKernel: missing graph output")
                return o
            end
            assert(last ~= nil, "CompiledKernel: empty graph")
            return last :: Types.Tensor
        end,
        inspect = function(self: CompiledKernel): string
            return "GraphIR nodes: " .. #ir.graph.nodes .. ", steps: " .. #plan.steps .. " (" .. fusedSteps .. " fused, " .. replayedSteps .. " replayed)"
        end,
        benchmark = function(self: CompiledKernel, iter: number?): Types.CompiledKernelStats
            return {compileTime=0, kernelCount=#plan.steps, nodeCount=#ir.graph.nodes, temporaryTensorCount=#plan.memory.allocations, allocationCount=#plan.memory.allocations, peakMemoryBytes=plan.memory.peakBytes}
        end,
        profile = function(self: CompiledKernel): Types.CompiledKernelStats
            return {compileTime=0, kernelCount=#plan.steps, nodeCount=#ir.graph.nodes, temporaryTensorCount=#plan.memory.allocations, allocationCount=#plan.memory.allocations, peakMemoryBytes=plan.memory.peakBytes}
        end,
        graph = function(self: CompiledKernel): Types.Graph
            return ir.graph
        end,
        getPlan = function(self: CompiledKernel): Types.ExecutionPlan
            return plan
        end,
    }
    if not hasClosures then Cache.Set(key, compiled) end
    return compiled
end
function Compiler.Optimize(ir: GraphIR, config: Types.OptimizationConfig?): GraphIR
    -- Run passes in order, each is no-op for now but preserves single source
    local passes = {require(script.Parent.ConstantFold), require(script.Parent.DeadCode), require(script.Parent.Fusion)}
    local cur = ir
    for _, mod in ipairs(passes) do
        if mod.Run then cur = mod.Run(cur) end
    end
    return cur
end
return Compiler
