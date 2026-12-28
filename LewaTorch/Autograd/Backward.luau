--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Autograd.Backward
--////////////////////////////////////////////////////////////////////

local GraphMod = require(script.Parent.Graph)
local PathCacheMod = require(script.Parent.PathCache)
local ConfigMod = require(script.Parent.Parent.Core.Config.Config)
local function anomalyCheck(t: Types.Tensor, context: string)
    if not ConfigMod.IsAnomalyEnabled() then return end
    local ok, bad = pcall(function()
        if t.numel == 0 then return false end
        return t:isnan():any():item() ~= 0 or t:isinf():any():item() ~= 0
    end)
    if ok and bad then
        error("anomaly: non-finite gradient at " .. context .. " shape=[" .. table.concat(t.shape, "x") .. "]", 0)
    end
end
local Types = require(script.Parent.Parent.Types)
type FreedNode = Types.TensorPrivate & Types.Tensor
local ShapeMod = require(script.Parent.Parent.Core.Tensor.Shape)

local Backward = {}

local function accumGrad(tensor: Types.Tensor, grad: Types.Tensor)
    if not tensor.requires_grad then return end
    -- Task 174bt: a promoted op (f32 + f64 -> f64) produces an f64 gradient. The leaf keeps its own
    -- dtype, so cast the incoming grad before it lands; otherwise an f32 leaf stores an f64 grad and
    -- the next op widens silently.
    if grad.dtype ~= tensor.dtype then
        grad = (grad :: Types.Tensor):to(tensor.dtype)
    end
    if tensor.grad == nil then
        -- Task 121: the leaf owns a contiguous grad buffer. A Linear weight grad arrives as a
        -- transposed view, and two leaves can receive the same grad object in one pass; later
        -- accumulations mutate the buffer in place, so it must be owned and contiguous.
        if (grad :: Types.Tensor):is_contiguous() then
            grad = (grad :: Types.Tensor):clone()
        else
            grad = (grad :: Types.Tensor):contiguous()
        end
        tensor.grad = grad
        tensor.grad.requires_grad = true -- grads stay graph-capable; wiring still gated on global grad-enabled, so eager behavior is unchanged
    else
        -- Task 34: accumulate in place when nothing is tracking the graph. A stored
        -- grad may alias graph state under create_graph, so this only runs with grad
        -- disabled (which is where Backward runs), and never when grad IS the grad.
        local prev = tensor.grad :: Types.Tensor
        local canInPlace = (not ConfigMod.IsGradEnabled())
            and (not rawequal(prev, grad))
            and ShapeMod.Equals(prev.shape, grad.shape)
            and prev.dtype == grad.dtype
        local st = rawget(_G, "__lewaTorchAccumStats")
        if type(st) ~= "table" then
            st = { inPlace = 0, outOfPlace = 0 }
            rawset(_G, "__lewaTorchAccumStats", st)
        end
        if canInPlace then
            -- Task 173c: `add_` needs a contiguous second operand. A transposed gradient view costs 2.45-3.99 ms
            -- per 1024 elements against 0.086 ms contiguous (measured), so compact it once here.
            local gAdd = grad
            if not (grad :: Types.Tensor):is_contiguous() then
                gAdd = (grad :: Types.Tensor):contiguous()
            end
            local rg = prev.requires_grad
            prev.requires_grad = false
            local okAdd = pcall(function()
                (prev :: Types.Tensor):add_(gAdd)
            end)
            prev.requires_grad = rg
            if okAdd then
                st.inPlace += 1
            else
                tensor.grad = (prev :: Types.Tensor):add(grad)
                st.outOfPlace += 1
            end
        else
            tensor.grad = (prev :: Types.Tensor):add(grad)
            st.outOfPlace += 1
        end
    end
    anomalyCheck(tensor.grad, "accum leaf")
    if tensor.OnGradReady then
        pcall(function() tensor.OnGradReady:Fire(tensor) end)
    end
end

-- Unbroadcast grad to target shape (for broadcasted ops).
-- Single semantic path: reuse the fast sum reduction kernel instead of a
-- manual per-element loop (identical math: sum over broadcast dims).
-- Runs with grad disabled (Backward entry), so no recursive edges.
local function unbroadcast(grad: Types.Tensor, targetShape: {number}): Types.Tensor
    local ShapeMod = require(script.Parent.Parent.Core.Tensor.Shape)
    if ShapeMod.Equals(grad.shape, targetShape) then return grad end
    local g: Types.Tensor = grad
    -- Task 104: terminate on a 0D target instead of calling sum(1) forever
    -- on shape {1} (this library's 1D sum result shape).
    if #targetShape == 0 then
        local s = if g.numel == 1 then g:reshape({}) else g:sum():reshape({})
        local out = s:clone()
        assert(ShapeMod.Equals(out.shape, targetShape), "unbroadcast shape mismatch")
        return out
    end
    while #g.shape > #targetShape do
        g = g:sum(1)
    end
    for d = 1, #targetShape do
        if targetShape[d] == 1 and g.shape[d] ~= 1 then
            g = g:sum(d, true)
        end
    end
    assert(ShapeMod.Equals(g.shape, targetShape), "unbroadcast shape mismatch")
    return g
end
local CREATE_GRAPH_OK: {[string]: boolean} = {
    add = true, sub = true, mul = true, div = true, neg = true,
    pow = true, matmul = true, dot = true, mv = true, outer = true,
    bmm = true, addmm = true, sum = true, mean = true,
    exp = true, log = true, sqrt = true, abs = true, square = true,
    clamp = true, sin = true, cos = true,
    transpose = true, permute = true, reshape = true, expand = true,
    map = true, map2 = true,
    repeat_tensor = true,
}
function Backward.Backward(root: Types.Tensor, opts: {grad: Types.Tensor?, useCache: boolean?, retainGraph: boolean?, createGraph: boolean?}?)
    -- create_graph keeps grad enabled so intermediate grad expressions wire
    -- edges for higher-order differentiation; otherwise disable to avoid
    -- recursive graph creation. retain_graph is accepted (no explicit frees
    -- exist yet; reserved for when intermediate release is implemented).
    local ConfigMod = require(script.Parent.Parent.Core.Config.Config)
    if typeof(root) ~= "table" or root.shape == nil then
        error("backward: expected a Tensor, got " .. typeof(root), 2)
    end
    if opts ~= nil and type(opts) ~= "table" then
        error("backward: opts must be a table, got " .. type(opts), 2)
    end
    local o = opts or {}
    for _, key in ipairs({"useCache", "retainGraph", "createGraph"}) do
        local v = o[key]
        if v ~= nil and type(v) ~= "boolean" then
            error("backward: opts." .. key .. " must be a boolean, got " .. type(v), 2)
        end
    end
    local useCache = o.useCache == true
    local retainGraph = o.retainGraph == true
    local createGraph = o.createGraph == true
    if createGraph then
    assert(ConfigMod.IsGradEnabled(), "backward(create_graph=true) needs grad enabled")
    end
    if rawget(root, "_graphFreed") == true then
    error("backward: graph has been freed; pass retain_graph=true to reuse a graph", 0)
    end
    local prevGradEnabled = ConfigMod.IsGradEnabled()
    local disabledHere = false
    if not createGraph then
    ConfigMod.SetGradEnabled(false)
    disabledHere = true
    end
    local function _restore() if disabledHere then ConfigMod.SetGradEnabled(prevGradEnabled) end end
    local PathCache = PathCacheMod
    -- Prepare incoming grad: if nil, assume ones for scalar
    local grad: Types.Tensor? = o.grad
    if grad == nil then
        if root.numel ~= 1 then
            _restore()
            local msgShape = "{" .. table.concat(root.shape, ", ") .. "}"
            error("backward: grad required for non-scalar tensor with shape " .. msgShape .. "; call sum()/mean() first or pass { grad = ... }", 0)
        end
        local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
        local seedShape: {number} = if root.ndim == 0 then {} else {1}
        grad = Tensor.new(seedShape, {dtype=root.dtype})
        grad:fill_(1)
    else
        local g: Types.TensorPrivate = grad :: Types.TensorPrivate
        if typeof(g) ~= "table" or g.shape == nil then
            _restore()
            error("backward: grad must be a Tensor, got " .. typeof(grad), 0)
        end
        local shapeOk = ShapeMod.Equals(g.shape, root.shape)
        -- LewaTorch uses both {} and {1} for a single-element scalar result; a seed of
        -- either shape is valid for the other, matching the library's scalar convention.
        if not shapeOk and root.numel == 1 and g.numel == 1 and root.ndim <= 1 and g.ndim <= 1 then
            shapeOk = true
        end
        if not shapeOk then
            local function fmtShape(s: {number}): string
                return "{" .. table.concat(s, ", ") .. "}"
            end
            _restore()
            error("backward: grad shape mismatch of " .. fmtShape(g.shape) .. ", expected " .. fmtShape(root.shape), 0)
        end
        local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
        if not DTypeDescriptor.IsFloating(g.dtype) then
            _restore()
            error("backward: grad dtype " .. tostring(g.dtype) .. " is not floating point; cast it to Float32 or Float64 first", 0)
        end
    end
    -- Topo order. With cachePath set, a root that was already traversed
    -- replays its stored plan instead of rebuilding the DFS (see PathCache).
    local order: {Types.Tensor}
    local orderOk, orderOrErr = pcall(function()
        if useCache then
            local cachedOrder = PathCache.GetOrder(root)
            if cachedOrder then
                return cachedOrder
            end
        end
        return GraphMod.TopoSort(root)
    end)
    if not orderOk then
        _restore()
        error(orderOrErr, 0)
    end
    order = orderOrErr
    for _, node in ipairs(order) do
        if rawget(node, "_graphFreed") == true then
            _restore()
            error("backward: graph has been freed at op '" .. tostring(node._op) .. "'; pass retain_graph=true to reuse a graph", 0)
        end
    end
    -- Initialize grads map
    local grads: {[Types.Tensor]: Types.Tensor} = {}
    grads[root] = grad
    -- For cache, build chain of nodes ids? For now we traverse and use cache suffix logic
    -- Simplified cache: if useCache then try to find reusable suffix
    -- We'll store chain as order list? In real spec, cache stores e->d->c->b->a chain after first backward.
    -- For second backward y->e->d->c->b->a, it can reuse e->d->c->b->a or d->c->b->a etc.
    -- We'll implement: after each backward, store order[2..] as reusable chain (excluding root) if useCache.
    -- On next backward, if root chain shares suffix with cached, reuse.

    -- The plan is the reuse: with cachePath set, `order` above came from the
    -- root's cached plan. Every node is still traversed with this pass's
    -- incoming grads, so no numbers are reused or invalidated.

    -- A/B switch: set _G.__lewaTorchGradEarlyRelease = false to restore the old keep-all map.
    local earlyRelease = rawget(_G, "__lewaTorchGradEarlyRelease") ~= false
    -- Guarded traversal: grad flag state restores even when a node throws.
    local failedNode: Types.TensorPrivate? = nil
    local traversalOk, traversalErr = pcall(function()
    for _, node in ipairs(order) do
        local g = grads[node]
        if g then
            -- Tensor hooks: each hook sees the incoming gradient and may replace it.
            local hooks = rawget(node, "_hooks")
            if hooks ~= nil then
                for i = 1, #hooks do
                    local entry = hooks[i]
                    if entry.fn ~= nil then
                        local replaced = entry.fn(g)
                        if replaced ~= nil then
                            if typeof(replaced) ~= "table" or replaced.shape == nil then
                                error("backward: tensor hook must return a Tensor or nil, got " .. typeof(replaced), 0)
                            end
                            if not ShapeMod.Equals(replaced.shape, g.shape) then
                                error("backward: tensor hook returned grad with shape {" .. table.concat(replaced.shape, ", ") .. "}, expected {" .. table.concat(g.shape, ", ") .. "}", 0)
                            end
                            g = replaced
                        end
                    end
                end
                grads[node] = g
            end
            -- call backward
            if node._backward then
                if createGraph and not CREATE_GRAPH_OK[node._op or ""] then
                error((node._op or "?") .. " does not support create_graph yet", 0)
                end
                -- version check
                failedNode = node :: Types.TensorPrivate
                do
                    -- _backward should have captured saved tensors and will call accumGrad internally?
                    -- Our _backward closures will handle grad propagation via accumGrad and grads map
                    -- For simplicity, _backward will be a function that takes incoming grad and distributes
                    -- But our current design: _backward is (): () that uses node._saved and grads[node]
                    -- Let's define convention: each node's _backward is function(grad) that populates grads for parents
                    -- For this version, we store _backward as function(self, grad)
                    if type(node._backward) == "function" then
                        -- try calling with grad
                        local results = node._backward(node, g)
                        -- results is {Tensor?} for parents
                        if results then
                            for i,parent in ipairs(node._children or {}) do
                                local pg = results[i]
                                if pg then
                                    anomalyCheck(pg, "bwd " .. tostring(node._op))
                                    if grads[parent] then
                                        -- accumulate
                                        -- need to handle broadcast reduction already done in pg?
                                        local old = grads[parent]
                                        -- add. Task 173c: the same compaction here, because `pg` is often the
                                        -- product of a transpose and falls off the elementwise fast path.
                                        local gAdd = pg
                                        if not (pg :: Types.Tensor):is_contiguous() then
                                            gAdd = (pg :: Types.Tensor):contiguous()
                                        end
                                        -- The accumulator can be a view too (an unbroadcast sum, a transpose
                                        -- upstream), and `add` needs both operands contiguous to take its fast path.
                                        local acc = old
                                        if not (acc :: Types.Tensor):is_contiguous() then
                                            acc = (acc :: Types.Tensor):contiguous()
                                        end
                                        local added = acc:add(gAdd) -- use tensor add via kernel
                                        grads[parent]=added
                                    else
                                        grads[parent]=pg
                                    end
                                end
                            end
                        end
                    end
                end
            end
            -- if node is leaf with requires_grad, accumulate
            if node.requires_grad and node ~= root then
                -- grads[node] is already g, but we need to store in tensor.grad
                -- This will be handled by child's backward that called accumGrad? For leaf, its grad should be g
                -- So we directly accumGrad for leaf if it has no children? Actually leaves have no _backward
                -- So we accumulate here
                if not node._backward then
                    accumGrad(node, g)
                end
            elseif node.requires_grad and #order==1 then
                -- root is leaf
                accumGrad(node, g)
            end
            -- also if node grad field should accumulate? For intermediate nodes with retain_grad, we also store
            if node._retain_grad and g then
                accumGrad(node, g)
            end
            -- Task 35: this node's incoming grad has been distributed to its parents (or
            -- into tensor.grad for a leaf), so the map entry is dead. Dropping it here
            -- keeps the live map proportional to graph width instead of node count.
            if earlyRelease then
                grads[node] = nil
            end
        end
    end

    end)
    if rawget(_G, "__lewaTorchGradMapProbe") == true then
        local left = 0
        for _ in pairs(grads) do
            left += 1
        end
        rawset(_G, "__lewaTorchGradMapLeft", left)
    end
    _restore()
    if not traversalOk then
    local traversalMsg = tostring(traversalErr)
    if string.find(traversalMsg, "anomaly:", 1, true) ~= nil then error(traversalMsg, 0) end
    -- One pcall for the whole traversal instead of one per node; the failing node is
    -- tracked in `failedNode`, so the message is unchanged.
    error("Backward failed for " .. tostring(failedNode and failedNode._op) .. " : " .. traversalMsg)
    end

    -- After traversal, set root's grad if needed? For root that requires_grad and numel=1, its grad should be incoming grad? But backward usually doesn't store grad for root? We'll store if retain.

    -- Cache store: keep the plan only while the graph can be reused.
    local freeGraph = not retainGraph and not createGraph
    if useCache and not freeGraph then
        PathCache.StoreOrder(root, order)
    elseif freeGraph then
        PathCache.Clear(root)
    end
    -- Deterministic graph release: drop closures and child edges on computed nodes so
    -- training steps do not pile up dead graphs. Internal temporary views marked by
    -- modules (for example Linear's weight transpose) release their storage handle too.
    if freeGraph then
        for _, node in ipairs(order) do
            local n: FreedNode = node :: FreedNode
            local wasNode = n._backward ~= nil or (n._children ~= nil and #n._children > 0)
            if wasNode then
                rawset(n, "_graphFreed", true)
                rawset(n, "_backward", nil)
                rawset(n, "_children", nil)
                rawset(n, "_saved", nil)
            end
            -- A marked temporary can be a non-grad operand (for example a frozen weight's
            -- transpose): it is in the topological order as a child but has no backward.
            if rawget(n, "_releaseOnGraphFree") == true and not n._destroyed then
                pcall(function() n:destroy() end)
            end
        end
    end

    if root.OnBackwardComplete then pcall(function() root.OnBackwardComplete:Fire(root) end) end
end

return Backward