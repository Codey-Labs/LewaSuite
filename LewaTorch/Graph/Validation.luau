--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Graph.Validation
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Validation = {}
local function numelOf(shape: Types.Shape): number
    local n = 1
    for _, d in ipairs(shape) do n *= d end
    return n
end
function Validation.Validate(ir: Types.GraphIR): boolean
    assert(ir.graph ~= nil, "Graph missing")
    assert(ir.values ~= nil, "Values missing")
    local seenInputs: {[number]: boolean} = {}
    for _, inp in ipairs(ir.graph.inputs) do
        assert(not seenInputs[inp.id], "Duplicate graph input id " .. tostring(inp.id))
        seenInputs[inp.id] = true
        local v = ir.values[inp.id]
        assert(v ~= nil, "Input value missing " .. tostring(inp.id))
        if inp.shape ~= nil and v.shape ~= nil then
            assert(#inp.shape == #v.shape, "Input rank mismatch id " .. tostring(inp.id))
            for d = 1, #inp.shape do
                assert(inp.shape[d] == v.shape[d], "Input shape mismatch id " .. tostring(inp.id))
            end
        end
        if inp.dtype ~= nil and v.dtype ~= nil then
            assert(inp.dtype == v.dtype, "Input dtype mismatch id " .. tostring(inp.id))
        end
    end
    local producers: {[number]: number} = {}
    local OperationMod = require(script.Parent.Parent.Execution.Operation)
    for _, node in ipairs(ir.graph.nodes) do
        assert(node.operation ~= nil and node.operation.name ~= nil, "Node missing operation")
        local def = OperationMod.Get(node.operation.name)
        assert(def ~= nil, "Unknown operation " .. tostring(node.operation.name))
        for _, id in ipairs(node.inputs) do
            assert(ir.values[id] ~= nil, "Node input missing " .. tostring(id))
        end
        for _, id in ipairs(node.outputs) do
            assert(ir.values[id] ~= nil, "Node output missing " .. tostring(id))
            assert(producers[id] == nil, "Value produced twice " .. tostring(id))
            producers[id] = node.id
        end
        -- Re-infer shape/dtype from recorded input values plus captured
        -- op params (dim/keepdim/stride/...). Defs take an optional ctx;
        -- without it dim-dependent shapes (e.g. sum dim) mis-infer.
        if #node.outputs == 1 then
            local pctx: Types.ExecutionContext & { [string]: Types.RuntimeValue } = {}
            if node.params ~= nil then
                for k, v in pairs(node.params) do
                    pctx[k] = v
                end
            end
            local proxyInputs: { { shape: Types.Shape?, dtype: Types.DType?, numel: number, ndim: number } } = {}
            for _, id in ipairs(node.inputs) do
                local vv = ir.values[id]
                table.insert(proxyInputs, {
                    shape = vv.shape,
                    dtype = vv.dtype,
                    numel = if vv.shape ~= nil then numelOf(vv.shape) else 0,
                    ndim = if vv.shape ~= nil then #vv.shape else 0,
                })
            end
            local okShape, inferred = pcall(function() return def.inferShape(proxyInputs, pctx) end)
            if okShape and inferred ~= nil then
                local recorded = ir.values[node.outputs[1]].shape
                if recorded ~= nil then
                    local infShape = inferred :: Types.Shape
                    assert(#infShape == #recorded, "Node shape rank mismatch op " .. node.operation.name)
                    for d = 1, #infShape do
                        assert(infShape[d] == recorded[d], "Node shape mismatch op " .. node.operation.name)
                    end
                end
            end
            local okDType, inferredDType = pcall(function() return def.inferDType(proxyInputs) end)
            if okDType and inferredDType ~= nil then
                local recordedDType = ir.values[node.outputs[1]].dtype
                if recordedDType ~= nil then
                    assert(inferredDType == recordedDType, "Node dtype mismatch op " .. node.operation.name)
                end
            end
        end
    end
    for _, out in ipairs(ir.graph.outputs) do
        assert(ir.values[out.id] ~= nil, "Graph output missing " .. tostring(out.id))
    end
    return true
end
return Validation
