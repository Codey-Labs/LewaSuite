--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Compiler.Fusion  pointwise-chain grouping (analysis only)
--
-- Groups maximal same-shape DAGs of scalar-forward ops (add/sub/mul/div,
-- comparisons, neg, isnan/isinf/isfinite) into single-kernel groups.
-- Single source of truth: scalar functions come from Kernels.Elementwise
-- (ScalarFn); this module only decides grouping. Codegen lives in
-- Compiler.FusedKernel; replay derives group I/O via GroupIO.
-- Scope v1: same shape throughout, number-dtype externals, single group
-- output. Reductions, matmuls, broadcasts, map-based math, and pow stay
-- unfused. Grad handling is decided at replay (runtime requires_grad).
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Enums = Types.Enums
local Elementwise = require(script.Parent.Parent.Kernels.Elementwise)
local OperationMod = require(script.Parent.Parent.Execution.Operation)
type FusionProgramStep = { fn: (vals: {number}) -> number, slots: {number} }
type FusionGroup = {
    members: {Types.GraphNode},
    inputIds: {number}?,
    outputId: number?,
    outShape: Types.Shape?,
    writeDtype: Types.DType?,
    program: { FusionProgramStep }?,
}

local Fusion = {}
local NUMBER_DTYPES: {[Types.DType]: boolean} = {}
for _, d in ipairs({
    Enums.DType.Float16, Enums.DType.Float32, Enums.DType.Float64,
    Enums.DType.Int8, Enums.DType.Int16, Enums.DType.Int32,
    Enums.DType.UInt8, Enums.DType.UInt16, Enums.DType.UInt32,
    Enums.DType.Bool,
}) do
    NUMBER_DTYPES[d] = true
end
local function sameShape(a: Types.Shape?, b: Types.Shape?): boolean
    if a == nil or b == nil then return false end
    if #a ~= #b then return false end
    for i = 1, #a do if a[i] ~= b[i] then return false end end
    return true
end
-- External inputs (in first-use order) + single output of a member set.
function Fusion.GroupIO(members: {Types.GraphNode}, ir: Types.GraphIR): ({Types.GraphNodeId}, Types.GraphNodeId)
    local produced: {[number]: boolean} = {}
    for _, n in ipairs(members) do
        for _, oid in ipairs(n.outputs) do produced[oid] = true end
    end
    local inputIds: {Types.GraphNodeId} = {}
    local seen: {[number]: boolean} = {}
    for _, n in ipairs(members) do
        for _, iid in ipairs(n.inputs) do
            if not produced[iid] and not seen[iid] then
                seen[iid] = true
                table.insert(inputIds, iid)
            end
        end
    end
    local consumedInternal: {[number]: boolean} = {}
    for _, n in ipairs(members) do
        for _, iid in ipairs(n.inputs) do
            if produced[iid] then consumedInternal[iid] = true end
        end
    end
    local outputId: Types.GraphNodeId? = nil
    local outCount = 0
    for _, n in ipairs(members) do
        for _, oid in ipairs(n.outputs) do
            if not consumedInternal[oid] then
                outputId = oid
                outCount += 1
            end
        end
    end
    assert(outCount == 1 and outputId ~= nil, "Fusion: group must have exactly one output")
    return inputIds, outputId :: Types.GraphNodeId
end
function Fusion.Plan(ir: Types.GraphIR): {FusionGroup}
    local useCount: {[number]: number} = {}
    for _, node in ipairs(ir.graph.nodes) do
        for _, iid in ipairs(node.inputs) do
            useCount[iid] = (useCount[iid] or 0) + 1
        end
    end
    for _, o in ipairs(ir.graph.outputs) do
        useCount[o.id] = (useCount[o.id] or 0) + 1
    end
    local groups: {FusionGroup} = {}
    local open: {Types.GraphNode}? = nil
    local openShape: Types.Shape? = nil
    local openMembers: {Types.GraphNode} = {}
    local function close()
        if #openMembers > 0 then
            table.insert(groups, {members = openMembers})
            openMembers = {}
        end
        open = nil
        openShape = nil
    end
    local function nodeOutShape(n: Types.GraphNode): Types.Shape?
        if #n.outputs == 0 then return nil end
        local v = ir.values[n.outputs[1]]
        if v == nil then return nil end
        return v.shape
    end
    for _, node in ipairs(ir.graph.nodes) do
        local join = false
        local def = OperationMod.Get(node.operation.name)
        if node.operation.name ~= "output" and Elementwise.ScalarFn(node.operation.name) ~= nil and
            def ~= nil and def.fusible ~= false then
            local outShape = nodeOutShape(node)
            if outShape ~= nil and (open == nil or sameShape(outShape, openShape)) then
                -- every input: external (any dtype checked below) or
                -- group-internal with no other consumer (single output rule).
                join = true
                local internalInputs: {number} = {}
                if open ~= nil then
                    local inOpen: {[number]: boolean} = {}
                    for _, m in ipairs(openMembers) do
                        for _, oid in ipairs(m.outputs) do inOpen[oid] = true end
                    end
                    for _, iid in ipairs(node.inputs) do
                        if inOpen[iid] then
                            if (useCount[iid] or 0) ~= 1 then join = false; break end
                            table.insert(internalInputs, iid)
                        end
                    end
                end
                if join then
                    -- external inputs: recorded dtype must be a Lua-number
                    -- dtype, all equal; final write dtype likewise.
                    local extDtype: Types.DType? = nil
                    local inOpen2: {[number]: boolean} = {}
                    if open ~= nil then
                        for _, m in ipairs(openMembers) do
                            for _, oid in ipairs(m.outputs) do inOpen2[oid] = true end
                        end
                    end
                    local extIds: {number} = {}
                    for _, iid in ipairs(node.inputs) do
                        if not inOpen2[iid] then table.insert(extIds, iid) end
                    end
                    -- open group's external dtypes must still match: recheck
                    -- across the whole candidate member set below via values.
                    local candIds: {number} = {}
                    for _, m in ipairs(openMembers) do
                        for _, iid in ipairs(m.inputs) do table.insert(candIds, iid) end
                    end
                    for _, iid in ipairs(extIds) do table.insert(candIds, iid) end
                    local producedAll: {[number]: boolean} = {}
                    for _, m in ipairs(openMembers) do
                        for _, oid in ipairs(m.outputs) do producedAll[oid] = true end
                    end
                    producedAll[node.outputs[1]] = true
                    for _, iid in ipairs(candIds) do
                        if not producedAll[iid] then
                            local vv = ir.values[iid]
                            if vv == nil or vv.dtype == nil or not NUMBER_DTYPES[vv.dtype] then join = false; break end
                            if extDtype == nil then extDtype = vv.dtype elseif extDtype ~= vv.dtype then join = false; break end
                        end
                    end
                    if join then
                        local outV = ir.values[node.outputs[1]]
                        if outV == nil or outV.dtype == nil or not NUMBER_DTYPES[outV.dtype] then join = false end
                    end
                end
                if join and open == nil then
                    openShape = outShape
                end
            end
        end
        if join then
            table.insert(openMembers, node)
            open = node
        else
            close()
            table.insert(groups, {members = {node}})
        end
    end
    close()
    -- Attach I/O + scalar programs to multi-member groups.
    for _, g in ipairs(groups) do
        local members = g.members
        if #members > 1 then
            local inputIds, outputId = Fusion.GroupIO(members, ir)
            local slotOf: {[number]: number} = {}
            for i, iid in ipairs(inputIds) do slotOf[iid] = i end
            local tempOf: {[number]: number} = {}
            for i, m in ipairs(members) do
                for _, oid in ipairs(m.outputs) do tempOf[oid] = -i end
            end
            local program: {FusionProgramStep} = {}
            for _, m in ipairs(members) do
                local fn = Elementwise.ScalarFn(m.operation.name)
                assert(fn ~= nil, "Fusion: scalar fn vanished")
                local slots: {number} = {}
                for _, iid in ipairs(m.inputs) do
                    if slotOf[iid] ~= nil then
                        table.insert(slots, slotOf[iid])
                    else
                        table.insert(slots, tempOf[iid])
                    end
                end
                table.insert(program, {fn = fn, slots = slots})
            end
            local outV = ir.values[outputId]
            g.inputIds = inputIds
            g.outputId = outputId
            g.outShape = table.clone((outV :: Types.GraphValue).shape :: Types.Shape)
            g.writeDtype = (outV :: Types.GraphValue).dtype :: Types.DType
            g.program = program
        end
    end
    return groups
end
return Fusion
