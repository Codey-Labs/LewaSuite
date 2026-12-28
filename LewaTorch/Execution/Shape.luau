--!strict
--////////////////////////////////////////////////////////////////////
-- Execution.Shape  shape inference utilities
--////////////////////////////////////////////////////////////////////
local ShapeMod = require(script.Parent.Parent.Core.Tensor.Shape)

local ExecShape = {}

function ExecShape.Broadcast(a: {number}, b: {number}): {number}?
    local na = #a
    local nb = #b
    local nout = math.max(na, nb)
    local out = table.create(nout, 1)
    if na==1 and a[1]==1 and nb>1 then return table.clone(b) end
    if nb==1 and b[1]==1 and na>1 then return table.clone(a) end
    for i=1,nout do
        local ai = na - nout + i
        local bi = nb - nout + i
        local da = if ai < 1 then 1 else a[ai]
        local db = if bi < 1 then 1 else b[bi]
        if da==db then out[i]=da
        elseif da==1 then out[i]=db
        elseif db==1 then out[i]=da
        else return nil end
    end
    return out
end

function ExecShape.InferBinary(aShape: {number}, bShape: {number}): {number}
    local out = ExecShape.Broadcast(aShape, bShape)
    assert(out ~= nil, "Incompatible broadcast shapes")
    return out
end

return ExecShape
