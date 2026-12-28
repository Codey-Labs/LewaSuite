--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Execution.Broadcast  central broadcast logic
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Shape = Types.Shape
type BroadcastPlan = Types.BroadcastPlan
local Broadcast = {}
function Broadcast.BroadcastShapes(aShape: Shape, bShape: Shape): Shape?
    local nA = #aShape
    local nB = #bShape
    local nOut = math.max(nA, nB)
    local out: Shape = table.create(nOut)
    for i=1,nOut do
        local aDim = aShape[nA - nOut + i] or 1
        local bDim = bShape[nB - nOut + i] or 1
        if aDim == bDim then out[i]=aDim
        elseif aDim==1 then out[i]=bDim
        elseif bDim==1 then out[i]=aDim
        else return nil end
    end
    return out
end
function Broadcast.Plan(aShape: Shape, bShape: Shape, aStrides: {number}, bStrides: {number}): BroadcastPlan?
    local outShape = Broadcast.BroadcastShapes(aShape, bShape)
    if not outShape then return nil end
    local nOut = #outShape
    local nA = #aShape
    local nB = #bShape
    local aOutStrides = table.create(nOut, 0)
    local bOutStrides = table.create(nOut, 0)
    for i=1,nOut do
        local aIdx = nA - nOut + i
        local bIdx = nB - nOut + i
        local aDim = if aIdx>=1 then aShape[aIdx] else 1
        local bDim = if bIdx>=1 then bShape[bIdx] else 1
        local outDim = outShape[i]
        if aDim==outDim then aOutStrides[i]= if aIdx>=1 then aStrides[aIdx] else 0
        else aOutStrides[i]=0 end
        if bDim==outDim then bOutStrides[i]= if bIdx>=1 then bStrides[bIdx] else 0
        else bOutStrides[i]=0 end
    end
    local needs = false
    for i=1,nOut do if aOutStrides[i]==0 or bOutStrides[i]==0 then needs=true; break end end
    return {outShape=outShape, aStrides=aOutStrides, bStrides=bOutStrides, needsBroadcast=needs}
end
function Broadcast.Compatible(aShape: Shape, bShape: Shape): boolean
    return Broadcast.BroadcastShapes(aShape, bShape) ~= nil
end
return Broadcast
