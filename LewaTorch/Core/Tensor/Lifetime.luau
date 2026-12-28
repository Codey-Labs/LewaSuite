--!strict
--////////////////////////////////////////////////////////////////////
-- Tensor.Lifetime
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Types)
local Lifetime = {}
type LifetimeTensor = Types.Tensor & {
    _viewBase: Types.Tensor?,
    _pathPlan: Types.Tensor?,
    _releaseOnGraphFree: boolean?,
}
function Lifetime.Destroy(tensor: Types.Tensor)
    if tensor._destroyed then return end
    tensor._destroyed = true
    if tensor.OnDestroy then
        pcall(function() tensor.OnDestroy:Fire(tensor) end)
    end
    -- release storage handle
    if tensor._storageHandle then
        tensor._storageHandle:Release()
        tensor._storageHandle = nil
    end
    -- Task 111: drop graph/view links on explicit destroy so old saved closures cannot pin
    -- the graph or its base tensors.
    local t = tensor :: LifetimeTensor
    t.grad = nil
    t._children = nil
    t._backward = nil
    t._saved = nil
    t._viewBase = nil
    t._pathPlan = nil
    t._releaseOnGraphFree = nil
end
return Lifetime
