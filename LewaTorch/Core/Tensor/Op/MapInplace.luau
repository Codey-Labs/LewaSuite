--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.MapInplace
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Op = {}
-- Direct loop (not a Router task): arbitrary Lua closures must never
-- cross the Parallel backend boundary (AGENTS.md rule 28), exactly like map/map2.
function Op.Execute(self: Types.Tensor, fn: (number) -> number): Types.Tensor
    assert(not (self :: Types.TensorPrivate)._destroyed, "map_ on destroyed tensor")
    assert(self.requires_grad == false, "map_: inplace not allowed on requires_grad tensor")
    local priv = self :: Types.TensorPrivate
    local IndexMod = require(script.Parent.Parent.Index)
    local Access = require(script.Parent.Parent.Parent.Storage.Access)
    local Codec = require(script.Parent.Parent.Parent.DType.Codec)
    local Descriptor = require(script.Parent.Parent.Parent.DType.Descriptor)
    local bs = Descriptor.ByteSize(priv.dtype)
    local storage = priv._storageHandle.storage
    for li = 0, priv.numel - 1 do
        local off = IndexMod.LinearToOffset(priv, li)
        local byte = priv.offset + off * bs
        local v = Access.ReadNumber(storage, priv.dtype, byte)
        local spans = storage:GetSpans(byte, bs)
        local sp = spans[1]
        Codec.Write(priv.dtype, sp.buffer, sp.offset, fn(v))
    end
    priv._version += 1
    local sig = rawget(priv, "_sigDataChange")
    if sig then (sig :: Types.Signal<Types.Tensor>):Fire(priv :: Types.Tensor) end
    return self
end
return Op
