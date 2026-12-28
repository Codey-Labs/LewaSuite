--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- DType.Registry
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
local Descriptor = require(script.Parent.Descriptor)
type DType = Types.DType
type DTypeDescriptor = Types.DTypeDescriptor

local Registry = {}

function Registry.Get(dtype: DType): DTypeDescriptor
    return Descriptor.Get(dtype)
end

function Registry.Exists(dtype: DType): boolean
    local ok,_ = pcall(function() return Descriptor.Get(dtype) end)
    return ok
end

function Registry.All(): {DTypeDescriptor}
    return Descriptor.All()
end

function Registry.Count(): number
    return #Registry.All()
end

function Registry.Names(): {string}
    local out = {}
    for _,d in ipairs(Registry.All()) do table.insert(out, d.label) end
    table.sort(out)
    return out
end

return Registry
