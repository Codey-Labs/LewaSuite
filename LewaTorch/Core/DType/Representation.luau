--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- DType.Representation
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
local Descriptor = require(script.Parent.Descriptor)
type DType = Types.DType
type Representation = Types.Representation

local Representation = {}

function Representation.Of(dtype: DType): Representation
    return Descriptor.Representation(dtype)
end

function Representation.IsNative(dtype: DType): boolean
    local r = Descriptor.Representation(dtype)
    return r == Types.Enums.Representation.Native
end

function Representation.IsSoftware(dtype: DType): boolean
    local r = Descriptor.Representation(dtype)
    return r == Types.Enums.Representation.Software
end

return Representation
