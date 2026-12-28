--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- DType.Size
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
local Descriptor = require(script.Parent.Descriptor)
type DType = Types.DType

local Size = {}

function Size.Of(dtype: DType): number
    return Descriptor.ByteSize(dtype)
end

return Size
