--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- DType.Cast
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
local Descriptor = require(script.Parent.Descriptor)
type DType = Types.DType

local Cast = {}

function Cast.CanCast(from: DType, to: DType): boolean
    -- All dtypes can cast to each other via numeric conversion
    return true
end

function Cast.CastNumber(value: number, from: DType, to: DType): number
    -- For native numeric types, just return number (clamping for ints happens in codecs)
    return value
end

return Cast
