--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- DType.Promote
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type DType = Types.DType
local Enums = Types.Enums

local Promote = {}

local rank: {[DType]: number} = {
    [Enums.DType.Bool] = 0,
    [Enums.DType.Int8] = 1,
    [Enums.DType.UInt8] = 1,
    [Enums.DType.Int16] = 2,
    [Enums.DType.UInt16] = 2,
    [Enums.DType.Float16] = 3,
    [Enums.DType.BFloat16] = 4,
    [Enums.DType.Int32] = 5,
    [Enums.DType.UInt32] = 5,
    [Enums.DType.Int64] = 6,
    [Enums.DType.UInt64] = 6,
    [Enums.DType.Float32] = 7,
    [Enums.DType.Int128] = 8,
    [Enums.DType.UInt128] = 8,
    [Enums.DType.Float64] = 9,
}

function Promote.Promote(a: DType, b: DType): DType
    if a == b then return a end
    local ra = rank[a] or 0
    local rb = rank[b] or 0
    if ra >= rb then return a else return b end
end

function Promote.PromoteList(dtypes: {DType}): DType
    assert(#dtypes > 0, "PromoteList requires at least one dtype")
    local best = dtypes[1]
    for i=2,#dtypes do best = Promote.Promote(best, dtypes[i]) end
    return best
end

return Promote
