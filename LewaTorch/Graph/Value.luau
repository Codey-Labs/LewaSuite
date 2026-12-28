--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Graph.Value
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type GraphValue = Types.GraphValue
local Value = {}
function Value.new(id: number, shape: Types.Shape?, dtype: Types.DType?): GraphValue
    return {id=id, shape=shape, dtype=dtype}
end
return Value
