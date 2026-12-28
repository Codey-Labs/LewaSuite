--!strict
local Promote = require(script.Parent.Parent.Core.DType.Promote)
local DType = {}
function DType.InferBinary(aDType, bDType)
    return Promote.Promote(aDType, bDType)
end
return DType
