--!strict
local Types = require(script.Parent.Parent.Parent.Types)
local AliasAnalysis = {}
function AliasAnalysis.Aliases(a: Types.Tensor, b: Types.Tensor): boolean
    return rawequal(a._storageHandle, b._storageHandle)
end
function AliasAnalysis.Overlap(a: Types.Tensor, b: Types.Tensor): boolean
    -- conservative: if same storage, assume overlap
    return rawequal(a._storageHandle.storage, b._storageHandle.storage)
end
return AliasAnalysis
