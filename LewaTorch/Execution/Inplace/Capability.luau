--!strict
local Types = require(script.Parent.Parent.Parent.Types)
local Capability = {}
function Capability.ForOp(op: string): Types.InplaceCapability
    local elem = {add=true, sub=true, mul=true, div=true}
    if elem[op] then return {supportsInplace=true, requiresContiguous=false} end
    return {supportsInplace=false}
end
return Capability
