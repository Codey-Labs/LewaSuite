--!strict
local Fallback = {}
function Fallback.NeedsAllocate(reason: string): boolean return true end
return Fallback
