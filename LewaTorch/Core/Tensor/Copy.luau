--!strict
local Copy = {}
function Copy.From(dst, src) return dst:copy_(src) end
return Copy
