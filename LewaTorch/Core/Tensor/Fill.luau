--!strict
local Fill = {}
function Fill.Value(tensor, v) return tensor:fill_(v) end
return Fill
