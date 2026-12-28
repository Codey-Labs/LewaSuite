--!strict
local Set = {}
function Set.Value(tensor, indices, v) tensor:set_(indices, v) end
return Set
