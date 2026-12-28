--!strict
local Get = {}
function Get.Value(tensor, indices) return tensor:get(indices) end
return Get
