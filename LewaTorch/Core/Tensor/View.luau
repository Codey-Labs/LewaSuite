--!strict
--////////////////////////////////////////////////////////////////////
-- Tensor.View  (re-exports view ops via Tensor)
--////////////////////////////////////////////////////////////////////
local View = {}
function View.Reshape(tensor, shape) return tensor:reshape(shape) end
function View.Transpose(tensor, d0,d1) return tensor:transpose(d0,d1) end
function View.Permute(tensor, order) return tensor:permute(order) end
return View
