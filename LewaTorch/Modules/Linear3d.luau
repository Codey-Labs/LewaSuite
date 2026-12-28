--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Linear3d
--
-- Static helper: applies a 2D-only Modules.Linear over the last dim
-- of a 3D [B, T, E] tensor via a flatten/apply/unflatten sandwich.
-- Single source of truth for the Linear-over-3D pattern
-- (Modules.Linear only supports 1D/2D inputs).
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module

local Linear3d = {}

function Linear3d.Apply(proj: Module, x: Tensor): Tensor
    assert(x.ndim == 3, "Linear3d.Apply needs 3D [B,T,E] input")
    local b = x.shape[1]
    local t = x.shape[2]
    local e = x.shape[3]
    local flat = proj:forward(x:reshape({b * t, e}))
    return flat:reshape({b, t, flat.shape[2]})
end

return Linear3d
