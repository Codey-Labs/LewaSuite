--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Dot
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Op = {}
function Op.Execute(self: Types.Tensor, other: Types.Tensor): Types.Tensor
    local Route = require(script.Parent.Route)
    local ConfigMod = require(script.Parent.Parent.Parent.Config.Config)
    local Enums = Types.Enums
    local cfg = ConfigMod.Resolve(self._configOverride, nil)
    local isGrad = (self.requires_grad or other.requires_grad) and ConfigMod.IsGradEnabled()
    local ctx: Types.ExecutionContext = {
        mode = Enums.ExecutionMode.Eager,
        training = Enums.TrainingMode.Train,
        autograd = if isGrad then Enums.AutogradMode.Enabled else Enums.AutogradMode.Disabled,
        device = self.device,
        dtype = self.dtype,
        Parallel = cfg.Parallel,
        cacheMode = Enums.CacheMode.None,
        cachePath = false,
    }
    return Route.Execute("dot", {self :: Types.Tensor, other}, ctx)
end
return Op
