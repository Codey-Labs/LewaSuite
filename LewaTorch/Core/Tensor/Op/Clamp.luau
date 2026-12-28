--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Clamp
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local ConfigMod = require(script.Parent.Parent.Parent.Config.Config)
local Enums = Types.Enums
local Op = {}
function Op.Execute(self: Types.Tensor, minV: number, maxV: number): Types.Tensor
    local Route = require(script.Parent.Route)
    local cfg = ConfigMod.Resolve(self._configOverride, nil)
    local isGrad = self.requires_grad and ConfigMod.IsGradEnabled()
    local ctx: Types.ExecutionContext & { minV: number?, maxV: number? } = {
        mode = Enums.ExecutionMode.Eager,
        training = Enums.TrainingMode.Train,
        autograd = if isGrad then Enums.AutogradMode.Enabled else Enums.AutogradMode.Disabled,
        device = self.device,
        dtype = self.dtype,
        Parallel = cfg.Parallel,
        cacheMode = Enums.CacheMode.None,
        cachePath = false,
    }
    ctx.minV = minV
    ctx.maxV = maxV
    return Route.Execute("clamp", {self :: Types.Tensor}, ctx)
end
return Op
