--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.IsClose
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local ConfigMod = require(script.Parent.Parent.Parent.Config.Config)
local Enums = Types.Enums
local Op = {}
function Op.Execute(self: Types.Tensor, other: Types.Tensor, rtol: number?, atol: number?): Types.Tensor
    local Route = require(script.Parent.Route)
    local cfg = ConfigMod.Resolve(self._configOverride, nil)
    local ctx: Types.ExecutionContext & { [string]: Types.RuntimeValue } = {
        mode = Enums.ExecutionMode.Eager,
        training = Enums.TrainingMode.Train,
        autograd = Enums.AutogradMode.Disabled,
        device = self.device,
        dtype = self.dtype,
        Parallel = cfg.Parallel,
        cacheMode = Enums.CacheMode.None,
        cachePath = false,
        rtol = rtol,
        atol = atol,
    }
    return Route.Execute("isclose", {self :: Types.Tensor, other}, ctx)
end
return Op
