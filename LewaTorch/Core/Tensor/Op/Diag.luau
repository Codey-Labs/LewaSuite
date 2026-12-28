--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Diag
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local ConfigMod = require(script.Parent.Parent.Parent.Config.Config)
local Enums = Types.Enums
local Op = {}
function Op.Execute(self: Types.Tensor, offset: number?): Types.Tensor
    local Route = require(script.Parent.Route)
    local cfg = ConfigMod.Resolve(self._configOverride, nil)
    local ctx: Types.ExecutionContext & { [string]: Types.RuntimeValue } = {
        mode = Enums.ExecutionMode.Eager,
        training = Enums.TrainingMode.Train,
        autograd = Enums.AutogradMode.Enabled, -- differentiable op; Router gates on inputs
        device = self.device,
        dtype = self.dtype,
        Parallel = cfg.Parallel,
        cacheMode = Enums.CacheMode.None,
        cachePath = false,
        offset = offset,
    }
    return Route.Execute("diag", {self :: Types.Tensor}, ctx)
end
return Op
