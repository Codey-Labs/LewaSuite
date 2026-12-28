--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Addmm
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local ConfigMod = require(script.Parent.Parent.Parent.Config.Config)
local Enums = Types.Enums
local Op = {}
function Op.Execute(self: Types.Tensor, mat1: Types.Tensor, mat2: Types.Tensor, alpha: number?, beta: number?): Types.Tensor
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
        alpha = alpha,
        beta = beta,
    }
    local DPP = require(script.Parent.Parent.Parent.Parent.Parallel.DataParallel)
    local ewA = DPP.EffectiveWorkers({self, mat1, mat2})
    if ewA ~= nil then ctx.Parallel = {Workers = ewA} end
    if DPP.ShouldUse("addmm", mat1, mat2, ctx) then
        return DPP.Execute("addmm", self, mat1, mat2, ctx)
    end
    return Route.Execute("addmm", {self :: Types.Tensor, mat1, mat2}, ctx)
end
return Op
