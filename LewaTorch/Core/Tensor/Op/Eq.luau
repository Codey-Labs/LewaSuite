--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Eq
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local ConfigMod = require(script.Parent.Parent.Parent.Config.Config)
local Enums = Types.Enums
local Op = {}
function Op.Execute(self: Types.Tensor, other: Types.Tensor | number): Types.Tensor
    local Tensor = require(script.Parent.Parent.Tensor)
    local Route = require(script.Parent.Route)
    local cfg = ConfigMod.Resolve(self._configOverride, nil)
    local ctx: Types.ExecutionContext = {
        mode = Enums.ExecutionMode.Eager,
        training = Enums.TrainingMode.Train,
        autograd = Enums.AutogradMode.Disabled,
        device = self.device,
        dtype = self.dtype,
        Parallel = cfg.Parallel,
        cacheMode = Enums.CacheMode.None,
        cachePath = false,
    }
    local otherT: Types.Tensor
    if typeof(other) == "number" then
        otherT = Tensor.new({}, {dtype = self.dtype})
        otherT:fill_(other)
    else
        otherT = other :: Types.Tensor
        assert(otherT.dtype == self.dtype, "eq: dtype mismatch")
    end
    return Route.Execute("eq", {self :: Types.Tensor, otherT}, ctx)
end
return Op
