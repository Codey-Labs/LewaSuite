--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Add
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
    -- Use Tensor's _ctx logic via direct require
    local isGrad = (self.requires_grad or (typeof(other) == "table" and (other :: Types.Tensor).requires_grad == true)) and ConfigMod.IsGradEnabled()
    ctx.autograd = if isGrad then Enums.AutogradMode.Enabled else Enums.AutogradMode.Disabled
    if typeof(other)=="number" then
        -- Task 63: with autograd off the scalar is a shared scratch tensor, so a scalar op allocates nothing.
        local s = if isGrad then (function()
            local t = Tensor.new({}, {dtype=self.dtype}); t:set_({}, other); return t
        end)() else Tensor.scalarFor(self.dtype, other)
        return Route.Execute("add", {self :: Types.Tensor, s}, ctx)
    else
        return Route.Execute("add", {self :: Types.Tensor, other :: Types.Tensor}, ctx)
    end
end
return Op