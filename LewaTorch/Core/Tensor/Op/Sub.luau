--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Sub
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local ConfigMod = require(script.Parent.Parent.Parent.Config.Config)
local Enums = Types.Enums
local Op = {}


function Op.Execute(self: Types.Tensor, other: Types.Tensor | number): Types.Tensor
    local Tensor = require(script.Parent.Parent.Tensor)
    local Route = require(script.Parent.Route)
    local cfg = ConfigMod.Resolve(self._configOverride, nil)
    local isGrad = (self.requires_grad or (typeof(other) == "table" and (other :: Types.Tensor).requires_grad == true)) and ConfigMod.IsGradEnabled()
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
    if typeof(other)=="number" then
        -- Task 63: with autograd off the scalar is a shared scratch tensor, so a scalar op allocates nothing.
        local s = if isGrad then (function()
            local t = Tensor.new({}, {dtype=self.dtype}); t:set_({}, other); return t
        end)() else Tensor.scalarFor(self.dtype, other)
        return Route.Execute("sub", {self :: Types.Tensor, s}, ctx)
    else
        return Route.Execute("sub", {self :: Types.Tensor, other :: Types.Tensor}, ctx)
    end
end-- Task 64: number - tensor without the neg-then-add round trip. The scalar is
-- handed to the same fused sub walk as the first operand, so it is one pass
-- over the output instead of two passes and two allocations.
function Op.ExecuteScalarFirst(self: Types.Tensor, scalar: number): Types.Tensor
    local Tensor = require(script.Parent.Parent.Tensor)
    local Route = require(script.Parent.Route)
    local cfg = ConfigMod.Resolve(self._configOverride, nil)
    local isGrad = self.requires_grad == true and ConfigMod.IsGradEnabled()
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
    local s = Tensor.new({}, {dtype=self.dtype})
    s:set_({}, scalar)
    return Route.Execute("sub", {s, self}, ctx)
end

return Op