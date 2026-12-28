--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.DivInplace
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local ConfigMod = require(script.Parent.Parent.Parent.Config.Config)
local StrideMod = require(script.Parent.Parent.Stride)
local Enums = Types.Enums
local Op = {}
function Op.Execute(self: Types.Tensor, other: Types.Tensor | number): Types.Tensor
    assert(not (self :: Types.Tensor)._destroyed, "div_ on destroyed tensor")
    assert((self :: Types.Tensor).requires_grad == false, "div_: inplace not allowed on requires_grad tensor")
    local contig = (self :: Types.Tensor):is_contiguous()
    -- Task 97: scalar inplace op on a strided-but-dense view (see AddInplace.luau).
    local denseScalar = not contig and typeof(other) == "number" and StrideMod.CoversWholeRange(self)
    assert(contig or denseScalar, "div_: requires contiguous tensor")
    local Tensor = require(script.Parent.Parent.Tensor)
    local Route = require(script.Parent.Route)
    -- planning via injected Route (no Execution require; see Route)
    local otherT: Types.Tensor
    if typeof(other) == "number" then
        -- Task 63: autograd is off for every inplace form (asserted above), so the scalar is shared.
        otherT = Tensor.scalarFor(self.dtype, other)
    else
        assert(not (other :: Types.Tensor)._destroyed, "div_ with destroyed tensor")
        otherT = other :: Types.Tensor
        assert(otherT.dtype == self.dtype, "div_: dtype mismatch")
    end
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
    if denseScalar then
        return Route.DenseScalarInplace(self, "div", otherT, ctx)
    end
    local plan = Route.PlanInplace("div", {self, otherT}, {self}, ctx)
    if plan.mode ~= Enums.OutputMode.InplaceSelf and plan.mode ~= Enums.OutputMode.Explicit then
        error("div_: inplace not supported here")
    end
    Route.ExecuteWithOutputs("div", {self, otherT}, {self}, ctx)
    self._version += 1
    local sig = rawget(self, "_sigDataChange")
    if sig then (sig :: Types.Signal<Types.Tensor>):Fire(self) end
    return self
end
return Op