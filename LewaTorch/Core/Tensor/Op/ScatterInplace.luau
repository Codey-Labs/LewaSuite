--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.ScatterInplace
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local ConfigMod = require(script.Parent.Parent.Parent.Config.Config)
local Enums = Types.Enums
local Op = {}
function Op.Execute(self: Types.Tensor, dim: number, index: Types.Tensor, src: Types.Tensor | number): Types.Tensor
    assert(not (self :: Types.Tensor)._destroyed, "scatter_ on destroyed tensor")
    assert((self :: Types.Tensor).requires_grad == false, "scatter_: inplace not allowed on requires_grad tensor")
    assert((self :: Types.Tensor):is_contiguous(), "scatter_: requires contiguous tensor")
    local Tensor = require(script.Parent.Parent.Tensor)
    local Route = require(script.Parent.Route)
    -- planning via injected Route (no Execution require; see Route)
    local srcT: Types.Tensor
    if typeof(src) == "number" then
        srcT = Tensor.new(index.shape, {dtype = self.dtype})
        srcT:fill_(src)
    else
        srcT = src :: Types.Tensor
        assert(srcT.dtype == self.dtype, "scatter_: dtype mismatch")
        -- exact per-dimension shape, not just numel (task 244): a same-numel wrong
        -- shape, e.g. {1,4} against a {2,2} index, used to be accepted and then indexed
        -- as if it were flat. Match Op/ScatterAdd's check from task 234.
        assert(#srcT.shape == #index.shape, "scatter_: src must have the same shape as index")
        for d = 1, #index.shape do
            assert(srcT.shape[d] == index.shape[d], "scatter_: src must have the same shape as index")
        end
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
        dim = dim,
    }
    local plan = Route.PlanInplace("scatter", {self, index, srcT}, {self}, ctx)
    if plan.mode ~= Enums.OutputMode.InplaceSelf and plan.mode ~= Enums.OutputMode.Explicit then
        error("scatter_: inplace not supported here")
    end
    Route.ExecuteWithOutputs("scatter", {self, index, srcT}, {self}, ctx)
    self._version += 1
    local sig = rawget(self, "_sigDataChange")
    if sig then (sig :: Types.Signal<Types.Tensor>):Fire(self) end
    return self
end
return Op
