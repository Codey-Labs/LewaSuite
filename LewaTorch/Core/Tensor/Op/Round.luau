--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.Round
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local ConfigMod = require(script.Parent.Parent.Parent.Config.Config)
local DTypeDescriptor = require(script.Parent.Parent.Parent.DType.Descriptor)
local Enums = Types.Enums
local Op = {}
function Op.Execute(self: Types.Tensor, ndigits: number?, mode: Types.RoundMode?): Types.Tensor
    local Route = require(script.Parent.Route)
    local cfg = ConfigMod.Resolve(self._configOverride, nil)
    local isGrad = self.requires_grad and ConfigMod.IsGradEnabled()
    -- Task 104: rounding is defined for floating-point tensors (PyTorch-like).
    -- The generic unary kernel crashes on wide integer codecs; refuse clearly.
    if not DTypeDescriptor.IsFloating(self.dtype) then
        error("round: expects a floating-point tensor, got " .. tostring(self.dtype), 2)
    end
    -- Task 104: ndigits defaults to 0 and the tie rule defaults to half-to-even (banker's).
    local nd: number = if ndigits == nil then 0 else ndigits
    if type(nd) ~= "number" or nd ~= nd or nd == math.huge or nd == -math.huge or nd ~= math.floor(nd) then
        error("round: ndigits must be an integer number of decimal places, got " .. tostring(ndigits), 2)
    end
    local modeKey = "half_to_even"
    if mode ~= nil then
        local modeNames: {[Types.RoundMode]: string} = Types.RoundModeNames
        local key = modeNames[mode]
        if key == nil then
            error("round: unknown rounding mode " .. tostring(mode)
                .. "; use Enums.RoundMode.HalfToEven, HalfToOdd, HalfUp, HalfDown, HalfAwayFromZero, or HalfTowardZero", 2)
        end
        modeKey = key
    end
    local ctx: Types.ExecutionContext = {
        mode = Enums.ExecutionMode.Eager,
        training = Enums.TrainingMode.Train,
        autograd = if isGrad then Enums.AutogradMode.Enabled else Enums.AutogradMode.Disabled,
        device = self.device,
        dtype = self.dtype,
        Parallel = cfg.Parallel,
        cacheMode = Enums.CacheMode.None,
        cachePath = false,
        roundNd = nd :: number,
        roundMode = modeKey,
    }
    return Route.Execute("round", {self :: Types.Tensor}, ctx)
end
return Op
