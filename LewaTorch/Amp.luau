--!strict
-- LewaTorch.Amp  torch.amp-compatible surface
-- autocast tracks the requested target dtype for the duration of the call; it
-- does not downcast kernels (LewaTorch kernels run in the tensor dtype).
-- GradScaler scales/unscales gradients and handles found_inf growth/backoff.
local Types = require(script.Parent.Types)
local C = require(script.Parent.ExtraCommon)
local ConfigMod = C.Config
local Enums = Types.Enums
type Tensor = Types.Tensor
type DType = Types.DType
type DTypeSpec = Types.DTypeSpec
type RuntimeValue = Types.RuntimeValue

export type AutocastOptions = {
    enabled: boolean?,
    dtype: DTypeSpec?,
    device_type: string?,
}
export type GradScalerOptions = {
    enabled: boolean?,
    init_scale: number?,
    growth_factor: number?,
    backoff_factor: number?,
    growth_interval: number?,
}
export type GradScalerState = {
    scale: number,
    growth_factor: number?,
    backoff_factor: number?,
    growth_interval: number?,
    _growth_tracker: number?,
    _found_inf: number?,
    enabled: boolean?,
}
export type OptimizerLike = {
    _params: {Tensor}?,
    params: {Tensor}?,
    _parameters: {Tensor}?,
    parameters: ((self: OptimizerLike) -> {Tensor})?,
    step: (self: OptimizerLike) -> RuntimeValue?,
}
export type GradScaler = {
    _scale: number,
    _growthFactor: number,
    _backoffFactor: number,
    _growthInterval: number,
    _growthTracker: number,
    _enabled: boolean,
    _foundInf: boolean,
    _unscaled: {[OptimizerLike | {Tensor}]: boolean},
    is_enabled: (self: GradScaler) -> boolean,
    get_scale: (self: GradScaler) -> number,
    set_scale: (self: GradScaler, v: number) -> (),
    scale: (self: GradScaler, loss: Tensor) -> Tensor,
    unscale_: (self: GradScaler, optimizer: OptimizerLike | {Tensor}) -> (),
    step: (self: GradScaler, optimizer: OptimizerLike | {Tensor}, closure: (() -> RuntimeValue?)?) -> RuntimeValue?,
    update: (self: GradScaler) -> (),
    state_dict: (self: GradScaler) -> GradScalerState,
    load_state_dict: (self: GradScaler, state: GradScalerState) -> GradScaler,
}

local M = {}

local autocastState: { enabled: boolean, dtype: DType } = {
    enabled = false,
    dtype = Enums.DType.Float16,
}

function M.is_autocast_enabled(): boolean
    return autocastState.enabled
end

function M.get_autocast_dtype(): DType
    return autocastState.dtype
end

function M.set_autocast_enabled(flag: boolean): ()
    autocastState.enabled = flag == true
end

function M.set_autocast_dtype(dtype: DTypeSpec): ()
    local d = C.resolveDType(dtype, "set_autocast_dtype")
    assert(d ~= nil, "set_autocast_dtype: dtype is required")
    autocastState.dtype = d
end

function M.autocast<T...>(fn: () -> T..., opts: AutocastOptions | DTypeSpec?, dtype: DTypeSpec?): T...
    assert(type(fn) == "function", "autocast: first argument must be a function to run under autocast")
    local prevEnabled = autocastState.enabled
    local prevDtype = autocastState.dtype
    local enabled = true
    local target: DType = prevDtype
    if type(opts) == "table" then
        local o = opts :: AutocastOptions
        if o.enabled ~= nil then enabled = o.enabled == true end
        if o.dtype ~= nil then target = C.resolveDType(o.dtype, "autocast") :: DType end
        if o.device_type ~= nil then
            assert(type(o.device_type) == "string", "autocast: device_type must be a string")
        end
    elseif opts ~= nil then
        target = C.resolveDType(opts, "autocast") :: DType
    end
    if dtype ~= nil then target = C.resolveDType(dtype, "autocast") :: DType end
    autocastState.enabled = enabled
    autocastState.dtype = target
    local packed = table.pack(pcall(fn))
    autocastState.enabled = prevEnabled
    autocastState.dtype = prevDtype
    if not packed[1] then error(packed[2], 0) end
    return table.unpack(packed, 2, packed.n)
end

-- GradScaler ----------------------------------------------------------------
local GradScalerMethods = {}
local GradScalerMeta = { __index = GradScalerMethods }
local GradScaler = {}
GradScaler.__index = GradScalerMethods

local function newScaler(opts: GradScalerOptions?): GradScaler
    local o: GradScalerOptions = opts or {}
    if type(o) ~= "table" then error("GradScaler: opts must be a table", 2) end
    local initScale = if o.init_scale == nil then 65536.0 else o.init_scale
    local growthFactor = if o.growth_factor == nil then 2.0 else o.growth_factor
    local backoffFactor = if o.backoff_factor == nil then 0.5 else o.backoff_factor
    local growthInterval = if o.growth_interval == nil then 2000 else o.growth_interval
    local enabled = if o.enabled == nil then true else o.enabled == true
    assert(type(initScale) == "number" and initScale > 0, "GradScaler: init_scale must be positive")
    assert(type(growthFactor) == "number" and growthFactor > 1, "GradScaler: growth_factor must be > 1")
    assert(type(backoffFactor) == "number" and backoffFactor > 0 and backoffFactor < 1,
        "GradScaler: backoff_factor must be in (0, 1)")
    assert(type(growthInterval) == "number" and growthInterval >= 1 and growthInterval == math.floor(growthInterval),
        "GradScaler: growth_interval must be a positive integer")
    local self = setmetatable({
        _scale = initScale,
        _growthFactor = growthFactor,
        _backoffFactor = backoffFactor,
        _growthInterval = growthInterval,
        _enabled = enabled,
        _growthTracker = 0,
        _foundInf = false,
        _unscaled = {},
    }, GradScalerMeta) :: GradScaler
    return self
end

function GradScaler.new(opts: GradScalerOptions?): GradScaler
    return newScaler(opts)
end

setmetatable(GradScaler, {
    __call = function(_: typeof(GradScaler), opts: GradScalerOptions?): GradScaler
        return newScaler(opts)
    end,
})

function GradScalerMethods.is_enabled(self: GradScaler): boolean
    return self._enabled
end

function GradScalerMethods.get_scale(self: GradScaler): number
    return self._scale
end

function GradScalerMethods.set_scale(self: GradScaler, v: number): ()
    assert(type(v) == "number" and v > 0 and v == v, "GradScaler:set_scale expects a positive number")
    self._scale = v
end

function GradScalerMethods.scale(self: GradScaler, loss: Tensor): Tensor
    assert(C.isTensor(loss), "GradScaler:scale expects a Tensor loss")
    if not self._enabled then return loss end
    local out = loss:mul(self._scale)
    if out.requires_grad then
        -- Mark that the scaled loss carries the scaler scale already applied.
        rawset(out, "_gradScalerScaled", true)
    end
    return out
end

local function paramsOf(optimizer: OptimizerLike | {Tensor}): {Tensor}
    if type(optimizer) == "table" then
        local opt = optimizer :: OptimizerLike
        if opt._params ~= nil then return opt._params end
        if opt.params ~= nil then return opt.params end
        if opt._parameters ~= nil then return opt._parameters end
        if type(opt.parameters) == "function" then
            local getParams = opt.parameters :: (OptimizerLike) -> {Tensor}
            return getParams(opt)
        end
    end
    error("GradScaler: optimizer does not expose its parameters (pass an optimizer or a parameter array)", 2)
end

local function gradHasNonFinite(g: Tensor): boolean
    local vals = g:to_table()
    for i = 1, #vals do
        local v = vals[i]
        if v ~= v or v == math.huge or v == -math.huge then return true end
    end
    return false
end

function GradScalerMethods.unscale_(self: GradScaler, optimizer: OptimizerLike | {Tensor}): ()
    if not self._enabled then return end
    local ps = paramsOf(optimizer)
    local found = false
    for _, p in ipairs(ps) do
        local g = p.grad
        if g ~= nil and gradHasNonFinite(g) then found = true end
    end
    if found then
        self._foundInf = true
    else
        ConfigMod.DoWithGrad(false, function()
            for _, p in ipairs(ps) do
                local g = p.grad
                if g ~= nil then
                    local scaled = g:div(self._scale)
                    rawset(p, "grad", scaled)
                end
            end
        end)
    end
    self._unscaled[optimizer] = true
end

function GradScalerMethods.step(self: GradScaler, optimizer: OptimizerLike | {Tensor}, closure: (() -> RuntimeValue?)?): RuntimeValue?
    local opt = optimizer :: OptimizerLike
    if not self._enabled then
        if closure ~= nil then
            local res = closure()
            return res
        end
        return opt:step()
    end
    if self._unscaled[optimizer] ~= true then
        self:unscale_(optimizer)
    end
    if self._foundInf then
        self._unscaled[optimizer] = nil
        return nil
    end
    local result
    if closure ~= nil then
        assert(type(closure) == "function", "GradScaler:step closure must be a function")
        local packed = table.pack(pcall(function()
            closure()
        end))
        if not packed[1] then
            self._unscaled[optimizer] = nil
            error(packed[2], 0)
        end
    end
    result = opt:step()
    self._unscaled[optimizer] = nil
    return result
end

function GradScalerMethods.update(self: GradScaler): ()
    if not self._enabled then return end
    if self._foundInf then
        self._scale *= self._backoffFactor
        self._growthTracker = 0
    else
        self._growthTracker += 1
        if self._growthTracker >= self._growthInterval then
            self._scale *= self._growthFactor
            self._growthTracker = 0
        end
    end
    self._foundInf = false
    self._unscaled = {}
end

function GradScalerMethods.state_dict(self: GradScaler): GradScalerState
    return {
        scale = self._scale,
        growth_factor = self._growthFactor,
        backoff_factor = self._backoffFactor,
        growth_interval = self._growthInterval,
        _growth_tracker = self._growthTracker,
        _found_inf = if self._foundInf then 1 else 0,
        enabled = self._enabled,
    }
end

function GradScalerMethods.load_state_dict(self: GradScaler, state: GradScalerState): GradScaler
    assert(type(state) == "table" and type(state.scale) == "number" and state.scale > 0,
        "GradScaler:load_state_dict needs a state table with a positive scale")
    self._scale = state.scale
    if state.growth_factor ~= nil then
        assert(type(state.growth_factor) == "number" and state.growth_factor > 1, "GradScaler: bad growth_factor")
        self._growthFactor = state.growth_factor
    end
    if state.backoff_factor ~= nil then
        assert(type(state.backoff_factor) == "number" and state.backoff_factor > 0 and state.backoff_factor < 1,
            "GradScaler: bad backoff_factor")
        self._backoffFactor = state.backoff_factor
    end
    if state.growth_interval ~= nil then
        assert(type(state.growth_interval) == "number" and state.growth_interval >= 1, "GradScaler: bad growth_interval")
        self._growthInterval = state.growth_interval
    end
    if state._growth_tracker ~= nil then self._growthTracker = state._growth_tracker end
    if state._found_inf ~= nil then self._foundInf = state._found_inf ~= 0 end
    if state.enabled ~= nil then self._enabled = state.enabled == true end
    self._unscaled = {}
    return self
end

M.GradScaler = GradScaler

return M
