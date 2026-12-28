--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Module.Base
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type RuntimeValue = Types.RuntimeValue
type DTypeSpec = Types.DTypeSpec

local Module = {}
Module.__index = Module
Module._skipInit = false

-- Pack loading overwrites every parameter, so the random fill done by the
-- constructors would be thrown away. Pretrained.Load turns this on around
-- model construction only; normal construction keeps the same random init.
function Module.BeginSkipInit(): boolean
    local prev = Module._skipInit
    Module._skipInit = true
    return prev
end

function Module.EndSkipInit(prev: boolean): ()
    Module._skipInit = prev
end

-- Task 382: one owner for the constructor rng contract (a function returning a number in
-- [0,1), or nil for the shared math.random stream). Constructors call this at entry.
function Module.ValidateRng(rng: (() -> number)?, name: string): (() -> number)?
    if rng ~= nil and type(rng) ~= "function" then
        error(name .. " rng must be a function returning a number in [0,1), got " .. type(rng), 2)
    end
    return rng :: (() -> number)?
end

export type PackedArgs = { n: number, [number]: RuntimeValue }
export type HookFunction = (mod: Module, ...RuntimeValue) -> RuntimeValue?
export type HookEntry = HookFunction | { fn: HookFunction? }
export type HookEntryTable = { fn: HookFunction? }
export type ForwardPreHook = (mod: Module, args: PackedArgs) -> PackedArgs?
export type ForwardHook = (mod: Module, args: PackedArgs, output: RuntimeValue) -> RuntimeValue?
export type FullBackwardHook = (mod: Module, gradInput: Tensor?, gradOutput: Tensor?) -> Tensor?
export type ModuleStateDict = { [string]: Tensor }
export type StateDictHook = (mod: Module, state: ModuleStateDict, prefix: string, metadata: ModuleStateDict) -> ModuleStateDict?
export type HookHandle = { remove: (self: HookHandle) -> HookHandle }
export type HookableTensor = Tensor & {
    register_hook: (self: HookableTensor, hook: (grad: Tensor) -> Tensor?) -> RuntimeValue,
}

export type Module = typeof(setmetatable({} :: {
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, Module))

function Module.new(name: string?): Module
    local self: Module = setmetatable({
        _name = name or "Module",
        _parameters = {},
        _buffers = {},
        _modules = {},
        _training = true,
    }, Module)
    return self
end

function Module:register_parameter(name: string, tensor: Tensor): ()
    assert(type(name) == "string" and name ~= "", "register_parameter: name must be a non-empty string, got " .. type(name))
    assert(typeof(tensor) == "table" and tensor.shape ~= nil, "register_parameter('" .. name .. "'): expected a Tensor, got " .. typeof(tensor))
    self._parameters[name] = tensor
    tensor._lewaTorchRole = 'parameter'
    rawset(self, name, tensor)
end

function Module:register_buffer(name: string, tensor: Tensor): ()
    -- Task 469: a cheap role marker so an optimizer can refuse a buffer by name.
    assert(type(name) == "string" and name ~= "", "register_buffer: name must be a non-empty string, got " .. type(name))
    assert(typeof(tensor) == "table" and tensor.shape ~= nil, "register_buffer('" .. name .. "'): expected a Tensor, got " .. typeof(tensor))
    self._buffers[name] = tensor
    tensor._lewaTorchRole = 'buffer'
    rawset(self, name, tensor)
end

function Module:register_module(name: string, module: Module): ()
    assert(type(name) == "string" and name ~= "", "register_module: name must be a non-empty string, got " .. type(name))
    assert(typeof(module) == "table" and module._modules ~= nil, "register_module('" .. name .. "'): expected a Module, got " .. typeof(module))
    -- Refuse cycles (self-registration or A -> B -> A): recursive walkers would otherwise recurse forever.
    local seen: {[Module]: boolean} = {}
    local stack = { module }
    while #stack > 0 do
        local cur = table.remove(stack)
        if cur == self then
            error("register_module('" .. name .. "'): cycle detected, cannot register a module that already contains this module", 2)
        end
        if not seen[cur] then
            seen[cur] = true
            for _, child in pairs(cur._modules) do table.insert(stack, child) end
        end
    end
    self._modules[name] = module
    rawset(self, name, module)
end

local function collectParams(m: Module, out: {Tensor}, seen: {[Tensor]: boolean}, seenModules: {[Module]: boolean})
    if seenModules[m] then return end
    seenModules[m] = true
    for _, p in pairs(m._parameters) do
        if not seen[p] then
            seen[p] = true
            table.insert(out, p)
        end
    end
    for _, child in pairs(m._modules) do
        collectParams(child, out, seen, seenModules)
    end
end

function Module:parameters(recurse: boolean?): {Tensor}
    -- Task 418: a module registered more than once (tied weights, a shared submodule) used to
    -- appear once per registration, so an optimizer stepped the SAME tensor twice and doubled
    -- its effective learning rate. Deduplicate by tensor identity, like PyTorch's parameters().
    local out: {Tensor} = {}
    local seen: {[Tensor]: boolean} = {}
    for _, p in pairs(self._parameters) do
        if not seen[p] then
            seen[p] = true
            table.insert(out, p)
        end
    end
    if recurse == nil or recurse == true then
        local seenModules: {[Module]: boolean} = { [self] = true }
        for _, m in pairs(self._modules) do
            collectParams(m, out, seen, seenModules)
        end
    end
    return out
end

-- Task 100: default reset follows PyTorch's set_to_none=True and drops gradient
-- references (call release_grad() to pool a lone grad's storage). Pass set_to_none=false
-- to zero in place and keep the gradient buffers allocated.
function Module:zero_grad(recurse: boolean?, set_to_none: boolean?, _seen: {[Module]: boolean}?): ()
    local drop = set_to_none ~= false
    local seen = _seen or {}
    if seen[self] then return end
    seen[self] = true
    for _, p in pairs(self._parameters) do
        local g = p.grad
        if g ~= nil then
            if drop then
                p:zero_grad()
            else
                g:zero_()
            end
        end
    end
    if recurse == nil or recurse == true then
        for _, m in pairs(self._modules) do
            m:zero_grad(true, set_to_none, seen)
        end
    end
end

function Module:buffers(recurse: boolean?, _seen: {[Module]: boolean}?): {Tensor}
    local out: {Tensor} = {}
    local seen = _seen or {}
    if seen[self] then return out end
    seen[self] = true
    for _, b in pairs(self._buffers) do table.insert(out, b) end
    if recurse == nil or recurse == true then
        for _, m in pairs(self._modules) do
            for _, b in ipairs(m:buffers(true, seen)) do table.insert(out, b) end
        end
    end
    return out
end

function Module:children(): {[string]: Module}
    return self._modules
end

function Module:named_parameters(prefix: string?, _path: {[Module]: boolean}?): {[string]: Tensor}
    local out: {[string]: Tensor} = {}
    -- A shared child is listed under every registration path (tied weights keep both names),
    -- while a cycle on the current recursion path is skipped.
    local path = _path or {}
    if path[self] then return out end
    path[self] = true
    local pre = if prefix then prefix .. "." else ""
    for n, p in pairs(self._parameters) do out[pre .. n] = p end
    for n, m in pairs(self._modules) do
        for k, v in pairs(m:named_parameters(pre .. n, path)) do out[k] = v end
    end
    path[self] = nil
    return out
end

function Module:state_dict(): {[string]: Tensor}
    -- Task 457: buffers (running statistics, masks) were never checkpointed. This returned
    -- named_parameters() only, so a save silently dropped every buffer while
    -- load_state_dict already knew how to copy buffer keys. Parameter names win a collision,
    -- and a shared child is walked once so a cycle cannot recurse.
    local out = self:named_parameters()
    local seen = {}
    local function walk(mod: Module, prefix: string)
        if seen[mod] then
            return
        end
        seen[mod] = true
        for name, tensor in pairs(mod._buffers) do
            local key = if prefix == '' then name else prefix .. '.' .. name
            if out[key] == nil then
                out[key] = tensor
            end
        end
        for name, child in pairs(mod._modules) do
            if child ~= mod then
                walk(child, if prefix == '' then name else prefix .. '.' .. name)
            end
        end
    end
    walk(self, '')
    -- Task 800: state_dict hooks run for the root and every reachable child.
    local seenHooks: {[Module]: boolean} = {}
    local function runStateHooks(mod: Module, prefix: string)
        if seenHooks[mod] then return end
        seenHooks[mod] = true
        local hooks = rawget(mod, "_stateDictHooks")
        if hooks ~= nil then
            for i = 1, #hooks do
                local entry = hooks[i]
                local rawFn = if type(entry) == "table" then entry.fn else entry
                if rawFn ~= nil then
                    local fn = rawFn :: StateDictHook
                    local r = fn(mod, out, prefix, {})
                    if r ~= nil then
                        if type(r) ~= "table" then
                            error("Module:state_dict: hook must return a table or nil, got " .. type(r), 0)
                        end
                        for hk, hv in pairs(r) do
                            if typeof(hv) ~= "table" or hv.shape == nil then
                                error("Module:state_dict: hook entry '" .. tostring(hk) .. "' must be a Tensor, got " .. typeof(hv), 0)
                            end
                        end
                        out = r
                    end
                end
            end
        end
        for name, child in pairs(mod._modules) do
            if child ~= mod then
                runStateHooks(child, if prefix == "" then name else prefix .. "." .. name)
            end
        end
    end
    runStateHooks(self, "")
    for sk, sv in pairs(out) do
        if type(sk) ~= "string" then
            error("Module:state_dict: keys must be strings, got " .. type(sk), 0)
        end
        if typeof(sv) ~= "table" or sv.shape == nil then
            error("Module:state_dict: entry '" .. tostring(sk) .. "' must be a Tensor, got " .. typeof(sv), 0)
        end
    end
    return out
end

function Module:state_names(): {string}
    -- Task 174ay: state_dict() is a {[string]: Tensor} map, so `#state_dict()` is 0 and `ipairs(state_dict)`
    -- visits nothing - a silent zero for anyone who loops the checkpoint. This returns the keys in sorted
    -- order; `for _, name in ipairs(mod:state_names()) do local t = mod:state_dict()[name] end` works.
    local names = {}
    for k in pairs(self:state_dict()) do
        names[#names + 1] = k
    end
    table.sort(names)
    return names
end

function Module:load_state_dict(state: {[string]: Tensor}, strict: boolean?): ()
    if type(state) ~= "table" then
        error("load_state_dict: state must be a table mapping names to Tensors, got " .. type(state), 2)
    end
    for k, v in pairs(state) do
        if type(k) ~= "string" then
            error("load_state_dict: state keys must be strings, got " .. type(k), 2)
        end
        if typeof(v) ~= "table" or v.shape == nil then
            error("load_state_dict: value for '" .. k .. "' must be a Tensor, got " .. typeof(v), 2)
        end
        local parts = string.split(k, ".")
        local cur: Module = self
        for i=1,#parts-1 do
            cur = cur._modules[parts[i]]
            assert(cur ~= nil, "module not found: " .. k)
        end
        local leaf = parts[#parts]
        -- Task 413: copy_ only compares element COUNTS, so a {3,2,1} tensor loaded into a
        -- {2,3} weight silently "worked". A checkpoint keyed by name cannot legitimately
        -- have the wrong shape, so say so instead of reinterpreting the data.
        local function sameShape(a: Tensor, b: Tensor): boolean
            if #a.shape ~= #b.shape then
                return false
            end
            for i = 1, #a.shape do
                if a.shape[i] ~= b.shape[i] then
                    return false
                end
            end
            return true
        end
        if cur._parameters[leaf] then
            assert(
                sameShape(cur._parameters[leaf], v),
                string.format(
                    "load_state_dict shape mismatch for '%s': parameter is [%s], state is [%s]",
                    k,
                    table.concat(cur._parameters[leaf].shape, ","),
                    table.concat(v.shape, ",")
                )
            )
            -- Task 467: copy_ reports only 'dtype mismatch'; name the key and the dtypes.
            assert(
                cur._parameters[leaf].dtype == v.dtype,
                string.format("load_state_dict dtype mismatch for '%s': parameter is %s, state is %s", k, tostring(cur._parameters[leaf].dtype), tostring(v.dtype))
            )
            cur._parameters[leaf]:copy_(v)
            rawset(cur, leaf, cur._parameters[leaf])
        elseif cur._buffers[leaf] then
            -- Task 460: the parameter branch got a shape check in task 413 but this one did not,
            -- so a wrong-shaped buffer was reinterpreted whenever the element counts matched.
            assert(
                sameShape(cur._buffers[leaf], v),
                string.format(
                    "load_state_dict shape mismatch for buffer '%s': buffer is [%s], state is [%s]",
                    k,
                    table.concat(cur._buffers[leaf].shape, ","),
                    table.concat(v.shape, ",")
                )
            )
            assert(
                cur._buffers[leaf].dtype == v.dtype,
                string.format("load_state_dict dtype mismatch for buffer '%s': buffer is %s, state is %s", k, tostring(cur._buffers[leaf].dtype), tostring(v.dtype))
            )
            cur._buffers[leaf]:copy_(v)
            rawset(cur, leaf, cur._buffers[leaf])
        else
            error("parameter not found: " .. k)
        end
    end
    -- Task 411: the loop above walks the DICT, so a state missing keys used to load
    -- "successfully" and leave those parameters at their random initial values - the worst
    -- kind of failure, because training then continues from a half-loaded model. An extra
    -- key already raised; a missing one now does too.
    if strict ~= false then
        local missing = {}
        local params = self:named_parameters()
        -- Parameters only: a checkpoint saved before buffers were written must still load
        -- under strict, so a missing buffer key is not counted as a missing parameter.
        for key in pairs(params) do
            if state[key] == nil then
                missing[#missing + 1] = key
            end
        end
        -- Task 174bc: the buffer exemption is deliberate (Task 460/461) but a silent exemption looks like
        -- a bug, so name the missing buffer keys in the error text and warn when only buffers are missing.
        local missingBuffers = {}
        for key in pairs(self:state_dict()) do
            if params[key] == nil and state[key] == nil then
                missingBuffers[#missingBuffers + 1] = key
            end
        end
        table.sort(missingBuffers)
        local bufferNote = if #missingBuffers > 0
            then string.format(" (buffers exempt from strict: %s)", table.concat(missingBuffers, ", "))
            else ""
        if #missing > 0 then
            table.sort(missing)
            error(
                string.format(
                    "load_state_dict is missing %d parameter(s): %s%s",
                    #missing,
                    table.concat(missing, ", "),
                    bufferNote
                ),
                0
            )
        end
        if #missingBuffers > 0 then
            warn(string.format("load_state_dict: %d buffer key(s) missing and exempt from strict: %s (buffers stay as they are; checkpoints saved before buffers existed must still load)",
                #missingBuffers, table.concat(missingBuffers, ", ")))
        end
    end
end

function Module:train(mode: boolean?, path: {[Module]: boolean}?, done: {[Module]: boolean}?): Module
    -- Task 174az setter sweep: `train('no')` stored the string and read as truthy. Require a boolean.
    if mode ~= nil and type(mode) ~= "boolean" then
        error("Module:train: mode must be true or false, got " .. type(mode), 2)
    end
    -- Task 397: recursion through _modules had no cycle guard, so a module that contains
    -- itself (or a cycle A -> B -> A) recursed until the stack died. `path` is the current
    -- recursion path (a repeat there is a real cycle), `done` is everything already
    -- visited (a legitimately SHARED child is just skipped once, not an error).
    local onPath = path or {}
    local finished = done or {}
    if onPath[self] then
        error(string.format("Module:train cycle detected: '%s' contains itself", tostring(self._name)), 0)
    end
    if finished[self] then
        return self
    end
    onPath[self] = true
    self._training = if mode == nil then true else mode
    for _, m in pairs(self._modules) do m:train(self._training, onPath, finished) end
    onPath[self] = nil
    finished[self] = true
    return self
end

function Module:eval(unexpected: RuntimeValue?): Module
    if unexpected ~= nil then
        error("Module:eval takes no arguments", 2)
    end
    return self:train(false)
end

function Module:is_training(): boolean
    return self._training
end

function Module:forward(input: Tensor): Tensor
    error("Module:forward not implemented for " .. self._name)
end

function Module:set_dtype(dtype: Types.DType | string): Module
	-- Task 174ab: `Tensor:to` took only the enum while the factories took names, and 694 fixed that there. This
	-- function had the same fault: `lin:set_dtype('float64')` died inside the descriptor with "unrecognized
	-- dtype float64", which names the value but not the fix. Both forms resolve here now, and an unknown name
	-- lists the names that work.
	local resolved: Types.DType
	if type(dtype) == "string" then
		local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
		local named = DTypeDescriptor.FromName(dtype)
		assert(named ~= nil, string.format("set_dtype: unknown dtype '%s'; known names are %s",
			dtype, table.concat(DTypeDescriptor.NameList(), ", ")))
		resolved = named :: Types.DType
	else
		local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
		assert(DTypeDescriptor.Exists(dtype),
			"set_dtype: expected a dtype enum value or dtype name, got " .. tostring(dtype) .. " (" .. type(dtype) .. ")")
		resolved = dtype :: Types.DType
	end

	-- Convert all parameters, and every gradient that already exists.
	-- Task 174ae: a gradient left in the old dtype kept accumulating into the new parameter in the old
	-- dtype; a Float64 weight with a Float32 .grad reported the old dtype after backward too.
	for name, param in pairs(self._parameters) do
		param:set_config({dtype = resolved})
		local g = param.grad
		if g ~= nil then
			g:set_config({dtype = resolved})
		end
		rawset(self, name, param)
	end

	-- Convert all buffers
	for name, buf in pairs(self._buffers) do
		buf:set_config({dtype = resolved})
		rawset(self, name, buf)
	end

	-- Recurse into submodules
	for name, submodule in pairs(self._modules) do
		submodule:set_dtype(resolved)
	end

	return self
end

-- Task 800: hooks + PyTorch Module API additions.
-- Contract: forward pre-hooks get (module, args) where args is table.pack(...) of
-- the call arguments; if a pre-hook returns a table it replaces args (.n or #).
-- Forward hooks get (module, args, output); a non-nil return replaces output.
-- Hook entries may be raw functions (NN/Utils pushes functions) or { fn = f }.
local function hookFn(entry: HookEntry): HookFunction?
    if type(entry) == "table" then return (entry :: { fn: HookFunction? }).fn end
    return entry :: HookFunction
end

Module.__call = function(self: Module, ...: RuntimeValue): RuntimeValue
    local args: PackedArgs = table.pack(...) :: PackedArgs
    local pre = rawget(self, "_forwardPreHooks") :: { HookEntry }?
    if pre ~= nil then
        for i = 1, #pre do
            local fn = hookFn(pre[i])
            if fn ~= nil then
                local preFn = fn :: ForwardPreHook
                local r = preFn(self, args)
                if r ~= nil then
                    assert(type(r) == "table", "forward pre-hook must return nil or an argument table")
                    if r.n ~= nil then
                        args = r
                    else
                        args = table.pack(table.unpack(r, 1, #r)) :: PackedArgs
                    end
                end
            end
        end
    end
    local out = self:forward(table.unpack(args, 1, args.n))
    local post = rawget(self, "_forwardHooks") :: { HookEntry }?
    if post ~= nil then
        for i = 1, #post do
            local fn = hookFn(post[i])
            if fn ~= nil then
                local postFn = fn :: ForwardHook
                local r = postFn(self, args, out)
                if r ~= nil then out = r end
            end
        end
    end
    return out
end

local function hookList(self: Module, field: string): { HookEntry }
    local list = rawget(self, field) :: { HookEntry }?
    if list == nil then
        list = {}
        rawset(self, field, list)
    end
    return list :: { HookEntry }
end

local function newHookHandle(entry: HookEntryTable): HookHandle
    local handle = {} :: HookHandle
    function handle.remove(self: HookHandle): HookHandle
        entry.fn = nil
        return self
    end
    return handle
end

function Module:register_forward_pre_hook(hook: ForwardPreHook): HookHandle
    assert(type(hook) == "function", "register_forward_pre_hook: hook must be a function, got " .. type(hook))
    local list = hookList(self, "_forwardPreHooks")
    local entry: HookEntryTable = { fn = hook :: HookFunction }
    list[#list + 1] = entry
    return newHookHandle(entry)
end

function Module:register_forward_hook(hook: ForwardHook): HookHandle
    assert(type(hook) == "function", "register_forward_hook: hook must be a function, got " .. type(hook))
    local list = hookList(self, "_forwardHooks")
    local entry: HookEntryTable = { fn = hook :: HookFunction }
    list[#list + 1] = entry
    return newHookHandle(entry)
end

local function registerOutputHook(out: RuntimeValue, hook: FullBackwardHook, mod: Module): ()
    if type(out) ~= "table" then return end
    local outT = out :: HookableTensor
    if type(outT.register_hook) == "function" then
        outT:register_hook(function(grad: Tensor): Tensor?
            local replaced = hook(mod, nil, grad)
            if replaced ~= nil then return replaced end
            return nil
        end)
        return
    end
    local list = out :: { Tensor }
    local first = list[1]
    if type(first) == "table" then
        local firstT = first :: HookableTensor
        if type(firstT.register_hook) == "function" then
            firstT:register_hook(function(grad: Tensor): Tensor?
                local replaced = hook(mod, nil, grad)
                if replaced ~= nil then return replaced end
                return nil
            end)
        end
    end
end

function Module:register_full_backward_hook(hook: FullBackwardHook): HookHandle
    assert(type(hook) == "function", "register_full_backward_hook: hook must be a function, got " .. type(hook))
    -- The module output is the only tensor this API can hook without a saved input
    -- graph, so grad_input is passed as nil and grad_output as the output gradient.
    return self:register_forward_hook(function(mod: Module, _args: PackedArgs, out: RuntimeValue): RuntimeValue?
        registerOutputHook(out, hook, mod)
        return nil
    end)
end

function Module:register_state_dict_hook(hook: StateDictHook): HookHandle
    assert(type(hook) == "function", "register_state_dict_hook: hook must be a function, got " .. type(hook))
    local list = hookList(self, "_stateDictHooks")
    local entry: HookEntryTable = { fn = hook :: HookFunction }
    list[#list + 1] = entry
    return newHookHandle(entry)
end

function Module:to(target: DTypeSpec): Module
    local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
    if type(target) == "string" then
        local named = DTypeDescriptor.FromName(target)
        if named ~= nil then return self:set_dtype(named) end
        if string.lower(target) == "cpu" then return self end
        error("Module:to: unsupported device '" .. target .. "' (LewaTorch tensors live on CPU only; pass a dtype to cast)", 2)
    end
    assert(DTypeDescriptor.Exists(target), "Module:to: expected a dtype or dtype name, got " .. type(target))
    return self:set_dtype(target)
end

function Module:float(): Module return self:set_dtype(Types.Enums.DType.Float32) end
function Module:double(): Module return self:set_dtype(Types.Enums.DType.Float64) end
function Module:half(): Module return self:set_dtype(Types.Enums.DType.Float16) end
function Module:bfloat16(): Module return self:set_dtype(Types.Enums.DType.BFloat16) end
function Module:int(): Module return self:set_dtype(Types.Enums.DType.Int32) end
function Module:long(): Module return self:set_dtype(Types.Enums.DType.Int64) end
function Module:bool(): Module return self:set_dtype(Types.Enums.DType.Bool) end

function Module:apply(fn: (Module) -> RuntimeValue?): Module
    assert(type(fn) == "function", "Module:apply expects a function")
    local seen: {[Module]: boolean} = {}
    local function rec(m: Module)
        if seen[m] then return end
        seen[m] = true
        for _, child in pairs(m._modules) do rec(child) end
        fn(m)
    end
    rec(self)
    return self
end

function Module:modules(): {Module}
    local out: {Module} = {}
    local seen: {[Module]: boolean} = {}
    local function rec(m: Module)
        if seen[m] then return end
        seen[m] = true
        table.insert(out, m)
        for _, child in pairs(m._modules) do rec(child) end
    end
    rec(self)
    return out
end

function Module:named_modules(prefix: string?): {[string]: Module}
    local out: {[string]: Module} = {}
    local seen: {[Module]: boolean} = {}
    local pre = prefix or ""
    local function rec(m: Module, name: string)
        if seen[m] then return end
        seen[m] = true
        out[name] = m
        for childName, child in pairs(m._modules) do
            if child ~= m then
                rec(child, if name == "" then childName else name .. "." .. childName)
            end
        end
    end
    rec(self, pre)
    return out
end

function Module:named_children(): {[string]: Module}
    local out: {[string]: Module} = {}
    for name, child in pairs(self._modules) do out[name] = child end
    return out
end

function Module:named_buffers(prefix: string?, _seen: {[Module]: boolean}?): {[string]: Tensor}
    local out: {[string]: Tensor} = {}
    local seen = _seen or {}
    if seen[self] then return out end
    seen[self] = true
    local pre = if prefix then prefix .. "." else ""
    for name, b in pairs(self._buffers) do out[pre .. name] = b end
    for name, m in pairs(self._modules) do
        for k, v in pairs(m:named_buffers(pre .. name, seen)) do out[k] = v end
    end
    return out
end

function Module:get_submodule(target: string): Module
    if target == "" then return self end
    assert(type(target) == "string", "get_submodule: target must be a string")
    local cur: Module = self
    for part in string.gmatch(target, "[^.]+") do
        local child = cur._modules[part]
        assert(child ~= nil, "get_submodule: module not found: '" .. target .. "' (missing '" .. part .. "')")
        cur = child
    end
    return cur
end

function Module:get_parameter(target: string): Tensor
    assert(type(target) == "string" and target ~= "", "get_parameter: target must be a non-empty string")
    local dot = string.find(target, ".", 1, true)
    if dot == nil then
        local p = self._parameters[target]
        assert(p ~= nil, "get_parameter: parameter not found: '" .. target .. "'")
        return p
    end
    local child = self._modules[string.sub(target, 1, dot - 1)]
    assert(child ~= nil, "get_parameter: module not found in '" .. target .. "'")
    return child:get_parameter(string.sub(target, dot + 1))
end

function Module:get_buffer(target: string): Tensor
    assert(type(target) == "string" and target ~= "", "get_buffer: target must be a non-empty string")
    local dot = string.find(target, ".", 1, true)
    if dot == nil then
        local b = self._buffers[target]
        assert(b ~= nil, "get_buffer: buffer not found: '" .. target .. "'")
        return b
    end
    local child = self._modules[string.sub(target, 1, dot - 1)]
    assert(child ~= nil, "get_buffer: module not found in '" .. target .. "'")
    return child:get_buffer(string.sub(target, dot + 1))
end

function Module:requires_grad_(flag: boolean?): Module
    local v = if flag == nil then true else flag
    assert(type(v) == "boolean", "requires_grad_: flag must be true or false")
    local seen: {[Module]: boolean} = {}
    local function rec(m: Module)
        if seen[m] then return end
        seen[m] = true
        for _, p in pairs(m._parameters) do
            if p.requires_grad ~= v and DTypeDescriptorFloating(p) then
                p:requires_grad_(v)
            end
        end
        for _, child in pairs(m._modules) do rec(child) end
    end
    rec(self)
    return self
end

function DTypeDescriptorFloating(t: Tensor): boolean
    local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
    return DTypeDescriptor.IsFloating(t.dtype)
end

function Module:share_memory(): Module
    return self
end

export type ModuleClass = typeof(Module)

function Module.Extend(base: Module?): ModuleClass
    local superModule = base or Module
    local subclass = {}
    subclass.__index = subclass
    setmetatable(subclass, {__index = superModule})
    -- Inherit static Extend
    rawset(subclass, "Extend", Module.Extend)
    -- Custom new that sets metatable to subclass
    function subclass.new(name: string?): Module
        local instance: Module = setmetatable({
            _name = name or "Module",
            _parameters = {},
            _buffers = {},
            _modules = {},
            _training = true,
        }, subclass)
        return instance
    end
    -- Forward __call to subclass instances
    rawset(subclass, "__call", Module.__call)
    return subclass :: ModuleClass
end

return Module