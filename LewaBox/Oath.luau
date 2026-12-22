--!strict
--!optimize 2
--[[
████████████████████████████████████████████████████████████████████████████████
█  Oath      Strongly-typed Promise library for Roblox Luau                    █
█  Version: 2.0.0                                                              █
█                                                                              █
█  Built on the Promise/A+ coroutine-reuse runtime. Every public method is     █
█  fully typed via the typeof(setmetatable) pattern so chains infer T through  █
█  the entire pipeline with zero :: any leakage.                               █
█                                                                              █
█  ▸ Creation ──────────────────────────────────────────────────────────────── █
█    Oath.new(executor)            → Oath<T>                                   █
█    Oath.defer(executor)          → Oath<T>   (deferred to next Heartbeat)    █
█    Oath.resolve(value)           → Oath<T>                                   █
█    Oath.reject(reason)           → Oath<never>                               █
█    Oath.try(fn, ...)             → Oath<T>                                   █
█    Oath.delay(seconds)           → Oath<number>                              █
█    Oath.fromEvent(signal, pred?) → Oath<T>                                   █
█    Oath.promisify(fn)            → wrapped fn returning Oath<T>              █
█                                                                              █
█  ▸ Combination ───────────────────────────────────────────────────────────── █
█    Oath.all(oaths)               → Oath<{T}>                                 █
█    Oath.allSettled(oaths)        → Oath<{SettledResult<T>}>                  █
█    Oath.any(oaths)               → Oath<T>                                   █
█    Oath.race(oaths)              → Oath<T>                                   █
█    Oath.some(oaths, n)           → Oath<{T}>                                 █
█    Oath.first(oaths)             → Oath<T>   (alias for any)                 █
█                                                                              █
█  ▸ Iteration ─────────────────────────────────────────────────────────────── █
█    Oath.each(list, fn)           → Oath<{U}>                                 █
█    Oath.fold(list, fn, seed)     → Oath<U>                                   █
█                                                                              █
█  ▸ Retry ─────────────────────────────────────────────────────────────────── █
█    Oath.retry(fn, times, ...)    → Oath<T>                                   █
█    Oath.retryWithDelay(fn,n,s,...) → Oath<T>                                 █
█                                                                              █
█  ▸ Chaining ──────────────────────────────────────────────────────────────── █
█    oath:andThen(onFulfilled)     → Oath<U>                                   █
█    oath:andThenCall(fn, ...)     → Oath<U>                                   █
█    oath:andThenReturn(value)     → Oath<U>                                   █
█    oath:catch(onRejected)        → Oath<T | U>                               █
█    oath:finally(onFinally)       → Oath<T>                                   █
█    oath:finallyCall(fn, ...)     → Oath<T>                                   █
█    oath:finallyReturn(...)       → Oath<T>                                   █
█    oath:tap(fn)                  → Oath<T>   (passthrough peek)              █
█    oath:tee(fn)                  → Oath<T>   (side-effect, ignores fn error) █
█    oath:mapErr(fn)               → Oath<T>   (transform rejection value)     █
█    oath:recover(fn)              → Oath<T>   (alias for catch returning T)   █
█    oath:timeout(secs, reason?)   → Oath<T>                                   █
█    oath:now(reason?)             → Oath<T>                                   █
█    oath:after(seconds)           → Oath<T>   (delay then pass value through) █
█    oath:unless(predicate, err?)  → Oath<T>   (reject if predicate is true)   █
█                                                                              █
█  ▸ Inspection ────────────────────────────────────────────────────────────── █
█    oath:getStatus()              → Status                                    █
█    oath:isPending()              → boolean                                   █
█    oath:isResolved()             → boolean                                   █
█    oath:isRejected()             → boolean                                   █
█    oath:isCancelled()            → boolean                                   █
█                                                                              █
█  ▸ Await (yields) ────────────────────────────────────────────────────────── █
█    oath:await()                  → (boolean, T | any)                        █
█    oath:expect()                 → T  (errors on rejection)                  █
█    oath:awaitStatus()            → (Status, T | any)                         █
█                                                                              █
█  ▸ Lifecycle ─────────────────────────────────────────────────────────────── █
█    oath:cancel()                 → ()                                        █
█                                                                              █
█  ▸ Error helpers ─────────────────────────────────────────────────────────── █
█    Oath.Error.new(opts, parent?) → OathError                                 █
█    Oath.Error.is(v)              → boolean                                   █
█    Oath.Error.isKind(v, kind)    → boolean                                   █
█    Oath.Error.Kind               : ErrorKind enum (symbol-based)             █
█                                                                              █
█  ▸ Diagnostics ───────────────────────────────────────────────────────────── █
█    Oath.is(v)                    → boolean                                   █
█    Oath.onUnhandledRejection(fn) → () -> ()  (disconnect fn)                 █
█                                                                              █
████████████████████████████████████████████████████████████████████████████████
--]]

-- ─── Services ─────────────────────────────────────────────────────────────────

local RunService = game:GetService("RunService")

-- ─── Version ──────────────────────────────────────────────────────────────────

local VERSION = "2.0.0"

-- ─── Aliases ──────────────────────────────────────────────────────────────────

local tinsert = table.insert
local tremove = table.remove
local tfind   = table.find
local sfmt    = string.format
local type_   = type
local oclock  = os.clock

-- ══════════════════════════════════════════════════════════════════════════════
--  §1  Symbol factory  (newproxy-based, identity comparison only)
-- ══════════════════════════════════════════════════════════════════════════════

local function Symbol(label: string): unknown
	local s = newproxy(true)
	getmetatable(s).__tostring = function() return "Oath." .. label end
	return s
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §2  Status enum  (symbols, not strings)
-- ══════════════════════════════════════════════════════════════════════════════

local StatusEnum = {
	Started   = Symbol("Status.Started"),
	Resolved  = Symbol("Status.Resolved"),
	Rejected  = Symbol("Status.Rejected"),
	Cancelled = Symbol("Status.Cancelled"),
}
table.freeze(StatusEnum)

export type Status =
	typeof(StatusEnum.Started)
| typeof(StatusEnum.Resolved)
| typeof(StatusEnum.Rejected)
| typeof(StatusEnum.Cancelled)

-- ══════════════════════════════════════════════════════════════════════════════
--  §3  OathError  (rich error object with chain support)
-- ══════════════════════════════════════════════════════════════════════════════

local ErrorKindEnum = {
	ExecutionError    = Symbol("Error.Kind.ExecutionError"),
	AlreadyCancelled  = Symbol("Error.Kind.AlreadyCancelled"),
	NotResolvedInTime = Symbol("Error.Kind.NotResolvedInTime"),
	TimedOut          = Symbol("Error.Kind.TimedOut"),
}
table.freeze(ErrorKindEnum)

export type ErrorKind =
	typeof(ErrorKindEnum.ExecutionError)
| typeof(ErrorKindEnum.AlreadyCancelled)
| typeof(ErrorKindEnum.NotResolvedInTime)
| typeof(ErrorKindEnum.TimedOut)

export type OathError = {
	error        : string,
	trace        : string?,
	context      : string?,
	kind         : ErrorKind?,
	parent       : OathError?,
	createdTick  : number,
	createdTrace : string,
	is           : (v: unknown) -> boolean,
	isKind       : (v: unknown, kind: ErrorKind) -> boolean,
	extend       : (self: OathError, opts: { error: string?, kind: ErrorKind?, trace: string?, context: string? }) -> OathError,
	getErrorChain: (self: OathError) -> { OathError },
}

local OathErrorMeta: { [string]: unknown } = {}
OathErrorMeta.__index = OathErrorMeta

local function _newOathError(
	opts: { error: string?, kind: ErrorKind?, trace: string?, context: string? }?,
	parent: OathError?
): OathError
	local o = opts or {}
	-- We build the table inline and cast once; all fields are known and typed.
	local obj = {
		error        = tostring(o.error or "[No error text provided]"),
		trace        = o.trace,
		context      = o.context,
		kind         = o.kind,
		parent       = parent,
		createdTick  = oclock(),
		createdTrace = debug.traceback(),
	}
	return (setmetatable(obj, OathErrorMeta) :: unknown) :: OathError
end

function OathErrorMeta:__tostring(): string
	local self2 = self :: OathError
	local parts: { string } = { sfmt("-- OathError(%s) --", tostring(self2.kind or "?")) }
	local chain = self2:getErrorChain()
	for _, e in ipairs(chain) do
		tinsert(parts, e.trace or e.error)
		if e.context then tinsert(parts, e.context) end
	end
	return table.concat(parts, "\n")
end

function OathErrorMeta:getErrorChain(): { OathError }
	local self2 = self :: OathError
	local chain: { OathError } = { self2 }
	while chain[#chain].parent do
		tinsert(chain, chain[#chain].parent :: OathError)
	end
	return chain
end

function OathErrorMeta:extend(
	opts: { error: string?, kind: ErrorKind?, trace: string?, context: string? }
): OathError
	local self2 = self :: OathError
	return _newOathError({
		error   = opts.error,
		kind    = opts.kind or self2.kind,
		trace   = opts.trace,
		context = opts.context,
	}, self2)
end

local OathErrorModule = {
	Kind = ErrorKindEnum,
	new  = _newOathError,
	is = function(v: unknown): boolean
		if type_(v) ~= "table" then return false end
		return getmetatable(v) == OathErrorMeta
	end,
	isKind = function(v: unknown, kind: ErrorKind): boolean
		if type_(v) ~= "table" then return false end
		if getmetatable(v) ~= OathErrorMeta then return false end
		return (v :: OathError).kind == kind
	end,
}

-- ══════════════════════════════════════════════════════════════════════════════
--  §4  Exported public types
-- ══════════════════════════════════════════════════════════════════════════════

export type SettledResult<T> = {
	status : Status,
	value  : T?,
	reason : unknown?,
}

--[[
	Oath<T> — the public-facing type.

	Using typeof(setmetatable(...)) gives Luau full generic inference through
	chains:  Oath<number>:andThen(n -> n*2)  →  Oath<number>  ✓

	Every method is declared here with exact generic signatures so that
	callers never see `any`.
--]]
export type Oath<T> = typeof(setmetatable(
	{} :: {
		-- Status inspection ──────────────────────────────────────────────────
		getStatus   : (self: Oath<T>) -> Status,
		isPending   : (self: Oath<T>) -> boolean,
		isResolved  : (self: Oath<T>) -> boolean,
		isRejected  : (self: Oath<T>) -> boolean,
		isCancelled : (self: Oath<T>) -> boolean,

		-- Core chaining ──────────────────────────────────────────────────────
		andThen       : <U>(self: Oath<T>, onFulfilled: ((value: T) -> (U | Oath<U>))?, onRejected: ((reason: unknown) -> (U | Oath<U>))?) -> Oath<U>,
		andThenCall   : <U>(self: Oath<T>, fn: (...unknown) -> U, ...unknown) -> Oath<U>,
		andThenReturn : <U>(self: Oath<T>, value: U) -> Oath<U>,
		catch         : <U>(self: Oath<T>, onRejected: (reason: unknown) -> (T | U | Oath<T | U>)) -> Oath<T | U>,
		finally       : (self: Oath<T>, onFinally: ((status: Status) -> unknown)?) -> Oath<T>,
		finallyCall   : (self: Oath<T>, fn: (...unknown) -> unknown, ...unknown) -> Oath<T>,
		finallyReturn : (self: Oath<T>, ...unknown) -> Oath<T>,

		-- Extra combinators ──────────────────────────────────────────────────
		tap     : (self: Oath<T>, fn: (value: T) -> unknown) -> Oath<T>,
		tee     : (self: Oath<T>, fn: (value: T) -> unknown) -> Oath<T>,
		mapErr  : <E>(self: Oath<T>, fn: (reason: unknown) -> E) -> Oath<T>,
		recover : (self: Oath<T>, fn: (reason: unknown) -> T | Oath<T>) -> Oath<T>,
		timeout : (self: Oath<T>, seconds: number, reason: unknown?) -> Oath<T>,
		now     : (self: Oath<T>, reason: unknown?) -> Oath<T>,
		after   : (self: Oath<T>, seconds: number) -> Oath<T>,
		unless  : (self: Oath<T>, predicate: (value: T) -> boolean, reason: unknown?) -> Oath<T>,

		-- Await (yielding) ───────────────────────────────────────────────────
		await       : (self: Oath<T>) -> (boolean, T),
		expect      : (self: Oath<T>) -> T,
		awaitStatus : (self: Oath<T>) -> (Status, T),

		-- Lifecycle ──────────────────────────────────────────────────────────
		cancel : (self: Oath<T>) -> (),
	},
	{} :: {
		__tostring : (self: Oath<T>) -> string,
	}
	))

-- ══════════════════════════════════════════════════════════════════════════════
--  §5  Internal implementation type
--      OathImpl is the concrete table the metatable is stamped onto.
--      It is NOT exported — consumers only ever see Oath<T>.
-- ══════════════════════════════════════════════════════════════════════════════

local MODE_KEY_MT = { __mode = "k" }

--[[
	OathImpl is typed as a struct (not { [string]: unknown }) so that every
	field access below is type-safe without casts.
--]]
type OathImpl = {
	_status          : Status,
	_source          : string,
	_values          : { unknown }?,
	_valuesLength    : number,
	_unhandledReject : boolean,
	_queuedResolve   : { (...unknown) -> () },
	_queuedReject    : { (...unknown) -> () },
	_queuedFinally   : { (Status) -> () },
	_cancellationHook: (() -> ())?,
	_parent          : OathImpl?,
	_consumers       : { [OathImpl]: boolean },
	_thread          : thread?,
}

-- ══════════════════════════════════════════════════════════════════════════════
--  §6  Typed OathProto  ← THE KEY FIX
--
--  Previously OathProto was typed as { [string]: unknown }, making every
--  method call return `unknown` and forcing :: any everywhere downstream.
--  Now it is a typed struct matching OathImpl's method surface, so the
--  type-checker can follow method calls without any casts.
-- ══════════════════════════════════════════════════════════════════════════════

type OathProtoType = {
	-- Internal helpers
	_andThen          : (self: OathImpl, traceback: string, successHandler: ((unknown) -> unknown)?, failureHandler: ((unknown) -> unknown)?) -> OathImpl,
	_finally          : (self: OathImpl, traceback: string, finallyHandler: ((Status) -> unknown)?) -> OathImpl,
	_resolve          : (self: OathImpl, ...unknown) -> (),
	_reject           : (self: OathImpl, ...unknown) -> (),
	_finalize         : (self: OathImpl) -> (),
	_consumerCancelled: (self: OathImpl, consumer: OathImpl) -> (),
	-- Public instance methods
	getStatus    : (self: OathImpl) -> Status,
	isPending    : (self: OathImpl) -> boolean,
	isResolved   : (self: OathImpl) -> boolean,
	isRejected   : (self: OathImpl) -> boolean,
	isCancelled  : (self: OathImpl) -> boolean,
	andThen      : (self: OathImpl, onFulfilled: ((unknown) -> unknown)?, onRejected: ((unknown) -> unknown)?) -> OathImpl,
	andThenCall  : (self: OathImpl, fn: (...unknown) -> unknown, ...unknown) -> OathImpl,
	andThenReturn: (self: OathImpl, ...unknown) -> OathImpl,
	catch        : (self: OathImpl, onRejected: ((unknown) -> unknown)?) -> OathImpl,
	tap          : (self: OathImpl, fn: (unknown) -> unknown) -> OathImpl,
	tee          : (self: OathImpl, fn: (unknown) -> unknown) -> OathImpl,
	mapErr       : (self: OathImpl, fn: (unknown) -> unknown) -> OathImpl,
	recover      : (self: OathImpl, fn: (unknown) -> unknown) -> OathImpl,
	finally      : (self: OathImpl, fn: ((Status) -> unknown)?) -> OathImpl,
	finallyCall  : (self: OathImpl, fn: (...unknown) -> unknown, ...unknown) -> OathImpl,
	finallyReturn: (self: OathImpl, ...unknown) -> OathImpl,
	timeout      : (self: OathImpl, seconds: number, reason: unknown?) -> OathImpl,
	now          : (self: OathImpl, reason: unknown?) -> OathImpl,
	after        : (self: OathImpl, seconds: number) -> OathImpl,
	unless       : (self: OathImpl, predicate: (unknown) -> boolean, reason: unknown?) -> OathImpl,
	awaitStatus  : (self: OathImpl) -> (Status, ...unknown),
	await        : (self: OathImpl) -> (boolean, ...unknown),
	expect       : (self: OathImpl) -> ...unknown,
	cancel       : (self: OathImpl) -> (),
}

local OathProto: OathProtoType = {} :: OathProtoType
local OathMeta = { __index = OathProto }

-- ══════════════════════════════════════════════════════════════════════════════
--  §7  GoodSignal-style coroutine runner  (zero-alloc hot path)
-- ══════════════════════════════════════════════════════════════════════════════

local freeRunnerThread: thread? = nil

local function _acquireAndCall(fn: (...unknown) -> (), ...: unknown)
	local acquired = freeRunnerThread
	freeRunnerThread = nil
	fn(...)
	freeRunnerThread = acquired
end

local function _runnerLoop()
	while true do
		_acquireAndCall(coroutine.yield())
	end
end

local function _spawnWithRunner(fn: (...unknown) -> (), ...: unknown)
	if not freeRunnerThread then
		freeRunnerThread = coroutine.create(_runnerLoop)
		coroutine.resume(freeRunnerThread :: thread)
	end
	task.spawn(freeRunnerThread :: thread, fn, ...)
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §8  Pack / unpack helpers
-- ══════════════════════════════════════════════════════════════════════════════

local function _pack(...): (number, { unknown })
	return select("#", ...), { ... }
end

local function _packResult(success: boolean, ...): (boolean, number, { unknown })
	return success, select("#", ...), { ... }
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §9  Error construction helpers
-- ══════════════════════════════════════════════════════════════════════════════

local function _makeErrorHandler(traceback: string): (unknown) -> OathError
	return function(err: unknown): OathError
		if type_(err) == "table" and getmetatable(err) == OathErrorMeta then
			return err :: OathError
		end
		return _newOathError({
			error   = tostring(err),
			kind    = ErrorKindEnum.ExecutionError,
			trace   = debug.traceback(tostring(err), 2),
			context = "Oath created at:\n\n" .. traceback,
		})
	end
end

local function _runExecutor(
	traceback: string,
	callback : (...unknown) -> (),
	...: unknown
): (boolean, number, { unknown })
	return _packResult(xpcall(callback, _makeErrorHandler(traceback), ...))
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §10  Internal callability check
-- ══════════════════════════════════════════════════════════════════════════════

local function _isCallable(v: unknown): boolean
	if type_(v) == "function" then return true end
	if type_(v) == "table" then
		local mt = getmetatable(v)
		if mt ~= nil and type_(mt) == "table" then
			return type_(rawget(mt :: { [string]: unknown }, "__call")) == "function"
		end
	end
	return false
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §11  Oath.is forward declaration + unhandled rejection registry
-- ══════════════════════════════════════════════════════════════════════════════

-- Forward-declared; body assigned in §13 after OathMeta is defined.
local _isOath: (v: unknown) -> boolean

local _unhandledRejectionCallbacks: { (oath: OathImpl, ...unknown) -> () } = {}

-- ══════════════════════════════════════════════════════════════════════════════
--  §12  Internal constructor _new
-- ══════════════════════════════════════════════════════════════════════════════

local _new: (traceback: string, callback: (...unknown) -> (), parent: OathImpl?) -> OathImpl

_new = function(traceback: string, callback: (...unknown) -> (), parent: OathImpl?): OathImpl
	if parent ~= nil and getmetatable(parent) ~= OathMeta then
		error("Argument #3 to Oath._new must be an Oath or nil", 2)
	end

	local self: OathImpl = setmetatable({
		_status          = StatusEnum.Started,
		_source          = traceback,
		_values          = nil,
		_valuesLength    = -1,
		_unhandledReject = true,
		_queuedResolve   = {},
		_queuedReject    = {},
		_queuedFinally   = {},
		_cancellationHook = nil,
		_parent          = parent,
		_consumers       = setmetatable({} :: { [OathImpl]: boolean }, MODE_KEY_MT),
		_thread          = nil,
	} :: OathImpl, OathMeta) :: OathImpl

	if parent and parent._status == StatusEnum.Started then
		parent._consumers[self] = true
	end

	local function resolve(...: unknown)
		OathProto._resolve(self, ...)
	end
	local function reject(...: unknown)
		OathProto._reject(self, ...)
	end
	local function onCancel(hook: (() -> ())?): boolean
		if hook then
			if self._status == StatusEnum.Cancelled then
				hook()
			else
				self._cancellationHook = hook
			end
		end
		return self._status == StatusEnum.Cancelled
	end

	self._thread = coroutine.create(function()
		local ok, _, result = _runExecutor(traceback, callback, resolve, reject, onCancel)
		if not ok then
			reject(result[1])
		end
	end)

	task.spawn(self._thread :: thread)
	return self
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §13  OathMeta.__tostring
-- ══════════════════════════════════════════════════════════════════════════════

function OathMeta.__tostring(self: OathImpl): string
	return sfmt("Oath(%s)", tostring(self._status))
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §14  Status inspection
-- ══════════════════════════════════════════════════════════════════════════════

function OathProto.getStatus(self: OathImpl): Status
	return self._status
end

function OathProto.isPending(self: OathImpl): boolean
	return self._status == StatusEnum.Started
end

function OathProto.isResolved(self: OathImpl): boolean
	return self._status == StatusEnum.Resolved
end

function OathProto.isRejected(self: OathImpl): boolean
	return self._status == StatusEnum.Rejected
end

function OathProto.isCancelled(self: OathImpl): boolean
	return self._status == StatusEnum.Cancelled
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §15  _andThen (internal workhorse)
--
--  Handlers receive `unknown` (not `any`). The public andThen<T,U> wrapper
--  supplies typed lambdas that satisfy this contract while the public Oath<T>
--  type propagates the generic through to callers.
-- ══════════════════════════════════════════════════════════════════════════════

function OathProto._andThen(
	self: OathImpl,
	traceback: string,
	successHandler: ((unknown) -> unknown)?,
	failureHandler: ((unknown) -> unknown)?
): OathImpl
	self._unhandledReject = false

	if self._status == StatusEnum.Cancelled then
		local cancelled = _new(traceback, function() end)
		OathProto.cancel(cancelled)
		return cancelled
	end

	local result = _new(traceback, function(
		resolve: (...unknown) -> (),
		reject : (...unknown) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local successCb: (...unknown) -> () = resolve
		local failureCb: (...unknown) -> () = reject

		if successHandler then
			local handler = successHandler
			successCb = function(...: unknown)
				local res = handler(...)
				if _isOath(res) then
					(res :: OathImpl):andThen(resolve, reject)
				else
					resolve(res)
				end
			end
		end

		if failureHandler then
			local handler = failureHandler
			failureCb = function(...: unknown)
				local res = handler(...)
				if _isOath(res) then
					(res :: OathImpl):andThen(resolve, reject)
				else
					resolve(res)
				end
			end
		end

		if self._status == StatusEnum.Started then
			tinsert(self._queuedResolve, successCb)
			tinsert(self._queuedReject, failureCb)

			onCancel(function()
				if self._status == StatusEnum.Started then
					local ri = tfind(self._queuedResolve, successCb)
					if ri then tremove(self._queuedResolve, ri) end
					local fi = tfind(self._queuedReject, failureCb)
					if fi then tremove(self._queuedReject, fi) end
				end
			end)
		elseif self._status == StatusEnum.Resolved then
			successCb(table.unpack(self._values :: { unknown }, 1, self._valuesLength))
		elseif self._status == StatusEnum.Rejected then
			failureCb(table.unpack(self._values :: { unknown }, 1, self._valuesLength))
		end
	end, self)

	return result
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §16  Public chaining methods
-- ══════════════════════════════════════════════════════════════════════════════

function OathProto.andThen(
	self: OathImpl,
	onFulfilled: ((unknown) -> unknown)?,
	onRejected : ((unknown) -> unknown)?
): OathImpl
	assert(onFulfilled == nil or _isCallable(onFulfilled),
		"Oath:andThen → onFulfilled must be a function or nil")
	assert(onRejected == nil or _isCallable(onRejected),
		"Oath:andThen → onRejected must be a function or nil")
	return OathProto._andThen(self, debug.traceback(nil, 2), onFulfilled, onRejected)
end

function OathProto.andThenCall(self: OathImpl, fn: (...unknown) -> unknown, ...: unknown): OathImpl
	assert(_isCallable(fn), "Oath:andThenCall → fn must be a function")
	local n, values = _pack(...)
	return OathProto._andThen(self, debug.traceback(nil, 2), function()
		return fn(table.unpack(values, 1, n))
	end, nil)
end

function OathProto.andThenReturn(self: OathImpl, ...: unknown): OathImpl
	local n, values = _pack(...)
	return OathProto._andThen(self, debug.traceback(nil, 2), function()
		return table.unpack(values, 1, n)
	end, nil)
end

function OathProto.catch(self: OathImpl, onRejected: ((unknown) -> unknown)?): OathImpl
	assert(onRejected == nil or _isCallable(onRejected),
		"Oath:catch → onRejected must be a function or nil")
	return OathProto._andThen(self, debug.traceback(nil, 2), nil, onRejected)
end

-- tap — passthrough peek; waits on a returned Oath but discards its value ─────

function OathProto.tap(self: OathImpl, fn: (unknown) -> unknown): OathImpl
	assert(_isCallable(fn), "Oath:tap → fn must be a function")
	local tb = debug.traceback(nil, 2)
	return OathProto._andThen(self, tb, function(...: unknown)
		local rv = fn(...)
		if _isOath(rv) then
			local n, values = _pack(...)
			return (rv :: OathImpl):andThen(function()
				return table.unpack(values, 1, n)
			end, nil)
		end
		return ...
	end, nil)
end

-- tee — fire-and-forget side-effect; fn errors are silently swallowed ─────────

function OathProto.tee(self: OathImpl, fn: (unknown) -> unknown): OathImpl
	assert(_isCallable(fn), "Oath:tee → fn must be a function")
	local tb = debug.traceback(nil, 2)
	return OathProto._andThen(self, tb, function(...: unknown)
		pcall(fn, ...)
		return ...
	end, nil)
end

-- mapErr — transform rejection value without recovering ───────────────────────

function OathProto.mapErr(self: OathImpl, fn: (unknown) -> unknown): OathImpl
	assert(_isCallable(fn), "Oath:mapErr → fn must be a function")
	local tb = debug.traceback(nil, 2)
	return _new(tb, function(
		resolve : (...unknown) -> (),
		reject  : (...unknown) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local inner = OathProto._andThen(self, tb, resolve, function(reason: unknown)
			local ok, transformed = pcall(fn, reason)
			reject(if ok then transformed else reason)
		end)
		onCancel(function()
			OathProto.cancel(inner)
		end)
	end, self)
end

-- recover — catch alias guaranteed to return T ────────────────────────────────

function OathProto.recover(self: OathImpl, fn: (unknown) -> unknown): OathImpl
	assert(_isCallable(fn), "Oath:recover → fn must be a function")
	return OathProto._andThen(self, debug.traceback(nil, 2), nil, fn)
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §17  _finally (internal)
-- ══════════════════════════════════════════════════════════════════════════════

function OathProto._finally(
	self: OathImpl,
	traceback: string,
	finallyHandler: ((Status) -> unknown)?
): OathImpl
	self._unhandledReject = false

	return _new(traceback, function(
		resolve : (...unknown) -> (),
		reject  : (...unknown) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local handlerOath: OathImpl? = nil

		onCancel(function()
			OathProto._consumerCancelled(self, self)
			if handlerOath then
				OathProto.cancel(handlerOath :: OathImpl)
			end
		end)

		local finallyCb: (Status) -> () = function(_status: Status)
			resolve(self)
		end

		if finallyHandler then
			local handler = finallyHandler
			finallyCb = function(status: Status)
				local rv = handler(status)
				if _isOath(rv) then
					local ho = rv :: OathImpl
					handlerOath = ho
					OathProto._finally(ho, traceback, function(s: Status)
						if s ~= StatusEnum.Rejected then
							resolve(self)
						end
					end)
					OathProto._andThen(ho, traceback, nil, function(...: unknown)
						reject(...)
					end)
				else
					resolve(self)
				end
			end
		end

		if self._status == StatusEnum.Started then
			tinsert(self._queuedFinally, finallyCb)
		else
			finallyCb(self._status)
		end
	end)
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §18  Public finally / finallyCall / finallyReturn
-- ══════════════════════════════════════════════════════════════════════════════

function OathProto.finally(self: OathImpl, fn: ((Status) -> unknown)?): OathImpl
	assert(fn == nil or _isCallable(fn), "Oath:finally → fn must be a function or nil")
	return OathProto._finally(self, debug.traceback(nil, 2), fn)
end

function OathProto.finallyCall(self: OathImpl, fn: (...unknown) -> unknown, ...: unknown): OathImpl
	assert(_isCallable(fn), "Oath:finallyCall → fn must be a function")
	local n, values = _pack(...)
	return OathProto._finally(self, debug.traceback(nil, 2), function()
		return fn(table.unpack(values, 1, n))
	end)
end

function OathProto.finallyReturn(self: OathImpl, ...: unknown): OathImpl
	local n, values = _pack(...)
	return OathProto._finally(self, debug.traceback(nil, 2), function()
		return table.unpack(values, 1, n)
	end)
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §19  timeout / now / after / unless
-- ══════════════════════════════════════════════════════════════════════════════

-- Forward-declare OathModule so timeout/now can call Oath.race / Oath.delay.
local OathModule: {
	Version : string,
	Status  : typeof(StatusEnum),
	Error   : typeof(OathErrorModule),
	is      : (v: unknown) -> boolean,
	new     : <T>(executor: (resolve: (T) -> (), reject: (unknown) -> (), onCancel: ((() -> ())?) -> boolean) -> ()) -> Oath<T>,
	defer   : <T>(executor: (resolve: (T) -> (), reject: (unknown) -> (), onCancel: ((() -> ())?) -> boolean) -> ()) -> Oath<T>,
	resolve : <T>(value: T) -> Oath<T>,
	reject  : (reason: unknown) -> Oath<never>,
	try     : <T>(fn: (...unknown) -> T, ...unknown) -> Oath<T>,
	delay   : (seconds: number) -> Oath<number>,
	fromEvent     : <T>(signal: RBXScriptSignal, predicate: ((...unknown) -> boolean)?) -> Oath<T>,
	promisify     : <A, T>(fn: (A) -> T) -> (A) -> Oath<T>,
	all           : <T>(oaths: { Oath<T> }) -> Oath<{ T }>,
	allSettled    : <T>(oaths: { Oath<T> }) -> Oath<{ SettledResult<T> }>,
	any           : <T>(oaths: { Oath<T> }) -> Oath<T>,
	race          : <T>(oaths: { Oath<T> }) -> Oath<T>,
	some          : <T>(oaths: { Oath<T> }, count: number) -> Oath<{ T }>,
	first         : <T>(oaths: { Oath<T> }) -> Oath<T>,
	each          : <T, U>(list: { T | Oath<T> }, fn: (value: T, index: number) -> (U | Oath<U>)) -> Oath<{ U }>,
	fold          : <T, U>(list: { T | Oath<T> }, fn: (acc: U, value: T, index: number) -> (U | Oath<U>), seed: U) -> Oath<U>,
	retry         : <T>(fn: (...unknown) -> Oath<T>, times: number, ...unknown) -> Oath<T>,
	retryWithDelay: <T>(fn: (...unknown) -> Oath<T>, times: number, seconds: number, ...unknown) -> Oath<T>,
	onUnhandledRejection: (fn: (oath: unknown, ...unknown) -> ()) -> () -> (),
} = {} :: {
	Version : string,
	Status  : typeof(StatusEnum),
	Error   : typeof(OathErrorModule),
	is      : (v: unknown) -> boolean,
	new     : <T>(executor: (resolve: (T) -> (), reject: (unknown) -> (), onCancel: ((() -> ())?) -> boolean) -> ()) -> Oath<T>,
	defer   : <T>(executor: (resolve: (T) -> (), reject: (unknown) -> (), onCancel: ((() -> ())?) -> boolean) -> ()) -> Oath<T>,
	resolve : <T>(value: T) -> Oath<T>,
	reject  : (reason: unknown) -> Oath<never>,
	try     : <T>(fn: (...unknown) -> T, ...unknown) -> Oath<T>,
	delay   : (seconds: number) -> Oath<number>,
	fromEvent     : <T>(signal: RBXScriptSignal, predicate: ((...unknown) -> boolean)?) -> Oath<T>,
	promisify     : <A, T>(fn: (A) -> T) -> (A) -> Oath<T>,
	all           : <T>(oaths: { Oath<T> }) -> Oath<{ T }>,
	allSettled    : <T>(oaths: { Oath<T> }) -> Oath<{ SettledResult<T> }>,
	any           : <T>(oaths: { Oath<T> }) -> Oath<T>,
	race          : <T>(oaths: { Oath<T> }) -> Oath<T>,
	some          : <T>(oaths: { Oath<T> }, count: number) -> Oath<{ T }>,
	first         : <T>(oaths: { Oath<T> }) -> Oath<T>,
	each          : <T, U>(list: { T | Oath<T> }, fn: (value: T, index: number) -> (U | Oath<U>)) -> Oath<{ U }>,
	fold          : <T, U>(list: { T | Oath<T> }, fn: (acc: U, value: T, index: number) -> (U | Oath<U>), seed: U) -> Oath<U>,
	retry         : <T>(fn: (...unknown) -> Oath<T>, times: number, ...unknown) -> Oath<T>,
	retryWithDelay: <T>(fn: (...unknown) -> Oath<T>, times: number, seconds: number, ...unknown) -> Oath<T>,
	onUnhandledRejection: (fn: (oath: unknown, ...unknown) -> ()) -> () -> (),
}

-- ─── _isOath body (needs OathMeta and OathModule both in scope) ───────────────
_isOath = function(v: unknown): boolean
	if type_(v) ~= "table" then return false end
	local mt = getmetatable(v)
	if mt == OathMeta then return true end
	-- Duck-type interop: check for andThen method
	if mt == nil then return _isCallable((v :: { [string]: unknown }).andThen) end
	if type_(mt) == "table" then
		local idx = rawget(mt :: { [string]: unknown }, "__index")
		if type_(idx) == "table" then
			return _isCallable(rawget(idx :: { [string]: unknown }, "andThen"))
		end
	end
	return false
end

function OathProto.timeout(self: OathImpl, seconds: number, reason: unknown?): OathImpl
	local tb = debug.traceback(nil, 2)
	local delayOath = _new(tb, function(
		resolve : (number) -> (),
		_reject : (...unknown) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		-- inline delay logic to avoid circular dependency at call time
		local startTime = oclock()
		local endTime   = startTime + (if seconds >= 1/60 and seconds ~= math.huge then seconds else 1/60)
		local conn: RBXScriptConnection
		conn = RunService.Heartbeat:Connect(function()
			if oclock() >= endTime then
				conn:Disconnect()
				resolve(oclock() - startTime)
			end
		end)
		onCancel(function() conn:Disconnect() end)
	end) :: OathImpl

	local timeoutOath = OathProto._andThen(delayOath, tb, function(_elapsed: unknown)
		return _new(tb, function(
			_r : (...unknown) -> (),
			rej: (...unknown) -> ()
		)
			rej(if reason ~= nil then reason else _newOathError({
				kind    = ErrorKindEnum.TimedOut,
				error   = "Timed out",
				context = sfmt("Timeout of %.2f seconds exceeded.\n:timeout() called at:\n\n%s", seconds, tb),
			}))
		end)
	end, nil)

	-- race between self and the timeout rejection
	local children: { OathImpl } = { self, timeoutOath }
	return _new(tb, function(
		resolve : (...unknown) -> (),
		reject  : (...unknown) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local finished = false
		local function cancelAll()
			for _, c in ipairs(children) do OathProto.cancel(c) end
		end
		local function settle(fn: (...unknown) -> ()): (...unknown) -> ()
			return function(...: unknown)
				if not finished then
					cancelAll()
					finished = true
					fn(...)
				end
			end
		end
		if onCancel(settle(reject)) then return end
		for _, c in ipairs(children) do
			OathProto._andThen(c, tb, settle(resolve), settle(reject))
		end
	end, self)
end

function OathProto.now(self: OathImpl, reason: unknown?): OathImpl
	local tb = debug.traceback(nil, 2)
	if self._status == StatusEnum.Resolved then
		return OathProto._andThen(self, tb, function(...: unknown)
			return ...
		end, nil)
	end
	return _new(tb, function(
		_r : (...unknown) -> (),
		rej: (...unknown) -> ()
	)
		rej(if reason ~= nil then reason else _newOathError({
			kind    = ErrorKindEnum.NotResolvedInTime,
			error   = "Oath was not resolved in time for :now()",
			context = ":now() called at:\n\n" .. tb,
		}))
	end)
end

-- after — delay then pass the resolved value straight through ─────────────────

function OathProto.after(self: OathImpl, seconds: number): OathImpl
	assert(type_(seconds) == "number", "Oath:after → seconds must be a number")
	local tb = debug.traceback(nil, 2)
	return OathProto._andThen(self, tb, function(...: unknown)
		local n, values = _pack(...)
		return _new(tb, function(
			resolve : (...unknown) -> (),
			_reject : (...unknown) -> (),
			onCancel: ((() -> ())?) -> boolean
		)
			local target = oclock() + (if seconds >= 1/60 then seconds else 1/60)
			local conn: RBXScriptConnection
			conn = RunService.Heartbeat:Connect(function()
				if oclock() >= target then
					conn:Disconnect()
					resolve(table.unpack(values, 1, n))
				end
			end)
			onCancel(function() conn:Disconnect() end)
		end)
	end, nil)
end

-- unless — reject if a predicate is truthy, otherwise pass value through ──────

function OathProto.unless(self: OathImpl, predicate: (unknown) -> boolean, reason: unknown?): OathImpl
	assert(_isCallable(predicate), "Oath:unless → predicate must be a function")
	local tb = debug.traceback(nil, 2)
	return OathProto._andThen(self, tb, function(...: unknown)
		if predicate(...) then
			return _new(tb, function(
				_r : (...unknown) -> (),
				rej: (...unknown) -> ()
			)
				rej(if reason ~= nil then reason else _newOathError({
					kind    = ErrorKindEnum.ExecutionError,
					error   = "Oath:unless → predicate returned true",
					context = ":unless() called at:\n\n" .. tb,
				}))
			end)
		end
		return ...
	end, nil)
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §20  Await methods (yielding)
-- ══════════════════════════════════════════════════════════════════════════════

function OathProto.awaitStatus(self: OathImpl): (Status, ...unknown)
	self._unhandledReject = false

	if self._status == StatusEnum.Started then
		local thread = coroutine.running()
		OathProto._finally(self, "[awaitStatus]", function()
			task.spawn(thread)
		end)
		OathProto._andThen(
			OathProto._finally(self, "[awaitStatus-catch]", nil),
			"[awaitStatus-catch-inner]",
			nil,
			function() end
		)
		coroutine.yield()
	end

	if self._status == StatusEnum.Resolved or self._status == StatusEnum.Rejected then
		return self._status, table.unpack(self._values :: { unknown }, 1, self._valuesLength)
	end
	return self._status
end

function OathProto.await(self: OathImpl): (boolean, ...unknown)
	local status, rest = OathProto.awaitStatus(self)
	if status == StatusEnum.Resolved then
		return true, table.unpack(self._values :: { unknown }, 1, self._valuesLength)
	else
		return false, table.unpack(self._values or {}, 1, self._valuesLength)
	end
end

function OathProto.expect(self: OathImpl): ...unknown
	local status = OathProto.awaitStatus(self)
	if status ~= StatusEnum.Resolved then
		local err = self._values and self._values[1]
		error(if err == nil then "Oath:expect() → Oath was not resolved" else err, 2)
	end
	return table.unpack(self._values :: { unknown }, 1, self._valuesLength)
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §21  cancel / _consumerCancelled
-- ══════════════════════════════════════════════════════════════════════════════

function OathProto.cancel(self: OathImpl)
	if self._status ~= StatusEnum.Started then return end

	self._status = StatusEnum.Cancelled

	if self._cancellationHook then
		self._cancellationHook()
	end

	if self._thread then
		coroutine.close(self._thread)
	end

	if self._parent then
		OathProto._consumerCancelled(self._parent, self)
	end

	for child in pairs(self._consumers) do
		OathProto.cancel(child)
	end

	OathProto._finalize(self)
end

function OathProto._consumerCancelled(self: OathImpl, consumer: OathImpl)
	if self._status ~= StatusEnum.Started then return end
	self._consumers[consumer] = nil
	if next(self._consumers) == nil then
		OathProto.cancel(self)
	end
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §22  _resolve / _reject / _finalize
-- ══════════════════════════════════════════════════════════════════════════════

function OathProto._resolve(self: OathImpl, ...: unknown)
	if self._status ~= StatusEnum.Started then
		if _isOath((...)) then
			((...) :: OathImpl):_consumerCancelled(self)
		end
		return
	end

	-- If resolving with another Oath, chain onto it
	if _isOath((...)) then
		if select("#", ...) > 1 then
			warn(sfmt(
				"Oath: When returning an Oath from andThen, extra arguments are discarded!\n%s",
				self._source
				))
		end

		local chainedOath = (...) :: OathImpl
		local p = OathProto._andThen(chainedOath, "[resolve-chain]",
			function(...: unknown)
				OathProto._resolve(self, ...)
			end,
			function(...: unknown)
				local maybeErr = chainedOath._values and chainedOath._values[1]
				if OathErrorModule.isKind(maybeErr, ErrorKindEnum.ExecutionError) then
					OathProto._reject(self, (maybeErr :: OathError):extend({
						error   = "This Oath was chained to an Oath that errored.",
						trace   = "",
						context = sfmt(
							"The Oath at:\n\n%s\n...rejected because it chained to a failing Oath.",
							self._source
						),
					}))
					return
				end
				OathProto._reject(self, ...)
			end
		)

		if p._status == StatusEnum.Cancelled then
			OathProto.cancel(self)
		elseif p._status == StatusEnum.Started then
			self._parent = p
			p._consumers[self] = true
		end
		return
	end

	self._status = StatusEnum.Resolved
	self._valuesLength, self._values = _pack(...)

	for _, cb in ipairs(self._queuedResolve) do
		_spawnWithRunner(cb, ...)
	end

	OathProto._finalize(self)
end

function OathProto._reject(self: OathImpl, ...: unknown)
	if self._status ~= StatusEnum.Started then return end

	self._status = StatusEnum.Rejected
	self._valuesLength, self._values = _pack(...)

	if #self._queuedReject > 0 then
		for _, cb in ipairs(self._queuedReject) do
			_spawnWithRunner(cb, ...)
		end
	else
		local errStr = tostring((...))
		local values, n = self._values, self._valuesLength
		coroutine.wrap(function()
			RunService.Heartbeat:Wait()
			if not self._unhandledReject then return end
			for _, cb in ipairs(_unhandledRejectionCallbacks) do
				task.spawn(cb, self, table.unpack(values :: { unknown }, 1, n))
			end
			warn(sfmt("Unhandled Oath rejection:\n\n%s\n\n%s", errStr, self._source))
		end)()
	end

	OathProto._finalize(self)
end

function OathProto._finalize(self: OathImpl)
	for _, cb in ipairs(self._queuedFinally) do
		coroutine.wrap(cb)(self._status)
	end

	self._queuedFinally  = nil :: { (Status) -> () }
	self._queuedReject   = nil :: { (...unknown) -> () }
	self._queuedResolve  = nil :: { (...unknown) -> () }
	self._parent         = nil
	self._consumers      = nil :: { [OathImpl]: boolean }

	if self._thread then
		task.defer(coroutine.close, self._thread)
	end
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §23  OathModule.is
-- ══════════════════════════════════════════════════════════════════════════════

OathModule.is = _isOath

-- ══════════════════════════════════════════════════════════════════════════════
--  §24  Constructors
-- ══════════════════════════════════════════════════════════════════════════════

function OathModule.new(executor: (...unknown) -> ()): OathImpl
	assert(_isCallable(executor), "Oath.new → executor must be a function")
	return _new(debug.traceback(nil, 2), executor)
end

function OathModule.defer(executor: (...unknown) -> ()): OathImpl
	assert(_isCallable(executor), "Oath.defer → executor must be a function")
	local tb = debug.traceback(nil, 2)
	return _new(tb, function(
		resolve : (...unknown) -> (),
		reject  : (...unknown) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local conn: RBXScriptConnection
		conn = RunService.Heartbeat:Connect(function()
			conn:Disconnect()
			local ok, _, result = _runExecutor(tb, executor, resolve, reject, onCancel)
			if not ok then reject(result[1]) end
		end)
	end)
end

function OathModule.resolve(value: unknown): OathImpl
	return _new(debug.traceback(nil, 2), function(resolve: (...unknown) -> ())
		resolve(value)
	end)
end

function OathModule.reject(reason: unknown): OathImpl
	return _new(debug.traceback(nil, 2), function(_: (...unknown) -> (), reject: (...unknown) -> ())
		reject(reason)
	end)
end

function OathModule.try(fn: (...unknown) -> unknown, ...: unknown): OathImpl
	assert(_isCallable(fn), "Oath.try → fn must be a function")
	local n, values = _pack(...)
	return _new(debug.traceback(nil, 2), function(resolve: (...unknown) -> ())
		resolve(fn(table.unpack(values, 1, n)))
	end)
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §25  Oath.delay  (high-accuracy sorted linked-list scheduler)
-- ══════════════════════════════════════════════════════════════════════════════

do
	type DelayNode = {
		resolve  : (elapsed: number) -> (),
		startTime: number,
		endTime  : number,
		next     : DelayNode?,
		previous : DelayNode?,
	}

	local firstNode: DelayNode? = nil
	local delayConn: RBXScriptConnection? = nil

	function OathModule.delay(seconds: number): OathImpl
		assert(type_(seconds) == "number", "Oath.delay → seconds must be a number")
		local secs = if seconds >= 1/60 and seconds ~= math.huge then seconds else 1/60

		return _new(debug.traceback(nil, 2), function(
			resolve : (number) -> (),
			_reject : (...unknown) -> (),
			onCancel: ((() -> ())?) -> boolean
		)
			local startTime = oclock()
			local endTime   = startTime + secs

			local node: DelayNode = {
				resolve   = resolve,
				startTime = startTime,
				endTime   = endTime,
			}

			if delayConn == nil then
				firstNode = node
				delayConn = RunService.Heartbeat:Connect(function()
					local now = oclock()
					while firstNode ~= nil and firstNode.endTime < now do
						local cur = firstNode :: DelayNode
						firstNode = cur.next
						if firstNode == nil then
							(delayConn :: RBXScriptConnection):Disconnect()
							delayConn = nil
						else
							firstNode.previous = nil
						end
						cur.resolve(now - cur.startTime)
					end
				end)
			elseif (firstNode :: DelayNode).endTime < endTime then
				local cur = firstNode :: DelayNode
				local nxt = cur.next
				while nxt ~= nil and nxt.endTime < endTime do
					cur = nxt; nxt = cur.next
				end
				cur.next = node; node.previous = cur
				if nxt ~= nil then node.next = nxt; nxt.previous = node end
			else
				node.next = firstNode
				;(firstNode :: DelayNode).previous = node
				firstNode = node
			end

			onCancel(function()
				local nxt = node.next
				if firstNode == node then
					if nxt == nil then
						if delayConn then
							(delayConn :: RBXScriptConnection):Disconnect()
							delayConn = nil
						end
					else
						nxt.previous = nil
					end
					firstNode = nxt
				else
					local prev = node.previous
					if prev then prev.next = nxt end
					if nxt  then nxt.previous = prev end
				end
			end)
		end)
	end
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §26  Combination: all / allSettled / race / some / any / first
-- ══════════════════════════════════════════════════════════════════════════════

local function _all(tb: string, oaths: { OathImpl }, amount: number?): OathImpl
	assert(type_(oaths) == "table", "Oath.all → must receive a table of Oaths")
	for i, o in ipairs(oaths) do
		assert(_isOath(o), sfmt("Oath.all → index %d is not an Oath", i))
	end

	local n = #oaths
	if n == 0 or amount == 0 then
		return _new(tb, function(resolve: (...unknown) -> ())
			resolve({})
		end)
	end

	return _new(tb, function(
		resolve : (...unknown) -> (),
		reject  : (...unknown) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local results: { unknown } = {}
		local children: { OathImpl } = {}
		local resolvedCount = 0
		local rejectedCount = 0
		local done = false

		local function cancelAll()
			for _, c in ipairs(children) do OathProto.cancel(c) end
		end

		local function resolveOne(i: number, ...: unknown)
			if done then return end
			resolvedCount += 1
			if amount == nil then
				results[i] = (...)
			else
				results[resolvedCount] = (...)
			end
			if resolvedCount >= (amount or n) then
				done = true
				resolve(results)
				cancelAll()
			end
		end

		onCancel(cancelAll)

		for i, o in ipairs(oaths) do
			children[i] = OathProto._andThen(o, tb,
				function(...: unknown) resolveOne(i, ...) end,
				function(...: unknown)
					rejectedCount += 1
					if amount == nil or n - rejectedCount < amount then
						cancelAll(); done = true; reject(...)
					end
				end
			)
		end

		if done then cancelAll() end
	end)
end

function OathModule.all(oaths: { OathImpl }): OathImpl
	return _all(debug.traceback(nil, 2), oaths)
end

function OathModule.allSettled(oaths: { OathImpl }): OathImpl
	assert(type_(oaths) == "table", "Oath.allSettled → must receive a table of Oaths")
	for i, o in ipairs(oaths) do
		assert(_isOath(o), sfmt("Oath.allSettled → index %d is not an Oath", i))
	end

	local n = #oaths
	if n == 0 then
		return _new(debug.traceback(nil, 2), function(resolve: (...unknown) -> ())
			resolve({})
		end)
	end

	local tb = debug.traceback(nil, 2)
	return _new(tb, function(
		resolve : (...unknown) -> (),
		_reject : (...unknown) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local fates: { unknown } = {}
		local children: { OathImpl } = {}
		local finishedCount = 0

		local function settleOne(i: number, result: unknown)
			finishedCount += 1
			fates[i] = result
			if finishedCount >= n then resolve(fates) end
		end

		onCancel(function()
			for _, c in ipairs(children) do OathProto.cancel(c) end
		end)

		for i, o in ipairs(oaths) do
			children[i] = OathProto._finally(o, tb, function(status: Status)
				local settled: SettledResult<unknown>
				if status == StatusEnum.Resolved then
					settled = { status = status, value = o._values and o._values[1] }
				else
					settled = { status = status, reason = o._values and o._values[1] }
				end
				settleOne(i, settled)
			end)
		end
	end)
end

function OathModule.race(oaths: { OathImpl }): OathImpl
	assert(type_(oaths) == "table", "Oath.race → must receive a table of Oaths")
	for i, o in ipairs(oaths) do
		assert(_isOath(o), sfmt("Oath.race → index %d is not an Oath", i))
	end

	local tb = debug.traceback(nil, 2)
	return _new(tb, function(
		resolve : (...unknown) -> (),
		reject  : (...unknown) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local children: { OathImpl } = {}
		local finished = false

		local function cancelAll()
			for _, c in ipairs(children) do OathProto.cancel(c) end
		end
		local function settle(fn: (...unknown) -> ()): (...unknown) -> ()
			return function(...: unknown)
				if not finished then
					cancelAll(); finished = true; fn(...)
				end
			end
		end

		if onCancel(settle(reject)) then return end

		for i, o in ipairs(oaths) do
			children[i] = OathProto._andThen(o, tb, settle(resolve), settle(reject))
		end

		if finished then cancelAll() end
	end)
end

function OathModule.some(oaths: { OathImpl }, count: number): OathImpl
	assert(type_(count) == "number", "Oath.some → count must be a number")
	return _all(debug.traceback(nil, 2), oaths, count)
end

function OathModule.any(oaths: { OathImpl }): OathImpl
	local inner = _all(debug.traceback(nil, 2), oaths, 1)
	return OathProto._andThen(inner, "[any-unwrap]", function(values: unknown)
		return (values :: { unknown })[1]
	end, nil)
end

OathModule.first = OathModule.any

-- ══════════════════════════════════════════════════════════════════════════════
--  §27  Iteration: each / fold
-- ══════════════════════════════════════════════════════════════════════════════

function OathModule.each(list: { unknown }, predicate: (...unknown) -> ()): OathImpl
	assert(type_(list)   == "table", "Oath.each → list must be a table")
	assert(_isCallable(predicate),   "Oath.each → predicate must be a function")

	local tb = debug.traceback(nil, 2)
	return _new(tb, function(
		resolve : (...unknown) -> (),
		reject  : (...unknown) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local results: { unknown } = {}
		local toCancel: { OathImpl } = {}
		local cancelled = false

		onCancel(function()
			cancelled = true
			for _, c in ipairs(toCancel) do OathProto.cancel(c) end
		end)

		local processed: { unknown } = {}
		for idx, v in ipairs(list) do
			if _isOath(v) then
				local o = v :: OathImpl
				if OathProto.getStatus(o) == StatusEnum.Cancelled then
					for _, c in ipairs(toCancel) do OathProto.cancel(c) end
					return reject(_newOathError({
						kind    = ErrorKindEnum.AlreadyCancelled,
						error   = "Oath in list was already cancelled",
						context = sfmt("Index %d in Oath.each list was cancelled before iteration began.\n\n%s", idx, o._source),
					}))
				elseif OathProto.getStatus(o) == StatusEnum.Rejected then
					for _, c in ipairs(toCancel) do OathProto.cancel(c) end
					return reject(table.unpack(o._values or {}, 1, o._valuesLength))
				end
				local ours = OathProto._andThen(o, tb, function(...: unknown) return ... end, nil)
				tinsert(toCancel, ours)
				processed[idx] = ours
			else
				processed[idx] = v
			end
		end

		for idx, v in ipairs(processed) do
			if _isOath(v) then
				local ok2, val = OathProto.await(v :: OathImpl)
				if not ok2 then
					for _, c in ipairs(toCancel) do OathProto.cancel(c) end
					return reject(val)
				end
				v = val
			end

			if cancelled then return end

			local predicateOath = _new(tb, function(res: (...unknown) -> ())
				res(predicate(v, idx))
			end)
			tinsert(toCancel, predicateOath)

			local ok2, result = OathProto.await(predicateOath)
			if not ok2 then
				for _, c in ipairs(toCancel) do OathProto.cancel(c) end
				return reject(result)
			end
			results[idx] = result
		end

		resolve(results)
	end)
end

function OathModule.fold(list: { unknown }, reducer: (...unknown) -> unknown, initialValue: unknown): OathImpl
	assert(type_(list)  == "table", "Oath.fold → list must be a table")
	assert(_isCallable(reducer),    "Oath.fold → reducer must be a function")

	local tb = debug.traceback(nil, 2)
	-- We thread the accumulator through a chain rather than a mutable upvalue.
	return _new(tb, function(resolve: (...unknown) -> (), reject: (...unknown) -> ())
		local acc: OathImpl = _new(tb, function(r: (...unknown) -> ())
			r(initialValue)
		end)

		for i, v in ipairs(list) do
			local elem = v
			local idx  = i
			acc = OathProto._andThen(acc, tb, function(prev: unknown): unknown
				-- If the list element is itself an Oath, resolve it first
				local el: unknown = elem
				if _isOath(el) then
					local ok, val = OathProto.await(el :: OathImpl)
					if not ok then error(val, 0) end
					el = val
				end
				return reducer(prev, el, idx)
			end, nil)
		end

		local ok, val = OathProto.await(acc)
		if ok then
			resolve(val)
		else
			reject(val)
		end
	end)
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §28  Retry
-- ══════════════════════════════════════════════════════════════════════════════

function OathModule.retry(fn: (...unknown) -> OathImpl, times: number, ...: unknown): OathImpl
	assert(_isCallable(fn),           "Oath.retry → fn must be a function")
	assert(type_(times) == "number",  "Oath.retry → times must be a number")

	local n, args = _pack(...)
	local attempt = fn(table.unpack(args, 1, n))

	-- Capture the varargs from the rejection
	return OathProto._andThen(attempt, debug.traceback(nil, 2), nil, function(...: unknown)  -- ← THIS function is vararg
		if times > 0 then
			return OathModule.retry(fn, times - 1, table.unpack(args, 1, n))
		end

		-- Now ... is available because this function has a vararg parameter
		local rejectionValues = table.pack(...)
		return _new("[retry-exhausted]", function(
			_r : (...unknown) -> (),
			rej: (...unknown) -> ()
		)
			rej(table.unpack(rejectionValues, 1, rejectionValues.n))
		end)
	end)
end

function OathModule.retryWithDelay(fn: (...unknown) -> OathImpl, times: number, seconds: number, ...: unknown): OathImpl
	assert(_isCallable(fn),            "Oath.retryWithDelay → fn must be a function")
	assert(type_(times)   == "number", "Oath.retryWithDelay → times must be a number")
	assert(type_(seconds) == "number", "Oath.retryWithDelay → seconds must be a number")

	local n, args = _pack(...)
	local attempt = fn(table.unpack(args, 1, n))

	return OathProto._andThen(attempt, debug.traceback(nil, 2), nil, function(...: unknown)  -- ← Capture here
		if times > 0 then
			OathProto.await(OathModule.delay(seconds))
			return OathModule.retryWithDelay(fn, times - 1, seconds, table.unpack(args, 1, n))
		end

		local rejectionValues = table.pack(...)
		return _new("[retry-exhausted]", function(
			_r : (...unknown) -> (),
			rej: (...unknown) -> ()
		)
			rej(table.unpack(rejectionValues, 1, rejectionValues.n))
		end)
	end)
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §29  fromEvent / promisify
-- ══════════════════════════════════════════════════════════════════════════════

function OathModule.fromEvent(signal: RBXScriptSignal, predicate: ((...unknown) -> boolean)?): OathImpl
	local pred: (...unknown) -> boolean = predicate or function() return true end
	return _new(debug.traceback(nil, 2), function(
		resolve : (...unknown) -> (),
		_reject : (...unknown) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local conn: RBXScriptConnection
		local shouldDisconnect = false

		local function disconnect()
			if conn then
				conn:Disconnect()
				conn = nil :: RBXScriptConnection
			end
		end

		conn = signal:Connect(function(...: unknown)
			if pred(...) then
				resolve(...)
				if conn then disconnect()
				else shouldDisconnect = true end
			end
		end)

		if shouldDisconnect and conn then disconnect() end
		onCancel(disconnect)
	end)
end

function OathModule.promisify(fn: (...unknown) -> unknown): (...unknown) -> OathImpl
	assert(_isCallable(fn), "Oath.promisify → fn must be a function")
	return function(...: unknown)
		local n, args = _pack(...)
		local tb = debug.traceback(nil, 2)
		return _new(tb, function(resolve: (...unknown) -> ())
			resolve(fn(table.unpack(args, 1, n)))
		end)
	end
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §30  onUnhandledRejection
-- ══════════════════════════════════════════════════════════════════════════════

function OathModule.onUnhandledRejection(fn: (oath: unknown, ...unknown) -> ()): () -> ()
	tinsert(_unhandledRejectionCallbacks, fn)
	return function()
		local idx = tfind(_unhandledRejectionCallbacks, fn)
		if idx then tremove(_unhandledRejectionCallbacks, idx) end
	end
end

-- ══════════════════════════════════════════════════════════════════════════════
--  §31  Assemble and freeze
-- ══════════════════════════════════════════════════════════════════════════════

OathModule.Version = VERSION
OathModule.Status  = StatusEnum
OathModule.Error   = OathErrorModule

return table.freeze(OathModule)