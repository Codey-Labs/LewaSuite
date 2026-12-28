--!strict
--!optimize 2
--[[
╔══════════════════════════════════════════════════════════════════════════════╗
║  Flux  —  Richly-featured, strongly-typed batched signal system            ║
║  Made by hello2e6                                                            ║
║  Version: 2.0.1                                                              ║
║                                                                              ║
║  Built on the GoodSignal coroutine-reuse core (stravant / sleitnick),        ║
║  extended with the design language of the surrounding module suite.          ║
║                                                                              ║
║  ── Core Constructors ───────────────────────────────────────────────────── ║
║    Signal.new<T...>()              → Signal<T...>                            ║
║    Signal.Stateful<T...>(...)      → Signal<T...>  (replays last value)      ║
║    Signal.Wrap(rbxSignal)          → Signal<...EventValue>                          ║
║    Signal.Is(obj)                  → boolean                                 ║
║                                                                              ║
║  ── Firing ──────────────────────────────────────────────────────────────── ║
║    signal:Fire(T...)               — synchronous, coroutine-reuse            ║
║    signal:FireDeferred(T...)       — task.defer, no thread reuse             ║
║    signal:FireOnce(T...)           — fire then DisconnectAll                 ║
║                                                                              ║
║  ── Connecting ──────────────────────────────────────────────────────────── ║
║    signal:Connect(fn, opts?)       → Connection<T...>                        ║
║    signal:Once(fn)                 → Connection<T...>                        ║
║    signal:ConnectOnce(fn)          → Connection<T...>  (alias for Once)      ║
║    signal:Subscribe(fn, opts?)     → () -> ()  (returns cleanup fn)          ║
║    signal:SubscribeOnce(fn)        → () -> ()  (returns cleanup fn)          ║
║    signal:ConnectWeak(obj, method) → Connection<T...>  (auto-GC disconnect)  ║
║                                                                              ║
║  ── Connection Options ──────────────────────────────────────────────────── ║
║    ConnectOptions = {                                                        ║
║      Priority : number?   higher value fires first  (default 0)             ║
║      Tag      : string?   group label for bulk ops                          ║
║    }                                                                         ║
║                                                                              ║
║  ── Awaiting ────────────────────────────────────────────────────────────── ║
║    signal:Wait()                   → T...   (yields current coroutine)       ║
║    signal:NextAsync(timeout?)      → Promise<T...>                           ║
║    signal:Collect(n, timeout?)     → Promise<{ FireRecord }>                 ║
║                                                                              ║
║  ── Connection Management ───────────────────────────────────────────────── ║
║    signal:DisconnectAll()                                                    ║
║    signal:DisconnectByTag(tag)     → number   connections removed            ║
║    signal:GetConnections()         → { Connection<T...> }                    ║
║    signal:GetConnectionsByTag(tag) → { Connection<T...> }                    ║
║    signal:ConnectionCount()        → number                                  ║
║                                                                              ║
║  ── Stateful helpers ────────────────────────────────────────────────────── ║
║    signal:GetLastFired()           → (boolean, ...EventValue)  (fired?, ...values)  ║
║    signal:ClearLastFired()                                                   ║
║                                                                              ║
║  ── Pipeline / Operators ────────────────────────────────────────────────── ║
║    All operators return a DerivedSignal that auto-cleans up when destroyed.  ║
║    signal:Filter(pred)             → DerivedSignal<T...>                     ║
║    signal:Map(fn)                  → DerivedSignal                           ║
║    signal:Tap(fn)                  → DerivedSignal<T...>  (passthrough)      ║
║    signal:Throttle(secs)           → DerivedSignal<T...>                     ║
║    signal:Debounce(secs)           → DerivedSignal<T...>                     ║
║    signal:DebounceImmediate(secs)  → DerivedSignal<T...>  (leading edge)     ║
║    signal:Buffer(n, timeout?)      → DerivedSignal<{ FireRecord }>           ║
║    signal:BufferTime(secs)         → DerivedSignal<{ FireRecord }>           ║
║    signal:Distinct(eq?)            → DerivedSignal<T...>                     ║
║    signal:Take(n)                  → DerivedSignal<T...>  (auto-destroys)    ║
║    signal:Skip(n)                  → DerivedSignal<T...>                     ║
║    signal:Scan(seed, reducer)      → DerivedSignal<accum>                    ║
║    signal:Sample(secs)             → DerivedSignal<T...>                     ║
║    signal:Delay(secs)              → DerivedSignal<T...>                     ║
║    signal:Timeout(secs)            → DerivedSignal<T...>  (auto-destroys)    ║
║    signal:SwitchMap(fn)            → DerivedSignal  (cancels previous inner) ║
║                                                                              ║
║  ── Combination (static) ────────────────────────────────────────────────── ║
║    Signal.Merge(signals)           → DerivedSignal  (any fires → fires)      ║
║    Signal.Zip(sigA, sigB)          → DerivedSignal  (pairs one-to-one)       ║
║    Signal.CombineLatest(signals)   → DerivedSignal  (table of latest vals)   ║
║    Signal.Race(signals, timeout?)  → Promise         (first to fire wins)    ║
║                                                                              ║
║  ── Middleware ──────────────────────────────────────────────────────────── ║
║    signal:Use(fn)                  → () -> ()  (returns disconnect fn)       ║
║      fn(next: (...EventValue)->(), ...EventValue)  call next(...) to allow, omit to block  ║
║                                                                              ║
║  ── Batch / Transaction ─────────────────────────────────────────────────── ║
║    signal:BeginBatch()                                                       ║
║    signal:CommitBatch()            — flush all queued firings in order       ║
║    signal:CancelBatch()            — discard all queued firings              ║
║    signal:IsBatching()             → boolean                                 ║
║                                                                              ║
║  ── Meta-Signals (lifecycle hooks, lazy-created) ────────────────────────── ║
║    signal.OnConnected              : Signal<Connection<T...>>                ║
║    signal.OnDisconnected           : Signal<Connection<T...>>                ║
║    signal.OnFired                  : Signal<>                                ║
║                                                                              ║
║  ── Diagnostics ─────────────────────────────────────────────────────────── ║
║    signal:Stats()                  → SignalStats                             ║
║    signal:Debug()                  — prints a formatted stats table          ║
║    signal:EnableLeakDetection(secs?)                                         ║
║    signal:DisableLeakDetection()                                             ║
║                                                                              ║
║  ── Lifecycle ───────────────────────────────────────────────────────────── ║
║    signal:Pause()                  — silently swallow all firings            ║
║    signal:Resume()                                                           ║
║    signal:IsPaused()               → boolean                                 ║
║    signal:Destroy()                — DisconnectAll + destroy meta-signals    ║
║    signal:IsDestroyed()            → boolean                                 ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

  ── Changes in 2.0.1 ─────────────────────────────────────────────────────────

  BUG FIX (critical): Removed __newindex from SignalMeta entirely.
    The old strict __newindex fired on ANY key write. The __index function
    tried to lazily create meta-signals (_onFired etc.) using rawset(), which
    bypasses __newindex and works fine. But READING sig._onFired (a private
    field name) hit __index, which only recognised the PUBLIC name "OnFired"
    in META_KEYS — so "_onFired" fell through to SignalMethods, wasn't found,
    and errored. The fix: remove __newindex (all internal fields are written
    at construction time so write protection was illusory) and use rawget()
    everywhere internal code needs to read a meta-signal field.

  BUG FIX: All internal accesses to _onFired / _onConnected / _onDisconnected
    now use rawget(sig, "_onFired") etc. instead of sig._onFired.
    rawget always reads the raw table, bypassing __index entirely, so there is
    no risk of triggering lazy creation or hitting the error path.

  BUG FIX: Removed dead `originalIndex` variable (was set but never used).

  BUG FIX: Connection nodes now use a proper method table (ConnectionMethods)
    with Disconnect / Destroy defined on it, instead of a strict __index that
    errored. This matches how Roblox RBXScriptConnections behave.

  ── Performance notes ────────────────────────────────────────────────────────

  Fire() reuses a single coroutine runner (GoodSignal technique) — zero
  heap allocation on the hot path for non-yielding handlers.

  The linked-list handler structure allows O(1) prepend and safe mid-traversal
  disconnection.

  Priority sorting is insertion-sort at Connect() time, not at Fire() time.

  ─────────────────────────────────────────────────────────────────────────────
--]]

-- ─── Dependencies ─────────────────────────────────────────────────────────────

local Promise = require(script.Promise)

-- ─── Promise type ─────────────────────────────────────────────────────────────

type PromiseType = typeof(Promise.new(function() end))

-- ─── RunService ───────────────────────────────────────────────────────────────

local RunService = game:GetService("RunService")

-- ─── Version ──────────────────────────────────────────────────────────────────

local VERSION: string = "2.0.1"

-- ─── Aliases ──────────────────────────────────────────────────────────────────

local oclock  = os.clock
local tinsert = table.insert
local tcreate = table.create
local tclone  = table.clone
local sfmt    = string.format
local mmax    = math.max

-- Fired values are runtime varargs. Inside this module signals are heterogeneous,
-- so packed values use one dynamic element type; the public Signal<T...> keeps
-- each signal's real argument tuple. Flux cannot require Types (Types requires
-- Flux), so this self-contained union is the internal value type for fired values.
type EventValue = number | boolean | string | buffer | { [string]: EventValue } | { EventValue }
type ValueList = { EventValue }
type EventFn = (...EventValue) -> ()
type MiddlewareFn = (next: EventFn, ...EventValue) -> ()
type BatchEntry = { n: number, values: ValueList }

-- ═══════════════════════════════════════════════════════════════════════════════
--  §1  Exported types
-- ═══════════════════════════════════════════════════════════════════════════════

export type Connection<T...> = {
	Connected : boolean,
	Tag       : string?,
	Priority  : number,
	Disconnect: (self: Connection<T...>) -> (),
	Destroy   : (self: Connection<T...>) -> (),
}

export type ConnectOptions = {
	Priority : number?,
	Tag      : string?,
}

export type FireRecord = {
	values    : ValueList,
	timestamp : number,
}

export type SignalStats = {
	Version          : string,
	ConnectionCount  : number,
	FireCount        : number,
	DropCount        : number,
	IsStateful       : boolean,
	IsPaused         : boolean,
	IsDestroyed      : boolean,
	IsBatching       : boolean,
	BatchQueueSize   : number,
	MiddlewareCount  : number,
	HasLeakDetection : boolean,
	UptimeSeconds    : number,
}

export type Signal<T...> = {
	OnConnected    : Signal<Connection<T...>>?,
	OnDisconnected : Signal<Connection<T...>>?,
	OnFired        : Signal<>?,

	Fire          : (self: Signal<T...>, T...) -> (),
	FireDeferred  : (self: Signal<T...>, T...) -> (),
	FireOnce      : (self: Signal<T...>, T...) -> (),

	Connect       : (self: Signal<T...>, fn: (T...) -> (), opts: ConnectOptions?) -> Connection<T...>,
	Once          : (self: Signal<T...>, fn: (T...) -> ()) -> Connection<T...>,
	ConnectOnce   : (self: Signal<T...>, fn: (T...) -> ()) -> Connection<T...>,
	Subscribe     : (self: Signal<T...>, fn: (T...) -> (), opts: ConnectOptions?) -> () -> (),
	SubscribeOnce : (self: Signal<T...>, fn: (T...) -> ()) -> () -> (),
	ConnectWeak   : (self: Signal<T...>, obj: {}, method: (T...) -> ()) -> Connection<T...>,

	Wait      : (self: Signal<T...>) -> T...,
	NextAsync : (self: Signal<T...>, timeout: number?) -> PromiseType,
	Collect   : (self: Signal<T...>, n: number, timeout: number?) -> PromiseType,

	DisconnectAll      : (self: Signal<T...>) -> (),
	DisconnectByTag    : (self: Signal<T...>, tag: string) -> number,
	GetConnections     : (self: Signal<T...>) -> { Connection<T...> },
	GetConnectionsByTag: (self: Signal<T...>, tag: string) -> { Connection<T...> },
	ConnectionCount    : (self: Signal<T...>) -> number,

	GetLastFired   : (self: Signal<T...>) -> (boolean, T...),
	ClearLastFired : (self: Signal<T...>) -> (),

	Use: (self: Signal<T...>, fn: (next: (T...) -> (), T...) -> ()) -> () -> (),

	BeginBatch  : (self: Signal<T...>) -> (),
	CommitBatch : (self: Signal<T...>) -> (),
	CancelBatch : (self: Signal<T...>) -> (),
	IsBatching  : (self: Signal<T...>) -> boolean,

	Filter           : (self: Signal<T...>, pred: (T...) -> boolean) -> Signal<T...>,
	Map              : <U...>(self: Signal<T...>, fn: (T...) -> U...) -> Signal<U...>,
	Tap              : (self: Signal<T...>, fn: (T...) -> ()) -> Signal<T...>,
	Throttle         : (self: Signal<T...>, seconds: number) -> Signal<T...>,
	Debounce         : (self: Signal<T...>, seconds: number) -> Signal<T...>,
	DebounceImmediate: (self: Signal<T...>, seconds: number) -> Signal<T...>,
	Buffer           : (self: Signal<T...>, n: number, timeout: number?) -> Signal<{ FireRecord }>,
	BufferTime       : (self: Signal<T...>, seconds: number) -> Signal<{ FireRecord }>,
	Distinct         : (self: Signal<T...>, eq: ((T...) -> (T...) -> boolean)?) -> Signal<T...>,
	Take             : (self: Signal<T...>, n: number) -> Signal<T...>,
	Skip             : (self: Signal<T...>, n: number) -> Signal<T...>,
	Scan             : <U>(self: Signal<T...>, seed: U, reducer: (accum: U, T...) -> U) -> Signal<U>,
	Sample           : (self: Signal<T...>, seconds: number) -> Signal<T...>,
	Delay            : (self: Signal<T...>, seconds: number) -> Signal<T...>,
	Timeout          : (self: Signal<T...>, seconds: number) -> Signal<T...>,
	SwitchMap        : <U...>(self: Signal<T...>, fn: (T...) -> Signal<U...>) -> Signal<U...>,

	Stats                : (self: Signal<T...>) -> SignalStats,
	Debug                : (self: Signal<T...>) -> (),
	EnableLeakDetection  : (self: Signal<T...>, thresholdSeconds: number?) -> (),
	DisableLeakDetection : (self: Signal<T...>) -> (),

	Pause       : (self: Signal<T...>) -> (),
	Resume      : (self: Signal<T...>) -> (),
	IsPaused    : (self: Signal<T...>) -> boolean,
	Destroy     : (self: Signal<T...>) -> (),
	IsDestroyed : (self: Signal<T...>) -> boolean,
}

type DynamicSignal = Signal<...EventValue>

-- ═══════════════════════════════════════════════════════════════════════════════
--  §2  GoodSignal coroutine-reuse runner
-- ═══════════════════════════════════════════════════════════════════════════════

local freeRunnerThread: thread? = nil

local function acquireRunnerThreadAndCallEventHandler(fn: (...EventValue) -> (), ...: EventValue)
	local acquiredRunnerThread = freeRunnerThread
	freeRunnerThread = nil
	fn(...)
	freeRunnerThread = acquiredRunnerThread
end

local function runEventHandlerInFreeThread(...: EventValue)
	acquireRunnerThreadAndCallEventHandler(...)
	while true do
		acquireRunnerThreadAndCallEventHandler(coroutine.yield())
	end
end

-- ═══════════════════════════════════════════════════════════════════════════════
--  §3  Internal types
-- ═══════════════════════════════════════════════════════════════════════════════

type Node = {
	Connected  : boolean,
	Tag        : string?,
	Priority   : number,
	_signal    : SignalImpl,
	_fn        : EventFn,
	_next      : Node?,
	_weakProxy : {}?,
}

type SignalImpl = {
	_head           : Node?,
	_connCount      : number,
	_fireCount      : number,
	_dropCount      : number,
	_stateful       : boolean,
	_lastFiredN     : number,
	_lastFiredV     : ValueList,
	_paused         : boolean,
	_destroyed      : boolean,
	_batching       : boolean,
	_batchQueue     : { BatchEntry },
	_middleware     : { MiddlewareFn },
	_yieldedThreads : { [thread]: true }?,
	-- Meta-signals: nil until lazily created via .OnFired / .OnConnected / .OnDisconnected
	-- ALWAYS access internally with rawget() to avoid hitting __index.
	_onConnected    : SignalImpl?,
	_onDisconnected : SignalImpl?,
	_onFired        : SignalImpl?,
	_leakThreshold  : number?,
	_leakDetectConn : RBXScriptConnection?,
	_connTimestamps : { [Node]: number }?,
	_startTime      : number,
	_upstreamConn   : Node?,
	_rsConn         : RBXScriptConnection?,
}

-- ═══════════════════════════════════════════════════════════════════════════════
--  §4  Metatables
-- ═══════════════════════════════════════════════════════════════════════════════

type MethodFn = (...EventValue) -> ...EventValue
local SignalMethods = {} :: { [string]: MethodFn }

-- Maps the three PUBLIC property names → their private raw-field names.
-- Used only by the __index lazy-creation path.
local META_KEYS: { [string]: string } = {
	OnConnected    = "_onConnected",
	OnDisconnected = "_onDisconnected",
	OnFired        = "_onFired",
}

--[[
	FIX: __newindex is gone.

	Why it was removed:
	  The old __newindex errored on every unknown key write. That broke nothing
	  for writes done with rawset() (rawset bypasses __newindex). But the
	  __index function lazily created meta-signals and stored them with rawset —
	  that part was fine. The breakage was on READS: internal code like
	  `if sig._onFired then` hits __index. __index checked META_KEYS for the
	  key "_onFired" — not found, because META_KEYS maps "OnFired" (the PUBLIC
	  name). It then fell through to SignalMethods, also not found, so it
	  errored. Fix: remove __newindex (all private fields are written at
	  construction time so write protection was fake anyway), and use rawget()
	  for all internal private-field reads.
--]]
type SignalMeta = {
	__tostring: (self: SignalImpl) -> string,
	__index: ((self: SignalImpl, key: string) -> EventValue)?,
}
local SignalMeta: SignalMeta = {
	__tostring = function(self: SignalImpl): string
		return sfmt("Signal(conns=%d, fires=%d)", self._connCount, self._fireCount)
	end,
}

-- Forward-declared; defined after newSignalImpl below.
SignalMeta.__index = nil

-- Connection nodes: simple method table, no strict __index.
local ConnectionMethods = {}
local ConnectionMeta    = { __index = ConnectionMethods }

-- ─── Internal signal constructor (forward-declared for __index patch) ──────────

local newSignalImpl: (stateful: boolean) -> SignalImpl

-- ─── Linked-list helpers ──────────────────────────────────────────────────────

local function listInsert(sig: SignalImpl, node: Node)
	local prev: Node? = nil
	local cur         = sig._head
	while cur ~= nil and cur.Priority >= node.Priority do
		prev = cur
		cur  = cur._next
	end
	node._next = cur
	if prev == nil then
		sig._head = node
	else
		prev._next = node
	end
	sig._connCount += 1
end

local function listRemove(sig: SignalImpl, node: Node)
	if not node.Connected then return end
	node.Connected = false
	if sig._head == node then
		sig._head = node._next
	else
		local prev = sig._head
		while prev ~= nil and prev._next ~= node do
			prev = prev._next
		end
		if prev ~= nil then
			prev._next = node._next
		end
	end
	sig._connCount = mmax(0, sig._connCount - 1)
	if sig._connTimestamps then
		sig._connTimestamps[node] = nil
	end
	-- FIX: rawget so we never hit __index for _onDisconnected
	local onDisc = rawget(sig, "_onDisconnected") :: SignalImpl?
	if onDisc then onDisc:Fire(node :: EventValue) end
end

-- ─── Connection Disconnect / Destroy ──────────────────────────────────────────

function ConnectionMethods:Disconnect()
	local node = self :: Node
	if node.Connected then
		listRemove(node._signal, node)
	end
end
ConnectionMethods.Destroy = ConnectionMethods.Disconnect

-- ─── Node constructor ─────────────────────────────────────────────────────────

local function newNode(sig: SignalImpl, fn: (...EventValue) -> (), priority: number, tag: string?): Node
	return setmetatable({
		Connected  = true,
		Tag        = tag,
		Priority   = priority,
		_signal    = sig,
		_fn        = fn,
		_next      = nil,
		_weakProxy = nil,
	} :: EventValue, ConnectionMeta) :: Node
end

-- ═══════════════════════════════════════════════════════════════════════════════
--  §5  Core raw-fire
-- ═══════════════════════════════════════════════════════════════════════════════

local weakRegistry: { [{}]: {} } = setmetatable({} :: { [{}]: {} }, { __mode = "v" })

local function rawFirePacked(sig: SignalImpl, n: number, values: { EventValue })
	-- FIX: rawget for all meta-signal reads — never hits __index, never errors
	local onFired = rawget(sig, "_onFired") :: SignalImpl?
	if onFired then onFired:Fire() end

	local middleware = sig._middleware
	local mwCount   = #middleware

	if mwCount > 0 then
		local mwIdx   = 0
		local allowed = false

		local function next(...: EventValue)
			mwIdx += 1
			if mwIdx <= mwCount then
				middleware[mwIdx](next, ...)
			else
				allowed = true
				n      = select("#", ...)
				values = { ... }
			end
		end

		next(table.unpack(values, 1, n))

		if not allowed then
			sig._dropCount += 1
			return
		end
	end

	if sig._stateful then
		sig._lastFiredN = n
		for i = 1, n do sig._lastFiredV[i] = values[i] end
		for i = n + 1, #sig._lastFiredV do sig._lastFiredV[i] = nil end
	end

	sig._fireCount += 1

	local node = sig._head
	while node ~= nil do
		local nextNode = node._next
		if node.Connected then
			if node._weakProxy ~= nil and weakRegistry[node._weakProxy] == nil then
				listRemove(sig, node)
				node = nextNode
				continue
			end
			if not freeRunnerThread then
				freeRunnerThread = coroutine.create(runEventHandlerInFreeThread)
			end
			task.spawn(freeRunnerThread, node._fn, table.unpack(values, 1, n))
		end
		node = nextNode
	end

	local yt = sig._yieldedThreads
	if yt ~= nil then
		for thread in pairs(yt) do
			yt[thread] = nil
			if coroutine.status(thread) == "suspended" then
				task.spawn(thread, table.unpack(values, 1, n))
			end
		end
	end
end

-- ═══════════════════════════════════════════════════════════════════════════════
--  §6  newSignalImpl — defined here so __index patch can reference it
-- ═══════════════════════════════════════════════════════════════════════════════

newSignalImpl = function(stateful: boolean): SignalImpl
	return setmetatable({
		_head            = nil,
		_connCount       = 0,
		_fireCount       = 0,
		_dropCount       = 0,
		_stateful        = stateful,
		_lastFiredN      = 0,
		_lastFiredV      = {},
		_paused          = false,
		_destroyed       = false,
		_batching        = false,
		_batchQueue      = {},
		_middleware      = {},
		_yieldedThreads  = nil,
		_onConnected     = nil,
		_onDisconnected  = nil,
		_onFired         = nil,
		_leakThreshold   = nil,
		_leakDetectConn  = nil,
		_connTimestamps  = nil,
		_startTime       = oclock(),
		_upstreamConn    = nil,
		_rsConn          = nil,
	} :: EventValue, SignalMeta) :: SignalImpl
end

-- ─── Patch __index now that newSignalImpl is available ────────────────────────

SignalMeta.__index = function(self: SignalImpl, key: string): EventValue
	-- Lazy meta-signal creation for the three public property names.
	-- Uses rawget/rawset so it never recurses into __index.
	local privKey = META_KEYS[key]
	if privKey then
		local existing = rawget(self, privKey)
		if existing then return existing end
		local ms = newSignalImpl(false)
		rawset(self, privKey, ms)
		return ms
	end
	-- All other keys: fall through to the methods table (returns nil if absent).
	return SignalMethods[key]
end

-- ═══════════════════════════════════════════════════════════════════════════════
--  §7  Method implementations
-- ═══════════════════════════════════════════════════════════════════════════════

-- ── Firing ────────────────────────────────────────────────────────────────────

function SignalMethods:Fire(...: EventValue)
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:Fire — signal has been destroyed")
	if sig._paused then sig._dropCount += 1; return end
	if sig._batching then
		tinsert(sig._batchQueue, { n = select("#", ...), values = { ... } })
		return
	end
	rawFirePacked(sig, select("#", ...), { ... })
end

function SignalMethods:FireDeferred(...: EventValue)
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:FireDeferred — signal has been destroyed")
	if sig._paused then sig._dropCount += 1; return end
	local n, values = select("#", ...), { ... }
	task.defer(function()
		if sig._destroyed or sig._paused then return end
		rawFirePacked(sig, n, values)
	end)
end

function SignalMethods:FireOnce(...: EventValue)
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:FireOnce — signal has been destroyed")
	sig:Fire(...)
	sig:DisconnectAll()
end

-- ── Connecting ────────────────────────────────────────────────────────────────

function SignalMethods:Connect(fn: (...EventValue) -> (), opts: ConnectOptions?): Node
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:Connect — signal has been destroyed")
	assert(type(fn) == "function", "Signal:Connect — fn must be a function")

	local priority: number = (opts and opts.Priority) or 0
	local tag: string?     = opts and opts.Tag
	local node             = newNode(sig, fn, priority, tag)
	listInsert(sig, node)

	if sig._connTimestamps then
		sig._connTimestamps[node] = oclock()
	end

	-- FIX: rawget for meta-signal access
	local onConn = rawget(sig, "_onConnected") :: SignalImpl?
	if onConn then onConn:Fire(node :: EventValue) end

	if sig._stateful and sig._lastFiredN > 0 then
		if not freeRunnerThread then
			freeRunnerThread = coroutine.create(runEventHandlerInFreeThread)
		end
		task.spawn(freeRunnerThread, fn, table.unpack(sig._lastFiredV, 1, sig._lastFiredN))
	end

	return node
end

function SignalMethods:Once(fn: (...EventValue) -> ()): Node
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:Once — signal has been destroyed")
	assert(type(fn) == "function", "Signal:Once — fn must be a function")
	local node: Node
	local done = false
	node = sig:Connect(function(...: EventValue)
		if done then return end
		done = true
		listRemove(sig, node)
		fn(...)
	end)
	return node
end

SignalMethods.ConnectOnce = SignalMethods.Once

function SignalMethods:Subscribe(fn: (...EventValue) -> (), opts: ConnectOptions?): () -> ()
	local node = (self :: SignalImpl):Connect(fn, opts)
	return function() listRemove(self :: SignalImpl, node) end
end

function SignalMethods:SubscribeOnce(fn: (...EventValue) -> ()): () -> ()
	local node = (self :: SignalImpl):Once(fn)
	return function() listRemove(self :: SignalImpl, node) end
end

function SignalMethods:ConnectWeak(obj: {}, method: (...EventValue) -> ()): Node
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:ConnectWeak — signal has been destroyed")
	assert(type(obj) == "table", "Signal:ConnectWeak — obj must be a table")
	assert(type(method) == "function", "Signal:ConnectWeak — method must be a function")
	local proxy = newproxy(false)
	weakRegistry[proxy] = obj
	local node = sig:Connect(method)
	node._weakProxy = proxy
	return node
end

-- ── Awaiting ──────────────────────────────────────────────────────────────────

function SignalMethods:Wait(): ...EventValue
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:Wait — signal has been destroyed")
	local yt = sig._yieldedThreads
	if yt == nil then yt = {}; sig._yieldedThreads = yt end
	local thread = coroutine.running()
	yt[thread] = true
	local conn: Node
	conn = sig:Once(function(...: EventValue)
		yt[thread] = nil
		if coroutine.status(thread) == "suspended" then task.spawn(thread, ...) end
	end)
	local _ = conn
	return coroutine.yield()
end

function SignalMethods:NextAsync(timeout: number?): PromiseType
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:NextAsync — signal has been destroyed")
	local base = Promise.new(function(
		resolve : (...EventValue) -> (),
		_reject : (EventValue) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local conn: Node
		conn = sig:Once(function(...: EventValue) resolve(...) end)
		onCancel(function() listRemove(sig, conn) end)
	end)
	if timeout then return base:timeout(timeout) end
	return base
end

function SignalMethods:Collect(n: number, timeout: number?): PromiseType
	assert(type(n) == "number" and n >= 1, "Signal:Collect — n must be >= 1")
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:Collect — signal has been destroyed")
	local base = Promise.new(function(
		resolve : (...EventValue) -> (),
		_reject : (EventValue) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local records: { FireRecord } = tcreate(n)
		local count = 0
		local conn: Node
		conn = sig:Connect(function(...: EventValue)
			count += 1
			records[count] = { values = { ... }, timestamp = oclock() }
			if count >= n then listRemove(sig, conn); resolve(records) end
		end)
		onCancel(function() listRemove(sig, conn) end)
	end)
	if timeout then return base:timeout(timeout) end
	return base
end

-- ── Connection management ─────────────────────────────────────────────────────

function SignalMethods:DisconnectAll()
	local sig  = self :: SignalImpl
	local node = sig._head
	while node ~= nil do
		node.Connected = false
		node = node._next
	end
	sig._head      = nil
	sig._connCount = 0
	local yt = sig._yieldedThreads
	if yt ~= nil then
		for thread in pairs(yt) do
			if coroutine.status(thread) == "suspended" then
				warn(debug.traceback(thread, "Signal:DisconnectAll — yielded thread cancelled", 2))
				task.cancel(thread)
			end
		end
		table.clear(yt)
	end
	if sig._connTimestamps then table.clear(sig._connTimestamps) end
end

function SignalMethods:DisconnectByTag(tag: string): number
	assert(type(tag) == "string", "Signal:DisconnectByTag — tag must be a string")
	local sig     = self :: SignalImpl
	local removed = 0
	local node    = sig._head
	while node ~= nil do
		local next = node._next
		if node.Tag == tag and node.Connected then
			listRemove(sig, node)
			removed += 1
		end
		node = next
	end
	return removed
end

function SignalMethods:GetConnections(): { Node }
	local sig    = self :: SignalImpl
	local result = tcreate(sig._connCount)
	local node   = sig._head
	local i      = 0
	while node ~= nil do
		if node.Connected then i += 1; result[i] = node end
		node = node._next
	end
	return result
end

function SignalMethods:GetConnectionsByTag(tag: string): { Node }
	assert(type(tag) == "string", "Signal:GetConnectionsByTag — tag must be a string")
	local sig    = self :: SignalImpl
	local result: { Node } = {}
	local node   = sig._head
	while node ~= nil do
		if node.Tag == tag and node.Connected then tinsert(result, node) end
		node = node._next
	end
	return result
end

function SignalMethods:ConnectionCount(): number
	return (self :: SignalImpl)._connCount
end

-- ── Stateful helpers ──────────────────────────────────────────────────────────

function SignalMethods:GetLastFired(): (boolean, ...EventValue)
	local sig = self :: SignalImpl
	if sig._lastFiredN == 0 then return false end
	return true, table.unpack(sig._lastFiredV, 1, sig._lastFiredN)
end

function SignalMethods:ClearLastFired()
	local sig = self :: SignalImpl
	sig._lastFiredN = 0
	table.clear(sig._lastFiredV)
end

-- ── Middleware ────────────────────────────────────────────────────────────────

function SignalMethods:Use(fn: MiddlewareFn): () -> ()
	assert(type(fn) == "function", "Signal:Use — fn must be a function")
	local sig = self :: SignalImpl
	tinsert(sig._middleware, fn)
	return function()
		local idx = table.find(sig._middleware, fn)
		if idx then table.remove(sig._middleware, idx) end
	end
end

-- ── Batch ─────────────────────────────────────────────────────────────────────

function SignalMethods:BeginBatch()
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:BeginBatch — signal has been destroyed")
	assert(not sig._batching,  "Signal:BeginBatch — already batching")
	sig._batching = true
end

function SignalMethods:CommitBatch()
	local sig = self :: SignalImpl
	assert(sig._batching, "Signal:CommitBatch — not currently batching")
	sig._batching   = false
	local queue     = sig._batchQueue
	sig._batchQueue = {}
	for _, entry in ipairs(queue) do
		if not sig._destroyed and not sig._paused then
			rawFirePacked(sig, entry.n, entry.values)
		end
	end
end

function SignalMethods:CancelBatch()
	local sig = self :: SignalImpl
	assert(sig._batching, "Signal:CancelBatch — not currently batching")
	sig._batching   = false
	sig._batchQueue = {}
end

function SignalMethods:IsBatching(): boolean
	return (self :: SignalImpl)._batching
end

-- ── Lifecycle ─────────────────────────────────────────────────────────────────

function SignalMethods:Pause()
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:Pause — signal has been destroyed")
	sig._paused = true
end

function SignalMethods:Resume()
	local sig = self :: SignalImpl
	assert(not sig._destroyed, "Signal:Resume — signal has been destroyed")
	sig._paused = false
end

function SignalMethods:IsPaused(): boolean
	return (self :: SignalImpl)._paused
end

function SignalMethods:IsDestroyed(): boolean
	return (self :: SignalImpl)._destroyed
end

function SignalMethods:Destroy()
	local sig = self :: SignalImpl
	if sig._destroyed then return end

	sig:DisconnectAll()

	if sig._upstreamConn then
		listRemove(sig._upstreamConn._signal, sig._upstreamConn)
		sig._upstreamConn = nil
	end
	if sig._rsConn then
		sig._rsConn:Disconnect()
		sig._rsConn = nil
	end
	if sig._leakDetectConn then
		sig._leakDetectConn:Disconnect()
		sig._leakDetectConn = nil
	end

	-- FIX: rawget — never create meta-signals during destruction
	local onConn = rawget(sig, "_onConnected")    :: SignalImpl?
	local onDisc = rawget(sig, "_onDisconnected") :: SignalImpl?
	local onFire = rawget(sig, "_onFired")        :: SignalImpl?
	if onConn then onConn:Destroy() end
	if onDisc then onDisc:Destroy() end
	if onFire then onFire:Destroy() end

	sig._destroyed = true
end

-- ── Diagnostics ───────────────────────────────────────────────────────────────

function SignalMethods:Stats(): SignalStats
	local sig = self :: SignalImpl
	return {
		Version          = VERSION,
		ConnectionCount  = sig._connCount,
		FireCount        = sig._fireCount,
		DropCount        = sig._dropCount,
		IsStateful       = sig._stateful,
		IsPaused         = sig._paused,
		IsDestroyed      = sig._destroyed,
		IsBatching       = sig._batching,
		BatchQueueSize   = #sig._batchQueue,
		MiddlewareCount  = #sig._middleware,
		HasLeakDetection = sig._leakThreshold ~= nil,
		UptimeSeconds    = oclock() - sig._startTime,
	}
end

function SignalMethods:Debug()
	local s   = (self :: SignalImpl):Stats()
	local bar = string.rep("═", 58)
	print(bar)
	print(sfmt("  Signal v%s", s.Version))
	print(bar)
	print(sfmt("  %-22s %d",    "Connections:",      s.ConnectionCount))
	print(sfmt("  %-22s %d",    "Total fires:",      s.FireCount))
	print(sfmt("  %-22s %d",    "Dropped fires:",    s.DropCount))
	print(sfmt("  %-22s %s",    "Stateful:",         tostring(s.IsStateful)))
	print(sfmt("  %-22s %s",    "Paused:",           tostring(s.IsPaused)))
	print(sfmt("  %-22s %s",    "Batching:",         tostring(s.IsBatching)))
	if s.IsBatching then
		print(sfmt("  %-22s %d", "Batch queue size:", s.BatchQueueSize))
	end
	print(sfmt("  %-22s %d",    "Middleware:",       s.MiddlewareCount))
	print(sfmt("  %-22s %s",    "Leak detection:",   tostring(s.HasLeakDetection)))
	print(sfmt("  %-22s %.2fs", "Uptime:",            s.UptimeSeconds))
	print(bar)
end

function SignalMethods:EnableLeakDetection(thresholdSeconds: number?)
	local sig       = self :: SignalImpl
	local threshold = thresholdSeconds or 60
	assert(type(threshold) == "number" and threshold > 0,
		"Signal:EnableLeakDetection — thresholdSeconds must be > 0")
	sig._leakThreshold  = threshold
	sig._connTimestamps = sig._connTimestamps or {}
	local ts   = sig._connTimestamps :: { [Node]: number }
	local node = sig._head
	local now  = oclock()
	while node ~= nil do
		if ts[node] == nil then ts[node] = now end
		node = node._next
	end
	if sig._leakDetectConn then sig._leakDetectConn:Disconnect() end
	sig._leakDetectConn = RunService.Heartbeat:Connect(function()
		if sig._destroyed then return end
		local checkNow = oclock()
		local ts2 = sig._connTimestamps :: { [Node]: number }
		local n   = sig._head
		while n ~= nil do
			local stamp = ts2[n]
			if stamp and (checkNow - stamp) >= (sig._leakThreshold :: number) then
				warn(sfmt("[Signal] Possible leaked connection — connected %.1f seconds ago, tag=%s",
					checkNow - stamp, tostring(n.Tag)))
			end
			n = n._next
		end
	end)
end

function SignalMethods:DisableLeakDetection()
	local sig = self :: SignalImpl
	sig._leakThreshold = nil
	if sig._leakDetectConn then
		sig._leakDetectConn:Disconnect()
		sig._leakDetectConn = nil
	end
	if sig._connTimestamps then
		table.clear(sig._connTimestamps)
		sig._connTimestamps = nil
	end
end

-- ═══════════════════════════════════════════════════════════════════════════════
--  §8  Pipeline operators
-- ═══════════════════════════════════════════════════════════════════════════════

local function makeDerived(upstream: SignalImpl, forwardFn: (derived: SignalImpl, ...EventValue) -> ()): SignalImpl
	local derived = newSignalImpl(false)
	local upConn  = upstream:Connect(function(...: EventValue)
		if not derived._destroyed then forwardFn(derived, ...) end
	end)
	derived._upstreamConn = upConn
	return derived
end

function SignalMethods:Filter(pred: (...EventValue) -> boolean): SignalImpl
	assert(type(pred) == "function", "Signal:Filter — pred must be a function")
	local upstream = self :: SignalImpl
	return makeDerived(upstream, function(derived, ...) if pred(...) then rawFirePacked(derived, select("#", ...), { ... }) end end)
end

function SignalMethods:Map(fn: EventFn): SignalImpl
	assert(type(fn) == "function", "Signal:Map — fn must be a function")
	local upstream = self :: SignalImpl
	return makeDerived(upstream, function(derived: SignalImpl, ...: EventValue)
		local outN, vals = (function(...: EventValue): (number, { EventValue }) return select("#", ...), { ... } end)(fn(...))
		rawFirePacked(derived, outN, vals)
	end)
end

function SignalMethods:Tap(fn: (...EventValue) -> ()): SignalImpl
	assert(type(fn) == "function", "Signal:Tap — fn must be a function")
	local upstream = self :: SignalImpl
	return makeDerived(upstream, function(derived: SignalImpl, ...: EventValue)
		pcall(fn, ...)
		rawFirePacked(derived, select("#", ...), { ... })
	end)
end

function SignalMethods:Throttle(seconds: number): SignalImpl
	assert(type(seconds) == "number" and seconds > 0, "Signal:Throttle — seconds must be > 0")
	local upstream = self :: SignalImpl
	local lastFire = -math.huge
	return makeDerived(upstream, function(derived: SignalImpl, ...: EventValue)
		local now = oclock()
		if now - lastFire >= seconds then lastFire = now; rawFirePacked(derived, select("#", ...), { ... }) end
	end)
end

function SignalMethods:Debounce(seconds: number): SignalImpl
	assert(type(seconds) == "number" and seconds > 0, "Signal:Debounce — seconds must be > 0")
	local upstream = self :: SignalImpl
	local pendingTask: thread? = nil
	return makeDerived(upstream, function(derived: SignalImpl, ...: EventValue)
		if pendingTask then pcall(task.cancel, pendingTask) end
		local n, values = select("#", ...), { ... }
		pendingTask = task.delay(seconds, function()
			pendingTask = nil
			if not derived._destroyed then rawFirePacked(derived, n, values) end
		end) :: thread
	end)
end

function SignalMethods:DebounceImmediate(seconds: number): SignalImpl
	assert(type(seconds) == "number" and seconds > 0, "Signal:DebounceImmediate — seconds must be > 0")
	local upstream = self :: SignalImpl
	local pendingTask: thread? = nil
	local leadFired = false
	return makeDerived(upstream, function(derived: SignalImpl, ...: EventValue)
		local n, values = select("#", ...), { ... }
		if not leadFired then leadFired = true; rawFirePacked(derived, n, values) end
		if pendingTask then pcall(task.cancel, pendingTask) end
		pendingTask = task.delay(seconds, function() pendingTask = nil; leadFired = false end) :: thread
	end)
end

function SignalMethods:Buffer(n: number, timeout: number?): SignalImpl
	assert(type(n) == "number" and n >= 1, "Signal:Buffer — n must be >= 1")
	local upstream = self :: SignalImpl
	local derived  = newSignalImpl(false)
	local buf: { FireRecord } = tcreate(n)
	local bufCount = 0
	local timeoutTask: thread? = nil
	local function flush()
		if timeoutTask then pcall(task.cancel, timeoutTask); timeoutTask = nil end
		local snap = tclone(buf); bufCount = 0; table.clear(buf)
		if not derived._destroyed then rawFirePacked(derived, 1, { snap }) end
	end
	local upConn = upstream:Connect(function(...: EventValue)
		if derived._destroyed then return end
		bufCount += 1
		buf[bufCount] = { values = { ... }, timestamp = oclock() }
		if bufCount >= n then flush()
		elseif timeout and timeoutTask == nil then
			timeoutTask = task.delay(timeout, flush) :: thread
		end
	end)
	derived._upstreamConn = upConn
	return derived
end

function SignalMethods:BufferTime(seconds: number): SignalImpl
	assert(type(seconds) == "number" and seconds > 0, "Signal:BufferTime — seconds must be > 0")
	local upstream = self :: SignalImpl
	local derived  = newSignalImpl(false)
	local buf: { FireRecord } = {}
	local windowActive = false
	local upConn = upstream:Connect(function(...: EventValue)
		if derived._destroyed then return end
		tinsert(buf, { values = { ... }, timestamp = oclock() })
		if not windowActive then
			windowActive = true
			task.delay(seconds, function()
				if derived._destroyed then return end
				windowActive = false
				local snap = tclone(buf); table.clear(buf)
				rawFirePacked(derived, 1, { snap })
			end)
		end
	end)
	derived._upstreamConn = upConn
	return derived
end

function SignalMethods:Distinct(eq: ((...EventValue) -> (...EventValue) -> boolean)?): SignalImpl
	local upstream = self :: SignalImpl
	local lastN    = -1
	local lastV: { EventValue } = {}
	local hasLast  = false
	return makeDerived(upstream, function(derived: SignalImpl, ...: EventValue)
		local n, values = select("#", ...), { ... }
		if not hasLast then
			hasLast = true; lastN = n; lastV = values
			rawFirePacked(derived, n, values); return
		end
		local same = (n == lastN)
		if same then
			if eq then
				same = eq(table.unpack(lastV, 1, lastN))(table.unpack(values, 1, n))
			else
				for i = 1, n do if values[i] ~= lastV[i] then same = false; break end end
			end
		end
		if not same then lastN = n; lastV = values; rawFirePacked(derived, n, values) end
	end)
end

function SignalMethods:Take(n: number): SignalImpl
	assert(type(n) == "number" and n >= 1, "Signal:Take — n must be >= 1")
	local upstream = self :: SignalImpl
	local count    = 0
	return makeDerived(upstream, function(derived: SignalImpl, ...: EventValue)
		if count >= n then return end
		count += 1
		rawFirePacked(derived, select("#", ...), { ... })
		if count >= n then derived:Destroy() end
	end)
end

function SignalMethods:Skip(n: number): SignalImpl
	assert(type(n) == "number" and n >= 0, "Signal:Skip — n must be >= 0")
	local upstream = self :: SignalImpl
	local skipped  = 0
	return makeDerived(upstream, function(derived: SignalImpl, ...: EventValue)
		if skipped < n then skipped += 1; return end
		rawFirePacked(derived, select("#", ...), { ... })
	end)
end

function SignalMethods:Scan(seed: EventValue, reducer: (accum: EventValue, ...EventValue) -> EventValue): SignalImpl
	assert(type(reducer) == "function", "Signal:Scan — reducer must be a function")
	local upstream = self :: SignalImpl
	local accum    = seed
	return makeDerived(upstream, function(derived: SignalImpl, ...: EventValue)
		accum = reducer(accum, ...)
		rawFirePacked(derived, 1, { accum })
	end)
end

function SignalMethods:Sample(seconds: number): SignalImpl
	assert(type(seconds) == "number" and seconds > 0, "Signal:Sample — seconds must be > 0")
	local upstream   = self :: SignalImpl
	local derived    = newSignalImpl(false)
	local latestN    = 0
	local latestV: { EventValue } = {}
	local hasPending = false
	local upConn = upstream:Connect(function(...: EventValue)
		latestN = select("#", ...); latestV = { ... }; hasPending = true
	end)
	task.spawn(function()
		while not derived._destroyed do
			task.wait(seconds)
			if derived._destroyed then break end
			if hasPending then hasPending = false; rawFirePacked(derived, latestN, latestV) end
		end
	end)
	derived._upstreamConn = upConn
	return derived
end

function SignalMethods:Delay(seconds: number): SignalImpl
	assert(type(seconds) == "number" and seconds > 0, "Signal:Delay — seconds must be > 0")
	local upstream = self :: SignalImpl
	return makeDerived(upstream, function(derived: SignalImpl, ...: EventValue)
		local n, values = select("#", ...), { ... }
		task.delay(seconds, function()
			if not derived._destroyed then rawFirePacked(derived, n, values) end
		end)
	end)
end

function SignalMethods:Timeout(seconds: number): SignalImpl
	assert(type(seconds) == "number" and seconds > 0, "Signal:Timeout — seconds must be > 0")
	local upstream = self :: SignalImpl
	local derived  = newSignalImpl(false)
	local upConn = upstream:Connect(function(...: EventValue)
		if not derived._destroyed then rawFirePacked(derived, select("#", ...), { ... }) end
	end)
	derived._upstreamConn = upConn
	task.delay(seconds, function() if not derived._destroyed then derived:Destroy() end end)
	return derived
end

function SignalMethods:SwitchMap(fn: (...EventValue) -> SignalImpl): SignalImpl
	assert(type(fn) == "function", "Signal:SwitchMap — fn must be a function")
	local upstream  = self :: SignalImpl
	local derived   = newSignalImpl(false)
	local innerConn: Node? = nil
	local upConn = upstream:Connect(function(...: EventValue)
		if derived._destroyed then return end
		if innerConn and innerConn.Connected then listRemove(innerConn._signal, innerConn); innerConn = nil end
		local inner: SignalImpl = fn(...)
		innerConn = inner:Connect(function(...: EventValue)
			if not derived._destroyed then rawFirePacked(derived, select("#", ...), { ... }) end
		end)
	end)
	derived._upstreamConn = upConn
	return derived
end

-- ═══════════════════════════════════════════════════════════════════════════════
--  §9  Static combination operators
-- ═══════════════════════════════════════════════════════════════════════════════

local function Merge(signals: { SignalImpl }): SignalImpl
	assert(type(signals) == "table" and #signals >= 1, "Signal.Merge — signals must be a non-empty array")
	local derived = newSignalImpl(false)
	local conns: { Node } = tcreate(#signals)
	for i, sig in ipairs(signals) do
		conns[i] = sig:Connect(function(...: EventValue)
			if not derived._destroyed then rawFirePacked(derived, select("#", ...), { ... }) end
		end)
	end
	local origDestroy = SignalMethods.Destroy
	function derived:Destroy()  -- luacheck: ignore
		for _, conn in ipairs(conns) do if conn.Connected then listRemove(conn._signal, conn) end end
		origDestroy(self :: SignalImpl)
	end
	return derived
end

local function Zip(sigA: SignalImpl, sigB: SignalImpl): SignalImpl
	assert(sigA ~= nil, "Signal.Zip — sigA must not be nil")
	assert(sigB ~= nil, "Signal.Zip — sigB must not be nil")
	local derived = newSignalImpl(false)
	local queueA: { { n: number, values: { EventValue } } } = {}
	local queueB: { { n: number, values: { EventValue } } } = {}
	local function tryPair()
		if #queueA > 0 and #queueB > 0 then
			local a = table.remove(queueA, 1)
			local b = table.remove(queueB, 1)
			rawFirePacked(derived, 2, { a.values, b.values })
		end
	end
	local connA = sigA:Connect(function(...: EventValue) tinsert(queueA, { n = select("#", ...), values = { ... } }); tryPair() end)
	local connB = sigB:Connect(function(...: EventValue) tinsert(queueB, { n = select("#", ...), values = { ... } }); tryPair() end)
	local origDestroy = SignalMethods.Destroy
	function derived:Destroy()  -- luacheck: ignore
		listRemove(connA._signal, connA); listRemove(connB._signal, connB)
		origDestroy(self :: SignalImpl)
	end
	return derived
end

local function CombineLatest(signals: { SignalImpl }): SignalImpl
	assert(type(signals) == "table" and #signals >= 1, "Signal.CombineLatest — signals must be a non-empty array")
	local n       = #signals
	local derived = newSignalImpl(false)
	local latest: { { EventValue }? } = tcreate(n)
	local fired: { boolean }   = tcreate(n)
	local allFired = false
	local conns: { Node } = tcreate(n)
	for i = 1, n do latest[i] = nil; fired[i] = false end
	for i, sig in ipairs(signals) do
		local idx = i
		conns[idx] = sig:Connect(function(...: EventValue)
			latest[idx] = { ... }
			if not fired[idx] then
				fired[idx] = true
				if not allFired then
					allFired = true
					for j = 1, n do if not fired[j] then allFired = false; break end end
				end
			end
			if allFired and not derived._destroyed then
				local snapshot: { { EventValue } } = tcreate(n)
				for j = 1, n do snapshot[j] = tclone(latest[j] :: { EventValue }) end
				rawFirePacked(derived, 1, { snapshot })
			end
		end)
	end
	local origDestroy = SignalMethods.Destroy
	function derived:Destroy()  -- luacheck: ignore
		for _, conn in ipairs(conns) do if conn.Connected then listRemove(conn._signal, conn) end end
		origDestroy(self :: SignalImpl)
	end
	return derived
end

local function Race(signals: { SignalImpl }, timeout: number?): PromiseType
	assert(type(signals) == "table" and #signals >= 1, "Signal.Race — signals must be a non-empty array")
	local base = Promise.new(function(
		resolve : (...EventValue) -> (),
		_reject : (EventValue) -> (),
		onCancel: ((() -> ())?) -> boolean
	)
		local conns: { Node } = tcreate(#signals)
		local settled = false
		local function cleanup()
			for _, conn in ipairs(conns) do if conn.Connected then listRemove(conn._signal, conn) end end
		end
		for i, sig in ipairs(signals) do
			conns[i] = sig:Connect(function(...: EventValue)
				if settled then return end
				settled = true; cleanup(); resolve(...)
			end)
		end
		onCancel(cleanup)
	end)
	if timeout then return base:timeout(timeout) end
	return base
end

-- ═══════════════════════════════════════════════════════════════════════════════
--  §10  Public module
-- ═══════════════════════════════════════════════════════════════════════════════

local SignalModule = {} :: {
	new          : <T...>() -> Signal<T...>,
	Stateful     : <T...>(T...) -> Signal<T...>,
	Wrap         : (rbxScriptSignal: RBXScriptSignal) -> DynamicSignal,
	Is           : (obj: EventValue) -> boolean,
	Merge        : (signals: { DynamicSignal }) -> DynamicSignal,
	Zip          : (sigA: DynamicSignal, sigB: DynamicSignal) -> Signal<{ { EventValue } }>,
	CombineLatest: (signals: { DynamicSignal }) -> Signal<{ { EventValue } }>,
	Race         : (signals: { DynamicSignal }, timeout: number?) -> PromiseType,
	Version      : string,
}

function SignalModule.new<T...>(): Signal<T...>
	return newSignalImpl(false) :: EventValue
end

function SignalModule.Stateful<T...>(...: T...): Signal<T...>
	local sig = newSignalImpl(true)
	local n   = select("#", ...)
	if n > 0 then
		sig._lastFiredN = n
		local vals = { ... }
		for i = 1, n do sig._lastFiredV[i] = vals[i] end
	end
	return sig :: EventValue
end

function SignalModule.Wrap(rbxScriptSignal: RBXScriptSignal): DynamicSignal
	assert(typeof(rbxScriptSignal) == "RBXScriptSignal",
		"Signal.Wrap — argument must be an RBXScriptSignal; got " .. typeof(rbxScriptSignal))
	local sig   = newSignalImpl(false)
	sig._rsConn = rbxScriptSignal:Connect(function(...: EventValue)
		if not sig._destroyed then sig:Fire(...) end
	end)
	return sig :: EventValue
end

function SignalModule.Is(obj: EventValue): boolean
	return type(obj) == "table" and getmetatable(obj) == SignalMeta
end

function SignalModule.Merge(signals: { DynamicSignal }): DynamicSignal
	return Merge(signals :: EventValue) :: EventValue
end

function SignalModule.Zip(sigA: DynamicSignal, sigB: DynamicSignal): Signal<{ { EventValue } }>
	return Zip(sigA :: EventValue, sigB :: EventValue) :: EventValue
end

function SignalModule.CombineLatest(signals: { DynamicSignal }): Signal<{ { EventValue } }>
	return CombineLatest(signals :: EventValue) :: EventValue
end

function SignalModule.Race(signals: { DynamicSignal }, timeout: number?): PromiseType
	return Race(signals :: EventValue, timeout)
end

SignalModule.Version = VERSION

return table.freeze(SignalModule)