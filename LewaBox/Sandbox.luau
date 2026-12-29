--!strict
--!optimize 2
--[[
????????????????????????????????????????????????????????????????????????????????
?  LewaBox.Sandbox                                                            ?
?  The core sandboxing class. Handles value poisoning, blacklisting,           ?
?  whitelisting, redirections, restrictions, module management, environment    ?
?  injection, lifecycle signals, profiling, typed execution, and now          ?
?  includes Instance tracking, Connection tracking, and Metamethod hooks.     ?
????????????????????????????????????????????????????????????????????????????????
--]]

--=====================
--// SETUP
--=====================

--[=[
	The core sandboxing class. It runs Luau code with a controlled environment,
	value poisoning, blacklisting, whitelisting, redirections, restrictions,
	module management, limits, tracking and lifecycle signals. Create one with
	`LewaBox.New(options?)`.

	```lua
	local Sandbox = LewaBox.New({ tag = "demo", timeoutSeconds = 1 })

	local ok, value = Sandbox:PcallString("return 21 * 2")
	print(ok, value) -- true 42

	Sandbox:Terminate("done")
	```

	@class Sandbox
	@__index PublicMethods
]=]

--[=[
	The termination state. `false` while the sandbox is active. After termination it holds the reason as a string or boolean. It is `true` when no reason was given.
	@prop Terminated boolean | string
	@within Sandbox
	@readonly
]=]

--[=[
	True when the sandbox is terminated.
	@prop IsTerminated boolean
	@within Sandbox
	@readonly
]=]

--[=[
	Fires when the sandbox terminates, with the reason passed to `Terminate`.
	@prop OnTerminate Signal
	@within Sandbox
	@readonly
]=]

--[=[
	Fires when `Unterminate` clears the terminated state.
	@prop OnUnterminate Signal
	@within Sandbox
	@readonly
]=]

--[=[
	Fires when a pcall-style or async run catches an error, with the error message. It does not fire for errors raised by raw `ExecuteString` or `ExecuteFunction`.
	@prop OnError Signal
	@within Sandbox
	@readonly
]=]

--[=[
	Fires at the start of each top-level run. The listener gets the code string from `ExecuteString`, or `nil` for function-based and pcall runs.
	@prop OnExecute Signal
	@within Sandbox
	@readonly
]=]

local PublicMethods, PrivateMethods = {}, {}
local PublicAPI, PrivateAPI = { __index = PublicMethods }, { __index = PrivateMethods }

local Private = setmetatable({} :: { [Sandbox]: SandboxPrivate }, { __mode = "k" })

local Exposed = {}

--=====================
--// TYPES
--=====================

type Private = {
	_id                : string,
	_tag               : string?,
	_verbose           : boolean,
	_startTime         : number,
	_poisonMap         : Types.PoisonMap,
	_imported          : { [any]: any },
	_exported          : { [any]: any },
	_blacklist         : { [any]: boolean | string },
	_classBlacklist    : { [string]: boolean | string },
	_classTypeBlacklist: { [string]: boolean | string },
	_rootBlacklist     : { [Instance]: boolean | string },
	_globalBlacklist   : { [string]: boolean },
	_restrictedValues  : { [any]: Types.RestrictionEntry },
	_timeoutSeconds : number?,
	_timeoutMessage : string?,
	_timeoutThread   : thread?,  -- the hook-watched thread, stored so we can clear the hook
	_datatypeHooks : { [string]: { [string]: Types.MetamethodHook } },
	_cloneTracker : boolean,
	_restrictedReturns : { [any]: boolean },
	_restrictedPatterns: { [string]: string },
	_redirections      : { [any]: Types.RedirectionEntry },
	_tracked           : Types.TrackedValues,
	_filterMode        : Types.FilterMode,
	_requireMode       : Types.RequireMode,
	_requireHook       : Types.RequireHook?,
	_modules           : { [any]: any },
	_executor          : Types.ExecutorFn?,
	_restrictMatch     : { Types.RestrictMatchEntry },
	_memoryLimitBytes  : number?,
	_instructionLimit  : number?,
	_memoryBaseline    : number?,
	_memoryCheckCounter: number,
	_tickSeq           : number,
	_timeoutStart      : number?,
	_timeoutCheckCounter: number,
	_readonlyGlobals   : boolean,
	_assetRequires     : boolean,
	_defaultsRestricted: boolean,
	_defaultsRedirected: boolean,
	_emulatedScript    : Instance?,
	_emulationEvents   : { RBXScriptConnection }?,
	_profilingEnabled  : boolean,
	_callCount         : number,
	_instructionCount  : number,
	_runDepth          : number,
	_executionTime     : number,
	_executionCount    : number,
	_errorCount        : number,
	_poisonMetatable   : { [string]: any },
	BaseEnvironment    : any,
	_activity          : any,
	_runner            : any,
	_activityEnabled   : boolean,
	_executorResults   : { any }?,
	_originalExecutor  : Types.ExecutorFn?,
	_usingDefaultEnv   : boolean,
	_safeGlobals       : { [string]: (...any) -> ...any }?,
	_envProxies        : { [any]: boolean },
	_helperNonce       : string,
	_tickHelperName    : string,
	_packHelperName    : string,
	_tickHelper        : () -> (),
	_packHelper        : (...any) -> { any },

	-- New tracking fields
	_trackInstances    : boolean,
	_trackConnections  : boolean,
	_createdInstances  : { [Instance]: boolean },
	_accessedInstances : { [Instance]: boolean },
	_trackedConnections: { [RBXScriptConnection]: boolean },
	_metamethodHooks   : { [Instance]: { [string]: Types.MetamethodHook } },
	_defaultRedirectionKeys: { [any]: boolean },
	_installingDefaults: boolean,
}

export type Sandbox = typeof(setmetatable({} :: Public, PublicAPI))
type SandboxPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

--=====================
--// IMPORTS
--=====================

local Types       = require(script.Parent:WaitForChild("Types"))
local Reflector   = require(script.Parent:WaitForChild("Reflector"))
local Environment = require(script.Parent:WaitForChild("Environment"))
local Activity    = require(script.Parent:WaitForChild("Activity"))
local Runner      = require(script.Parent:WaitForChild("Runner"))
local Flux        = require(script.Parent:WaitForChild("Flux"))
local OathLib     = require(script.Parent:WaitForChild("Oath"))
local ParserCore  = require(script.Parent:WaitForChild("ParserCore"))

type Signal<T...> = Flux.Signal<T...>
type Oath<T> = OathLib.Oath<T>

type Public = {
	Terminated   : boolean | string,
	IsTerminated : boolean,
	OnTerminate  : Signal<string | boolean>,
	OnUnterminate: Signal<>,
	OnError      : Signal<string>,
	OnExecute    : Signal<string?>,
}

local Enums           = Types.Enums
local FilterModeEnum  = Enums.FilterMode
local RequireModeEnum = Enums.RequireMode
local ReportFmtEnum   = Enums.ReportFormat

local FILTER_MODE_TO_NAME = {
	[FilterModeEnum.Blacklist] = 'Blacklist',
	[FilterModeEnum.Whitelist] = 'Whitelist',
}
local FILTER_MODE_FROM_NAME = {
	Blacklist = FilterModeEnum.Blacklist,
	Whitelist = FilterModeEnum.Whitelist,
}
local REQUIRE_MODE_TO_NAME = {
	[RequireModeEnum.Disable] = 'Disable',
	[RequireModeEnum.Vanilla] = 'Vanilla',
	[RequireModeEnum.Roblox] = 'Roblox',
	[RequireModeEnum.Custom] = 'Custom',
}
local REQUIRE_MODE_FROM_NAME = {
	Disable = RequireModeEnum.Disable,
	Vanilla = RequireModeEnum.Vanilla,
	Roblox = RequireModeEnum.Roblox,
	Custom = RequireModeEnum.Custom,
}

-- Sentinel values
local DO_NOT_IMPORT_OR_EXPORT = newproxy() :: never
local BLACKLIST_EXCEPTION     = newproxy() :: never

-- Weak metatables
local WEAK_KEYS   = table.freeze({ __mode = "k" })
local WEAK_VALUES = table.freeze({ __mode = "v" })
local WEAK_BOTH   = table.freeze({ __mode = "kv" })

-- Primitive type IDs
local PRIMITIVE_IDS: { [string]: number } = table.freeze({
	string  = 1,
	boolean = 2,
	number  = 3,
	["nil"] = 4,
	vector  = 5,
})

local DEFAULT_SAFE_GLOBALS: { string } = table.freeze({
	"_VERSION",
	"assert", "error", "getmetatable", "setmetatable", "ipairs", "pairs", "next", "pcall", "xpcall",
	"print", "warn", "rawequal", "rawget", "rawlen", "rawset", "select", "tonumber", "tostring", "type", "typeof", "unpack",
	"bit32", "buffer", "coroutine", "math", "os", "string", "table", "utf8", "vector",
	"task", "wait", "delay", "tick", "time", "elapsedTime",
	"Axes", "BrickColor", "CFrame", "Color3", "ColorSequence", "ColorSequenceKeypoint", "DateTime", "Enum", "Faces",
	"FloatCurveKey", "Font", "NumberRange", "NumberSequence", "NumberSequenceKeypoint", "OverlapParams", "PathWaypoint",
	"PhysicalProperties", "Random", "Ray", "RaycastParams", "RaycastResult", "Rect", "Region3", "Region3int16",
	"RotationCurveKey", "TweenInfo", "UDim", "UDim2", "Vector2", "Vector2int16", "Vector3", "Vector3int16",
})

local DEFAULT_BLOCKED_GLOBALS: { string } = table.freeze({
	"game", "workspace", "script", "shared", "_G", "Instance", "debug",
	"getfenv", "setfenv", "loadstring", "load", "newproxy", "collectgarbage",
})

local ISOLATED_LIBRARY_GLOBALS: { [string]: boolean } = table.freeze({
	bit32 = true,
	buffer = true,
	coroutine = true,
	math = true,
	os = true,
	string = true,
	table = true,
	task = true,
	utf8 = true,
	vector = true,
})

-- Mutable typeof names
local MUTABLE_TYPES: { [string]: boolean } = table.freeze({
	userdata = true,
	table    = true,
})

-- Alias for table functions to avoid global lookup issues
local _unpack = table.unpack
local _insert = table.insert
local _remove = table.remove
local _clear = table.clear
local _freeze = table.freeze
local _pack = table.pack
local _select = select
local _hostGetfenv = getfenv
local _hostSetfenv = setfenv
local _moduleEnv = _hostGetfenv()
local _HELPER_NONCE = string.gsub(tostring({}), "%W", "")

local prepareExecutionEnv: (Sandbox, SandboxPrivate, any?) -> any

local function sanitizeGlobalValue(priv: SandboxPrivate, name: string, value: any): any
	if type(value) == "function" and priv._safeGlobals then
		local safe = priv._safeGlobals[name]
		if safe then
			return safe
		end
	end
	return value
end

--=====================
--// PRIVATE HELPERS
--=====================

local function _realOf(poisonMap: Types.PoisonMap, value: any): any
	local real = poisonMap.Real[value]
	return real ~= nil and real or value
end

local _idCounter = 0
local function _newId(): string
	_idCounter += 1
	return string.format("LewaBox-%d-%d", os.time(), _idCounter)
end

--=====================
--// CONSTRUCTOR
--=====================

local SERIALIZE_VERSION = 1

-- Primitive deep-copy: only keeps values that survive JSON / DataStore round-trips.
-- Silently drops functions, userdata, threads, and any circular refs.
local function serializableValue(value: any, depth: number, seen: { [any]: boolean }?): any
	if depth > 32 then return nil end
	local t = type(value)
	if t == "string" or t == "number" or t == "boolean" then
		return value
	elseif t == "table" then
		seen = seen or {}
		if seen[value] then return nil end
		seen[value] = true
		local copy: { [any]: any } = {}
		local isArray = true
		local maxN = 0
		for k in pairs(value) do
			if type(k) ~= "number" or k < 1 or math.floor(k) ~= k then
				isArray = false
			else
				if k > maxN then maxN = k end
			end
		end
		-- If sparse or mixed, treat as dictionary
		for k, v in pairs(value) do
			if type(k) == "string" or type(k) == "number" then
				local sv = serializableValue(v, depth + 1, seen)
				if sv ~= nil then
					copy[k] = sv
				end
			end
		end
		return next(copy) ~= nil and copy or nil
	end
	-- functions, userdata, thread, nil → not serializable
	return nil
end

local function deserializeFilterMap(raw: { [string]: any }): { [string]: any }
	local out: { [string]: any } = {}
	for k, v in pairs(raw) do
		if v == "__exception__" then
			out[k] = BLACKLIST_EXCEPTION
		else
			out[k] = v
		end
	end
	return out
end

-- Internal helper, not exposed on PublicMethods
local function executeWithTimeout(self, priv, fn, ...)
	local timeoutMsg = priv._timeoutMessage
		or string.format("LewaBox: execution timed out after %gs", priv._timeoutSeconds)
	local state: { done: boolean, results: { any }? } = { done = false }
	local startTime = os.clock()
	local prevStart = priv._timeoutStart
	priv._timeoutStart = startTime
	priv._timeoutCheckCounter = 0
	local workerThread = task.spawn(function(...: any)
		local results = _pack(pcall(priv._runner.ExecuteFunction, priv._runner, fn, ...))
		state.results = results
		state.done = true
	end, ...)

	while not state.done do
		if (os.clock() - startTime) >= (priv._timeoutSeconds or 0) then
			self:Terminate(timeoutMsg)
			priv._timeoutStart = prevStart
			if workerThread and coroutine.status(workerThread) ~= "dead" then
				pcall(coroutine.close, workerThread)
			end
			error(timeoutMsg, 0)
		end
		task.wait(0.01)
	end

	priv._timeoutStart = prevStart
	local results = state.results :: { any }
	if not results[1] then
		error(results[2], 0)
	end
	return _unpack(results, 2, results.n)
end

--=====================
--// RESOURCE LIMIT HELPERS
--=====================

local function _lineStarts(code: string): { number }
	local starts: { number } = { 1 }
	local pos = 1
	local len = #code
	while pos <= len do
		local b = string.byte(code, pos)
		if b == 13 then
			if pos < len and string.byte(code, pos + 1) == 10 then
				pos += 1
			end
			table.insert(starts, pos + 1)
			pos += 1
		elseif b == 10 then
			table.insert(starts, pos + 1)
			pos += 1
		else
			pos += 1
		end
	end
	return starts
end

local function _positionToByte(starts: { number }, loc: any, len: number): number?
	if type(loc) ~= "table" then return nil end
	local line = loc.line
	local column = loc.column
	if type(line) ~= "number" or type(column) ~= "number" then return nil end
	local start = starts[line + 1]
	if not start then return nil end
	local p = start + column
	if p < 1 or p > len + 1 then return nil end
	return p
end

local function _collectInstrumentPositions(root: any, positions: { number }, seenNodes: { [any]: boolean }, seenPos: { [number]: boolean }, starts: { number }, len: number): ()
	local walk: (any) -> ()
	walk = function(node: any): ()
		if type(node) ~= "table" then return end
		if seenNodes[node] then return end
		seenNodes[node] = true

		local kind = node.kind
		if kind == "StatTypeAlias" or kind == "StatTypeFunction" or (type(kind) == "string" and string.sub(kind, 1, 4) == "Type") then
			return
		end
		if kind == "StatWhile" or kind == "StatRepeat" or kind == "StatFor" or kind == "StatForIn" or kind == "ExprFunction" then
			local body = node.body
			local loc = type(body) == "table" and body.location or nil
			local p = _positionToByte(starts, type(loc) == "table" and loc.begin or nil, len)
			if p and not seenPos[p] then
				seenPos[p] = true
				table.insert(positions, p)
			end
		end

		for key, value in pairs(node) do
			if type(value) == "table" and key ~= "parent" and key ~= "_parent" and key ~= "cstNode" and key ~= "tokens" and key ~= "local" and key ~= "upvalue" then
				walk(value)
			end
		end
	end
	walk(root)
end

local function _instrumentUserCode(priv: SandboxPrivate, code: string, tickGlobalName: string): (string, string, string)
	local ok, result = ParserCore.parse(code)
	if not ok then
		local msg = "invalid syntax"
		if type(result) == "table" then
			local first = (result :: any).errors and (result :: any).errors[1]
			if type(first) == "table" and first.message ~= nil then
				msg = tostring(first.message)
			end
		elseif result ~= nil then
			msg = tostring(result)
		end
		error("LewaBox: failed to instrument code: " .. msg, 0)
	end

	local starts = _lineStarts(code)
	local positions: { number } = {}
	_collectInstrumentPositions((result :: any).root, positions, {}, {}, starts, #code)
	table.sort(positions)

	priv._tickSeq += 1
	local suffix = priv._helperNonce .. "_" .. tostring(priv._tickSeq)
	local stepLocal = "__LewaBoxStep_" .. suffix
	local packLocal = "__LewaBoxReturn_" .. suffix

	local pieces: { string } = {}
	local cursor = 1
	for _, p in ipairs(positions) do
		pieces[#pieces + 1] = string.sub(code, cursor, p - 1)
		pieces[#pieces + 1] = " " .. stepLocal .. "() "
		cursor = p
	end
	pieces[#pieces + 1] = string.sub(code, cursor)
	local body = table.concat(pieces)

	local instrumented = "local " .. stepLocal .. " = " .. tickGlobalName .. "; " .. stepLocal .. "(); " .. body
	local packed = "local " .. packLocal .. " = " .. priv._packHelperName .. "; return " .. packLocal .. "((function(...) " .. instrumented .. "\nend)(...))"
	return packed, stepLocal, packLocal
end

local function limitTick(self: Sandbox, priv: SandboxPrivate): ()
	local limit = priv._instructionLimit
	if limit then
		local count = priv._instructionCount + 1
		priv._instructionCount = count
		if count > limit then
			self:Terminate('Instruction limit exceeded')
		end
	end
	local memLimit = priv._memoryLimitBytes
	if memLimit then
		local baseline = priv._memoryBaseline
		if not baseline then
			baseline = gcinfo() * 1024
			priv._memoryBaseline = baseline
		end
		if (gcinfo() * 1024) - baseline > memLimit then
			self:Terminate('Memory limit exceeded')
		end
	end
	local timeoutSeconds = priv._timeoutSeconds
	if timeoutSeconds and priv._timeoutStart then
		if (os.clock() - priv._timeoutStart) >= timeoutSeconds then
			local msg = priv._timeoutMessage
				or string.format('LewaBox: execution timed out after %gs', timeoutSeconds)
			self:Terminate(msg)
		end
	end
	if self.Terminated then
		self:CheckTermination()
	end
end

local function _packEnvelope(...: any): { any }
	local n = _select("#", ...)
	local packed = { ... }
	packed.n = n
	return packed
end

local function _setGuardHelper(envTable: any, name: string, value: any): ()
	local ok = pcall(Environment.SetInternal, envTable, name, value)
	if not ok then
		error("LewaBox: failed to install internal execution helper", 0)
	end
end

local function buildPoisonMetatable(priv: SandboxPrivate, self: Sandbox): { [string]: any }
	local poisonMap = priv._poisonMap
	local real_map  = poisonMap.Real
	local imported  = priv._imported

	local function doImport(value: any, _index: any): any
		local prim = type(value)
		if prim == "function" or prim == "table" or prim == "userdata" then
			return value
		end
		return value
	end

	local metatable = {
		__index = function(object: any, index: any): any
			self:CheckTermination()

			local real = real_map[object]
			if not real then
				real = object
			end

			local value: any

			-- Per-instance hooks first
			local hooks = priv._metamethodHooks[real]
			if hooks and hooks.__index then
				local original = function(obj: any, idx: any): any
					if type(real) == "table" then
						local val = rawget(real, idx)
						if val == nil then val = real[idx] end
						return val
					end
					return real[idx]
				end

				local hookResult = hooks.__index(original, object, index)

				if priv._activityEnabled then priv._activity:Track('Get', object, index, hookResult) end
				if priv._trackInstances and typeof(real) == "Instance" then
					priv._accessedInstances[real] = true
				end

				if type(hookResult) == "function" then
					local rawFn = hookResult
					return function(...)
						local args = _pack(...)
						for i = 1, args.n do
							local r = real_map[args[i]]
							if r ~= nil then args[i] = r end
						end
						local results = _pack(rawFn(table.unpack(args, 1, args.n)))
						for i = 1, results.n do
							if results[i] ~= nil then
								if priv._trackInstances and index == "Clone" and typeof(results[i]) == "Instance" then
									priv._createdInstances[results[i]] = true
								end
								results[i] = self:Poison(results[i])
							end
						end
						return table.unpack(results, 1, results.n)
					end
				end

				return self:Poison(hookResult, nil, 0)
			end

			-- Datatype hooks (fires for any instance matching a class name)
			if typeof(real) == "Instance" then
				local real_inst = real :: Instance
				for dtClassName, dtHooks in pairs(priv._datatypeHooks) do
					if real_inst:IsA(dtClassName) and dtHooks.__index then
						local original = function(obj: any, idx: any): any
							return real_inst[idx]
						end

						local hookResult = dtHooks.__index(original, object, index)

						if priv._activityEnabled then priv._activity:Track('Get', object, index, hookResult) end
						if priv._trackInstances then
							priv._accessedInstances[real_inst] = true
						end

						if type(hookResult) == "function" then
							local rawFn = hookResult
							return function(...)
								local args = _pack(...)
								for i = 1, args.n do
									local r = real_map[args[i]]
									if r ~= nil then args[i] = r end
								end
								local results = _pack(rawFn(table.unpack(args, 1, args.n)))
								for i = 1, results.n do
									if results[i] ~= nil then
										if priv._trackInstances and index == "Clone" and typeof(results[i]) == "Instance" then
											priv._createdInstances[results[i]] = true
										end
										results[i] = self:Poison(results[i])
									end
								end
								return table.unpack(results, 1, results.n)
							end
						end

						return self:Poison(hookResult, nil, 0)
					end
				end
			end

			-- Default path
			if real then
				value = real[index]
			else
				value = rawget(object, index)
			end

			local vtype = type(value)
			if vtype == "function" then
				if typeof(real) == "Instance" then
					local rawFn = value
					local capturedIndex = index
					local wrapper = function(...)
						local args = _pack(...)
						for i = 1, args.n do
							local r = real_map[args[i]]
							if r ~= nil then args[i] = r end
						end
						local results = _pack(rawFn(table.unpack(args, 1, args.n)))
						for i = 1, results.n do
							if results[i] ~= nil then
								if priv._trackInstances and capturedIndex == "Clone" and typeof(results[i]) == "Instance" then
									priv._createdInstances[results[i]] = true
								end
								results[i] = self:Poison(results[i])
							end
						end
						return table.unpack(results, 1, results.n)
					end

					if priv._trackInstances and typeof(real) == "Instance" then
						priv._accessedInstances[real] = true
					end
					if priv._activityEnabled then priv._activity:Track('Get', object, index, wrapper) end

					return wrapper
				elseif not MUTABLE_TYPES[typeof(real)] then
					value = doImport(value, index)
				end
			elseif vtype == "table" then
				value = doImport(value, index)
			end

			if imported[real] then
				value = doImport(value, index)
			end

			if priv._trackInstances and typeof(real) == "Instance" then
				priv._accessedInstances[real] = true
			end

			if priv._activityEnabled then priv._activity:Track('Get', object, index, value) end
			return self:Poison(value, nil, 0)
		end,

		__newindex = function(object: any, index: any, value: any): ()
			self:CheckTermination()

			local real = real_map[object]
			if not real then
				real = object
			end

			-- Per-instance hooks first
			local hooks = priv._metamethodHooks[real]
			if hooks and hooks.__newindex then
				local original = function(obj: any, idx: any, val: any): ()
					if real then
						real[idx] = val
					elseif type(obj) == "table" then
						rawset(obj, idx, val)
					end
				end
				hooks.__newindex(original, object, index, value)
				return
			end

			-- Datatype hooks
			if typeof(real) == "Instance" then
				local real_inst = real :: Instance
				for dtClassName, dtHooks in pairs(priv._datatypeHooks) do
					if real_inst:IsA(dtClassName) and dtHooks.__newindex then
						local original = function(obj: any, idx: any, val: any): ()
							real_inst[idx] = val
						end
						dtHooks.__newindex(original, object, index, value)
						return
					end
				end
			end

			-- Default path
			local realValue = real_map[value]
			if realValue ~= nil then
				value = realValue
			end

			if not imported[value] then
				imported[value] = DO_NOT_IMPORT_OR_EXPORT :: any
			end
			if not priv._exported[value] then
				priv._exported[value] = DO_NOT_IMPORT_OR_EXPORT :: any
			end

			if priv._trackInstances and typeof(real) == "Instance" then
				priv._accessedInstances[real] = true
			end

			if priv._activityEnabled then priv._activity:Track('Set', object, index, value) end

			if real then
				real[index] = value
				return
			end

			if type(object) == "table" then
				rawset(object, index, value)
			end
		end,
	}

	local metamethods = {
		"__tostring", "__call", "__concat", "__add", "__sub", "__mul",
		"__div", "__idiv", "__mod", "__pow", "__unm", "__eq", "__lt",
		"__le", "__len", "__iter"
	}

	for _, mm in ipairs(metamethods) do
		metatable[mm] = function(...)
			local args = _pack(...)
			local object = args[1]

			self:CheckTermination()

			local real = real_map[object]
			if not real then
				real = object
			end

			local unwrapped = {}
			for i = 1, args.n do
				local r = real_map[args[i]]
				unwrapped[i] = r ~= nil and r or args[i]
			end

			-- Per-instance hooks first
			local hooks = priv._metamethodHooks[real]
			if hooks and hooks[mm] then
				local original = function(realObj: any, ...: any): any
					local default = Reflector.new(realObj)
					return default[mm](...)
				end
				return hooks[mm](original, table.unpack(unwrapped, 1, args.n))
			end

			-- Datatype hooks
			if typeof(real) == "Instance" then
				local real_inst = real :: Instance
				for dtClassName, dtHooks in pairs(priv._datatypeHooks) do
					if real_inst:IsA(dtClassName) and dtHooks[mm] then
						local original = function(realObj: any, ...: any): any
							local default = Reflector.new(realObj)
							return default[mm](...)
						end
						return dtHooks[mm](original, table.unpack(unwrapped, 1, args.n))
					end
				end
			end

			-- Default fallback
			local default = Reflector.new(real)
			local startIndex = 1
			if mm == "__call" then
				startIndex = 2
			end
			return self:Poison(default[mm](table.unpack(unwrapped, startIndex, args.n)))
		end
	end

	return metatable
end

--=====================
--// PUBLIC METHODS
--=====================

--[=[
	Returns true when a global name is blocked by `BlacklistGlobal` or by the default restrictions.

	@param name string -- Global name to check.
	@return boolean -- True when the name is blocked.
	@within Sandbox
]=]
function PublicMethods:IsGlobalBlacklisted(name: string): boolean
	local priv = Private[self]
	return priv._globalBlacklist[name] == true
end

--[=[
	Returns the unique id for this sandbox. The id is generated when the sandbox is created and does not change.

	@return string -- Unique sandbox id with the form `LewaBox-<time>-<number>`.
	@within Sandbox
]=]
function PublicMethods:GetId(): string
	local priv = Private[self]
	return priv._id
end

--[=[
	Sets the sandbox tag name. The tag appears in `GetStats()`. `Clone()` builds the clone tag from this tag with a `_clone` suffix.

	@param name string -- New tag name.
	@within Sandbox
]=]
function PublicMethods:Tag(name: string): ()
	local priv = Private[self]
	priv._tag = name
end

--[=[
	Returns the sandbox tag name, or `nil` when no tag is set.

	@return string? -- The tag name, or `nil`.
	@within Sandbox
]=]
function PublicMethods:GetTag(): string?
	local priv = Private[self]
	return priv._tag
end

--[=[
	Stores the verbose flag on the sandbox. The current implementation keeps the flag for future use and does not add it to `GetStats()`.

	@param state boolean -- Turn verbose messages on (`true`) or off (`false`).
	@within Sandbox
]=]
function PublicMethods:SetVerbose(state: boolean): ()
	local priv = Private[self]
	priv._verbose = state
end

-- Execution
--[=[
	Loads a host function into the sandbox and returns a wrapped function. The wrapper sets the sandbox environment and filters values that cross the boundary. It does not call the function.

	```lua
	local Sandbox = LewaBox.New()

	local function add(a, b)
		return a + b
	end

	local wrapped = Sandbox:LoadFunction(add)
	print(wrapped(2, 3)) -- 5
	```

	@param fn function -- Host function to wrap.
	@return (...any) -> ...any -- Wrapped function that runs with the sandbox environment.
	@within Sandbox
]=]
function PublicMethods:LoadFunction(fn: (...any) -> ...any): (...any)
	local priv = Private[self]
	return self:Export(priv.BaseEnvironment:Apply(fn))
end

--[=[
	Compiles a code string and returns a callable function. Use this when the same code runs many times with different arguments. Source pattern checks from `AddRestrictMatch` run before compile. Compile errors raise an error.

	```lua
	local Sandbox = LewaBox.New()

	local fn = Sandbox:LoadString([[
		local a, b = ...
		return a * b
	]])

	print(fn(2, 3)) -- 6
	print(fn(4, 5)) -- 20
	```

	@param code string -- Luau source text to compile.
	@param env Types.env? -- Optional per-run environment. It replaces the sandbox globals for this function.
	@return (...any) -> ...any -- Wrapped function that runs the code in the sandbox.
	@within Sandbox
]=]
function PublicMethods:LoadString(code: string, env: Types.env?): ((...any) -> ...any)
	local priv = Private[self]
	assert(type(code) == "string", "LewaBox: LoadString expects a string")
	PrivateMethods._checkRestrictMatch(priv, code)

	local targetEnv = prepareExecutionEnv(self, priv, env)
	local packedSource = _instrumentUserCode(priv, code, priv._tickHelperName)

	local fn: (...any) -> ...any
	if priv._executor then
		local results = _pack(priv._executor(packedSource, targetEnv))
		local first = results[1]
		if type(first) ~= "function" then
			local err = results[2]
			if err == nil then err = "LewaBox: executor failed to load code" end
			error(err, 2)
		end
		fn = first :: (...any) -> ...any
		priv._executorResults = results
	else
		local result, err = loadstring(packedSource)
		if not result then
			error(err or 'LewaBox: failed to compile code', 0)
		end
		fn = result :: (...any) -> ...any
		priv._executorResults = nil
	end

	local wrappedRaw = self:LoadFunction(fn)
	_hostSetfenv(wrappedRaw, targetEnv)

	local tickName = priv._tickHelperName
	local packName = priv._packHelperName
	local tickHelper = priv._tickHelper
	local packHelper = priv._packHelper

	local _type = type
	local _error = error
	local _pcall = pcall
	local function wrapped(...: any): ...any
		_setGuardHelper(targetEnv, tickName, tickHelper)
		_setGuardHelper(targetEnv, packName, packHelper)
		if priv._runDepth == 0 then
			priv._instructionCount = 0
		end
		priv._runDepth += 1
		local callOk, packed = _pcall(wrappedRaw, ...)
		priv._runDepth -= 1
		if not callOk then
			_error(packed, 0)
		end
		if _type(packed) ~= "table" then
			_error("LewaBox: executor returned an invalid result envelope", 0)
		end
		local count = (packed :: any).n
		if _type(count) ~= "number" or count < 0 or count % 1 ~= 0 then
			_error("LewaBox: executor returned an invalid result envelope", 0)
		end
		return _unpack(packed, 1, count)
	end
	_hostSetfenv(wrapped, targetEnv)
	return wrapped
end

--[=[
	Compiles a code string and returns a function that catches runtime errors. The compile step runs now, so a syntax error still raises from this method. Runtime errors return `(false, err)`.

	```lua
	local Sandbox = LewaBox.New()

	local safe = Sandbox:LoadStringPcall("error('runtime failure')")
	local ok, err = safe()
	print(ok, err) -- false ...runtime failure
	```

	@param code string -- Luau source text to compile.
	@param env Types.env? -- Optional per-run environment. It replaces the sandbox globals for this function.
	@return (...any) -> ...any -- Callable function that returns `(ok, ...)`.
	@within Sandbox
]=]
function PublicMethods:LoadStringPcall(code: string, env: Types.env?): (...any)
	local wrapped = self:LoadString(code, env)

	local function pcalledFunc(...: any): ...any
		local ok, packed = pcall(function(...: any): any
			return _pack(wrapped(...))
		end, ...)
		if ok then
			return true, _unpack(packed, 1, packed.n or #packed)
		end
		return false, packed
	end

	return pcalledFunc
end

--[=[
	Loads a host function into the sandbox and returns a function that catches runtime errors with `(ok, ...)`.

	```lua
	local Sandbox = LewaBox.New()

	local safe = Sandbox:LoadFunctionPcall(function()
		error("bad function")
	end)

	local ok, err = safe()
	print(ok, err) -- false ...bad function
	```

	@param fn function -- Host function to wrap.
	@return (...any) -> ...any -- Callable function that returns `(ok, ...)`.
	@within Sandbox
]=]
function PublicMethods:LoadFunctionPcall(fn: (...any) -> ...any): (...any)
	local wrapped = self:LoadFunction(fn)

	local function pcalledFunc(...: any): ...any
		local ok, packed = pcall(function(...: any): any
			return _pack(wrapped(...))
		end, ...)
		if ok then
			return true, _unpack(packed, 1, packed.n or #packed)
		end
		return false, packed
	end

	return pcalledFunc
end

--[=[
	Runs a function with the sandbox environment and the given arguments. Errors raise. `OnExecute` fires with `nil` at the start of the run.

	```lua
	local Sandbox = LewaBox.New()

	local sum = Sandbox:ExecuteFunction(function(a, b)
		return a + b
	end, 20, 22)

	print(sum) -- 42
	```

	@param fn function -- Function to run.
	@param ... any -- Arguments passed to the function.
	@return ...any -- Values returned by the function.
	@within Sandbox
]=]
function PublicMethods:ExecuteFunction(fn: (...any) -> ...any, ...: any): ...any
	local priv = Private[self]
	local start = os.clock()

	if not priv._suppressExecuteEvent then
		self.OnExecute:Fire(nil)
	end

	if priv._runDepth == 0 then
		priv._instructionCount = 0
	end
	local results: { any }
	if priv._timeoutSeconds then
		results = _pack(executeWithTimeout(self, priv, fn, ...))
	else
		results = _pack(priv._runner:ExecuteFunction(fn, ...))
	end

	if priv._profilingEnabled then
		priv._executionTime += os.clock() - start
		priv._executionCount += 1
	end

	return _unpack(results, 1, results.n)
end

--[=[
	Compiles and runs a code string with the sandbox environment and the given arguments. Errors raise. `OnExecute` fires with the code string. Source pattern checks run before compile.

	```lua
	local Sandbox = LewaBox.New()

	local sum = Sandbox:ExecuteString([[
		local a, b = ...
		return a + b
	]], nil, 20, 22)

	print(sum) -- 42
	```

	@param code string -- Luau source text to run.
	@param env Types.env? -- Optional per-run environment. It replaces the sandbox globals for this run.
	@param ... any -- Arguments passed to the chunk as `...`.
	@return ...any -- Values returned by the code.
	@within Sandbox
]=]
function PublicMethods:ExecuteString(code: string, env: Types.env?, ...: any): ...any
	local priv = Private[self]
	local start = os.clock()
	self.OnExecute:Fire(code)
	PrivateMethods._checkRestrictMatch(priv, code)
	local customEnv = env
	local execArgs = _pack(...)
	local originalEnv = priv.BaseEnvironment.env
	local originalExecutorResults = priv._executorResults
	local targetEnv = prepareExecutionEnv(self, priv, customEnv)
	if customEnv then
		priv.BaseEnvironment.env = targetEnv
	end
	local function restoreCustomEnv()
		if customEnv then
			priv.BaseEnvironment.env = originalEnv
			priv._executorResults = originalExecutorResults
		end
	end
	local loadOk, loadResults = pcall(function()
		return _pack(self:LoadString(code, targetEnv))
	end)
	if not loadOk then
		restoreCustomEnv()
		error(loadResults, 0)
	end
	local loaded = loadResults[1]
	priv._suppressExecuteEvent = true
	local execOk, execResults = pcall(function()
		return _pack(self:ExecuteFunction(function(...: any): ...any return loaded(...) end, _unpack(execArgs, 1, execArgs.n)))
	end)
	priv._suppressExecuteEvent = false
	restoreCustomEnv()
	if not execOk then
		error(execResults, 0)
	end
	if priv._profilingEnabled then
		priv._executionTime += os.clock() - start
		priv._executionCount += 1
	end
	return _unpack(execResults, 1, execResults.n)
end

--[=[
	Runs a function with the sandbox environment and returns `(ok, ...)`. On failure it returns `false` and the error message, increments the error count, and fires `OnError`.

	```lua
	local Sandbox = LewaBox.New()

	local ok, result = Sandbox:PcallFunction(function(a, b)
		return a .. "-" .. b
	end, "left", "right")

	print(ok, result) -- true left-right
	```

	@param fn function -- Function to run.
	@param ... any -- Arguments passed to the function.
	@return boolean -- True when the function completed without an error.
	@return ...any -- Return values, or the error message when `ok` is false.
	@within Sandbox
]=]
function PublicMethods:PcallFunction(fn: (...any) -> ...any, ...: any): (boolean, ...any)
	local priv = Private[self]
	local ok, results = pcall(function(...)
		return _pack(self:ExecuteFunction(fn, ...))
	end, ...)

	if not ok then
		priv._errorCount += 1
		local errMsg = tostring(results)
		self.OnError:Fire(errMsg)
		return false, errMsg :: any
	end

	local packed = results :: { any }
	return true, _unpack(packed, 1, packed.n or #packed)
end

--[=[
	Compiles and runs a code string and returns `(ok, ...)`. On failure it returns `false` and the error message, increments the error count, and fires `OnError`. Source pattern checks run before compile; a match returns `(false, err)` without compiling.

	```lua
	local Sandbox = LewaBox.New()

	local ok, result = Sandbox:PcallString("return 10 / 2")
	print(ok, result) -- true 5

	local ok2, err = Sandbox:PcallString("error('something broke')")
	print(ok2, err) -- false ...something broke
	```

	@param code string -- Luau source text to run.
	@param env Types.env? -- Optional per-run environment. It replaces the sandbox globals for this run.
	@param ... any -- Arguments passed to the chunk as `...`.
	@return boolean -- True when the code completed without an error.
	@return ...any -- Return values, or the error message when `ok` is false.
	@within Sandbox
]=]
function PublicMethods:PcallString(code: string, env: Types.env?, ...: any): (boolean, ...any)
	local priv = Private[self]

	for _, entry in ipairs(priv._restrictMatch :: { Types.RestrictMatchEntry }) do
		if string.find(code, entry.k) then
			priv._errorCount += 1
			self.OnError:Fire(entry.err)
			return false, entry.err :: any
		end
	end

	local customEnv = env
	local execArgs = _pack(...)
	local originalEnv = priv.BaseEnvironment.env
	local originalExecutorResults = priv._executorResults
	local targetEnv = prepareExecutionEnv(self, priv, customEnv)

	if customEnv then
		priv.BaseEnvironment.env = targetEnv
	end

	local ok, results = pcall(function(...: any): any
		local loadResults = _pack(self:LoadString(code, targetEnv))
		local loaded = loadResults[1]
		return _pack(self:ExecuteFunction(loaded, ...))
	end, _unpack(execArgs, 1, execArgs.n))

	if customEnv then
		priv.BaseEnvironment.env = originalEnv
		priv._executorResults = originalExecutorResults
	end

	if not ok then
		priv._errorCount += 1
		local errMsg = tostring(results)
		self.OnError:Fire(errMsg)
		return false, errMsg :: any
	end

	local packed = results :: { any }
	return true, _unpack(packed, 1, packed.n or #packed)
end

--[=[
	Returns the extra values that the custom executor returned after the loaded function. Returns `nil` when no executor is set or the executor did not return extra values.

	@return { any }? -- Packed executor results, or `nil`.
	@within Sandbox
]=]
function PublicMethods:GetExecutorExtras(): { any }?
	local priv = Private[self]
	return priv._executorResults
end

--[=[
	Clears the extra values stored from the last custom executor call.
	@within Sandbox
]=]
function PublicMethods:ClearExecutorExtras(): ()
	local priv = Private[self]
	priv._executorResults = nil
end

--[=[
	Runs a function in an async task and returns an Oath that resolves with the results. On failure the Oath rejects with the error message, the error count increases, and `OnError` fires.

	```lua
	local Sandbox = LewaBox.New()

	local oath = Sandbox:ExecuteFunctionAsync(function(a, b)
		return a + b
	end, 20, 22)

	print(oath:expect()) -- 42
	```

	@param fn function -- Function to run.
	@param ... any -- Arguments passed to the function.
	@return Oath<any> -- Oath that resolves with the function results or rejects with the error message.
	@within Sandbox
]=]
function PublicMethods:ExecuteFunctionAsync(fn: (...any) -> ...any, ...: any): Oath<any>
	local priv = Private[self]
	local args = _pack(...)
	return OathLib.new(function(resolve: (...any) -> (), reject: (any) -> ()): ()
		local ok, results = pcall(function()
			return _pack(self:ExecuteFunction(fn, _unpack(args, 1, args.n)))
		end)
		if ok then
			local packed = results :: { any }
			resolve(_unpack(packed, 1, packed.n or #packed))
		else
			priv._errorCount += 1
			local errMsg = tostring(results)
			self.OnError:Fire(errMsg)
			reject(errMsg)
		end
	end) :: Oath<any>
end

--[=[
	Compiles a code string, runs it in an async task, and returns an Oath that resolves with the results. Use `:expect()` or `:await()` to get the results. On failure the Oath rejects with the error message and `OnError` fires.

	```lua
	local Sandbox = LewaBox.New()

	local oath = Sandbox:ExecuteStringAsync([[
		task.wait(0.1)
		return "finished"
	]])

	print(oath:expect()) -- finished
	```

	@param code string -- Luau source text to run.
	@param env Types.env? -- Optional per-run environment. It replaces the sandbox globals for this run.
	@param ... any -- Arguments passed to the chunk as `...`.
	@return Oath<any> -- Oath that resolves with the code results or rejects with the error message.
	@within Sandbox
]=]
function PublicMethods:ExecuteStringAsync(code: string, env: Types.env?, ...: any): Oath<any>
	local priv = Private[self]
	local customEnv = env
	local execArgs = _pack(...)

	return OathLib.new(function(resolve: (...any) -> (), reject: (any) -> ()): ()
		local prepOk, targetOrErr = pcall(function()
			return prepareExecutionEnv(self, priv, customEnv)
		end)
		if not prepOk then
			priv._errorCount += 1
			local errMsg = tostring(targetOrErr)
			self.OnError:Fire(errMsg)
			reject(errMsg)
			return
		end
		local targetEnv = targetOrErr
		local loadOk, loadResults = pcall(function()
			return _pack(self:LoadString(code, targetEnv))
		end)
		if not loadOk then
			priv._errorCount += 1
			local errMsg = tostring(loadResults)
			self.OnError:Fire(errMsg)
			reject(errMsg)
			return
		end

		local loaded = loadResults[1]

		task.spawn(function()
			local ok, results = pcall(function()
				return _pack(self:ExecuteFunction(function(...: any): ...any return loaded(...) end, _unpack(execArgs, 1, execArgs.n)))
			end)

			if ok then
				local packed = results :: { any }
				resolve(_unpack(packed, 1, packed.n or #packed))
			else
				priv._errorCount += 1
				local errMsg = tostring(results)
				self.OnError:Fire(errMsg)
				reject(errMsg)
			end
		end)
	end) :: Oath<any>
end

--[=[
	Compiles a code string and runs it in an async task. The Oath resolves with the results and rejects with the error message. It does not resolve to `(false, err)`. Source pattern checks run first; a match returns a rejected Oath and fires `OnError`.

	```lua
	local Sandbox = LewaBox.New()

	local oath = Sandbox:PcallStringAsync("error('async failed')")
	local ok, err = oath:await()

	print(ok, err) -- false ...async failed
	```

	@param code string -- Luau source text to run.
	@param env Types.env? -- Optional per-run environment. It replaces the sandbox globals for this run.
	@param ... any -- Arguments passed to the chunk as `...`.
	@return Oath<any> -- Oath that resolves with the code results or rejects with the error message.
	@within Sandbox
]=]
function PublicMethods:PcallStringAsync(code: string, env: Types.env?, ...: any): Oath<any>
	local priv = Private[self]

	for _, entry in ipairs(priv._restrictMatch :: { Types.RestrictMatchEntry }) do
		if string.find(code, entry.k) then
			priv._errorCount += 1
			self.OnError:Fire(entry.err)
			return OathLib.reject(entry.err)
		end
	end

	local customEnv = env
	local execArgs = _pack(...)

	return OathLib.new(function(resolve: (...any) -> (), reject: (any) -> ()): ()
		local prepOk, targetOrErr = pcall(function()
			return prepareExecutionEnv(self, priv, customEnv)
		end)
		if not prepOk then
			priv._errorCount += 1
			local errMsg = tostring(targetOrErr)
			self.OnError:Fire(errMsg)
			reject(errMsg)
			return
		end
		local targetEnv = targetOrErr
		local loadOk, loadResults = pcall(function()
			return _pack(self:LoadString(code, targetEnv))
		end)
		if not loadOk then
			priv._errorCount += 1
			local errMsg = tostring(loadResults)
			self.OnError:Fire(errMsg)
			reject(errMsg)
			return
		end

		local loaded = loadResults[1]

		task.spawn(function()
			local ok, results = pcall(function()
				return _pack(self:ExecuteFunction(function(...: any): ...any return loaded(...) end, _unpack(execArgs, 1, execArgs.n)))
			end)

			if ok then
				local packed = results :: { any }
				resolve(_unpack(packed, 1, packed.n or #packed))
			else
				priv._errorCount += 1
				local errMsg = tostring(results)
				self.OnError:Fire(errMsg)
				reject(errMsg)
			end
		end)
	end) :: Oath<any>
end

-- Executor
--[=[
	Sets a custom code executor. LewaBox calls the executor as `fn(code, env?)` and expects a function back, or `nil` and an error message. LewaBox adds limit checks to the code before it calls the executor.

	```lua
	local Sandbox = LewaBox.New()

	Sandbox:SetExecutor(function(code)
		return loadstring(code)
	end)

	local ok, value = Sandbox:PcallString("return 6 * 7")
	print(ok, value) -- true 42

	Sandbox:ClearExecutor()
	```

	@param fn Types.ExecutorFn -- Loader function with the form `(code, env?) -> function | nil, string`.
	@within Sandbox
]=]
function PublicMethods:SetExecutor(fn: Types.ExecutorFn): ()
	assert(type(fn) == "function", "LewaBox: SetExecutor expects a function")
	local priv = Private[self]
	priv._executor = fn
end

--[=[
	Removes the custom executor. New code loads through `loadstring` again.

	```lua
	Sandbox:SetExecutor(loadstring)
	Sandbox:ClearExecutor()
	print(Sandbox:GetExecutor()) -- nil
	```
	@within Sandbox
]=]
function PublicMethods:ClearExecutor(): ()
	local priv = Private[self]
	priv._executor = nil
end

--[=[
	Returns the active custom executor, or `nil` when no executor is set.

	@return Types.ExecutorFn? -- The custom executor, or `nil`.
	@within Sandbox
]=]
function PublicMethods:GetExecutor(): Types.ExecutorFn?
	local priv = Private[self]
	return priv._executor
end

-- Environment / Globals
--[=[
	Adds or replaces one global in the sandbox environment. Sandbox code sees it on the next run. The value passes through the sandbox import and filter rules.

	```lua
	local Sandbox = LewaBox.New()

	Sandbox:SetGlobal("answer", 42)
	print(Sandbox:GetGlobal("answer")) -- 42
	```

	@param name string -- Global name.
	@param value any -- Value to store.
	@within Sandbox
]=]
function PublicMethods:SetGlobal(name: string, value: any): ()
	local priv = Private[self]
	priv.BaseEnvironment:SetGlobal(name, sanitizeGlobalValue(priv, name, value))
end

--[=[
	Reads one global from the sandbox environment through the sandbox filter. Returns `nil` when the name is absent or blocked.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:SetGlobal("version", 2)
	print(Sandbox:GetGlobal("version")) -- 2
	```

	@param name string -- Global name.
	@return any -- The global value, or `nil`.
	@within Sandbox
]=]
function PublicMethods:GetGlobal(name: string): any
	local priv = Private[self]
	return priv.BaseEnvironment:GetGlobal(name)
end

--[=[
	Removes one global from the sandbox environment. Removing a name that does not exist does nothing.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:SetGlobal("answer", 42)
	Sandbox:RemoveGlobal("answer")
	print(Sandbox:GetGlobal("answer")) -- nil
	```

	@param name string -- Global name to remove.
	@within Sandbox
]=]
function PublicMethods:RemoveGlobal(name: string): ()
	local priv = Private[self]
	priv.BaseEnvironment:RemoveGlobal(name)
end

--[=[
	Returns a frozen copy of all globals in the sandbox environment.

	```lua
	local Sandbox = LewaBox.New({ env = {} })
	Sandbox:SetGlobal("answer", 42)

	local globals = Sandbox:GetGlobals()
	print(globals.answer) -- 42
	```

	@return { [string]: any } -- Frozen table of globals.
	@within Sandbox
]=]
function PublicMethods:GetGlobals(): { [string]: any }
	local priv = Private[self]
	return priv.BaseEnvironment:GetAllGlobals()
end

--[=[
	Copies each entry of a table into the sandbox environment. Existing names are replaced.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:MergeEnv({ a = 1, b = 2 })
	print(Sandbox:GetGlobal("a"), Sandbox:GetGlobal("b")) -- 1 2
	```

	@param tbl { [string]: any } -- Table of globals to add.
	@within Sandbox
]=]
function PublicMethods:MergeEnv(tbl: { [string]: any }): ()
	local priv = Private[self]
	for k, v in pairs(tbl) do
		priv.BaseEnvironment:SetGlobal(k, sanitizeGlobalValue(priv, k, v))
	end
end

--[=[
	Turns read-only global mode on or off. In read-only mode, sandbox code cannot write any global, new or existing. Host code can still use `SetGlobal` and `MergeEnv`.

	```lua
	local Sandbox = LewaBox.New({ readonlyGlobals = true })

	local ok, err = Sandbox:PcallString("answer = 42")
	print(ok, err) -- false ...read-only environment
	```

	@param state boolean -- Block global writes from sandbox code when `true`.
	@within Sandbox
]=]
function PublicMethods:SetReadonlyGlobals(state: boolean): ()
	local priv = Private[self]
	priv.BaseEnvironment:SetReadonly(state)
	priv._readonlyGlobals = state
end

--[=[
	Returns the environment table that sandbox code reads globals from. Use `SetGlobal` and `MergeEnv` for normal changes.

	```lua
	local Sandbox = LewaBox.New()
	local env = Sandbox:GetEnv()
	print(type(env)) -- table
	```

	@return { [string]: any } -- The sandbox environment table.
	@within Sandbox
]=]
function PublicMethods:GetEnv(): { [string]: any }
	local priv = Private[self]
	return priv.BaseEnvironment.subenv
end

--[=[
	Replaces the sandbox environment with a shallow copy. Later changes to the original table no longer affect the sandbox.

	```lua
	local source = { value = 1 }
	local Sandbox = LewaBox.New({ env = source })

	Sandbox:IsolateEnv()
	source.value = 2

	local ok, value = Sandbox:PcallString("return value")
	print(ok, value) -- true 1
	```
	@within Sandbox
]=]
function PublicMethods:IsolateEnv(): ()
	local priv = Private[self]
	priv.BaseEnvironment:Isolate()
end

-- Filter mode
--[=[
	Sets the filter mode. `Blacklist` allows values unless a filter blocks them. `Whitelist` blocks values unless a filter allows them.

	```lua
	local Enums = LewaBox.Enums
	local Sandbox = LewaBox.New()

	Sandbox:SetMode(Enums.FilterMode.Whitelist)
	print(Sandbox:GetMode() == Enums.FilterMode.Whitelist) -- true
	```

	@param mode Types.FilterMode -- `Enums.FilterMode.Blacklist` or `Enums.FilterMode.Whitelist`.
	@within Sandbox
]=]
function PublicMethods:SetMode(mode: Types.FilterMode): ()
	local priv = Private[self]
	priv._filterMode = mode
end

--[=[
	Returns the active filter mode.

	@return Types.FilterMode -- The active `Enums.FilterMode` value.
	@within Sandbox
]=]
function PublicMethods:GetMode(): Types.FilterMode
	local priv = Private[self]
	return priv._filterMode
end

-- Blacklist / Whitelist
--[=[
	Blocks one table, function, userdata, or Instance. Sandbox code that reads the value gets `nil`. Primitive values cannot be blacklisted directly; use `BlacklistPrimitive` or `BlacklistType`.

	```lua
	local secret = { key = "hidden" }
	local Sandbox = LewaBox.New()
	Sandbox:SetGlobal("secret", secret)
	Sandbox:Blacklist(secret)

	local ok, value = Sandbox:PcallString("return secret")
	print(ok, value) -- true nil
	```

	@param value any -- Non-primitive value to block.
	@within Sandbox
]=]
function PublicMethods:Blacklist(value: any): ()
	local priv = Private[self]
	value = _realOf(priv._poisonMap, value)
	if PRIMITIVE_IDS[type(value)] then
		error("LewaBox: Cannot blacklist primitive value types", 2)
	end
	priv._blacklist[value] = true
end

--[=[
	Allows one value in whitelist mode. You can also pass a primitive type name such as `"number"`.

	```lua
	local Enums = LewaBox.Enums
	local safe = { answer = 42 }
	local Sandbox = LewaBox.New({
		env = {},
		filterMode = Enums.FilterMode.Whitelist,
	})

	Sandbox:Whitelist("number")
	Sandbox:Whitelist(safe)
	Sandbox:SetGlobal("safe", safe)

	local ok, result = Sandbox:PcallString("return safe.answer")
	print(ok, result) -- true 42
	```

	@param value any -- Value or primitive type name to allow.
	@within Sandbox
]=]
function PublicMethods:Whitelist(value: any): ()
	local priv = Private[self]
	value = _realOf(priv._poisonMap, value)
	priv._blacklist[value] = false
end

--[=[
	Adds a value that broad filters must not block. Use it with a class, type, or tree filter.

	```lua
	local part = Instance.new("Part")
	local Sandbox = LewaBox.New({ env = { Part = part } })

	Sandbox:BlacklistClass("BasePart")
	Sandbox:Except(part)

	local ok, result = Sandbox:PcallString("return Part.ClassName")
	print(ok, result) -- true Part
	```

	@param value any -- Value to exempt from broad filters.
	@within Sandbox
]=]
function PublicMethods:Except(value: any): ()
	local priv = Private[self]
	value = _realOf(priv._poisonMap, value)
	if PRIMITIVE_IDS[type(value)] then
		error("LewaBox: Cannot except primitive value types", 2)
	end
	priv._blacklist[value] = BLACKLIST_EXCEPTION :: any
end

--[=[
	Removes a value or type name from the blacklist. `Unwhitelist` is an alias for this method.

	```lua
	local secret = { key = "hidden" }
	local Sandbox = LewaBox.New()
	Sandbox:Blacklist(secret)
	Sandbox:Unblacklist(secret)

	print(Sandbox:InBlacklist(secret)) -- false
	```

	@param value any -- Value or name to unblock.
	@within Sandbox
]=]
function PublicMethods:Unblacklist(value: any): ()
	local priv = Private[self]
	value = _realOf(priv._poisonMap, value)
	priv._blacklist[value] = nil
end

PublicMethods.Unwhitelist = PublicMethods.Unblacklist

--[=[
	Blocks values with a Luau `typeof` name, such as `"Instance"`, `"Vector3"`, `"function"`, or `"table"`.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:BlacklistType("Vector3")
	Sandbox:SetGlobal("point", Vector3.new(1, 2, 3))

	local ok, value = Sandbox:PcallString("return point")
	print(ok, value) -- true nil
	```

	@param typeName string -- Luau `typeof` name to block.
	@within Sandbox
]=]
function PublicMethods:BlacklistType(typeName: string): ()
	assert(type(typeName) == "string", "LewaBox: BlacklistType expects a string")
	local priv = Private[self]
	priv._blacklist[typeName] = true
end

--[=[
	Blocks one primitive type. Accepted names are `string`, `boolean`, `number`, `nil`, and `vector`. Other names raise an error.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:BlacklistPrimitive("string")
	Sandbox:SetGlobal("text", "hidden")

	local ok, value = Sandbox:PcallString("return text")
	print(ok, value) -- true nil
	```

	@param primitive string -- Primitive type name to block.
	@within Sandbox
]=]
function PublicMethods:BlacklistPrimitive(primitive: string): ()
	assert(type(primitive) == "string", "LewaBox: BlacklistPrimitive expects a string")
	local id = PRIMITIVE_IDS[primitive]
	assert(id, "LewaBox: Unknown primitive type: " .. primitive)
	local priv = Private[self]
	priv._blacklist[id] = true
end

--[=[
	Blocks instances with this exact `ClassName`. Subclasses are not blocked by this filter.

	```lua
	local part = Instance.new("Part")
	local Sandbox = LewaBox.New({ env = { Part = part } })
	Sandbox:BlacklistClassName("Part")

	local ok, value = Sandbox:PcallString("return Part")
	print(ok, value) -- true nil
	```

	@param className string -- Exact class name to block.
	@within Sandbox
]=]
function PublicMethods:BlacklistClassName(className: string): ()
	assert(type(className) == "string", "LewaBox: BlacklistClassName expects a string")
	local priv = Private[self]
	priv._classBlacklist[className] = true
end

--[=[
	Blocks instances that are this class or derive from it. For example, `BlacklistClass("BasePart")` blocks parts and meshes.

	```lua
	local part = Instance.new("Part")
	local Sandbox = LewaBox.New({ env = { Part = part } })
	Sandbox:BlacklistClass("BasePart")

	local ok, value = Sandbox:PcallString("return Part")
	print(ok, value) -- true nil
	```

	@param className string -- Class name and its derived classes to block.
	@within Sandbox
]=]
function PublicMethods:BlacklistClass(className: string): ()
	assert(type(className) == "string", "LewaBox: BlacklistClass expects a string")
	local priv = Private[self]
	priv._classTypeBlacklist[className] = true
end

--[=[
	Blocks one instance and all of its descendants.

	```lua
	local folder = Instance.new("Folder")
	local child = Instance.new("Part")
	child.Parent = folder

	local Sandbox = LewaBox.New({ env = { Folder = folder } })
	Sandbox:BlacklistTree(folder)

	local ok, value = Sandbox:PcallString("return Folder")
	print(ok, value) -- true nil
	```

	@param root Instance -- Root instance to block.
	@within Sandbox
]=]
function PublicMethods:BlacklistTree(root: Instance): ()
	assert(typeof(root) == "Instance", "LewaBox: BlacklistTree expects an Instance")
	local priv = Private[self]
	priv._rootBlacklist[root] = true
end

--[=[
	Blocks one global name. Sandbox code that reads or writes the name gets an error. The global name filter is separate from the value blacklist.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:BlacklistGlobal("os")
	print(Sandbox:IsGlobalBlacklisted("os")) -- true

	local ok, err = Sandbox:PcallString("return os.clock()")
	print(ok, err) -- false ...blacklisted global "os" is blocked
	```

	@param name string -- Global name to block.
	@within Sandbox
]=]
function PublicMethods:BlacklistGlobal(name: string): ()
	assert(type(name) == "string", "LewaBox: BlacklistGlobal expects a string")
	local priv = Private[self]
	priv._globalBlacklist[name] = true
end

--[=[
	Removes one global name from the global blacklist.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:BlacklistGlobal("os")
	Sandbox:AllowGlobal("os")
	print(Sandbox:IsGlobalBlacklisted("os")) -- false
	```

	@param name string -- Global name to allow.
	@within Sandbox
]=]
function PublicMethods:AllowGlobal(name: string): ()
	assert(type(name) == "string", "LewaBox: AllowGlobal expects a string")
	local priv = Private[self]
	priv._globalBlacklist[name] = nil
end

--[=[
	Adds an exception for one exact `ClassName`. Instances of that class pass class filters.

	@param className string -- Exact class name to exempt.
	@within Sandbox
]=]
function PublicMethods:ExceptClassName(className: string): ()
	local priv = Private[self]
	priv._classBlacklist[className] = BLACKLIST_EXCEPTION :: any
end

--[=[
	Adds an exception for a class and all of its derived classes.

	@param className string -- Class name and derived classes to exempt.
	@within Sandbox
]=]
function PublicMethods:ExceptClass(className: string): ()
	local priv = Private[self]
	priv._classTypeBlacklist[className] = BLACKLIST_EXCEPTION :: any
end

--[=[
	Adds an exception for one instance and all of its descendants.

	@param root Instance -- Root instance to exempt.
	@within Sandbox
]=]
function PublicMethods:ExceptTree(root: Instance): ()
	local priv = Private[self]
	priv._rootBlacklist[root] = BLACKLIST_EXCEPTION :: any
end

--[=[
	Removes an exact `ClassName` filter that was added by `BlacklistClassName`.

	@param className string -- Exact class name to remove.
	@within Sandbox
]=]
function PublicMethods:UnblacklistClassName(className: string): ()
	local priv = Private[self]
	priv._classBlacklist[className] = nil
end

--[=[
	Removes a class hierarchy filter that was added by `BlacklistClass`.

	@param className string -- Class name filter to remove.
	@within Sandbox
]=]
function PublicMethods:UnblacklistClass(className: string): ()
	local priv = Private[self]
	priv._classTypeBlacklist[className] = nil
end

--[=[
	Removes an instance tree filter that was added by `BlacklistTree`.

	@param root Instance -- Root instance filter to remove.
	@within Sandbox
]=]
function PublicMethods:UnblacklistTree(root: Instance): ()
	local priv = Private[self]
	priv._rootBlacklist[root] = nil
end

--[=[
	Removes a primitive type filter that was added by `BlacklistPrimitive`.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:BlacklistPrimitive("string")
	Sandbox:UnblacklistPrimitive("string")
	```

	@param primitive string -- Primitive type name to unblock.
	@within Sandbox
]=]
function PublicMethods:UnblacklistPrimitive(primitive: string): ()
	local id = PRIMITIVE_IDS[primitive]
	if id then
		local priv = Private[self]
		priv._blacklist[id] = nil
	end
end

--[=[
	Returns a frozen copy of the current filter settings and mode.

	```lua
	local Sandbox = LewaBox.New()
	local snapshot = Sandbox:SnapshotFilter()

	Sandbox:BlacklistClassName("Part")
	Sandbox:SetMode(LewaBox.Enums.FilterMode.Whitelist)
	Sandbox:RestoreFilter(snapshot)
	```

	@return Types.FilterSnapshot -- Snapshot that can be passed to `RestoreFilter`.
	@within Sandbox
]=]
function PublicMethods:SnapshotFilter(): Types.FilterSnapshot
	local priv = Private[self]
	local function copyMap(m: { [any]: any }): { [any]: any }
		local c: { [any]: any } = {}
		for k, v in pairs(m) do c[k] = v end
		return c
	end
	return _freeze({
		blacklist          = copyMap(priv._blacklist),
		classBlacklist     = copyMap(priv._classBlacklist),
		classTypeBlacklist = copyMap(priv._classTypeBlacklist),
		rootBlacklist      = copyMap(priv._rootBlacklist),
		mode               = priv._filterMode,
	}) :: Types.FilterSnapshot
end

--[=[
	Replaces the current filter entries and filter mode with the values from a snapshot made by `SnapshotFilter`.

	```lua
	local Sandbox = LewaBox.New()
	local snapshot = Sandbox:SnapshotFilter()

	Sandbox:BlacklistClassName("Part")
	Sandbox:RestoreFilter(snapshot)
	print(Sandbox:InBlacklist(Instance.new("Part"))) -- false
	```

	@param snapshot Types.FilterSnapshot -- Filter snapshot to apply.
	@within Sandbox
]=]
function PublicMethods:RestoreFilter(snapshot: Types.FilterSnapshot): ()
	local priv = Private[self]

	_clear(priv._blacklist)
	_clear(priv._classBlacklist)
	_clear(priv._classTypeBlacklist)
	_clear(priv._rootBlacklist)

	for k, v in pairs(snapshot.blacklist) do
		priv._blacklist[k] = v
	end
	for k, v in pairs(snapshot.classBlacklist) do
		priv._classBlacklist[k] = v
	end
	for k, v in pairs(snapshot.classTypeBlacklist) do
		priv._classTypeBlacklist[k] = v
	end
	for k, v in pairs(snapshot.rootBlacklist) do
		priv._rootBlacklist[k] = v
	end
	priv._filterMode = snapshot.mode
end

-- InBlacklist
--[=[
	Checks whether a value is blocked by the current filter mode and filters. Without an error level it returns a boolean and does not raise. With `errLevel` greater than `0`, a blocked value raises an error.

	```lua
	local secret = { token = "abc" }
	local Sandbox = LewaBox.New()
	Sandbox:Blacklist(secret)

	print(Sandbox:InBlacklist(secret)) -- true

	local ok, err = pcall(function()
		return Sandbox:InBlacklist(secret, 2)
	end)
	print(ok, err) -- false ...blacklisted value
	```

	@param value any -- Value to check.
	@param errLevel number? -- Error level for a blocked value. Use `0` or `nil` to return a boolean.
	@param restrictLevel number? -- Error level for restricted values. A restriction can also terminate the sandbox.
	@return boolean -- True when the value is blocked.
	@within Sandbox
]=]
function PublicMethods:InBlacklist(value: any, errLevel: number?, restrictLevel: number?): boolean
	local priv = Private[self]

	if errLevel and errLevel > 0 then errLevel += 1 end
	if restrictLevel and restrictLevel > 0 then restrictLevel += 1 end

	local real       = priv._poisonMap.Real[value] or value
	local blacklist  = priv._blacklist
	local isWhitelist = priv._filterMode == FilterModeEnum.Whitelist

	if restrictLevel then
		local entry = priv._restrictedValues[real]
		if entry then
			if entry.Terminate then
				self:Terminate(entry.Message or true)
			end
			error(entry.Message or "Access restricted", restrictLevel)
		end
	end

	local primitive = type(real)
	local primId    = PRIMITIVE_IDS[primitive]

	if primId then
		local bl = blacklist[primId]
		if bl == nil then
			bl = blacklist[primitive]
		end
		if isWhitelist then
			if bl == false then return false end
			if bl == BLACKLIST_EXCEPTION then return false end
			if errLevel then error("Attempt to access non-whitelisted primitive", errLevel) end
			return true
		else
			if not bl or bl == BLACKLIST_EXCEPTION then return false end
			if errLevel then error("Attempt to access blacklisted primitive", errLevel) end
			return true
		end
	end

	local function checkEntry(entry: any): boolean?
		if entry == nil then return nil end
		if entry == BLACKLIST_EXCEPTION then return false end
		if isWhitelist then
			if entry == false then return false end
			if errLevel then error("Attempt to access non-whitelisted value", errLevel) end
			return true
		else
			if entry == true then
				if errLevel then error("Attempt to access blacklisted value", errLevel) end
				return true
			end
		end
		return nil
	end

	-- Value-level
	do
		local entry = blacklist[real]
		if entry == nil then
			entry = blacklist[value]
		end
		local r = checkEntry(entry)
		if r ~= nil then return r end
	end

	-- typeof-level
	local typeName = typeof(real)
	do
		local r = checkEntry(blacklist[typeName])
		if r ~= nil then return r end
	end

	-- Instance-specific
	if typeName == "Instance" then
		local inst = real :: Instance

		do
			local r = checkEntry(priv._classBlacklist[inst.ClassName])
			if r ~= nil then return r end
		end

		for className, isBlacklisted in pairs(priv._classTypeBlacklist) do
			if inst:IsA(className) then
				local r = checkEntry(isBlacklisted)
				if r ~= nil then return r end
			end
		end

		for rootInst, isBlacklisted in pairs(priv._rootBlacklist) do
			if inst == rootInst or inst:IsDescendantOf(rootInst) then
				local r = checkEntry(isBlacklisted)
				if r ~= nil then return r end
			end
		end
	end

	if isWhitelist then
		if errLevel then error("Attempt to access non-whitelisted value", errLevel) end
		return true
	end

	return false
end

-- FilterValue
--[=[
	Runs a value through the sandbox filter and returns the value to use. It returns the value, its redirection, or `nil` when the value is blocked.

	```lua
	local secret = { token = "abc" }
	local Sandbox = LewaBox.New()
	Sandbox:Blacklist(secret)

	print(Sandbox:FilterValue(secret)) -- nil
	```

	@param value any -- Value to filter.
	@param errLevel number? -- Error level for a blocked value.
	@param restrictLevel number? -- Error level for restricted values.
	@return any -- The filtered value, its redirection, or `nil`.
	@within Sandbox
]=]
function PublicMethods:FilterValue(value: any, errLevel: number?, restrictLevel: number?): any
	if errLevel and errLevel > 0 then errLevel += 1 end
	if restrictLevel and restrictLevel > 0 then restrictLevel += 1 end

	local priv = Private[self]

	if not self:InBlacklist(value, errLevel, restrictLevel) then
		local redir = self:GetRedirected(value)
		if redir then
			local cb = redir.Callback
			if cb then
				if cb ~= value then
					if redir.SafeMode then
						local exported = self:Export(self:Poison(cb))
						return self:Poison(exported(value))
					end
					return self:Poison(cb(self, value))
				end
				return cb
			end
			return redir.Value
		end
		return value
	end
	return nil
end

-- Restrictions
--[=[
	Blocks access to one value. When sandbox code touches the value, the sandbox raises an error with `errMsg`. If `terminate` is `true`, the sandbox also calls `Terminate(errMsg or true)`. Primitive values are ignored; use a global name filter or primitive filter for those.

	```lua
	local secret = { token = "abc" }
	local Sandbox = LewaBox.New()
	Sandbox:Restrict(secret, "secret data is blocked")
	Sandbox:SetGlobal("secret", secret)

	local ok, err = Sandbox:PcallString("return secret.token")
	print(ok, err) -- false secret data is blocked
	```

	@param value any -- Non-primitive value to restrict.
	@param errMsg string? -- Error message raised on access.
	@param terminate boolean? -- Terminate the sandbox on access when `true`.
	@within Sandbox
]=]
function PublicMethods:Restrict(value: any, errMsg: string?, terminate: boolean?): ()
	local priv = Private[self]
	local prim = type(value)
	if PRIMITIVE_IDS[prim] then return end
	local real = _realOf(priv._poisonMap, value)
	priv._restrictedValues[real] = {
		Message   = errMsg,
		Terminate = terminate,
	}
end

--[=[
	Blocks access to a value and every value inside its tables. It does not walk Instance descendants; use `BlacklistTree` for an Instance tree.

	```lua
	local data = { api = { token = "abc" } }
	local Sandbox = LewaBox.New()
	Sandbox:RestrictTree(data, "data is blocked")
	```

	@param object any -- Value to restrict.
	@param errMsg string? -- Error message raised on access.
	@param terminate boolean? -- Terminate the sandbox on access when `true`.
	@within Sandbox
]=]
function PublicMethods:RestrictTree(object: any, errMsg: string?, terminate: boolean?): ()
	local priv = Private[self]
	local queue = { object }
	local visited: { [any]: boolean } = setmetatable({}, WEAK_KEYS :: any)
	while queue[1] do
		local val = table.remove(queue, 1) :: any
		if not visited[val] then
			visited[val] = true
			self:Restrict(val, errMsg, terminate)
			if type(val) == "table" then
				for _, child in pairs(val) do
					table.insert(queue, child)
				end
			end
		end
	end
end

--[=[
	Removes one value from results returned by sandbox-proxied functions. The slot becomes `nil` instead of raising an error.

	```lua
	local hidden = { label = "hidden" }
	local Sandbox = LewaBox.New()
	Sandbox:RestrictReturn(hidden)

	local provider = Sandbox:Import(function()
		return hidden, "visible"
	end)

	Sandbox:SetGlobal("provider", provider)
	local ok, first, second = Sandbox:PcallString("return provider()")
	print(ok, first, second) -- true nil visible
	```

	@param value any -- Value to remove from return lists.
	@within Sandbox
]=]
function PublicMethods:RestrictReturn(value: any): ()
	local priv = Private[self]
	local real = _realOf(priv._poisonMap, value)
	priv._restrictedReturns[real] = true
end

--[=[
	Blocks strings that match a Lua pattern when a proxied function returns them. Call it again to add more patterns. Pass `nil` for `pattern` to clear every pattern.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:RestrictPattern("token=.*", "token strings are blocked")

	local provider = Sandbox:Import(function()
		return "token=abc123"
	end)

	Sandbox:SetGlobal("provider", provider)
	local ok, err = Sandbox:PcallString("return provider()")
	print(ok, err) -- false token strings are blocked

	Sandbox:RestrictPattern(nil) -- clear patterns
	```

	@param pattern string? -- Lua pattern to block. Pass `nil` to clear all patterns.
	@param errMsg string? -- Error message raised when a returned string matches.
	@within Sandbox
]=]
function PublicMethods:RestrictPattern(pattern: string?, errMsg: string?): ()
	local priv = Private[self]
	if pattern == nil then
		_clear(priv._restrictedPatterns)
		return
	end
	priv._restrictedPatterns[pattern] = errMsg or 'LewaBox: restricted pattern matched'
end

--[=[
	Sets a memory growth limit in bytes. LewaBox takes a baseline when you set the limit and checks Lua heap growth during limit ticks. Pass `nil` to remove the limit. `gcinfo()` measures the whole Lua heap, so this limit is approximate.

	```lua
	local Sandbox = LewaBox.New({
		timeoutSeconds = 1,
		memoryLimitBytes = 1024 * 1024,
	})

	print(Sandbox:GetStats().IsTerminated) -- false
	Sandbox:SetMemoryLimit(nil) -- remove the limit
	```

	@param bytes number? -- Allowed heap growth in bytes, or `nil` to remove the limit.
	@within Sandbox
]=]
function PublicMethods:SetMemoryLimit(bytes: number?): ()
	local priv = Private[self]
	priv._memoryLimitBytes = bytes
	priv._memoryBaseline = if type(bytes) == 'number' then gcinfo() * 1024 else nil
	priv._memoryCheckCounter = 0
end

--[=[
	Sets the number of limit checks a run can use before it stops. LewaBox inserts limit checks at loop starts and function bodies, so this value is not a raw Luau instruction count. Pass `nil` to remove the limit. When the limit passes, the sandbox terminates with `Instruction limit exceeded`.

	```lua
	local Sandbox = LewaBox.New({ instructionLimit = 1000 })

	local ok, err = Sandbox:PcallString([[
		local total = 0
		for i = 1, 100000 do
			total += i
		end
		return total
	]])

	print(ok, err) -- false Instruction limit exceeded
	Sandbox:SetInstructionLimit(nil)
	```

	@param count number? -- Limit check count, or `nil` to remove the limit.
	@within Sandbox
]=]
function PublicMethods:SetInstructionLimit(count: number?): ()
	local priv = Private[self]
	priv._instructionLimit = count
end

-- Redirections
--[=[
	Replaces one value with another value when it passes through the sandbox filter.

	```lua
	local Sandbox = LewaBox.New()
	local provider = Sandbox:Import(function()
		return "old"
	end)

	Sandbox:SetGlobal("provider", provider)
	Sandbox:Redirect(provider, Sandbox:Import(function()
		return "new"
	end))

	local ok, result = Sandbox:PcallString("return provider()")
	print(ok, result) -- true new
	Sandbox:RemoveRedirect(provider)
	```

	@param valueA any -- Value to replace.
	@param valueB any -- Replacement value.
	@within Sandbox
]=]
function PublicMethods:Redirect(valueA: any, valueB: any): ()
	local priv = Private[self]
	local real = _realOf(priv._poisonMap, valueA)
	priv._redirections[real] = { Value = valueB }
	if priv._installingDefaults then
		priv._defaultRedirectionKeys[real] = true
	end
end

--[=[
	Replaces one value with the result of a callback. The callback gets the sandbox and the value on each use.

	```lua
	local Sandbox = LewaBox.New()
	local provider = Sandbox:Import(function()
		return "old"
	end)

	Sandbox:SetGlobal("provider", provider)
	Sandbox:RedirectHandle(provider, function(sandbox, value)
		return sandbox:Import(function()
			return "handled"
		end)
	end)
	```

	@param valueA any -- Value to replace.
	@param callback (sandbox: Sandbox, value: any) -> any -- Function that returns the replacement value.
	@within Sandbox
]=]
function PublicMethods:RedirectHandle(valueA: any, callback: (sandbox: Sandbox, value: any) -> any): ()
	local priv = Private[self]
	local real = _realOf(priv._poisonMap, valueA)
	priv._redirections[real] = { Callback = callback }
end

--[=[
	Removes the redirection for one value. The value passes through unchanged again.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:Redirect(a, b)
	Sandbox:RemoveRedirect(a)
	```

	@param valueA any -- Value whose redirection to remove.
	@within Sandbox
]=]
function PublicMethods:RemoveRedirect(valueA: any): ()
	local priv = Private[self]
	local real = _realOf(priv._poisonMap, valueA)
	priv._redirections[real] = nil
	priv._redirections[valueA] = nil
end

--[=[
	Returns the redirection entry for a value, or `nil` when the value has no redirection.

	@param value any -- Value to check.
	@return Types.RedirectionEntry? -- The redirection entry, or `nil`.
	@within Sandbox
]=]
function PublicMethods:GetRedirected(value: any): Types.RedirectionEntry?
	local priv = Private[self]
	local real = priv._poisonMap.Real[value]
	return priv._redirections[value] or (real and priv._redirections[real]) or nil
end

function PublicMethods:__redirectScript(newScript: Instance): ()
	self:Redirect(script, newScript)
end

--[=[
	Sets the script instance that sandboxed code sees as `script`. For a `BaseScript`, LewaBox also watches the `Disabled` property: a disabled script terminates the sandbox, and an enabled script calls `Unterminate()`. Pass `nil` to clear the setting.

	```lua
	local scriptObject = Instance.new("Script")
	local Sandbox = LewaBox.New()

	Sandbox:SetScript(scriptObject)
	Sandbox:SetScript(nil) -- clear the script
	```

	@param newScript Instance? -- Script instance to emulate, or `nil` to clear it.
	@within Sandbox
]=]
function PublicMethods:SetScript(newScript: Instance?): ()
	local priv = Private[self]

	if priv._emulationEvents then
		for _, conn in ipairs(priv._emulationEvents) do
			conn:Disconnect()
		end
		priv._emulationEvents = nil
	end

	priv._emulatedScript = newScript
	if newScript then
		self:__redirectScript(newScript)

		if newScript:IsA("BaseScript") then
			local baseScript = newScript :: BaseScript
			local wasDisabled = baseScript.Disabled

			if wasDisabled and not self.Terminated then
				self:Terminate("Script was disabled")
			end

			priv._emulationEvents = {
				baseScript:GetPropertyChangedSignal("Disabled"):Connect(function()
					local disabled = baseScript.Disabled
					if disabled ~= wasDisabled then
						if disabled then
							self:Terminate("Script was disabled")
						else
							self:Unterminate()
						end
					end
					wasDisabled = disabled
				end)
			}
		end
	end
end

-- RedirectorDefaults
--[=[
	Installs the default redirections once. The constructor calls this unless you pass `noRedirectorDefaults = true`. Defaults wrap `wait`, `delay`, `coroutine.resume`, `pairs`, `ipairs`, `type`, `typeof`, and `require`, and add instance creation tracking.

	```lua
	local Sandbox = LewaBox.New({ noRedirectorDefaults = true })
	Sandbox:RedirectorDefaults()
	```
	@within Sandbox
]=]
function PublicMethods:RedirectorDefaults(): ()
	local priv = Private[self]
	if priv._defaultsRedirected then return end
	priv._installingDefaults = true

	local iwait = self:Import(function(waitTime: number?): number
		local thread = coroutine.running()
		delay(waitTime or 0, function(elapsed: number)
			if not self.Terminated then
				coroutine.resume(thread, elapsed)
			end
		end)
		return coroutine.yield()
	end)

	local idelay = self:Import(function(waitTime: number, callback: (...any) -> ...any): ()
		delay(waitTime, function(...: any)
			if not self.Terminated then
				callback(...)
			end
		end)
	end)

	local iresume = self:Import(function(...: any): (boolean, ...any)
		if not self.Terminated then
			return coroutine.resume(...)
		end
		return false, "Sandbox terminated"
	end)

	self:Redirect(coroutine.resume, iresume)
	self:Redirect(delay, idelay)
	self:Redirect(wait, iwait)
	self:Redirect(ipairs, self:Import(ipairs))
	self:Redirect(pairs, self:Import(pairs))
	self:Redirect(type, self:Import(type))
	self:Redirect(typeof, self:Import(typeof))

	local requireMode = priv._requireMode
	local modules     = priv._modules
	local itype       = self:Import(type)

	local irequire = self:Import(function(target: any): any
		local mode = priv._requireMode

		if mode == RequireModeEnum.Disable then
			error("require is disabled in this sandbox", 2)
		end

		if modules[target] then
			return self:Import(modules[target])
		end

		if mode == RequireModeEnum.Roblox then
			if itype(target) == "number" then
				if not priv._assetRequires then
					error("Attempted to require an asset ID but asset requires are disabled", 2)
				end
			end
			local ok, result = pcall(require, target)
			if not ok then error(result, 2) end
			return result
		elseif mode == RequireModeEnum.Vanilla then
			if itype(target) ~= "string" then
				error(string.format(
					"bad argument #1 to 'require' (string expected, got %s)",
					itype(target)
					), 2)
			end
			error(string.format(
				"module '%s' not found:\n\tno file '.\\%s.lua'",
				tostring(target), tostring(target)
				), 2)
		elseif mode == RequireModeEnum.Custom then
			local hook = priv._requireHook
			if hook then
				local ok2, res = pcall(hook, target)
				if not ok2 then error(res, 2) end
				return res
			end
		end

		return nil
	end)

	self:Redirect(require, irequire)
	self:Redirect(priv.BaseEnvironment.subenv, priv.BaseEnvironment.env)
	
	-- Instance creation tracking
	if priv._trackInstances then
		local realInstanceNew = Instance.new
		local realInstanceFromExisting = Instance.fromExisting

		local iInstanceNew = self:Import(function(className: string, parent: Instance?): Instance
			local inst = realInstanceNew(className, parent)
			priv._createdInstances[inst] = true
			return inst
		end)

		local iInstanceFromExisting = self:Import(function(original: Instance, parent: Instance?): Instance
			local realOriginal = priv._poisonMap.Real[original] or original
			local realParent = parent and (priv._poisonMap.Real[parent] or parent) or nil
			local inst = realInstanceFromExisting(realOriginal, realParent)
			priv._createdInstances[inst] = true
			return inst
		end)

		-- Also intercept :Clone() at the method level via __index hook on all instances
		-- by wrapping the returned Clone function when accessed
		local originalCloneTracker = function(inst: Instance): Instance
			local clone = inst:Clone()
			if clone then
				priv._createdInstances[clone] = true
			end
			return clone
		end

		self:Redirect(Instance.new, iInstanceNew)
		self:Redirect(Instance.fromExisting, iInstanceFromExisting)
		self:Redirect(Instance.new, iInstanceNew) -- ensure both paths covered

		-- Store the clone tracker so __index can use it
		priv._cloneTracker = originalCloneTracker
	end

	priv._defaultsRedirected = true
	priv._installingDefaults = false
end

-- Modules / Require
--[=[
	Sets how `require` behaves inside the sandbox: `Disable`, `Vanilla`, `Roblox`, or `Custom`.

	```lua
	local Enums = LewaBox.Enums
	local Sandbox = LewaBox.New()

	Sandbox:SetRequireMode(Enums.RequireMode.Disable)
	local ok, err = Sandbox:PcallString("return require('anything')")
	print(ok, err) -- false ...require is disabled in this sandbox
	```

	@param mode Types.RequireMode -- New require mode from `LewaBox.Enums.RequireMode`.
	@within Sandbox
]=]
function PublicMethods:SetRequireMode(mode: Types.RequireMode): ()
	local priv = Private[self]
	priv._requireMode = mode
end

--[=[
	Returns the active require mode.

	@return Types.RequireMode -- The active `Enums.RequireMode` value.
	@within Sandbox
]=]
function PublicMethods:GetRequireMode(): Types.RequireMode
	local priv = Private[self]
	return priv._requireMode
end

--[=[
	Sets a custom require hook and switches the sandbox to `Custom` require mode. The hook gets the target passed to `require` and returns the module value, or raises an error.

	```lua
	local Sandbox = LewaBox.New()

	Sandbox:SetRequireHook(function(target)
		if target == "mathx" then
			return { double = function(value) return value * 2 end }
		end
		error("module not found: " .. tostring(target))
	end)

	local ok, result = Sandbox:PcallString([[
		local mathx = require("mathx")
		return mathx.double(21)
	]])
	print(ok, result) -- true 42
	```

	@param fn Types.RequireHook -- Function with the form `(target) -> any`.
	@within Sandbox
]=]
function PublicMethods:SetRequireHook(fn: Types.RequireHook): ()
	local priv = Private[self]
	priv._requireHook = fn
	priv._requireMode = RequireModeEnum.Custom
end

--[=[
	Adds a module to the sandbox module list. The sandbox imports the value and stores it under `key`. Module list entries resolve before the active require mode runs.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:AddModule("config", { version = 2 })

	print(Sandbox:GetModule("config").version) -- 2

	local ok, version = Sandbox:PcallString([[
		local config = require("config")
		return config.version
	]])
	print(ok, version) -- true 2
	```

	@param key any -- Key that `require` receives.
	@param value any -- Module value to store.
	@within Sandbox
]=]
function PublicMethods:AddModule(key: any, value: any): ()
	local priv = Private[self]
	priv._modules[key] = self:Import(value)
end

--[=[
	Removes one module from the sandbox module list.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:AddModule("config", { version = 2 })
	Sandbox:RemoveModule("config")
	print(Sandbox:GetModule("config")) -- nil
	```

	@param key any -- Key to remove.
	@within Sandbox
]=]
function PublicMethods:RemoveModule(key: any): ()
	local priv = Private[self]
	priv._modules[key] = nil
end

--[=[
	Returns a module from the sandbox module list, or `nil` when the key is absent.

	@param key any -- Key to look up.
	@return any -- The stored module, or `nil`.
	@within Sandbox
]=]
function PublicMethods:GetModule(key: any): any
	local priv = Private[self]
	return priv._modules[key]
end

--[=[
	Returns all keys in the sandbox module list.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:AddModule("config", { version = 2 })
	print(Sandbox:ListModules()[1]) -- config
	```

	@return { any } -- Array of module keys.
	@within Sandbox
]=]
function PublicMethods:ListModules(): { any }
	local priv = Private[self]
	local keys: { any } = {}
	for k in pairs(priv._modules) do
		_insert(keys, k)
	end
	return keys
end

--[=[
	Allows `require` calls with number asset IDs in `Roblox` require mode.

	```lua
	local Sandbox = LewaBox.New({
		requireMode = LewaBox.Enums.RequireMode.Roblox,
	})

	Sandbox:AllowAssetRequires()
	```
	@within Sandbox
]=]
function PublicMethods:AllowAssetRequires(): ()
	local priv = Private[self]
	priv._assetRequires = true
end

--[=[
	Blocks `require` calls with number asset IDs in `Roblox` require mode. This is the default.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:AllowAssetRequires()
	Sandbox:RestrictAssetRequires()
	```
	@within Sandbox
]=]
function PublicMethods:RestrictAssetRequires(): ()
	local priv = Private[self]
	priv._assetRequires = false
end

-- Restrict-match
--[=[
	Adds a source pattern check. LewaBox tests each check against the raw source text before the code compiles. A match blocks the run with the entry message.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:AddRestrictMatch({ k = "getfenv", err = "getfenv is not allowed" })

	local ok, err = Sandbox:PcallString("return getfenv()")
	print(ok, err) -- false getfenv is not allowed
	```

	@param entry Types.RestrictMatchEntry -- Entry with `k` (Lua pattern) and `err` (error message).
	@within Sandbox
]=]
function PublicMethods:AddRestrictMatch(entry: Types.RestrictMatchEntry): ()
	local priv = Private[self]
	_insert(priv._restrictMatch, entry)
end

--[=[
	Removes one source pattern check by its pattern text.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:RemoveRestrictMatch("getfenv")
	```

	@param pattern string -- Pattern text passed to `AddRestrictMatch`.
	@within Sandbox
]=]
function PublicMethods:RemoveRestrictMatch(pattern: string): ()
	local priv = Private[self]
	local list = priv._restrictMatch :: { Types.RestrictMatchEntry }
	for i, entry in ipairs(list) do
		if entry.k == pattern then
			_remove(list, i)
			return
		end
	end
end

--[=[
	Removes every source pattern check.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:ClearRestrictMatch()
	```
	@within Sandbox
]=]
function PublicMethods:ClearRestrictMatch(): ()
	local priv = Private[self]
	_clear(priv._restrictMatch)
end

--function PublicMethods:Poison(value: any, errLevel: number?, restrictLevel: number?): any
--	local priv = Private[self]
--	local poisonMap = priv._poisonMap
--	local poisoned  = poisonMap.Poisoned

--	value = self:FilterValue(value, errLevel, restrictLevel)
--	if value == nil then return nil end

--	local existing = poisoned[value]
--	if existing then
--		return self:FilterValue(existing, errLevel, restrictLevel)
--	end

--	local tracked  = priv._tracked
--	local typeName = typeof(value)
--	local primType = type(value)

--	local byTypeOf   = tracked.ByTypeOf :: { [string]: { any } }
--	local byPrimitive = tracked.ByPrimitive :: { [string]: { any } }

--	local typeList  = byTypeOf[typeName]
--	if not typeList then
--		typeList = {}
--		byTypeOf[typeName] = typeList
--	end
--	_insert(typeList, value)

--	local primList  = byPrimitive[primType]
--	if not primList then
--		primList = {}
--		byPrimitive[primType] = primList
--	end
--	_insert(primList, value)

--	-- Instance tracking: creation - get the REAL instance
--	if priv._trackInstances and typeName == "Instance" then
--		local realInstanceForTracking = poisonMap.Real[value] or value
--		priv._createdInstances[realInstanceForTracking] = true
--	end

--	-- Connection tracking: if it's a RBXScriptConnection
--	if priv._trackConnections and typeName == "RBXScriptConnection" then
--		priv._trackedConnections[value] = true
--	end

--	-- Profiling: call count
--	if primType == "function" and priv._profilingEnabled then
--		priv._callCount += 1
--	end

--	local real     = poisonMap.Real
--	local poisonMT = priv._poisonMetatable

--	if primType == "table" then
--		local proxy: { [any]: any } = {}
--		real[value] = value
--		real[proxy] = value
--		poisoned[value] = proxy
--		poisoned[proxy] = proxy
--		Reflector.registerProxy(proxy)
--		local mt = Reflector.from(value, poisonMT, self)
--		return self:FilterValue(setmetatable(proxy, mt), errLevel, restrictLevel)

--	elseif primType == "userdata" then
--		local proxy = newproxy(true)
--		real[value] = value
--		real[proxy] = value
--		poisoned[value] = proxy
--		poisoned[proxy] = proxy
--		Reflector.registerProxy(proxy)
--		local mt      = Reflector.from(value, poisonMT, self :: any)
--		local proxyMT = getmetatable(proxy) :: { [string]: any }
--		for k, v in pairs(mt) do
--			proxyMT[k] = v
--		end
--		return self:FilterValue(proxy, errLevel, restrictLevel)

--	elseif primType == "function" then
--		local proxy = function(...: any): ...any
--			self:CheckTermination()

--			if priv._instructionLimit then
--				priv._callCount += 1
--				if priv._callCount > priv._instructionLimit then
--					self:Terminate("Instruction limit exceeded")
--				end
--			end

--			local args = _pack(...)
--			local resultValues = _pack(value(_unpack(args, 1, args.n)))
--			local resultLen = resultValues.n
--			self:CheckTermination()

--			priv._activity:Track("Call", value, args, resultValues)

--			for i = 1, resultLen do
--				local r = resultValues[i]
--				if r ~= nil then
--					local realR = real[r] or r
--					if priv._restrictedReturns[realR] then
--						resultValues[i] = nil
--						continue
--					end
--					if type(r) == "string" then
--						for pat, msg in pairs(priv._restrictedPatterns) do
--							if string.find(r, pat) then
--								error(msg, 2)
--							end
--						end
--					end
--					resultValues[i] = self:Poison(r)
--				end
--			end

--			self:CheckTermination()
--			return _unpack(resultValues, 1, resultLen)
--		end

--		real[value] = value
--		real[proxy] = value
--		poisoned[value] = proxy
--		poisoned[proxy] = proxy
--		Reflector.registerProxy(proxy)
--		return self:FilterValue(proxy, errLevel, restrictLevel)
--	end

--	return value
--end

--[=[
	Returns a proxy for a table, userdata, or function. Each read, write, call, or metamethod on the proxy checks termination and filters again. Primitive values pass through unchanged. A blocked value returns `nil`, unless `errLevel` is greater than `0`, which raises an error.

	```lua
	local data = { count = 1 }
	local Sandbox = LewaBox.New()
	local proxy = Sandbox:Poison(data)

	print(proxy.count) -- 1
	proxy.count = 2
	print(data.count) -- 2
	```

	@param value any -- Value to wrap in a proxy.
	@param errLevel number? -- Error level for blocked values.
	@param restrictLevel number? -- Error level for restricted values.
	@return any -- The proxied value, or a primitive value unchanged.
	@within Sandbox
]=]
function PublicMethods:Poison(value: any, errLevel: number?, restrictLevel: number?): any
	local priv = Private[self]
	local poisonMap = priv._poisonMap
	local poisoned  = poisonMap.Poisoned

	value = self:FilterValue(value, errLevel, restrictLevel)
	if value == nil then return nil end

	local existing = poisoned[value]
	if existing then
		return self:FilterValue(existing, errLevel, restrictLevel)
	end

	local tracked  = priv._tracked
	local typeName = typeof(value)
	local primType = type(value)

	local byTypeOf   = tracked.ByTypeOf :: { [string]: { any } }
	local byPrimitive = tracked.ByPrimitive :: { [string]: { any } }

	local typeList  = byTypeOf[typeName] --THATS HERE
	if not typeList then
		typeList = {}
		byTypeOf[typeName] = typeList
	end
	_insert(typeList, value)

	local primList  = byPrimitive[primType]
	if not primList then
		primList = {}
		byPrimitive[primType] = primList
	end
	_insert(primList, value)

	-- Instance tracking: creation - get the REAL instance
	if priv._trackInstances and typeName == "Instance" then
		local realInstanceForTracking = poisonMap.Real[value] or value
		priv._accessedInstances[realInstanceForTracking] = true
	end

	-- Connection tracking: if it's a RBXScriptConnection
	if priv._trackConnections and typeName == "RBXScriptConnection" then
		priv._trackedConnections[value] = true
	end

	-- Profiling: call count
	if primType == "function" and priv._profilingEnabled then
		priv._callCount += 1
	end

	local real     = poisonMap.Real
	local poisonMT = priv._poisonMetatable

	if primType == "table" then
		local proxy: { [any]: any } = {}
		real[value] = value
		real[proxy] = value
		poisoned[value] = proxy
		poisoned[proxy] = proxy
		Reflector.registerProxy(proxy)
		local mt = Reflector.from(value, poisonMT, self)
		return self:FilterValue(setmetatable(proxy, mt), errLevel, restrictLevel)

	elseif primType == "userdata" then
		local proxy = newproxy(true)
		real[value] = value
		real[proxy] = value
		poisoned[value] = proxy
		poisoned[proxy] = proxy
		Reflector.registerProxy(proxy)
		local mt      = Reflector.from(value, poisonMT, self :: any)
		local proxyMT = getmetatable(proxy) :: { [string]: any }
		for k, v in pairs(mt) do
			proxyMT[k] = v
		end
		return self:FilterValue(proxy, errLevel, restrictLevel)

	elseif primType == "function" then
		local proxy = function(...: any): ...any
			self:CheckTermination()

			limitTick(self, priv)

			local args = _pack(...)
			if value ~= tostring then
			for i = 1, args.n do
				local arg = args[i]
				if arg ~= nil then
					local r = real[arg]
					if r ~= nil then
						args[i] = r
					end
				end
			end
			end

			local resultValues = _pack(value(_unpack(args, 1, args.n)))
			local resultLen = resultValues.n
			self:CheckTermination()

			if priv._activityEnabled then priv._activity:Track('Call', value, args, resultValues) end

			for i = 1, resultLen do
				local r = resultValues[i]
				if r ~= nil then
					local realR = real[r] or r
					if priv._restrictedReturns[realR] then
						resultValues[i] = nil
						continue
					end
					if type(r) == "string" then
						for pat, msg in pairs(priv._restrictedPatterns) do
							if string.find(r, pat) then
								error(msg, 2)
							end
						end
					end
					if priv._trackInstances and typeof(r) == "Instance" then
						local fnName = debug.info(value, "n")
						if fnName == "Clone" then
							priv._createdInstances[r] = true
						end
					end
					resultValues[i] = self:Poison(r)
				end
			end

			self:CheckTermination()
			return _unpack(resultValues, 1, resultLen)
		end

		-- THESE LINES WERE MISSING:
		real[value] = value
		real[proxy] = value
		poisoned[value] = proxy
		poisoned[proxy] = proxy
		Reflector.registerProxy(proxy)
		return self:FilterValue(proxy, errLevel, restrictLevel)
	end

	return value
end

-- Import
--[=[
	Prepares a host value for sandbox code. Tables, functions, and userdata become proxies. The sandbox caches imported values, so the same host value maps to the same sandbox value.

	```lua
	local Sandbox = LewaBox.New()
	local helper = Sandbox:Import({
		double = function(value)
			return value * 2
		end,
	})

	Sandbox:SetGlobal("helper", helper)
	local ok, result = Sandbox:PcallString("return helper.double(21)")
	print(ok, result) -- true 42
	```

	@param object any -- Host value to import.
	@return any -- Sandbox value to give to sandbox code.
	@within Sandbox
]=]
function PublicMethods:Import(object: any): any
	local priv = Private[self]
	local poisonMap = priv._poisonMap
	local real_map  = poisonMap.Real
	local imported  = priv._imported

	local realObj = real_map[object]
	if realObj ~= nil then object = realObj end

	local cached = imported[object]
	if cached == DO_NOT_IMPORT_OR_EXPORT then return object end
	if cached then return self:Poison(cached) end

	local primType = type(object)

	if primType == "function" then
		local fenv = getfenv(object)
		if fenv == priv.BaseEnvironment.env then
			imported[object] = object
			return object
		end

		local importFn: (...any) -> ...any
		importFn = function(...: any): ...any
			self:CheckTermination()

			local args = _pack(...)
			for i = 1, args.n do
				local arg = args[i]
				if arg ~= nil then
					local r = real_map[arg]
					if r ~= nil then
						args[i] = self:Export(r) or r
					end
				end
			end

			local results = _pack(object(_unpack(args, 1, args.n)))

			for i = 1, results.n do
				local res = results[i]
				if res ~= nil then
					results[i] = self:Poison(self:Import(res) or res)
				end
			end

			return _unpack(results, 1, results.n)
		end

		local poisoned = self:Poison(priv.BaseEnvironment:Apply(importFn))

		real_map[importFn] = realObj ~= nil and realObj or object
		if poisoned then
			real_map[poisoned] = real_map[importFn]
			imported[importFn]  = importFn
			imported[object]    = importFn
			imported[real_map[importFn]] = importFn
			imported[poisoned]  = importFn
		end

		return poisoned

	elseif primType == "table" or primType == "userdata" then
		local poisoned = self:Poison(object)
		local realRef  = realObj ~= nil and realObj or object

		real_map[object]  = realRef
		if poisoned then
			real_map[poisoned]  = realRef
			imported[object]    = object
			imported[realRef]   = object
			imported[poisoned]  = object
		end

		return poisoned
	end

	return object
end

-- Export
--[=[
	Turns a sandbox function into a wrapper that host code can call. The wrapper checks termination, poisons arguments, and exports results. For values that are not functions, `Export` returns `nil`.

	```lua
	local Sandbox = LewaBox.New()
	local adder = Sandbox:ExecuteString([[
		return function(a, b)
			return a + b
		end
	]])

	local hostAdder = Sandbox:Export(adder)
	print(hostAdder(2, 3)) -- 5
	```

	@param object any -- Sandbox function to wrap for host use.
	@return any -- Host-callable function, or `nil`.
	@within Sandbox
]=]
function PublicMethods:Export(object: any): any
	local priv = Private[self]
	local poisonMap = priv._poisonMap
	local real_map  = poisonMap.Real
	local exported  = priv._exported

	local realObj = real_map[object]
	if realObj ~= nil then object = realObj end

	local cached = exported[object]
	if cached == DO_NOT_IMPORT_OR_EXPORT then return object end
	if cached then return cached end

	local primType = type(object)

	if primType == "function" then
		local fenv = getfenv(object)
		if fenv == priv.BaseEnvironment.env then
			exported[object] = object
			return object
		end

		local exportFn: (...any) -> ...any
		exportFn = function(...: any): ...any
			self:CheckTermination()

			local args = _pack(...)
			for i = 1, args.n do
				local arg = args[i]
				if arg ~= nil then
					args[i] = self:Poison(self:Import(arg) or arg)
				end
			end

			local results = _pack(object(_unpack(args, 1, args.n)))

			for i = 1, results.n do
				local res = results[i]
				if res ~= nil then
					local r = real_map[res]
					if r ~= nil then
						results[i] = self:Export(r) or r
					end
				end
			end

			return _unpack(results, 1, results.n)
		end

		priv.BaseEnvironment:Apply(exportFn)
		exported[object] = exportFn

		return exportFn
	end

	return nil
end

--[=[
	Returns the real value behind a proxy, or `nil` when the value is not a proxy.

	```lua
	local data = { count = 1 }
	local Sandbox = LewaBox.New()
	local proxy = Sandbox:Poison(data)

	print(Sandbox:GetRealOf(proxy) == data) -- true
	```

	@param value any -- Value to unwrap.
	@return any -- The real value, or `nil`.
	@within Sandbox
]=]
function PublicMethods:GetRealOf(value: any): any
	local priv = Private[self]
	return priv._poisonMap.Real[value]
end

-- Lifecycle
--[=[
	Stops the sandbox and sets the termination reason. `Terminated` becomes the reason, or `true` when no reason is given, and `IsTerminated` becomes `true`. Terminate also disables emulated scripts, disconnects tracked connections, cleans up instances when tracking is on, and fires `OnTerminate`.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox.OnTerminate:Connect(function(reason)
		print("terminated:", reason)
	end)

	Sandbox:Terminate("stop now")
	print(Sandbox.IsTerminated) -- true
	print(Sandbox.Terminated) -- stop now
	```

	@param reason (string | boolean)? -- Termination reason. Defaults to `true`.
	@within Sandbox
]=]
function PublicMethods:Terminate(reason: (string | boolean)?): ()
	local priv = Private[self]
	if self.Terminated then return end

	self.Terminated   = reason or true
	self.IsTerminated = true

	local emScript = priv._emulatedScript
	if emScript and emScript:IsA("BaseScript") then
		(emScript :: BaseScript).Disabled = true
	end

	local runner     = priv._runner
	local scriptObj  = runner.ScriptObject
	if scriptObj:IsA("BaseScript") then
		(scriptObj :: BaseScript).Disabled = true
	end

	local tracked     = priv._tracked
	local byTypeOf    = tracked.ByTypeOf :: { [string]: { any } }
	local byPrimitive = tracked.ByPrimitive :: { [string]: { any } }

	local connections = byTypeOf["RBXScriptConnection"] :: { RBXScriptConnection }?
	if connections then
		for i, conn in ipairs(connections) do
			pcall(function() conn:Disconnect() end)
			connections[i] = nil :: any
		end
	end

	local threads = byPrimitive["thread"] :: { thread }?
	if threads then
		for _, thread in ipairs(threads) do
			local status = coroutine.status(thread)
			if status == "suspended" then
				pcall(coroutine.close, thread)
			elseif status == "running" then
				task.defer(coroutine.close, thread)
			end
		end
	end

	if priv._trackInstances then
		self:CleanupInstances()
	end
	if priv._trackConnections then
		self:CleanupConnections()
	end

	self.OnTerminate:Fire(reason or true)
end

--[=[
	Clears the terminated state and enables scripts that `Terminate` disabled. Fires `OnUnterminate`.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:Terminate("stop")
	Sandbox:Unterminate()
	print(Sandbox.IsTerminated) -- false
	```
	@within Sandbox
]=]
function PublicMethods:Unterminate(): ()
	local priv = Private[self]
	self.Terminated   = false
	self.IsTerminated = false

	local emScript = priv._emulatedScript
	if emScript and emScript:IsA("BaseScript") then
		(emScript :: BaseScript).Disabled = false
	end

	local runner    = priv._runner
	local scriptObj = runner.ScriptObject
	if scriptObj:IsA("BaseScript") then
		(scriptObj :: BaseScript).Disabled = false
	end

	self.OnUnterminate:Fire()
end

--[=[
	Raises an error when the sandbox is terminated. Loaded code calls this during checks. If the reason is a string, this method raises that string. If the reason is `true`, it yields until the thread closes.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:Terminate("stop")

	local ok, err = pcall(Sandbox.CheckTermination, Sandbox)
	print(ok, err) -- false stop
	```
	@within Sandbox
]=]
function PublicMethods:CheckTermination(): ()
	local reason = self.Terminated
	if not reason then return end

	if reason == true then
		local attempts = 0
		while true do
			local ok = pcall(coroutine.yield)
			attempts += 1
			if not ok or attempts >= 100 then
				error("cannot resume dead coroutine", 0)
			end
		end
	end

	error(reason :: string, 0)
end

-- Profiling
--[=[
	Returns a frozen stats table with counts, timing, memory use, and settings. Enable profiling to collect execution counts and timing.

	```lua
	local Sandbox = LewaBox.New({ tag = "profiled", profilingEnabled = true })
	Sandbox:PcallString("return 1 + 1")
	Sandbox:PcallString("error('bad')")

	local stats = Sandbox:GetStats()
	print(stats.Tag) -- profiled
	print(stats.ExecutionCount >= 1) -- true
	print(stats.ErrorCount) -- 1
	```

	@return Types.SandboxStats -- Frozen table of sandbox stats.
	@within Sandbox
]=]
function PublicMethods:GetStats(): Types.SandboxStats
	local priv = Private[self]
	return _freeze({
		Id              = priv._id,
		Tag             = priv._tag,
		IsTerminated    = self.IsTerminated,
		IsProfiling     = priv._profilingEnabled,
		CallCount       = priv._callCount,
		ExecutionTime   = priv._executionTime,
		ExecutionCount  = priv._executionCount,
		ErrorCount      = priv._errorCount,
		MemoryUsed      = gcinfo(),
		ConnectionCount = #(priv._tracked.ByTypeOf["RBXScriptConnection"] or {}),
		ModuleCount     = #self:ListModules(),
		FilterMode      = priv._filterMode,
		RequireMode     = priv._requireMode,
		HasExecutor     = priv._executor ~= nil,
		UptimeSeconds   = os.clock() - priv._startTime,
	}) :: Types.SandboxStats
end

--[=[
	Returns the recorded call count. `ResetStats()` sets it back to zero.

	@return number -- Recorded call count.
	@within Sandbox
]=]
function PublicMethods:GetCallCount(): number
	local priv = Private[self]
	return priv._callCount
end

--[=[
	Returns the recorded execution time in seconds. Profiling must be on for runs to add to it. `ResetStats()` sets it back to zero.

	@return number -- Recorded execution time in seconds.
	@within Sandbox
]=]
function PublicMethods:GetExecutionTime(): number
	local priv = Private[self]
	return priv._executionTime
end

--[=[
	Resets the call count, execution time, execution count, and error count to zero.

	```lua
	local Sandbox = LewaBox.New({ profilingEnabled = true })
	Sandbox:PcallString("error('bad')")
	Sandbox:ResetStats()
	print(Sandbox:GetStats().ErrorCount) -- 0
	```
	@within Sandbox
]=]
function PublicMethods:ResetStats(): ()
	local priv = Private[self]
	priv._callCount     = 0
	priv._executionTime = 0
	priv._executionCount = 0
	priv._errorCount    = 0
end

--[=[
	Turns profiling collection on. While profiling is on, runs record execution count and execution time.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:EnableProfiling()
	Sandbox:PcallString("return 1 + 1")
	print(Sandbox:GetStats().IsProfiling) -- true
	```
	@within Sandbox
]=]
function PublicMethods:EnableProfiling(): ()
	local priv = Private[self]
	priv._profilingEnabled = true
end

--[=[
	Turns profiling collection off. Existing stats stay until you call `ResetStats()`.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:EnableProfiling()
	Sandbox:DisableProfiling()
	print(Sandbox:GetStats().IsProfiling) -- false
	```
	@within Sandbox
]=]
function PublicMethods:DisableProfiling(): ()
	local priv = Private[self]
	priv._profilingEnabled = false
end

-- Activity
--[=[
	Turns activity tracking on. Activity tracking records actions that happen through LewaBox checks. It is off by default.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:EnableActivityTracking()
	Sandbox:SetGlobal("answer", 42)
	Sandbox:PcallString("return answer")

	print(#Sandbox:GetActivityHistory() > 0) -- true
	```
	@within Sandbox
]=]
function PublicMethods:EnableActivityTracking(): ()
	local priv = Private[self]
	priv._activityEnabled = true
end

--[=[
	Turns activity tracking off. Existing history stays until you call `ResetActivity()`.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:EnableActivityTracking()
	Sandbox:DisableActivityTracking()
	```
	@within Sandbox
]=]
function PublicMethods:DisableActivityTracking(): ()
	local priv = Private[self]
	priv._activityEnabled = false
end

--[=[
	Records a manual activity event when activity tracking is on. Use the recorder names `"Call"`, `"Get"`, `"Set"`, `"GetGlobal"`, or `"SetGlobal"`. The names are case-sensitive.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:EnableActivityTracking()
	Sandbox:ActivityEvent("GetGlobal", "answer", 42)

	local history = Sandbox:GetActivityHistory()
	print(history[1].event, history[1].index, history[1].value) -- getGlobal answer 42
	```

	@param eventType string -- Recorder event name.
	@param ... any -- Event values such as the global name and value.
	@within Sandbox
]=]
function PublicMethods:ActivityEvent(eventType: string, ...: any): ()
	local priv = Private[self]
	if not rawget(priv, "_activityEnabled") then return end
	priv._activity:Track(eventType, ...)
end

--[=[
	Returns the activity history or a text report, depending on the format. `ReportFormat.Data` returns the raw history array. `ReportFormat.H6x` returns a text report. `ReportFormat.Lua` returns a placeholder string and is not implemented yet.

	```lua
	local Enums = LewaBox.Enums
	local Sandbox = LewaBox.New()
	Sandbox:EnableActivityTracking()
	Sandbox:ActivityEvent("SetGlobal", "answer", 42)

	local history = Sandbox:GenerateActivityReport(Enums.ReportFormat.Data)
	print(#history) -- 1

	local report = Sandbox:GenerateActivityReport(Enums.ReportFormat.H6x)
	print(type(report)) -- string
	```

	@param format Types.ReportFormat -- Report format from `LewaBox.Enums.ReportFormat`.
	@return string | { Types.ActivityEntry } -- Text report, or the history array for the `Data` format.
	@within Sandbox
]=]
function PublicMethods:GenerateActivityReport(format: Types.ReportFormat): string | { Types.ActivityEntry }
	local priv = Private[self]
	return priv._activity:GenerateReport(format)
end

--[=[
	Clears the activity history.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:EnableActivityTracking()
	Sandbox:ResetActivity()
	print(#Sandbox:GetActivityHistory()) -- 0
	```
	@within Sandbox
]=]
function PublicMethods:ResetActivity(): ()
	local priv = Private[self]
	priv._activity:Reset()
end

--[=[
	Returns the recorded activity entries. Each entry has an `event` field with one of `"call"`, `"get"`, `"set"`, `"getGlobal"`, or `"setGlobal"`.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:EnableActivityTracking()
	Sandbox:SetGlobal("answer", 42)
	Sandbox:PcallString("return answer")

	for _, entry in ipairs(Sandbox:GetActivityHistory()) do
		print(entry.event)
	end
	```

	@return { Types.ActivityEntry } -- Array of activity entries.
	@within Sandbox
]=]
function PublicMethods:GetActivityHistory(): { Types.ActivityEntry }
	local priv = Private[self]
	return priv._activity:GetHistory()
end

-- Clone / Fork
--[=[
	Returns a new sandbox with the same settings, globals, filters, modules, redirections, restrictions, executor, and hooks. The clone tag ends in `_clone`. Clone does not copy the instruction limit, memory limit, activity history, or stats.

	```lua
	local Sandbox = LewaBox.New({ tag = "base" })
	Sandbox:BlacklistClassName("Part")

	local clone = Sandbox:Clone()
	print(clone:GetTag()) -- base_clone
	```

	@return Sandbox -- The cloned sandbox.
	@within Sandbox
]=]
function PublicMethods:Clone(): Sandbox
	local priv = Private[self]
	local snap = self:SnapshotFilter()
	local restrictMatchCopy: { Types.RestrictMatchEntry } = {}
	for _, entry in ipairs(priv._restrictMatch) do
		_insert(restrictMatchCopy, { k = entry.k, err = entry.err })
	end
	local newSB = Exposed.New({
		globals        = self:GetGlobals(),
		filterMode     = snap.mode,
		requireMode    = priv._requireMode,
		executor       = priv._executor,
		restrictMatch  = restrictMatchCopy,
		readonlyGlobals = priv._readonlyGlobals,
		allowAssetRequires = priv._assetRequires,
		profilingEnabled = priv._profilingEnabled,
		timeoutSeconds = priv._timeoutSeconds,
		timeoutMessage = priv._timeoutMessage,
		trackInstances = priv._trackInstances,
		trackConnections = priv._trackConnections,
		tag            = priv._tag and (priv._tag .. '_clone') or nil,
	})
	newSB:RestoreFilter(snap)

	local newPriv = Private[newSB]
	if priv._requireHook then
		newPriv._requireHook = priv._requireHook
	end

	for k, v in pairs(priv._modules) do
		local realValue = priv._poisonMap.Real[v] or v
		newSB:AddModule(k, realValue)
	end

	for k, v in pairs(priv._redirections) do
		if not priv._defaultRedirectionKeys[k] then
			newPriv._redirections[k] = v
		end
	end

	for k, v in pairs(priv._restrictedPatterns) do
		newPriv._restrictedPatterns[k] = v
	end

	for k, v in pairs(priv._restrictedValues) do
		newPriv._restrictedValues[k] = v
	end

	for k, v in pairs(priv._restrictedReturns) do
		newPriv._restrictedReturns[k] = v
	end

	for k, v in pairs(priv._metamethodHooks) do
		local hooks = {}
		for mm, hk in pairs(v) do hooks[mm] = hk end
		newPriv._metamethodHooks[k] = hooks
	end

	for k, v in pairs(priv._datatypeHooks) do
		local hooks = {}
		for mm, hk in pairs(v) do hooks[mm] = hk end
		newPriv._datatypeHooks[k] = hooks
	end

	return newSB
end

--[=[
	Clones the sandbox and applies new options. Fork uses `executor`, `requireMode`, `filterMode`, `tag`, `profilingEnabled`, `globals`, and `restrictMatch` overrides. It ignores other option fields.

	```lua
	local Sandbox = LewaBox.New({ tag = "base" })

	local fork = Sandbox:Fork({
		tag = "forked",
		globals = { bonus = 5 },
		timeoutSeconds = 1,
	})

	print(fork:GetTag()) -- forked
	print(fork:GetGlobal("bonus")) -- 5
	```

	@param overrides Types.SandboxOptions? -- Options to apply to the fork.
	@return Sandbox -- The forked sandbox.
	@within Sandbox
]=]
function PublicMethods:Fork(overrides: Types.SandboxOptions?): Sandbox
	local clone = self:Clone()
	local privClone = Private[clone]
	if overrides then
		if overrides.executor         then privClone._executor     = overrides.executor     end
		if overrides.requireMode      then privClone._requireMode  = overrides.requireMode  end
		if overrides.filterMode       then privClone._filterMode   = overrides.filterMode   end
		if overrides.tag              then privClone._tag          = overrides.tag          end
		if overrides.profilingEnabled then privClone._profilingEnabled = overrides.profilingEnabled end
		if overrides.globals then
			clone:MergeEnv(overrides.globals)
		end
		if overrides.restrictMatch then
			for _, entry in ipairs(overrides.restrictMatch) do
				clone:AddRestrictMatch(entry)
			end
		end
	end
	return clone
end

--[=[
	Sets a run timeout in seconds and an optional error message. The value must be positive. When a run passes the timeout, the sandbox terminates and the run fails. Use `ClearTimeout()` and `Unterminate()` before more runs.

	```lua
	local Sandbox = LewaBox.New({ timeoutSeconds = 0.5 })

	local ok, err = Sandbox:PcallString("while true do end")
	print(ok, err) -- false LewaBox: execution timed out after 0.5s
	print(Sandbox.IsTerminated) -- true

	Sandbox:ClearTimeout()
	Sandbox:Unterminate()
	```

	@param seconds number -- Timeout in seconds. Must be greater than zero.
	@param message string? -- Custom timeout error message.
	@within Sandbox
]=]
function PublicMethods:SetTimeout(seconds: number, message: string?): ()
	assert(type(seconds) == "number" and seconds > 0,
		"LewaBox: SetTimeout expects a positive number")
	local priv = Private[self]
	priv._timeoutSeconds = seconds
	priv._timeoutMessage = message
end

--[=[
	Removes the run timeout and its custom message.

	```lua
	local Sandbox = LewaBox.New({ timeoutSeconds = 1 })
	Sandbox:ClearTimeout()
	print(Sandbox:GetStats().IsTerminated) -- false
	```
	@within Sandbox
]=]
function PublicMethods:ClearTimeout(): ()
	local priv = Private[self]
	priv._timeoutSeconds = nil
	priv._timeoutMessage = nil
end

-- RestrictionDefaults
--[=[
	Applies the default restrictions once. The constructor calls this unless you pass `noRestrictionDefaults = true`. Defaults restrict the LewaBox module folder and the Sandbox object with termination, and block the default global names when the sandbox uses the default environment. Calling it again has no effect.

	```lua
	local Sandbox = LewaBox.New({ noRestrictionDefaults = true })
	Sandbox:RestrictionDefaults()
	print(Sandbox:IsGlobalBlacklisted("game")) -- true
	```
	@within Sandbox
]=]
function PublicMethods:RestrictionDefaults(): ()
	local priv = Private[self]
	if priv._defaultsRestricted then return end

	local LewaBox = script.Parent
	self:RestrictTree(LewaBox, nil, true)
	self:Restrict(self, nil, true)

	if priv._usingDefaultEnv then
		for _, name in ipairs(DEFAULT_BLOCKED_GLOBALS :: { string }) do
			priv._globalBlacklist[name] = true
		end
	end

	priv._defaultsRestricted = true
end

-- ===================== NEW FEATURES =====================

-- Instance Tracking
local function installInstanceTracking(self: any, priv: any): ()
	if priv._cloneTracker then return end
	priv._cloneTracker = true
	local realInstanceNew = Instance.new
	local realInstanceFromExisting = Instance.fromExisting
	local iInstanceNew = self:Import(function(className: string, parent: Instance?): Instance
		local inst = realInstanceNew(className, parent)
		priv._createdInstances[inst] = true
		return inst
	end)
	local iInstanceFromExisting = self:Import(function(original: Instance, parent: Instance?): Instance
		local realOriginal = priv._poisonMap.Real[original] or original
		local realParent = parent and (priv._poisonMap.Real[parent] or parent) or nil
		local inst = realInstanceFromExisting(realOriginal, realParent)
		priv._createdInstances[inst] = true
		return inst
	end)
	local originalCloneTracker = function(inst: Instance): Instance
		local clone = inst:Clone()
		if clone then
			priv._createdInstances[clone] = true
		end
		return clone
	end
	self:Redirect(Instance.new, iInstanceNew)
	self:Redirect(Instance.fromExisting, iInstanceFromExisting)
	priv._cloneTracker = originalCloneTracker
end

--[=[
	Turns instance tracking on or off. When tracking is on, sandbox code that creates instances with `Instance.new`, `Instance.fromExisting`, or `:Clone()` records them.

	```lua
	local Sandbox = LewaBox.New({ env = { Instance = Instance } })
	Sandbox:TrackInstances(true)
	print(Sandbox:IsTrackingInstances()) -- true
	```

	@param enable boolean -- Turn instance tracking on (`true`) or off (`false`).
	@within Sandbox
]=]
function PublicMethods:TrackInstances(enable: boolean): ()
	local priv = Private[self]
	priv._trackInstances = enable
	if enable and not priv._cloneTracker then
		installInstanceTracking(self, priv)
	end
end


--[=[
	Returns true when instance tracking is on.

	@return boolean -- Current instance tracking state.
	@within Sandbox
]=]
function PublicMethods:IsTrackingInstances(): boolean
	local priv = Private[self]
	return priv._trackInstances
end

--[=[
	Returns tracked instances. Created instances come first, then instances that sandbox code read. Instance tracking must be on.

	```lua
	local Sandbox = LewaBox.New({
		env = { Instance = Instance },
		trackInstances = true,
	})
	Sandbox:PcallString([[
		local part = Instance.new("Part")
		part.Name = "SandboxPart"
	]])

	local tracked = Sandbox:GetTrackedInstances()
	print(#tracked >= 1) -- true
	```

	@return { Instance } -- Array of tracked instances.
	@within Sandbox
]=]
function PublicMethods:GetTrackedInstances(): { Instance }
	local priv = Private[self]
	local result: { Instance } = {}
	for inst in pairs(priv._createdInstances) do
		result[#result + 1] = inst
	end
	for inst in pairs(priv._accessedInstances) do
		if not priv._createdInstances[inst] then
			result[#result + 1] = inst
		end
	end
	return result
end

--[=[
	Returns instances that sandbox code created while instance tracking is on.

	```lua
	local Sandbox = LewaBox.New({
		env = { Instance = Instance },
		trackInstances = true,
	})
	Sandbox:PcallString([[
		local part = Instance.new("Part")
		part.Name = "SandboxPart"
	]])

	local created = Sandbox:GetCreatedInstances()
	print(#created) -- 1
	print(created[1].Name) -- SandboxPart
	Sandbox:CleanupInstances()
	```

	@return { Instance } -- Array of created instances.
	@within Sandbox
]=]
function PublicMethods:GetCreatedInstances(): { Instance }
	local priv = Private[self]
	local result: { Instance } = {}
	for inst in pairs(priv._createdInstances) do
		result[#result + 1] = inst
	end
	return result
end

--[=[
	Calls `Destroy()` on every created instance, then clears the created and accessed instance lists.

	```lua
	local Sandbox = LewaBox.New({
		env = { Instance = Instance },
		trackInstances = true,
	})
	Sandbox:PcallString([[
		Instance.new("Part")
	]])

	Sandbox:CleanupInstances()
	print(#Sandbox:GetCreatedInstances()) -- 0
	```
	@within Sandbox
]=]
function PublicMethods:CleanupInstances(): ()
	local priv = Private[self]
	for inst in pairs(priv._createdInstances) do
		pcall(function()
			inst:Destroy()
		end)
	end
	_clear(priv._createdInstances)
	_clear(priv._accessedInstances)
end

-- Connection Tracking
--[=[
	Turns connection tracking on or off. When tracking is on, `RBXScriptConnection` values that sandbox code gets through proxies are recorded.

	```lua
	local Sandbox = LewaBox.New({ env = { workspace = workspace } })
	Sandbox:TrackConnections(true)
	print(Sandbox:IsTrackingConnections()) -- true
	```

	@param enable boolean -- Turn connection tracking on (`true`) or off (`false`).
	@within Sandbox
]=]
function PublicMethods:TrackConnections(enable: boolean): ()
	local priv = Private[self]
	priv._trackConnections = enable
end

--[=[
	Returns true when connection tracking is on.

	@return boolean -- Current connection tracking state.
	@within Sandbox
]=]
function PublicMethods:IsTrackingConnections(): boolean
	local priv = Private[self]
	return priv._trackConnections
end

--[=[
	Returns a table with serializable settings, globals, and filters. Use `LewaBox.Deserialize(state)` to rebuild a sandbox from it. Functions, userdata, threads, and cyclic globals are not saved.

	```lua
	local Sandbox = LewaBox.New({ tag = "saved", timeoutSeconds = 1 })
	Sandbox:SetGlobal("score", 10)
	Sandbox:BlacklistClassName("Part")

	local state = Sandbox:Serialize()
	local copy = LewaBox.Deserialize(state)

	print(copy:GetTag()) -- saved
	print(copy:GetGlobal("score")) -- 10
	```

	@return { [string]: any } -- Serializable sandbox state with format version `1`.
	@within Sandbox
]=]
function PublicMethods:Serialize(): { [string]: any }
	local priv = Private[self]

	-- Globals: only include string-keyed, serializable values
	local serializedGlobals: { [string]: any } = {}
	for k, v in pairs(priv.BaseEnvironment:GetAllGlobals()) do
		if type(k) == "string" then
			local sv = serializableValue(v, 0, {})
			if sv ~= nil then
				serializedGlobals[k] = sv
			end
		end
	end

	-- Class blacklists (string→boolean/string, always serializable)
	local classBlacklist: { [string]: any } = {}
	for k, v in pairs(priv._classBlacklist) do
		if v ~= BLACKLIST_EXCEPTION then
			classBlacklist[k] = v
		else
			classBlacklist[k] = "__exception__"
		end
	end

	local classTypeBlacklist: { [string]: any } = {}
	for k, v in pairs(priv._classTypeBlacklist) do
		classTypeBlacklist[k] = v ~= BLACKLIST_EXCEPTION and v or "__exception__"
	end

	-- RestrictMatch
	local restrictMatch: { { k: string, err: string } } = {}
	for _, entry in ipairs(priv._restrictMatch :: { Types.RestrictMatchEntry }) do
		_insert(restrictMatch, { k = entry.k, err = entry.err })
	end

	-- RestrictedPatterns
	local restrictedPatterns: { [string]: string } = {}
	for pat, msg in pairs(priv._restrictedPatterns) do
		restrictedPatterns[pat] = msg
	end

	-- Global and value/type blacklists
	local globalBlacklist: { [string]: boolean } = {}
	for k, v in pairs(priv._globalBlacklist) do
		if v then globalBlacklist[k] = true end
	end
	local blacklist: { [any]: any } = {}
	for k, v in pairs(priv._blacklist) do
		if type(k) == "string" or type(k) == "number" then
			if v == BLACKLIST_EXCEPTION then
				blacklist[k] = "__exception__"
			else
				blacklist[k] = v
			end
		end
	end

	return {
		version            = SERIALIZE_VERSION,
		filterMode         = FILTER_MODE_TO_NAME[priv._filterMode] or 'Blacklist',
		requireMode        = REQUIRE_MODE_TO_NAME[priv._requireMode] or 'Roblox',
		readonlyGlobals    = priv._readonlyGlobals,
		assetRequires      = priv._assetRequires,
		tag                = priv._tag,
		profilingEnabled   = priv._profilingEnabled,
		trackInstances     = priv._trackInstances,
		trackConnections   = priv._trackConnections,
		timeoutSeconds     = priv._timeoutSeconds,
		timeoutMessage     = priv._timeoutMessage,
		instructionLimit   = priv._instructionLimit,
		memoryLimitBytes   = priv._memoryLimitBytes,
		globals            = serializedGlobals,
		globalBlacklist    = globalBlacklist,
		blacklist          = blacklist,
		classBlacklist     = classBlacklist,
		classTypeBlacklist = classTypeBlacklist,
		restrictMatch      = restrictMatch,
		restrictedPatterns = restrictedPatterns,
	}
end

--[=[
	Returns connections that sandbox code got through proxies while connection tracking is on.

	```lua
	local Sandbox = LewaBox.New({
		env = { workspace = workspace },
		trackConnections = true,
	})
	Sandbox:PcallString([[
		local connection = workspace.ChildAdded:Connect(function() end)
	]])

	local connections = Sandbox:GetTrackedConnections()
	print(#connections >= 1) -- true
	Sandbox:CleanupConnections()
	```

	@return { RBXScriptConnection } -- Array of tracked connections.
	@within Sandbox
]=]
function PublicMethods:GetTrackedConnections(): { RBXScriptConnection }
	local priv = Private[self]
	local result: { RBXScriptConnection } = {}
	for conn in pairs(priv._trackedConnections) do
		result[#result + 1] = conn
	end
	return result
end

--[=[
	Disconnects every tracked connection and clears the tracked connection list.

	```lua
	local Sandbox = LewaBox.New({
		env = { workspace = workspace },
		trackConnections = true,
	})
	Sandbox:PcallString([[
		workspace.ChildAdded:Connect(function() end)
	]])

	Sandbox:CleanupConnections()
	print(#Sandbox:GetTrackedConnections()) -- 0
	```
	@within Sandbox
]=]
function PublicMethods:CleanupConnections(): ()
	local priv = Private[self]
	for conn in pairs(priv._trackedConnections) do
		pcall(function()
			conn:Disconnect()
		end)
	end
	_clear(priv._trackedConnections)
end

-- Metamethod Hooks (simplified: store only on real)
--[=[
	Installs or replaces a metamethod hook on one instance. The hook gets the original function first, then the access arguments. For `__index`, the arguments are `(object, key)`. For `__newindex`, they are `(object, key, value)`. Hooks run only for values that pass through LewaBox proxies.

	```lua
	local part = Instance.new("Part")
	part.Name = "RealName"

	local Sandbox = LewaBox.New()
	Sandbox:SetGlobal("part", part)
	Sandbox:HookMetamethod(part, "__index", function(original, object, key)
		if key == "Name" then
			return "HiddenName"
		end
		return original(object, key)
	end)

	local ok, value = Sandbox:PcallString("return part.Name")
	print(ok, value) -- true HiddenName
	```

	@param instance Instance -- Instance whose metamethod to hook.
	@param metamethod string -- Metamethod name such as `__index`.
	@param hook Types.MetamethodHook -- Hook function that receives the original function and access arguments.
	@within Sandbox
]=]
function PublicMethods:HookMetamethod(instance: Instance, metamethod: string, hook: Types.MetamethodHook): ()
	assert(typeof(instance) == "Instance", "LewaBox: HookMetamethod expects an Instance")
	assert(type(metamethod) == "string", "LewaBox: HookMetamethod expects a string metamethod name")
	assert(type(hook) == "function", "LewaBox: HookMetamethod expects a function hook")
	local priv = Private[self]
	local real = _realOf(priv._poisonMap, instance)

	if not priv._metamethodHooks[real] then
		priv._metamethodHooks[real] = {}
	end
	priv._metamethodHooks[real][metamethod] = hook
end

--[=[
	Removes one metamethod hook from an instance.

	```lua
	local Sandbox = LewaBox.New()
	local part = Instance.new("Part")

	Sandbox:HookMetamethod(part, "__index", function(original, object, key)
		return original(object, key)
	end)
	Sandbox:UnhookMetamethod(part, "__index")
	print(Sandbox:GetMetamethodHooks(part)) -- nil
	```

	@param instance Instance -- Instance to change.
	@param metamethod string -- Metamethod name to unhook.
	@within Sandbox
]=]
function PublicMethods:UnhookMetamethod(instance: Instance, metamethod: string): ()
	assert(typeof(instance) == "Instance", "LewaBox: UnhookMetamethod expects an Instance")
	assert(type(metamethod) == "string", "LewaBox: UnhookMetamethod expects a string metamethod name")
	local priv = Private[self]
	local real = _realOf(priv._poisonMap, instance)

	if priv._metamethodHooks[real] then
		priv._metamethodHooks[real][metamethod] = nil
		if next(priv._metamethodHooks[real]) == nil then
			priv._metamethodHooks[real] = nil
		end
	end
end

--[=[
	Returns the metamethod hooks installed on one instance, or `nil` when the instance has no hooks.

	@param instance Instance -- Instance to inspect.
	@return { [string]: Types.MetamethodHook }? -- Map of metamethod name to hook, or `nil`.
	@within Sandbox
]=]
function PublicMethods:GetMetamethodHooks(instance: Instance): { [string]: Types.MetamethodHook }?
	assert(typeof(instance) == "Instance", "LewaBox: GetMetamethodHooks expects an Instance")
	local priv = Private[self]
	local real = _realOf(priv._poisonMap, instance)
	return priv._metamethodHooks[real]
end

--[=[
	Clears metamethod hooks for one instance. Pass `nil` to clear hooks for every instance.

	@param instance Instance? -- Instance to clear, or `nil` to clear all instances.
	@within Sandbox
]=]
function PublicMethods:ClearMetamethodHooks(instance: Instance?): ()
	local priv = Private[self]
	if instance then
		assert(typeof(instance) == "Instance", "LewaBox: ClearMetamethodHooks expects an Instance or nil")
		local real = _realOf(priv._poisonMap, instance)
		priv._metamethodHooks[real] = nil
	else
		_clear(priv._metamethodHooks)
	end
end

-- Datatype Metamethod Hooks (fires for any instance of a given ClassName or class type)
--[=[
	Installs or replaces a metamethod hook for a data type. The hook runs for any instance that matches `className` through `IsA`. An instance hook takes priority over a data type hook for the same metamethod.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:HookMetamethodDataType("BasePart", "__index", function(original, object, key)
		if key == "Name" then
			return "Protected"
		end
		return original(object, key)
	end)
	```

	@param className string -- Class name to match with `IsA`.
	@param metamethod string -- Metamethod name such as `__index`.
	@param hook Types.MetamethodHook -- Hook function that receives the original function and access arguments.
	@within Sandbox
]=]
function PublicMethods:HookMetamethodDataType(className: string, metamethod: string, hook: Types.MetamethodHook): ()
	assert(type(className) == "string", "LewaBox: HookMetamethodDataType expects a string className")
	assert(type(metamethod) == "string", "LewaBox: HookMetamethodDataType expects a string metamethod name")
	assert(type(hook) == "function", "LewaBox: HookMetamethodDataType expects a function hook")
	local priv = Private[self]

	if not priv._datatypeHooks[className] then
		priv._datatypeHooks[className] = {}
	end
	priv._datatypeHooks[className][metamethod] = hook
end

--[=[
	Returns the data type metamethod hooks for a class name, or `nil` when no hooks exist for that class.

	@param className string -- Class name to inspect.
	@return { [string]: Types.MetamethodHook }? -- Map of metamethod name to hook, or `nil`.
	@within Sandbox
]=]
function PublicMethods:GetMetamethodDataTypeHooks(className: string): { [string]: Types.MetamethodHook }?
	assert(type(className) == "string", "LewaBox: GetMetamethodDataTypeHooks expects a string className")
	local priv = Private[self]
	return priv._datatypeHooks[className]
end

--[=[
	Removes one data type metamethod hook.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:UnhookMetamethodDataType("BasePart", "__index")
	```

	@param className string -- Class name to change.
	@param metamethod string -- Metamethod name to unhook.
	@within Sandbox
]=]
function PublicMethods:UnhookMetamethodDataType(className: string, metamethod: string): ()
	assert(type(className) == "string", "LewaBox: UnhookMetamethodDataType expects a string className")
	assert(type(metamethod) == "string", "LewaBox: UnhookMetamethodDataType expects a string metamethod name")
	local priv = Private[self]

	if priv._datatypeHooks[className] then
		priv._datatypeHooks[className][metamethod] = nil
		if next(priv._datatypeHooks[className]) == nil then
			priv._datatypeHooks[className] = nil
		end
	end
end

--[=[
	Clears data type metamethod hooks for one class name. Pass `nil` to clear hooks for every class.

	```lua
	local Sandbox = LewaBox.New()
	Sandbox:ClearMetamethodDataTypeHooks("BasePart")
	Sandbox:ClearMetamethodDataTypeHooks() -- clear all classes
	```

	@param className string? -- Class name to clear, or `nil` to clear all classes.
	@within Sandbox
]=]
function PublicMethods:ClearMetamethodDataTypeHooks(className: string?): ()
	local priv = Private[self]
	if className then
		assert(type(className) == "string", "LewaBox: ClearMetamethodDataTypeHooks expects a string or nil")
		priv._datatypeHooks[className] = nil
	else
		_clear(priv._datatypeHooks)
	end
end

--=====================
--// PRIVATE METHODS
--=====================

function PrivateMethods._checkRestrictMatch(priv: ClassPrivate, code: string): ()
	for _, entry in ipairs(priv._restrictMatch :: { Types.RestrictMatchEntry }) do
		if string.find(code, entry.k) then
			error(entry.err, 3)
		end
	end
end
--=====================
--// DEFAULT ENVIRONMENT HELPERS
--=====================

local function buildDefaultEnvironment(includeRequire: boolean): { [string]: any }
	local env: { [string]: any } = {}
	for _, name in ipairs(DEFAULT_SAFE_GLOBALS :: { string }) do
		local value = (_moduleEnv :: any)[name]
		if value ~= nil then
			if ISOLATED_LIBRARY_GLOBALS[name] and type(value) == "table" then
				local copy: { [any]: any } = {}
				for k, v in pairs(value) do copy[k] = v end
				pcall(table.freeze, copy)
				value = copy
			end
			env[name] = value
		end
	end
	if includeRequire then
		local req = (_moduleEnv :: any).require
		if req ~= nil then
			env.require = req
		end
	end
	return env
end

local function buildSafeEnvGlobals(
	self: Sandbox,
	priv: SandboxPrivate,
	envProvider: (() -> any)?,
	subenvProvider: (() -> any)?
): { [string]: (...any) -> ...any }
	local function activeEnv(): any
		if envProvider then
			local provided = envProvider()
			if provided ~= nil then return provided end
		end
		return priv.BaseEnvironment and priv.BaseEnvironment.env or nil
	end

	local function activeSubenv(): any
		if subenvProvider then
			local provided = subenvProvider()
			if provided ~= nil then return provided end
		end
		return priv.BaseEnvironment and priv.BaseEnvironment.subenv or nil
	end

	local safe: { [string]: (...any) -> ...any } = {}

	safe.getfenv = function(target: any): any
		local env = activeEnv()
		if type(target) == "function" then
			local realTarget = self:GetRealOf(target) or target
			if type(realTarget) == "function" and env ~= nil and _hostGetfenv(realTarget) == env then
				return env
			end
			return nil
		end
		return env
	end

	safe.setfenv = function(target: any, newEnv: any): any
		local env = activeEnv()
		local realNew = self:GetRealOf(newEnv) or newEnv
		if env == nil or (realNew ~= env and realNew ~= activeSubenv()) then
			error("LewaBox: setfenv cannot switch to a foreign environment", 2)
		end
		if type(target) ~= "function" then
			error("LewaBox: setfenv only accepts a sandbox function", 2)
		end
		local realTarget = self:GetRealOf(target) or target
		if type(realTarget) ~= "function" or _hostGetfenv(realTarget) ~= env then
			error("LewaBox: setfenv cannot change a foreign function", 2)
		end
		return target
	end

	local function safeCompile(name: string, code: any, envArg: any?): any
		if type(code) ~= "string" then
			return nil, string.format("bad argument #1 to '%s' (string expected)", name)
		end
		local active = activeEnv()
		local target = active
		if envArg ~= nil then
			local realArg = self:GetRealOf(envArg) or envArg
			if active == nil or (realArg ~= active and realArg ~= activeSubenv()) then
				return nil, string.format("LewaBox: %s cannot switch to a foreign environment", name)
			end
			if realArg == activeSubenv() and realArg ~= active then
				target = realArg
			end
		end
		local ok, loaded = pcall(function()
			return self:LoadString(code, target)
		end)
		if not ok then
			return nil, tostring(loaded)
		end
		return loaded
	end

	safe.loadstring = function(code: any): any
		return safeCompile("loadstring", code, nil)
	end

	safe.load = function(code: any, _chunkname: any, _mode: any, envArg: any): any
		return safeCompile("load", code, envArg)
	end

	return safe
end

prepareExecutionEnv = function(self: Sandbox, priv: SandboxPrivate, env: any?): any
	local baseProxy = priv.BaseEnvironment.env
	if env == nil then return baseProxy end
	if env == baseProxy then return env end
	if priv._envProxies[env] then return env end
	assert(type(env) == "table", "LewaBox: env must be a table")
	local exemptGlobals: { [string]: boolean } = {}
	for k in pairs(env) do
		if type(k) == "string" then
			exemptGlobals[k] = true
		end
	end
	local envObj = Environment.new(self :: any, env, priv._readonlyGlobals, exemptGlobals)

	local envProxy = envObj.env
	priv._envProxies[envProxy] = true
	local safe = buildSafeEnvGlobals(
		self,
		priv,
		function() return envProxy end,
		function() return env end
	)
	for _, name in ipairs({"getfenv", "setfenv", "loadstring", "load"}) do
		local okPresent, value = pcall(function() return env[name] end)
		if okPresent and value ~= nil then
			envObj:DefineProperty(name, {
				value = safe[name],
				writeable = false,
				configurable = false,
			})
		end
	end
	return envProxy
end

--=====================
--// EXPOSED CONSTRUCTOR
--=====================
--[=[
	Creates a new Sandbox. `options` is a `SandboxOptions` table; all fields are optional. The constructor builds the environment, applies default restrictions and default redirections, imports the environment, and installs any `metahooks`.

	```lua
	local LewaBox = require(ReplicatedStorage.LewaBox)
	local Sandbox = LewaBox.New({
		tag = "demo",
		timeoutSeconds = 1,
	})

	local ok, value = Sandbox:PcallString("return 21 * 2")
	print(ok, value) -- true 42

	Sandbox:Terminate("done")
	```

	@param options Types.SandboxOptions? -- Optional settings table. See `SandboxOptions` in the Reference.
	@return Sandbox -- The new sandbox.
	@within Sandbox
]=]
function Exposed.New(options: Types.SandboxOptions?): Sandbox
	local opts = options or {}

	-- PoisonMap
	local poisonMap: Types.PoisonMap = {
		Real     = setmetatable({} :: { [any]: any }, WEAK_KEYS :: any),
		Poisoned = setmetatable({} :: { [any]: any }, WEAK_KEYS :: any),
	}

	-- Tracked values
	local byTypeOf: { [string]: { any } } = setmetatable({}, {
		__index = function(t: { [string]: { any } }, k: string): { any }
			local list: { any } = setmetatable({}, WEAK_VALUES :: any)
			t[k] = list
			return list
		end
	})
	local byPrimitive: { [string]: { any } } = setmetatable({}, {
		__index = function(t: { [string]: { any } }, k: string): { any }
			local list: { any } = setmetatable({}, WEAK_VALUES :: any)
			t[k] = list
			return list
		end
	})
	local tracked: Types.TrackedValues = {
		ByTypeOf    = byTypeOf,
		ByPrimitive = byPrimitive,
	} :: any

	-- Build public instance
	local self: Public = {
		Terminated   = false,
		IsTerminated = false,
		OnTerminate  = Flux.new() :: Signal<string | boolean>,
		OnUnterminate = Flux.new() :: Signal<>,
		OnError      = Flux.new() :: Signal<string>,
		OnExecute    = Flux.new() :: Signal<string?>,
	}

	-- Private state
	local priv: Private = {
		_id                = _newId(),
		_tag               = opts.tag,
		_verbose           = opts.verbose == true,
		_startTime         = os.clock(),
		_poisonMap         = poisonMap,
		_imported          = setmetatable({} :: { [any]: any }, WEAK_KEYS :: any),
		_exported          = setmetatable({} :: { [any]: any }, WEAK_KEYS :: any),
		_blacklist         = setmetatable({} :: { [any]: any }, WEAK_KEYS :: any),
		_classBlacklist    = {} :: { [string]: any },
		_classTypeBlacklist= {} :: { [string]: any },
		_rootBlacklist     = setmetatable({} :: { [Instance]: any }, WEAK_KEYS :: any),
		_globalBlacklist   = {} :: { [string]: boolean },
		_restrictedValues  = setmetatable({} :: { [any]: Types.RestrictionEntry }, WEAK_KEYS :: any),
		_restrictedReturns = setmetatable({} :: { [any]: boolean }, WEAK_KEYS :: any),
		_restrictedPatterns= {} :: { [string]: string },
		_redirections      = setmetatable({} :: { [any]: Types.RedirectionEntry }, WEAK_KEYS :: any),
		_tracked           = tracked,
		_filterMode        = opts.filterMode or FilterModeEnum.Blacklist,
		_requireMode       = opts.requireMode or RequireModeEnum.Roblox,
		_requireHook       = nil :: Types.RequireHook?,
		_modules           = opts.modules or {} :: { [any]: any },
		_executor          = opts.executor :: Types.ExecutorFn?,
		_restrictMatch     = opts.restrictMatch or {} :: { Types.RestrictMatchEntry },
		_memoryLimitBytes  = opts.memoryLimitBytes,
		_instructionLimit  = opts.instructionLimit,
		_memoryBaseline    = if type(opts.memoryLimitBytes) == 'number' then gcinfo() * 1024 else nil,
		_memoryCheckCounter= 0,
		_tickSeq           = 0,
		_timeoutStart      = nil,
		_timeoutCheckCounter = 0,
		_readonlyGlobals   = opts.readonlyGlobals == true,
		_assetRequires     = opts.allowAssetRequires == true,
		_defaultsRestricted= false,
		_defaultsRedirected= false,
		_activityEnabled   = false,
		_emulatedScript    = nil :: Instance?,
		_emulationEvents   = nil :: { RBXScriptConnection }?,
		_profilingEnabled  = opts.profilingEnabled == true,
		_timeoutSeconds = opts.timeoutSeconds,
		_timeoutMessage = opts.timeoutMessage,
		_timeoutThread  = nil,
		_callCount         = 0,
		_instructionCount  = 0,
		_runDepth          = 0,
		_executionTime     = 0.0,
		_executionCount    = 0,
		_errorCount        = 0,
		_executorResults   = nil,
		_originalExecutor  = nil,
		_usingDefaultEnv   = false,
		_safeGlobals       = nil,
		_envProxies        = setmetatable({} :: { [any]: boolean }, WEAK_KEYS :: any),
		_helperNonce       = _HELPER_NONCE,
		_tickHelperName    = "__LewaBoxTick_" .. _HELPER_NONCE,
		_packHelperName    = "__LewaBoxPack_" .. _HELPER_NONCE,
		_tickHelper        = nil :: any,
		_packHelper        = nil :: any,
		-- New fields
		_trackInstances    = opts.trackInstances == true,
		_trackConnections  = opts.trackConnections == true,
		_createdInstances  = {} :: { [Instance]: boolean },
		_datatypeHooks = {} :: { [string]: { [string]: Types.MetamethodHook } },
		_accessedInstances = {} :: { [Instance]: boolean },
		_trackedConnections= {} :: { [RBXScriptConnection]: boolean },
		_metamethodHooks   = {} :: { [Instance]: { [string]: Types.MetamethodHook } },
		_defaultRedirectionKeys = {} :: { [any]: boolean },
		_installingDefaults = false,
	}

	-- Link public and private
	setmetatable(self, PublicAPI)
	Private[self] = priv

	priv._tickHelper = function(): ()
		limitTick(self :: any, priv)
	end
	priv._packHelper = _packEnvelope

	-- Build poison metatable
	priv._poisonMetatable = buildPoisonMetatable(priv, self)
	local mt = priv._poisonMetatable
	mt.__sandbox = self

	-- Activity
	priv._activity = Activity.new(poisonMap)

	-- Base environment
	local baseEnv: { [string]: any }
	local usingDefaultEnv = opts.env == nil
	if opts.env then
		if opts.isolateEnv then
			baseEnv = {}
			for k, v in pairs(opts.env) do
				baseEnv[k] = v
			end
		else
			baseEnv = opts.env
		end
	else
		-- Default environments are allow-listed. They never inherit the module
		-- environment, so Roblox host globals and host functions stay unreachable.
		baseEnv = buildDefaultEnvironment(not opts.noRedirectorDefaults)
	end

	priv.BaseEnvironment = Environment.new(self :: any, baseEnv, opts.readonlyGlobals)
	priv._usingDefaultEnv = usingDefaultEnv
	priv._envProxies[priv.BaseEnvironment.env] = true
	priv._safeGlobals = buildSafeEnvGlobals(self :: any, priv)

	-- Replace stack-sensitive host functions with sandbox-bound versions.
	-- Normal proxy wrapping runs them on the wrapper frame and exposes the host environment.
	if opts.env then
		for _, name in ipairs({"getfenv", "setfenv", "loadstring", "load"}) do
			if priv.BaseEnvironment.subenv[name] ~= nil then
				priv.BaseEnvironment:DefineProperty(name, {
					value = priv._safeGlobals[name],
					writeable = false,
					configurable = false,
				})
			end
		end
	end

	if opts.globals then
		for k, v in pairs(opts.globals) do
			self:SetGlobal(k, v)
		end
	end

	-- Runner
	priv._runner = Runner.new(self :: any)

	-- Defaults
	if not opts.noRestrictionDefaults then
		self:RestrictionDefaults()
	end
	if not opts.noRedirectorDefaults then
		self:RedirectorDefaults()
	end

	-- Import env
	self:Import(priv.BaseEnvironment.env)

	-- Apply metamethod hooks from options
	if opts.metahooks then
		for _, hookDef in ipairs(opts.metahooks) do
			assert(type(hookDef.instance) == "Instance", "metahooks: instance must be an Instance")
			assert(type(hookDef.metamethod) == "string", "metahooks: metamethod must be a string")
			assert(type(hookDef.hook) == "function", "metahooks: hook must be a function")
			self:HookMetamethod(hookDef.instance, hookDef.metamethod, hookDef.hook)
		end
	end

	return self
end

--[=[
	Rebuilds a Sandbox from a table made by `Sandbox:Serialize()`. The table must have a supported format version; a wrong version raises an error. Deserialize restores settings, filters, globals, patterns, and limits from the table, but not modules, executors, value restrictions, redirections, hooks, or activity history.

	```lua
	local Sandbox = LewaBox.New({ tag = "saved" })
	Sandbox:SetGlobal("score", 10)

	local state = Sandbox:Serialize()
	local copy = LewaBox.Deserialize(state)

	print(copy:GetTag()) -- saved
	print(copy:GetGlobal("score")) -- 10
	```

	@param state { [string]: any } -- State table returned by `Serialize()`.
	@return Sandbox -- Restored sandbox.
	@within Sandbox
]=]
function Exposed.Deserialize(state: { [string]: any }): Sandbox
	assert(type(state) == "table", "LewaBox: deserialize expects a table")
	assert(state.version == SERIALIZE_VERSION,
		string.format("LewaBox: unsupported serialized version %s (expected %d)",
			tostring(state.version), SERIALIZE_VERSION))

	-- Rebuild restrict-match entries
	local restrictMatch: { Types.RestrictMatchEntry } = {}
	if type(state.restrictMatch) == "table" then
		for _, entry in ipairs(state.restrictMatch) do
			_insert(restrictMatch, { k = entry.k, err = entry.err })
		end
	end

local filterMode = type(state.filterMode) == 'string' and FILTER_MODE_FROM_NAME[state.filterMode] or state.filterMode
local requireMode = type(state.requireMode) == 'string' and REQUIRE_MODE_FROM_NAME[state.requireMode] or state.requireMode

local newSB = Exposed.New({
	filterMode       = filterMode,
	requireMode      = requireMode,
	readonlyGlobals  = state.readonlyGlobals,
	allowAssetRequires = state.assetRequires,
	tag              = state.tag,
	profilingEnabled = state.profilingEnabled,
	trackInstances   = state.trackInstances,
	trackConnections = state.trackConnections,
	timeoutSeconds   = state.timeoutSeconds,
	timeoutMessage   = state.timeoutMessage,
	restrictMatch    = restrictMatch,
})

	local priv = Private[newSB]

	-- Restore globals (plain data only — no functions/instances)
	if type(state.globals) == "table" then
		newSB:MergeEnv(state.globals)
	end

	-- Restore global and primitive/type blacklists
	if type(state.globalBlacklist) == "table" then
		for k, v in pairs(state.globalBlacklist) do
			if v then priv._globalBlacklist[k] = true end
		end
	end
	if type(state.blacklist) == "table" then
		for k, v in pairs(deserializeFilterMap(state.blacklist)) do
			priv._blacklist[k] = v
		end
	end

	-- Restore class-level blacklists
	if type(state.classBlacklist) == "table" then
		for k, v in pairs(deserializeFilterMap(state.classBlacklist)) do
			priv._classBlacklist[k] = v
		end
	end
	if type(state.classTypeBlacklist) == "table" then
		for k, v in pairs(deserializeFilterMap(state.classTypeBlacklist)) do
			priv._classTypeBlacklist[k] = v
		end
	end

	-- Restore restricted patterns
	if type(state.restrictedPatterns) == "table" then
		for pat, msg in pairs(state.restrictedPatterns) do
			priv._restrictedPatterns[pat] = msg
		end
	end

	-- Restore timeout
	if type(state.timeoutSeconds) == "number" then
		newSB:SetTimeout(state.timeoutSeconds, state.timeoutMessage)
	end

	-- Restore instruction and memory limits
	if type(state.instructionLimit) == "number" then
		newSB:SetInstructionLimit(state.instructionLimit)
	end
	if type(state.memoryLimitBytes) == "number" then
		newSB:SetMemoryLimit(state.memoryLimitBytes)
	end

	return newSB
end

--=====================
--// EXPOSED MODULE
--=====================

return table.freeze(Exposed)