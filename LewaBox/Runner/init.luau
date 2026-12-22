--!strict
--!optimize 2
--[[
????????????????????????????????????????????????????????????????????????????????
?  LewaBox.Runner                                                             ?
?  Coroutine-based execution engine. Manages runner scripts, coroutine         ?
?  lifetime, environment application, and thread tracking.                    ?
?  Rewritten with Public/Private pattern.                                      ?
????????????????????????????????????????????????????????????????????????????????
--]]

--=====================
--// SETUP
--=====================

local PublicMethods, PrivateMethods = {}, {}
local PublicAPI, PrivateAPI = { __index = PublicMethods }, { __index = PrivateMethods }

local Private = setmetatable({} :: { [Class]: ClassPrivate }, { __mode = "k" })

local Exposed = {}

--=====================
--// TYPES
--=====================

type Public = {
	ScriptObject : BaseScript | ModuleScript,
	RunnerThread : thread?,
}

type Private = {
	Sandbox      : any?, -- SandboxRef
	_runnerFn    : (...any) -> ...any, -- factory result
	_runnerThread: thread?,
}

export type Class = typeof(setmetatable({} :: Public, PublicAPI))
type ClassPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

type SandboxRef = {
	LoadFunction    : (self: any, fn: (...any) -> ...any) -> (...any) -> ...any,
	LoadString      : (self: any, code: string) -> (...any) -> ...any,
	CheckTermination: (self: any) -> (),
	Terminated      : boolean | string,
	BaseEnvironment : { Apply: (self: any, target: any) -> any, env: { [string]: any } }?,
	__redirectScript: (self: any, newScript: Instance) -> (),
}

--=====================
--// IMPORTS
--=====================

local RunService          = game:GetService("RunService")
local ServerScriptService = game:GetService("ServerScriptService")
local Players             = game:GetService("Players")

-- Localized globals
local coroutine_create = coroutine.create
local coroutine_resume = coroutine.resume
local coroutine_yield  = coroutine.yield
local coroutine_status = coroutine.status
local coroutine_close  = coroutine.close
local coroutine_wrap   = coroutine.wrap
local coroutine_running= coroutine.running
local table_pack       = table.pack
local table_unpack     = table.unpack
local xpcall_fn        = xpcall
local debug_traceback  = debug.traceback
local getfenv_fn       = getfenv
local setfenv_fn       = setfenv

--=====================
--// PRIVATE HELPERS (Runner Factory)
--=====================

local function makeRunnerFactory(): (...any) -> ...any
	return coroutine_wrap(function()
		while true do
			local callingThread: thread?
			local runnerThread:  thread

			local runner = coroutine_wrap(function()
				runnerThread = coroutine_running()

				local callback: (...any) -> ...any
				local args:     { any }
				callback, args = coroutine_yield()

				local sandboxEnv = getfenv_fn(callback)
				setfenv_fn(0, sandboxEnv)
				setfenv_fn(1, sandboxEnv)

				local parentThread = coroutine_running()

				local subThread = coroutine_create(function()
					local function errHandler(err: any): string
						local ok, msg = pcall(debug_traceback, tostring(err), 3)
						return ok and (msg :: string) or debug_traceback("Error occurred, no output from Lua.", 2)
					end

					local function finish(success: boolean, ...: any)
						local results = table_pack(...)
						if parentThread then
							if coroutine_status(parentThread) == "suspended" then
								coroutine_resume(parentThread, success, results)
								return
							end
						end
					end

					finish(xpcall_fn(callback, errHandler, table_unpack(args, 1, args.n)))
				end)

				local resumed, success, results = coroutine_resume(subThread, table_unpack(args, 1, args.n))

				if not resumed then
					results = { success }
					success = false
				end

				if coroutine_status(subThread) ~= "dead" then
					success, results = coroutine_yield()
				end

				parentThread = nil

				if callingThread then
					if coroutine_status(callingThread) == "suspended" then
						coroutine_resume(callingThread, success, results)
						return
					end
				end
				return success, results
			end)
			runner() -- prime

			coroutine_yield(function(callback: (...any) -> ...any, args: { any }): (boolean, { any })
				callingThread = coroutine_running()
				local success, results = runner(callback, args)
				if success == nil then
					success, results = coroutine_yield()
				end
				if not success then
					error((results :: { any })[1], 2)
				end
				return success, results :: { any }
			end, runnerThread)
		end
	end)
end

--=====================
--// PUBLIC METHODS
--=====================

function PublicMethods:ExecuteFunction(callback: (...any) -> ...any, ...: any): ...any
	local priv = Private[self]
	local sandbox = priv.Sandbox
	if sandbox then
		callback = sandbox:LoadFunction(callback)
		if sandbox.Terminated then
			return sandbox:CheckTermination()
		end
	end

	local scriptObj = self.ScriptObject
	if scriptObj:IsA('BaseScript') and (scriptObj :: BaseScript).Disabled then
		error('LewaBox: The runner script is disabled; cannot execute', 2)
	end

	if sandbox and sandbox.BaseEnvironment then
		sandbox.BaseEnvironment:Apply(callback)
	end

	local packed = table_pack(xpcall_fn(callback, function(err)
		return debug_traceback(tostring(err), 2)
	end, ...))

	if not packed[1] then
		error(packed[2], 0)
	end

	return table_unpack(packed, 2, packed.n)
end


function PublicMethods:ExecuteString(str: string, ...: any): ...any
	local priv = Private[self]
	local sandbox = priv.Sandbox
	if sandbox then
		local loaded = sandbox:LoadString(str)
		return self:ExecuteFunction(loaded, ...)
	end

	warn("LewaBox [Runner]: Executing string in unsafe (no sandbox) runner.")
	local fn, err = loadstring(str)
	assert(fn, err)
	return self:ExecuteFunction(fn :: (...any) -> ...any, ...)
end

function PublicMethods:IsRunning(): boolean
	local priv = Private[self]
	local t = self.RunnerThread :: thread?
	return t ~= nil and coroutine_status(t) ~= "dead"
end

function PublicMethods:GetThread(): thread?
	return self.RunnerThread :: thread?
end

function PublicMethods:Abort(): ()
	local priv = Private[self]
	local t = self.RunnerThread :: thread?
	if t and coroutine_status(t) ~= "dead" then
		coroutine_close(t)
		self.RunnerThread = nil
	end
end

--=====================
--// CONSTRUCTOR
--=====================

local baseServerRunner = script:WaitForChild("ServerRunner")    :: Script
local baseLocalRunner  = script:WaitForChild("LocalRunner")     :: LocalScript
local baseRunnerModule = script:WaitForChild("RunnerModule")    :: ModuleScript

function Exposed.new(sandbox: SandboxRef?): Class
	local isClient = RunService:IsClient()

	local moduleClone = baseRunnerModule:Clone() :: ModuleScript

	if isClient then
		local localPlayer = Players.LocalPlayer
		local playerScripts = localPlayer:WaitForChild("PlayerScripts") :: PlayerScripts
		moduleClone.Parent = playerScripts
	else
		moduleClone.Parent = ServerScriptService
	end

	local priv: Private = {
		Sandbox = sandbox,
		_runnerFn = nil,
		_runnerThread = nil,
	}

	local self: Public = {
		ScriptObject  = moduleClone,
		RunnerThread  = nil,
	}

	setmetatable(self, PublicAPI)
	Private[self] = priv

	if sandbox then
		pcall(function()
			(sandbox :: any):__redirectScript(moduleClone)
		end)
	end

	return self :: any
end

--=====================
--// EXPOSED MODULE
--=====================

return table.freeze({
	new = Exposed.new,
	makeRunnerFactory = makeRunnerFactory,
})