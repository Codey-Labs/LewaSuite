--!strict
--!optimize 2
--[[
????????????????????????????????????????????????????????????????????????????????
?  LewaBox.Environment                                                        ?
?  Typed environment proxy. Wraps a base env table in a metatabled proxy that  ?
?  intercepts global reads/writes for activity tracking, property descriptors, ?
?  readonly enforcement, and POISONS returned values.                         ?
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
	env   : { [string]: any },
	subenv: { [string]: any },
}

type Private = {
	properties     : { [string]: Types.PropertyDescriptor },
	subEnv         : { [string]: any },
	sandbox        : any?, -- SandboxRef
	readonlyGlobals: boolean,
	exemptGlobals: { [string]: boolean },
}

export type Class = typeof(setmetatable({} :: Public, PublicAPI))
type ClassPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

type SandboxRef = {
	ActivityEvent: (self: any, eventType: string, ...any) -> (),
	Poison       : (self: any, value: any) -> any,
	IsGlobalBlacklisted: (self: any, name: string) -> boolean,
}

--=====================
--// IMPORTS
--=====================

local Types = require(script.Parent:WaitForChild("Types"))
local Reflector = require(script.Parent:WaitForChild("Reflector"))

local envStateMap: { [any]: ClassPrivate } = setmetatable(
{} :: { [any]: ClassPrivate },
{ __mode = "k" }
)

--=====================
--// ENV METATABLE
--=====================

local envMeta: { [string]: any } = {
	__index = function(env: any, index: string): any
		local priv = envStateMap[env]
		if not priv then return nil end

		local prop = priv.properties[index]
		if prop then
			if prop.get then
				return prop.get(prop)
			end
			return prop.value
		end

		if priv.sandbox and priv.sandbox:IsGlobalBlacklisted(index) and not priv.exemptGlobals[index] then
			error(string.format("LewaBox: access to blacklisted global %q is blocked", index), 2)
		end

		local value = priv.subEnv[index]

		if priv.sandbox then
			priv.sandbox:ActivityEvent("GetGlobal", index, value)
			-- ⚡ CRITICAL: Poison the returned value so it goes through the sandbox proxy
			value = priv.sandbox:Poison(value, nil, 0) --THATS HERE
		end

		return value
	end,

	__newindex = function(env: any, index: string, value: any): ()
		local priv = envStateMap[env]
		if not priv then return end

		if priv.readonlyGlobals then
			error(
				string.format("LewaBox: attempt to write global %q in read-only environment", index),
				2
			)
		end

		local prop = priv.properties[index]
		if prop then
			if prop.set then
				prop.set(prop, value)
				return
			end
			if prop.writeable and prop.configurable then
				prop.value = value
			end
			return
		end

		if priv.sandbox and priv.sandbox:IsGlobalBlacklisted(index) and not priv.exemptGlobals[index] then
			error(string.format("LewaBox: access to blacklisted global %q is blocked", index), 2)
		end

		if priv.sandbox then
			priv.sandbox:ActivityEvent("SetGlobal", index, value)
		end

		priv.subEnv[index] = value
	end,
}

--=====================
--// PUBLIC METHODS
--=====================

function PublicMethods:Apply(target: ((...any) -> ...any) | number): ((...any) -> ...any) | number
	local priv = Private[self]
	if not priv then return target end

	if type(target) == "number" and target > 0 then
		target = (target :: number) + 1
	end
	return setfenv(target :: any, self.env) :: any
end

function PublicMethods:DefineProperty(name: string, descriptor: Types.PropertyDescriptor): ()
	local priv = Private[self]
	if priv then
		priv.properties[name] = descriptor
	end
end

function PublicMethods:DefineProperties(descriptors: { [string]: Types.PropertyDescriptor }): ()
	for name, desc in pairs(descriptors) do
		self:DefineProperty(name, desc)
	end
end

function PublicMethods:GetProperty(name: string): Types.PropertyDescriptor?
	local priv = Private[self]
	return priv and priv.properties[name] or nil
end

function PublicMethods:RemoveProperty(name: string): ()
	local priv = Private[self]
	if priv then
		priv.properties[name] = nil
	end
end

function PublicMethods:HasProperty(name: string): boolean
	local priv = Private[self]
	return priv ~= nil and priv.properties[name] ~= nil
end

function PublicMethods:Snapshot(): { [string]: Types.PropertyDescriptor }
	local priv = Private[self]
	if not priv then return {} end
	local snap: { [string]: Types.PropertyDescriptor } = {}
	for k, v in pairs(priv.properties) do
		snap[k] = v
	end
	return table.freeze(snap)
end

function PublicMethods:SetGlobal(name: string, value: any): ()
	local priv = Private[self]
	if priv then
		priv.subEnv[name] = value
	end
end

function PublicMethods:GetGlobal(name: string): any
	local priv = Private[self]
	local value = priv and priv.subEnv[name] or nil
	if priv and priv.sandbox and value ~= nil then
		value = priv.sandbox:Poison(value, nil, 0)
	end
	return value
end

function PublicMethods:RemoveGlobal(name: string): ()
	local priv = Private[self]
	if priv then
		priv.subEnv[name] = nil
	end
end

function PublicMethods:GetAllGlobals(): { [string]: any }
	local priv = Private[self]
	if not priv then return {} end
	local snap: { [string]: any } = {}
	for k, v in pairs(priv.subEnv) do
		snap[k] = v
	end
	return table.freeze(snap)
end

function PublicMethods:MergeGlobals(tbl: { [string]: any }): ()
	local priv = Private[self]
	if not priv then return end
	for k, v in pairs(tbl) do
		priv.subEnv[k] = v
	end
end

function PublicMethods:Isolate(): { [string]: any }
	local priv = Private[self]
	local copy: { [string]: any } = setmetatable({}, getmetatable(priv.subEnv))
	for k, v in pairs(priv.subEnv) do
		copy[k] = v
	end
	priv.subEnv = copy
	self.subenv = copy
	return copy
end

function PublicMethods:SetReadonly(state: boolean): ()
	local priv = Private[self]
	if priv then
		priv.readonlyGlobals = state
	end
end

--=====================
--// CONSTRUCTOR
--=====================

local envCache: { [any]: Class } = setmetatable(
{} :: { [any]: Class },
{ __mode = "v" }
)

function Exposed.new(sandbox: SandboxRef?, subEnvironment: { [string]: any }, readonlyGlobals: boolean?, exemptGlobals: { [string]: boolean }?): Class
	local priv: Private = {
		properties      = {},
		subEnv          = subEnvironment,
		sandbox         = sandbox,
		readonlyGlobals = readonlyGlobals == true,
		exemptGlobals   = exemptGlobals or {},
	}

	local proxyMeta = { __index = envMeta.__index, __newindex = envMeta.__newindex }
	local env: { [string]: any } = setmetatable({}, proxyMeta) :: { [string]: any }

	envStateMap[env] = priv
	table.freeze(env)
	proxyMeta.__metatable = false
	table.freeze(proxyMeta)

	local self: Public = {
		env    = env,
		subenv = subEnvironment,
	}

	setmetatable(self, PublicAPI)
	Private[self] = priv


	return self :: any
end

--=====================
--// EXPOSED MODULE
--=====================

function Exposed.SetInternal(envProxy: any, name: string, value: any): ()
	local priv = envStateMap[envProxy]
	if not priv then
		error("LewaBox: invalid environment proxy", 2)
	end
	priv.properties[name] = {
		value = value,
		writeable = false,
		configurable = false,
	}
end
return table.freeze({
	new = Exposed.new,
	SetInternal = Exposed.SetInternal,
})