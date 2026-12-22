--!strict
--!optimize 2
--[[
????????????????????????????????????????????????????????????????????????????????
?  LewaBox.Reflector                                                          ?
?  Typed metamethod bridge. Builds a metatable that proxies all metamethod     ?
?  operations through to a real underlying value, with optional sandbox        ?
?  environment injection on each handler.                                     ?
?  Rewritten with Public/Private pattern (though it's mostly functional).      ?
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

type Public = {}

type Private = {}

export type Class = typeof(setmetatable({} :: Public, PublicAPI))
type ClassPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

type SandboxRef = {
	Import          : (self: any, object: any) -> any,
	BaseEnvironment : { Apply: (self: any, target: any) -> any }?,
}

--=====================
--// IMPORTS
--=====================

local proxyRegistry: { [any]: boolean } = setmetatable(
{} :: { [any]: boolean },
{ __mode = "k" }
)

--=====================
--// REFLECTOR PROTO
--=====================

local ReflectorProto = {
	__concat = function(real: any, value: any): any return real .. value end,
	__unm    = function(real: any): any return -real end,
	__add    = function(real: any, value: any): any return real + value end,
	__sub    = function(real: any, value: any): any return real - value end,
	__mul    = function(real: any, value: any): any return real * value end,
	__div    = function(real: any, value: any): any return real / value end,
	__idiv   = function(real: any, value: any): any return real // value end,
	__mod    = function(real: any, value: any): any return real % value end,
	__pow    = function(real: any, value: any): any return real ^ value end,
	__tostring = function(real: any): string return tostring(real) end,
	__eq     = function(real: any, value: any): boolean return real == value end,
	__lt     = function(real: any, value: any): boolean return real < value end,
	__le     = function(real: any, value: any): boolean return real <= value end,
	__len    = function(real: any): number return #real end, --RIGHT HERE FOR SOME REASON LINE 66
	__iter   = function(real: any): any
		local mt = getmetatable(real)
		if type(mt) == "table" and type(mt.__iter) == "function" then
			return mt.__iter(real)
		end
		return next, real, nil
	end,
}

--=====================
--// CONSTRUCTOR (for when a class instance is needed)
--=====================

function Exposed.new(): Class
	local self = setmetatable({} :: Public, PublicAPI)
	Private[self] = {} :: Private
	return self :: any
end

--=====================
--// PUBLIC METHODS (these expect self as first arg)
--=====================

-- newReflector: builds a metatable that reflects all metamethod calls to `real`.
function PublicMethods:newReflector(real: any, sandbox: SandboxRef?): { [string]: any }
	local meta: { [string]: any } = {
		__index    = real,
		__newindex = real,
		__call     = real,
		__metatable = getmetatable(real),
	}

	-- Build each metamethod handler
	for _, name in ipairs({
		"__concat", "__unm", "__add", "__sub", "__mul",
		"__div", "__idiv", "__mod", "__pow", "__eq", "__lt",
		"__iter",
		"__le", "__len",
		}) do
		local protoFn = ReflectorProto[name]
		if protoFn then
			if sandbox and sandbox.BaseEnvironment then
				meta[name] = sandbox:Import(function(object: any, ...: any): any
					return protoFn(real, ...)
				end)
			else
				meta[name] = function(object: any, ...: any): any
					return protoFn(real, ...)
				end
			end
		end
	end

	-- __tostring for all types
	if sandbox and sandbox.BaseEnvironment then
		meta.__tostring = sandbox:Import(function(object: any): string
			return ReflectorProto.__tostring(real)
		end)
	else
		meta.__tostring = function(object: any): string
			return ReflectorProto.__tostring(real)
		end
	end

	return meta
end

-- from: merges an existing metatable on top of a newly-built reflector.
function PublicMethods:fromReflector(real: any, meta: { [string]: any }, sandbox: SandboxRef?): { [string]: any }
	local reflector = self:newReflector(real, sandbox)
	local result = reflector
	for k, v in pairs(meta) do
		result[k] = v
	end
	return result
end

function PublicMethods:isProxy(value: any): boolean
	return proxyRegistry[value] == true
end

function PublicMethods:registerProxy(proxy: any): ()
	proxyRegistry[proxy] = true
end

--=====================
--// STATIC EXPORTS (no self needed)
--=====================

-- We create a static instance to call the methods with self
local _static = Exposed.new()

local module = {
	new = function(...)
		return _static:newReflector(...)
	end,
	from = function(...)
		return _static:fromReflector(...)
	end,
	isProxy = function(...)
		return _static:isProxy(...)
	end,
	registerProxy = function(...)
		return _static:registerProxy(...)
	end,
}

return table.freeze(module)