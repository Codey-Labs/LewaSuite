--!strict
--!optimize 2
--[[
????????????????????????????????????????????????????????????????????????????????
?  LewaBox.Activity                                                           ?
?  Typed activity tracking system. Records every sandboxed get/set/call event  ?
?  and can emit them as structured data or a human-readable report.           ?
?  Rewritten with Public/Private pattern.                                     ?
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
	Name: NameTracker,
}

type Private = {
	_history   : { Types.ActivityEntry },
	_poisonMap : Types.PoisonMap,
	_names     : { [any]: string },
}

export type Class = typeof(setmetatable({} :: Public, PublicAPI))
type ClassPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

-- NameTracker is a separate class used internally; we can also define it with the same pattern.
type NameTracker = {
	Track: (self: NameTracker, object: any, name: string?) -> (),
	Get: (self: NameTracker, object: any, specialMode: boolean?) -> string,
}

local NameTrackerMethods = {}
local NameTrackerMeta = { __index = NameTrackerMethods }

function NameTrackerMethods:Track(object: any, name: string?): ()
	local priv = Private[self]
	if object == nil then return end
	local realObj = priv._poisonMap.Real[object] or object
	if name then
		priv._names[realObj] = name
	end
end

function NameTrackerMethods:Get(object: any, specialMode: boolean?): string
	local priv = Private[self]
	if object == nil then return "<nil>" end

	local realObj = priv._poisonMap.Real[object] or object
	local names   = priv._names
	local typeName = typeof(realObj)

	if typeName == "string" then
		if specialMode then
			return string.format("%q", realObj :: string)
		end
		return realObj :: string
	elseif typeName == "number" then
		return tostring(realObj)
	end

	local nameStr = names[realObj] or tostring(realObj)
	local parts = { "<", typeName, " ", nameStr }
	if typeName == "Instance" then
		table.insert(parts, string.format(" %q", tostring(realObj)))
	end
	table.insert(parts, ">")
	return table.concat(parts)
end

local function newNameTracker(poisonMap: Types.PoisonMap): NameTracker
	local priv: Private = {
		_names    = setmetatable({} :: { [any]: string }, { __mode = "k" }),
		_poisonMap = poisonMap,
		_history  = {}, -- unused here
	}
	local self = setmetatable({} :: Public, NameTrackerMeta)
	Private[self] = priv
	return self :: any
end

--=====================
--// IMPORTS
--=====================

local Types = require(script.Parent:WaitForChild("Types"))
local Enums = Types.Enums
local ReportFormat = Enums.ReportFormat

--=====================
--// PUBLIC METHODS
--=====================

function PublicMethods:AddEntry(entry: Types.ActivityEntry): ()
	local priv = Private[self]
	table.insert(priv._history, entry)
end

function PublicMethods:Reset(): ()
	local priv = Private[self]
	priv._history = {}
end

function PublicMethods:GetHistory(): { Types.ActivityEntry }
	local priv = Private[self]
	return priv._history
end

function PublicMethods:Track(eventType: string, ...: any): ()
	local priv = Private[self]
	local recorder = self[eventType] :: EventRecorder?
	if recorder then
		recorder:Track(...)
	end
end

function PublicMethods:GenerateReport(format: Types.ReportFormat): string | { Types.ActivityEntry }
	local priv = Private[self]
	local history = priv._history

	if format == ReportFormat.Data then
		return history
	end

	if format == ReportFormat.H6x then
		local lines: { string } = table.create(#history)
		for _, entry in ipairs(history) do
			local parts: { string } = { entry.event }

			if entry.event == "get" or entry.event == "set" then
				table.insert(parts, string.format(
					"%s.%s = %s",
					entry.objectName or "?",
					entry.indexName  or "?",
					entry.valueName  or "?"
					))
			elseif entry.event == "getGlobal" or entry.event == "setGlobal" then
				table.insert(parts, string.format(
					"%s = %s",
					entry.indexName or "?",
					entry.valueName or "?"
					))
			elseif entry.event == "call" then
				local argNames    = entry.argNames    or {}
				local resultNames = entry.resultNames or {}
				table.insert(parts, string.format(
					"%s(%s)\n\treturn %s",
					entry.funcName or "?",
					table.concat(argNames, ", "),
					table.concat(resultNames, ", ")
					))
			end

			table.insert(lines, table.concat(parts, " "))
		end
		return table.concat(lines, "\n")
	end

	return "-- Lua report format not yet implemented"
end

--=====================
--// PRIVATE HELPERS for event recorders
--=====================

type EventRecorder = {
	Track: (self: EventRecorder, ...any) -> (),
}

local function makeCallRecorder(
	history: { Types.ActivityEntry },
	name: NameTracker,
	poisonMap: Types.PoisonMap
): EventRecorder
	return {
		Track = function(_self: EventRecorder, func: (...any) -> ...any, args: { any }, results: { any }): ()
			local nargs, _, rawName = debug.info(func, "an")
			name:Track(func, rawName)

			local argNames: { string } = table.create(#args)
			local resultNames: { string } = table.create(#results)

			for i = 1, args.n or #args do
				argNames[i] = name:Get(args[i], true)
			end
			for i = 1, results.n or #results do
				resultNames[i] = name:Get(results[i], true)
			end

			local entry: Types.ActivityEntry = {
				event       = "call",
				timestamp   = os.clock(),
				func        = func,
				funcName    = name:Get(func),
				rawName     = rawName,
				argNames    = argNames,
				resultNames = resultNames,
			}
			table.insert(history, entry)
		end,
	}
end

local function makeGetRecorder(
	history: { Types.ActivityEntry },
	name: NameTracker
): EventRecorder
	return {
		Track = function(_self: EventRecorder, object: any, index: any, value: any): ()
			name:Track(value, name:Get(index))
			local entry: Types.ActivityEntry = {
				event      = "get",
				timestamp  = os.clock(),
				object     = object,
				index      = index,
				value      = value,
				objectName = name:Get(object),
				indexName  = name:Get(index),
				valueName  = name:Get(value),
			}
			table.insert(history, entry)
		end,
	}
end

local function makeSetRecorder(
	history: { Types.ActivityEntry },
	name: NameTracker
): EventRecorder
	return {
		Track = function(_self: EventRecorder, object: any, index: any, value: any): ()
			name:Track(value, name:Get(index))
			local entry: Types.ActivityEntry = {
				event      = "set",
				timestamp  = os.clock(),
				object     = object,
				index      = index,
				value      = value,
				objectName = name:Get(object),
				indexName  = name:Get(index),
				valueName  = name:Get(value),
			}
			table.insert(history, entry)
		end,
	}
end

local function makeGetGlobalRecorder(
	history: { Types.ActivityEntry },
	name: NameTracker
): EventRecorder
	return {
		Track = function(_self: EventRecorder, index: any, value: any): ()
			name:Track(value, name:Get(index))
			local entry: Types.ActivityEntry = {
				event     = "getGlobal",
				timestamp = os.clock(),
				index     = index,
				value     = value,
				indexName = name:Get(index),
				valueName = name:Get(value),
			}
			table.insert(history, entry)
		end,
	}
end

local function makeSetGlobalRecorder(
	history: { Types.ActivityEntry },
	name: NameTracker
): EventRecorder
	return {
		Track = function(_self: EventRecorder, index: any, value: any): ()
			name:Track(value, name:Get(index))
			local entry: Types.ActivityEntry = {
				event     = "setGlobal",
				timestamp = os.clock(),
				index     = index,
				value     = value,
				indexName = name:Get(index),
				valueName = name:Get(value),
			}
			table.insert(history, entry)
		end,
	}
end

--=====================
--// CONSTRUCTOR
--=====================

function Exposed.new(poisonMap: Types.PoisonMap): Class
	local history: { Types.ActivityEntry } = {}
	local nameTracker = newNameTracker(poisonMap)

	local priv: Private = {
		_history   = history,
		_poisonMap = poisonMap,
		_names     = {}, -- actually stored in nameTracker's private
	}

	local self: Public = {
		Name      = nameTracker,
		Call      = makeCallRecorder(history, nameTracker, poisonMap),
		Get       = makeGetRecorder(history, nameTracker),
		Set       = makeSetRecorder(history, nameTracker),
		GetGlobal = makeGetGlobalRecorder(history, nameTracker),
		SetGlobal = makeSetGlobalRecorder(history, nameTracker),
	}

	setmetatable(self, PublicAPI)
	Private[self] = priv

	return self :: any
end

--=====================
--// EXPOSED MODULE
--=====================

return table.freeze({
	new = Exposed.new,
})