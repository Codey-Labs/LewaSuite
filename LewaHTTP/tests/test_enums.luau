local Harness = require("./harness")
local L = Harness.LoadMain()
local E = L.Enums
local suite = Harness.suite("enums")

suite:check(L.Version == "1.0.0", "version")
suite:check(table.isfrozen(E), "Enums frozen")

local groups = {
	Methods = { "Get", "Post", "Put", "Patch", "Delete", "Head", "Options" },
	Errors = {
		"HttpStatus",
		"Timeout",
		"Network",
		"HttpDisabled",
		"RateLimited",
		"TooLarge",
		"BadURL",
		"BadHeader",
		"BadBody",
		"BadOptions",
	},
	RetryReasons = { "Timeout", "Network", "RateLimited", "RequestTimeout", "ServerError" },
	AuthKinds = { "Basic", "Bearer" },
	Compression = { "None", "Gzip" },
}

local all = {}
for groupName, names in pairs(groups) do
	local group = E[groupName]
	suite:check(type(group) == "table", groupName .. " is a table")
	suite:check(table.isfrozen(group), groupName .. " is frozen")
	for _, name in ipairs(names) do
		local value = group[name]
		suite:check(value ~= nil, groupName .. "." .. name .. " exists")
		suite:check(type(value) == "userdata", groupName .. "." .. name .. " is userdata")
		suite:eq(tostring(value), "LewaHTTP." .. groupName .. "." .. name, "label " .. groupName .. "." .. name)
		suite:eq(value, group[name], "identity " .. groupName .. "." .. name)
		suite:check(all[value] == nil, "unique " .. groupName .. "." .. name)
		all[value] = true
	end
end

suite:check(E.Methods.Get ~= E.Errors.Timeout, "groups do not compare equal")
suite:check(E.AuthKinds.Basic ~= E.AuthKinds.Bearer, "auth kinds differ")
suite:check(E.Compression.None ~= E.Compression.Gzip, "compression differ")

local EnumSets = Harness.loadFile("Internal/EnumSets")
suite:check(EnumSets.IsMethod(E.Methods.Get) == true, "IsMethod true")
suite:check(EnumSets.IsMethod(E.Errors.Timeout) == false, "IsMethod false for error")
suite:check(EnumSets.IsMethod(nil) == false, "IsMethod false for nil")
suite:check(EnumSets.IsError(E.Errors.TooLarge) == true, "IsError true")
suite:check(EnumSets.IsRetryReason(E.RetryReasons.ServerError) == true, "IsRetryReason true")
suite:check(EnumSets.IsAuthKind(E.AuthKinds.Bearer) == true, "IsAuthKind true")
suite:check(EnumSets.IsCompression(E.Compression.Gzip) == true, "IsCompression true")
suite:check(EnumSets.IsCompression(E.Methods.Get) == false, "IsCompression false for method")

assert(suite:report())
