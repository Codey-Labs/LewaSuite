--!strict
--!optimize 2
-- Basic and Bearer auth helpers. Bad setup arguments throw.

local Types = require(script.Parent.Types)
local Enums = require(script.Parent.Enums)
local EnumSets = require(script.Parent.Internal.EnumSets)
local Base64 = require(script.Parent.Internal.Base64)

--[=[
	Auth helpers. Auth values are frozen tables with a `Kind` enum and a full
	Authorization header `Value`.

	@class Auth
]=]
local Auth = {}

--[=[
	Builds a Basic auth value. Throws for a non-string user or password, or a
	colon in the user.

	@within Auth
	@param user string
	@param password string
	@return Auth
]=]
function Auth.Basic(user: string, password: string): Types.Auth
	if type(user) ~= "string" or type(password) ~= "string" then
		error("LewaHTTP.Basic: user and password must be strings.", 2)
	end
	if string.find(user, ":", 1, true) ~= nil then
		error("LewaHTTP.Basic: user cannot contain a colon.", 2)
	end
	local value = "Basic " .. Base64.Encode(user .. ":" .. password)
	return table.freeze({
		Kind = Enums.AuthKinds.Basic,
		Value = value,
	})
end

--[=[
	Builds a Bearer auth value. Throws for a non-string, empty, or newline token.

	@within Auth
	@param token string
	@return Auth
]=]
function Auth.Bearer(token: string): Types.Auth
	if type(token) ~= "string" then
		error("LewaHTTP.Bearer: token must be a string.", 2)
	end
	if token == "" then
		error("LewaHTTP.Bearer: token cannot be empty.", 2)
	end
	if string.find(token, "[\r\n]") ~= nil then
		error("LewaHTTP.Bearer: token cannot contain CR or LF.", 2)
	end
	return table.freeze({
		Kind = Enums.AuthKinds.Bearer,
		Value = "Bearer " .. token,
	})
end

--[=[
	Returns true when value has a valid auth shape.

	@within Auth
	@ignore
]=]
function Auth.IsAuth(value: Types.Auth?): boolean
	if value == nil or type(value) ~= "table" then
		return false
	end
	if not EnumSets.IsAuthKind(value.Kind) then
		return false
	end
	local header = value.Value
	if type(header) ~= "string" or string.find(header, "[\r\n]") ~= nil then
		return false
	end
	return true
end

return table.freeze(Auth)
