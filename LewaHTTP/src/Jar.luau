--!strict
--!optimize 2
-- Cookie jar class. Operations never yield and never throw for bad data.

local Clock = require(script.Parent.Support.Clock)
local Types = require(script.Parent.Types)
local Cookies = require(script.Parent.Internal.Cookies)
local Headers = require(script.Parent.Internal.Headers)
local URL = require(script.Parent.Internal.URL)

--[=[
	A cookie jar. Pass it to a session with `cookies` to share cookies between
	sessions. Operations never yield and never throw for bad data.

	@class Jar
]=]
local PublicMethods, PrivateMethods = {}, {}
local PublicAPI, PrivateAPI = { __index = PublicMethods }, { __index = PrivateMethods }

type Public = {}
type Private = {
	cookies: { Types.Cookie },
}

export type Jar = typeof(setmetatable({} :: Public, PublicAPI))
type JarPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

local Private = setmetatable({} :: { [Jar]: JarPrivate }, { __mode = "k" })
local Exposed = {}

local function validHost(host: string): string?
	if type(host) ~= "string" or host == "" then
		return nil
	end
	local lower = string.lower(host)
	if string.find(lower, "[^a-z0-9%.%-]") ~= nil then
		return nil
	end
	if string.sub(lower, 1, 1) == "." or string.sub(lower, -1) == "." or string.find(lower, "..", 1, true) ~= nil then
		return nil
	end
	if string.find(lower, "%w") == nil then
		return nil
	end
	return lower
end

local function validValue(value: string): boolean
	if type(value) ~= "string" then
		return false
	end
	if string.find(value, "[%z\1-\31\127]") ~= nil then
		return false
	end
	if string.find(value, ";", 1, true) ~= nil then
		return false
	end
	return true
end

local function copyCookie(cookie: Types.Cookie): Types.Cookie
	return {
		Name = cookie.Name,
		Value = cookie.Value,
		Domain = cookie.Domain,
		HostOnly = cookie.HostOnly,
		Path = cookie.Path,
		Secure = cookie.Secure,
		HttpOnly = cookie.HttpOnly,
		ExpiresAt = cookie.ExpiresAt,
	}
end

function PrivateMethods.PruneExpired(self: JarPrivate, nowEpoch: number): ()
	local cookies = self.cookies
	for i = #cookies, 1, -1 do
		local expiresAt = cookies[i].ExpiresAt
		if expiresAt ~= nil and expiresAt <= nowEpoch then
			table.remove(cookies, i)
		end
	end
end

function PrivateMethods.RemoveIdentity(
	self: JarPrivate,
	name: string,
	domain: string,
	hostOnly: boolean,
	path: string
): boolean
	local cookies = self.cookies
	local removed = false
	for i = #cookies, 1, -1 do
		local cookie = cookies[i]
		if cookie.Name == name and cookie.Domain == domain and cookie.HostOnly == hostOnly and cookie.Path == path then
			table.remove(cookies, i)
			removed = true
		end
	end
	return removed
end

--[=[
	Returns the value of a cookie by name, or nil when it is missing or expired.

	@within Jar
	@param name string
	@return string?
]=]
function PublicMethods.Get(self: Jar, name: string): string?
	if type(name) ~= "string" then
		return nil
	end
	local private = Private[self]
	local now = Clock.Epoch()
	private:PruneExpired(now)
	local cookies = private.cookies
	for i = #cookies, 1, -1 do
		local cookie = cookies[i]
		if cookie.Name == name and (cookie.ExpiresAt == nil or cookie.ExpiresAt > now) then
			return cookie.Value
		end
	end
	return nil
end

--[=[
	Stores a host-only cookie. Returns false for a bad host, name, or value.

	@within Jar
	@param host string
	@param name string
	@param value string
	@return boolean
]=]
function PublicMethods.Set(self: Jar, host: string, name: string, value: string): boolean
	local domain = validHost(host)
	if domain == nil then
		return false
	end
	if type(name) ~= "string" or not Headers.IsToken(name) then
		return false
	end
	if not validValue(value) then
		return false
	end
	local private = Private[self]
	private:RemoveIdentity(name, domain, true, "/")
	private.cookies[#private.cookies + 1] = {
		Name = name,
		Value = value,
		Domain = domain,
		HostOnly = true,
		Path = "/",
		Secure = true,
		HttpOnly = false,
		ExpiresAt = nil,
	}
	return true
end

--[=[
	Removes every cookie with the given name. Returns true when one or more were removed.

	@within Jar
	@param name string
	@return boolean
]=]
function PublicMethods.Remove(self: Jar, name: string): boolean
	if type(name) ~= "string" then
		return false
	end
	local cookies = Private[self].cookies
	local removed = false
	for i = #cookies, 1, -1 do
		if cookies[i].Name == name then
			table.remove(cookies, i)
			removed = true
		end
	end
	return removed
end

--[=[
	Removes all cookies from the jar.

	@within Jar
]=]
function PublicMethods.Clear(self: Jar): ()
	local cookies = Private[self].cookies
	for i = #cookies, 1, -1 do
		cookies[i] = nil
	end
end

--[=[
	Returns copies of all cookies stored in the jar.

	@within Jar
	@return { Cookie }
]=]
function PublicMethods.All(self: Jar): { Types.Cookie }
	local private = Private[self]
	private:PruneExpired(Clock.Epoch())
	local cookies = private.cookies
	local copies = table.create(#cookies)
	for i = 1, #cookies do
		copies[i] = copyCookie(cookies[i])
	end
	return copies
end

--[=[
	Returns how many cookies the jar holds.

	@within Jar
	@return number
]=]
function PublicMethods.Count(self: Jar): number
	local private = Private[self]
	private:PruneExpired(Clock.Epoch())
	return #private.cookies
end

--[=[
	Reads Set-Cookie reply headers and applies them to the jar.

	@within Jar
	@ignore
]=]
function PublicMethods.Capture(self: Jar, url: string, headers: Types.ResponseHeaders, nowEpoch: number): ()
	if type(url) ~= "string" or type(headers) ~= "table" then
		return
	end
	local private = Private[self]
	private:PruneExpired(nowEpoch)
	local parsed = URL.Parse(url)
	for key, value in pairs(headers) do
		if type(key) == "string" and string.lower(key) == "set-cookie" and type(value) == "string" then
			local list = Cookies.ParseSetCookie(value, parsed.Host, parsed.Path, nowEpoch)
			for i = 1, #list do
				local item = list[i]
				local cookie = item.Cookie
				private:RemoveIdentity(cookie.Name, cookie.Domain, cookie.HostOnly, cookie.Path)
				if not item.Delete then
					private.cookies[#private.cookies + 1] = cookie
				end
			end
		end
	end
end

--[=[
	Builds the Cookie request header for a URL.

	@within Jar
	@ignore
]=]
function PublicMethods.HeaderFor(self: Jar, url: string, nowEpoch: number): string?
	if type(url) ~= "string" then
		return nil
	end
	local private = Private[self]
	private:PruneExpired(nowEpoch)
	local parsed = URL.Parse(url)
	return Cookies.BuildHeader(private.cookies, parsed.Host, parsed.Path, nowEpoch)
end

--[=[
	Creates a new empty jar.

	@within Jar
	@return Jar
]=]
function Exposed.new(): Jar
	local self = setmetatable({} :: Public, PublicAPI)
	local private = setmetatable({ cookies = {} } :: Private, PrivateAPI)
	Private[self] = private
	return self
end

--[=[
	Returns true when value is a Jar.

	@within Jar
	@ignore
]=]
function Exposed.Is(value: Jar?): boolean
	if value == nil then
		return false
	end
	return Private[value] ~= nil
end

table.freeze(PublicAPI)
table.freeze(PrivateAPI)

return table.freeze(Exposed)
