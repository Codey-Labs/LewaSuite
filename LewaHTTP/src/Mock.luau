--!strict
--!optimize 2
-- Scriptable mock transport for tests.

local Clock = require(script.Parent.Support.Clock)
local Enums = require(script.Parent.Enums)
local EnumSets = require(script.Parent.Internal.EnumSets)
local Types = require(script.Parent.Types)
local Transport = require(script.Parent.Internal.Transport)

type ReplyFunction = (request: Types.MockRequest) -> Types.MockReply
type ReplyInput = Types.MockReply | ReplyFunction

type Registration = {
	Method: Types.Method,
	Pattern: string,
	Reply: ReplyInput,
}

--[=[
	A scriptable mock transport for tests. Pass it to a session with `mock`.

	@class Mock
]=]
local PublicMethods, PrivateMethods = {}, {}
local PublicAPI, PrivateAPI = { __index = PublicMethods }, { __index = PrivateMethods }

type Public = {}
type Private = {
	registrations: { Registration },
	calls: { Types.MockCall },
}

export type Mock = typeof(setmetatable({} :: Public, PublicAPI))
type MockPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

local Private = setmetatable({} :: { [Mock]: MockPrivate }, { __mode = "k" })
local Exposed = {}

local ALLOWED_REPLY_KEYS: { [string]: boolean } = {
	Status = true,
	StatusText = true,
	Headers = true,
	Body = true,
	Delay = true,
	Error = true,
	ErrorText = true,
}

local METHOD_LABEL: { [Types.Method]: string } = table.freeze({
	[Enums.Methods.Get] = "GET",
	[Enums.Methods.Post] = "POST",
	[Enums.Methods.Put] = "PUT",
	[Enums.Methods.Patch] = "PATCH",
	[Enums.Methods.Delete] = "DELETE",
	[Enums.Methods.Head] = "HEAD",
	[Enums.Methods.Options] = "OPTIONS",
})

local function isFinite(value: number): boolean
	return value == value and value ~= math.huge and value ~= -math.huge
end

local function checkReply(reply: Types.MockReply): (boolean, string?)
	if type(reply) ~= "table" then
		return false, "reply must be a table or function."
	end
	for key in pairs(reply) do
		if type(key) ~= "string" or ALLOWED_REPLY_KEYS[key] ~= true then
			return false, "unknown reply field " .. tostring(key) .. "."
		end
	end
	if reply.Status ~= nil then
		local status = reply.Status
		if type(status) ~= "number" or not isFinite(status) or status % 1 ~= 0 or status < 100 or status > 599 then
			return false, "reply Status must be a whole number from 100 to 599."
		end
	end
	if reply.StatusText ~= nil and type(reply.StatusText) ~= "string" then
		return false, "reply StatusText must be a string."
	end
	if reply.Body ~= nil and type(reply.Body) ~= "string" then
		return false, "reply Body must be a string."
	end
	if reply.Delay ~= nil then
		local delay = reply.Delay
		if type(delay) ~= "number" or not isFinite(delay) or delay < 0 then
			return false, "reply Delay must be a finite number 0 or more."
		end
	end
	if reply.Error ~= nil and not EnumSets.IsError(reply.Error) then
		return false, "reply Error must be a LewaHTTP.Errors enum."
	end
	if reply.ErrorText ~= nil and type(reply.ErrorText) ~= "string" then
		return false, "reply ErrorText must be a string."
	end
	if reply.Headers ~= nil then
		local headers = reply.Headers
		if type(headers) ~= "table" then
			return false, "reply Headers must be a table."
		end
		for key, value in pairs(headers) do
			if type(key) ~= "string" or type(value) ~= "string" then
				return false, "reply header names and values must be strings."
			end
		end
	end
	return true, nil
end

local function copyHeaders(headers: Types.Headers): Types.Headers
	local copy: Types.Headers = {}
	for key, value in pairs(headers) do
		copy[key] = value
	end
	return copy
end

local function copyRequest(request: Types.MockRequest): Types.MockRequest
	return {
		Method = request.Method,
		URL = request.URL,
		Headers = copyHeaders(request.Headers),
		Body = request.Body,
		Timeout = request.Timeout,
		Compress = request.Compress,
	}
end

local function copyResponseHeaders(headers: Types.ResponseHeaders?): Types.ResponseHeaders
	local copy: Types.ResponseHeaders = {}
	if headers ~= nil then
		for key, value in pairs(headers) do
			if type(key) == "string" and type(value) == "string" then
				copy[key] = value
			end
		end
	end
	return copy
end

local function matches(pattern: string, url: string): boolean
	if string.sub(pattern, -1) == "*" then
		local prefix = string.sub(pattern, 1, #pattern - 1)
		return string.sub(url, 1, #prefix) == prefix
	end
	return pattern == url
end

--[=[
	Registers a reply table or function for a method and URL pattern. A pattern
	ending in `*` matches by prefix. Adding the same method and pattern replaces
	the old reply.

	@within Mock
	@param method Method
	@param urlPattern string
	@param reply MockReply | (MockRequest) -> MockReply
]=]
function PublicMethods.Reply(self: Mock, method: Types.Method, urlPattern: string, reply: ReplyInput): ()
	if not EnumSets.IsMethod(method) then
		error("LewaHTTP.Mock: reply method must be a LewaHTTP.Methods enum.", 2)
	end
	if type(urlPattern) ~= "string" or urlPattern == "" then
		error("LewaHTTP.Mock: url pattern must be a non-empty string.", 2)
	end
	if type(reply) ~= "table" and type(reply) ~= "function" then
		error("LewaHTTP.Mock: reply must be a table or a function.", 2)
	end
	if type(reply) == "table" then
		local ok, err = checkReply(reply :: Types.MockReply)
		if not ok then
			error("LewaHTTP.Mock: " .. (err or "invalid reply."), 2)
		end
	end
	local private = Private[self]
	local registrations = private.registrations
	for i = 1, #registrations do
		local registration = registrations[i]
		if registration.Method == method and registration.Pattern == urlPattern then
			registration.Reply = reply
			return
		end
	end
	registrations[#registrations + 1] = {
		Method = method,
		Pattern = urlPattern,
		Reply = reply,
	}
end

--[=[
	Registers a failing reply. The default error is `Enums.Errors.Network`.

	@within Mock
	@param method Method
	@param urlPattern string
	@param errorCode ErrorCode?
	@param errorText string?
]=]
function PublicMethods.Fail(
	self: Mock,
	method: Types.Method,
	urlPattern: string,
	errorCode: Types.ErrorCode?,
	errorText: string?
): ()
	if errorCode ~= nil and not EnumSets.IsError(errorCode) then
		error("LewaHTTP.Mock: fail error must be a LewaHTTP.Errors enum.", 2)
	end
	if errorText ~= nil and type(errorText) ~= "string" then
		error("LewaHTTP.Mock: fail error text must be a string.", 2)
	end
	PublicMethods.Reply(self, method, urlPattern, {
		Error = errorCode or Enums.Errors.Network,
		ErrorText = errorText,
	})
end

--[=[
	Returns copies of the requests the mock has received.

	@within Mock
	@return { MockCall }
]=]
function PublicMethods.Calls(self: Mock): { Types.MockCall }
	local private = Private[self]
	local calls = private.calls
	local copies = table.create(#calls)
	for i = 1, #calls do
		copies[i] = copyRequest(calls[i])
	end
	return copies
end

--[=[
	Removes all replies and clears the call log.

	@within Mock
]=]
function PublicMethods.Clear(self: Mock): ()
	local private = Private[self]
	private.registrations = {}
	private.calls = {}
end

--[=[
	Sends a request through the mock transport. Used by sessions.

	@within Mock
	@ignore
]=]
function PublicMethods.Send(self: Mock, request: Types.MockRequest): Transport.TransportReply
	local private = Private[self]
	private.calls[#private.calls + 1] = copyRequest(request)
	local registrations = private.registrations
	for i = 1, #registrations do
		local registration = registrations[i]
		if registration.Method == request.Method and matches(registration.Pattern, request.URL) then
			local resolved: Types.MockReply
			local registered = registration.Reply
			if type(registered) == "function" then
				local ok, result = pcall(registered, copyRequest(request))
				if not ok then
					return {
						OK = false,
						Error = Enums.Errors.Network,
						ErrorText = "Mock reply function failed: " .. tostring(result),
					}
				end
				if type(result) ~= "table" then
					return {
						OK = false,
						Error = Enums.Errors.Network,
						ErrorText = "Mock reply function must return a table.",
					}
				end
				local checked, checkError = checkReply(result :: Types.MockReply)
				if not checked then
					return {
						OK = false,
						Error = Enums.Errors.Network,
						ErrorText = "Mock reply function returned an invalid reply: " .. (checkError or ""),
					}
				end
				resolved = result :: Types.MockReply
			else
				resolved = registered :: Types.MockReply
			end
			if resolved.Delay ~= nil and (resolved.Delay :: number) > 0 then
				Clock.Sleep(resolved.Delay :: number)
			end
			if resolved.Error ~= nil then
				return {
					OK = false,
					Error = resolved.Error,
					ErrorText = resolved.ErrorText or "",
				}
			end
			return {
				OK = true,
				Status = resolved.Status or 200,
				StatusText = resolved.StatusText or "",
				Headers = copyResponseHeaders(resolved.Headers),
				Body = resolved.Body or "",
			}
		end
	end
	return {
		OK = false,
		Error = Enums.Errors.Network,
		ErrorText = "Mock: no reply for " .. METHOD_LABEL[request.Method] .. " " .. request.URL,
	}
end

--[=[
	Creates an empty mock transport.

	@within Mock
	@return Mock
]=]
function Exposed.new(): Mock
	local self = setmetatable({} :: Public, PublicAPI)
	local private = setmetatable(
		{
			registrations = {},
			calls = {},
		} :: Private,
		PrivateAPI
	)
	Private[self] = private
	return self
end

--[=[
	Returns true when value is a Mock.

	@within Mock
	@ignore
]=]
function Exposed.Is(value: Mock?): boolean
	if value == nil then
		return false
	end
	return Private[value] ~= nil
end

table.freeze(PublicAPI)
table.freeze(PrivateAPI)

return table.freeze(Exposed)
