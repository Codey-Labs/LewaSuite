--!strict
--!optimize 2
-- Config and Settings types, defaults, and validation.

local Enums = require(script.Parent.Enums)
local Types = require(script.Parent.Types)
local Auth = require(script.Parent.Auth)
local Jar = require(script.Parent.Jar)
local Limiter = require(script.Parent.Limiter)
local Mock = require(script.Parent.Mock)
local URL = require(script.Parent.Internal.URL)
local Headers = require(script.Parent.Internal.Headers)
local EnumSets = require(script.Parent.Internal.EnumSets)

export type Config = {
	base: string?,
	headers: Types.Headers?,
	auth: Types.Auth?,
	timeout: number?,
	retries: number?,
	retryWait: number?,
	limiter: Limiter.Limiter?,
	cache: number?,
	maxBytes: number?,
	compress: Types.Compression?,
	cookies: Jar.Jar?,
	mock: Mock.Mock?,
}

export type Settings = {
	base: string?,
	headers: { Headers.Entry },
	auth: Types.Auth?,
	timeout: number?,
	retries: number,
	retryWait: number,
	limiter: Limiter.Limiter?,
	cache: number,
	maxBytes: number?,
	compress: Types.Compression,
	jar: Jar.Jar,
	mock: Mock.Mock?,
}

local CONFIG_KEYS: { [string]: boolean } = {
	base = true,
	headers = true,
	auth = true,
	timeout = true,
	retries = true,
	retryWait = true,
	limiter = true,
	cache = true,
	maxBytes = true,
	compress = true,
	cookies = true,
	mock = true,
}
table.freeze(CONFIG_KEYS)

local function isFinite(value: number): boolean
	return value == value and value ~= math.huge and value ~= -math.huge
end

local function checkTimeout(value: number?): number?
	if value == nil then
		return nil
	end
	if type(value) ~= "number" or not isFinite(value) or value % 1 ~= 0 or value < 1 or value > 30 then
		error("LewaHTTP.New: timeout must be a whole number from 1 to 30.", 3)
	end
	return value
end

local function checkRetries(value: number?): number?
	if value == nil then
		return nil
	end
	if type(value) ~= "number" or not isFinite(value) or value % 1 ~= 0 or value < 0 or value > 10 then
		error("LewaHTTP.New: retries must be a whole number from 0 to 10.", 3)
	end
	return value
end

local function checkRetryWait(value: number?): number?
	if value == nil then
		return nil
	end
	if type(value) ~= "number" or not isFinite(value) or value < 0 then
		error("LewaHTTP.New: retryWait must be a finite number 0 or more.", 3)
	end
	return value
end

local function checkCache(value: number?): number?
	if value == nil then
		return nil
	end
	if type(value) ~= "number" or not isFinite(value) or value < 0 then
		error("LewaHTTP.New: cache must be a finite number 0 or more.", 3)
	end
	return value
end

local function checkMaxBytes(value: number?): number?
	if value == nil then
		return nil
	end
	if type(value) ~= "number" or not isFinite(value) or value % 1 ~= 0 or value < 0 then
		error("LewaHTTP.New: maxBytes must be a whole number 0 or more.", 3)
	end
	return value
end

local function Validate(raw: Config?): Settings
	if raw ~= nil and type(raw) ~= "table" then
		error("LewaHTTP.New: config must be a table.", 2)
	end
	local config: Config = if raw ~= nil then raw else {}
	for key in pairs(config) do
		if type(key) ~= "string" or CONFIG_KEYS[key] ~= true then
			error("LewaHTTP.New: unknown config field " .. tostring(key) .. ".", 2)
		end
	end

	local base: string? = nil
	if config.base ~= nil then
		if type(config.base) ~= "string" then
			error("LewaHTTP.New: base must be an https URL string.", 2)
		end
		local result = URL.ValidateBase(config.base)
		if not result.OK then
			error("LewaHTTP.New: " .. (result.Error or "base is invalid."), 2)
		end
		base = result.Base
	end

	local normalizedHeaders = Headers.Normalize(config.headers)
	if not normalizedHeaders.OK then
		error("LewaHTTP.New: headers: " .. (normalizedHeaders.Error or "invalid headers."), 2)
	end

	local auth: Types.Auth? = nil
	if config.auth ~= nil then
		if not Auth.IsAuth(config.auth) then
			error("LewaHTTP.New: auth must be from LewaHTTP.Basic or LewaHTTP.Bearer.", 2)
		end
		auth = table.freeze({
			Kind = config.auth.Kind,
			Value = config.auth.Value,
		})
	end

	local timeout = checkTimeout(config.timeout)
	local retriesValue = checkRetries(config.retries)
	local retryWaitValue = checkRetryWait(config.retryWait)
	local cacheValue = checkCache(config.cache)
	local maxBytes = checkMaxBytes(config.maxBytes)

	if config.limiter ~= nil and not Limiter.Is(config.limiter) then
		error("LewaHTTP.New: limiter must be from LewaHTTP.Limiter.", 2)
	end
	local compress: Types.Compression = Enums.Compression.None
	if config.compress ~= nil then
		if not EnumSets.IsCompression(config.compress) then
			error("LewaHTTP.New: compress must be a LewaHTTP.Compression enum.", 2)
		end
		compress = config.compress
	end
	local jar: Jar.Jar
	if config.cookies == nil then
		jar = Jar.new()
	else
		if not Jar.Is(config.cookies) then
			error("LewaHTTP.New: cookies must be from LewaHTTP.Jar.", 2)
		end
		jar = config.cookies
	end
	if config.mock ~= nil and not Mock.Is(config.mock) then
		error("LewaHTTP.New: mock must be from LewaHTTP.Mock.", 2)
	end

	return {
		base = base,
		headers = normalizedHeaders.Entries,
		auth = auth,
		timeout = timeout,
		retries = retriesValue or 2,
		retryWait = retryWaitValue or 1,
		limiter = config.limiter,
		cache = cacheValue or 0,
		maxBytes = maxBytes,
		compress = compress,
		jar = jar,
		mock = config.mock,
	}
end

return table.freeze({
	Validate = Validate,
})
