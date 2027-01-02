--!strict
--!optimize 2
-- Token bucket rate limiter. State lives on the object, so sessions can share it.

local Clock = require(script.Parent.Support.Clock)

--[=[
	A token bucket rate limiter. Share one limiter between sessions to keep their
	combined request rate under a limit.

	@class Limiter
]=]
local PublicMethods, PrivateMethods = {}, {}
local PublicAPI, PrivateAPI = { __index = PublicMethods }, { __index = PrivateMethods }

type Public = {}
type Private = {
	ratePerSecond: number,
	capacity: number,
	tokens: number,
	lastTime: number,
}

export type Limiter = typeof(setmetatable({} :: Public, PublicAPI))
type LimiterPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

local Private = setmetatable({} :: { [Limiter]: LimiterPrivate }, { __mode = "k" })
local Exposed = {}

local function isFinite(value: number): boolean
	return value == value and value ~= math.huge and value ~= -math.huge
end

function PrivateMethods.Refill(self: LimiterPrivate): ()
	local now = Clock.Now()
	local elapsed = now - self.lastTime
	if elapsed > 0 then
		local tokens = self.tokens + elapsed * self.ratePerSecond
		self.tokens = if tokens > self.capacity then self.capacity else tokens
		self.lastTime = now
	end
end

--[=[
	Takes a token without waiting. Returns false when no token is free.

	@within Limiter
	@return boolean
]=]
function PublicMethods.TryTake(self: Limiter): boolean
	local private = Private[self]
	private:Refill()
	if private.tokens >= 1 then
		private.tokens -= 1
		return true
	end
	return false
end

--[=[
	Returns the number of tokens currently available.

	@within Limiter
	@return number
]=]
function PublicMethods.Available(self: Limiter): number
	local private = Private[self]
	private:Refill()
	return private.tokens
end

--[=[
	Takes a token, yielding when none is free. Returns the seconds waited.

	@within Limiter
	@return number
]=]
function PublicMethods.Take(self: Limiter): number
	local private = Private[self]
	local started = Clock.Now()
	local didWait = false
	while true do
		private:Refill()
		if private.tokens >= 1 then
			private.tokens -= 1
			if not didWait then
				return 0
			end
			return Clock.Now() - started
		end
		local needed = (1 - private.tokens) / private.ratePerSecond
		if needed < 0.000001 then
			needed = 0.000001
		end
		didWait = true
		Clock.Sleep(needed)
	end
end

--[=[
	Creates a limiter. `perMinute` is the steady rate. `burst` is the bucket size.
	When omitted, burst is `math.max(1, math.ceil(perMinute / 60))`.

	@within Limiter
	@param perMinute number
	@param burst number?
	@return Limiter
]=]
function Exposed.new(perMinute: number, burst: number?): Limiter
	if type(perMinute) ~= "number" or not isFinite(perMinute) or perMinute <= 0 then
		error("LewaHTTP.Limiter: perMinute must be a finite number above 0.", 2)
	end
	local capacity: number
	if burst == nil then
		capacity = math.max(1, math.ceil(perMinute / 60))
	else
		if type(burst) ~= "number" or not isFinite(burst) or burst % 1 ~= 0 or burst < 1 then
			error("LewaHTTP.Limiter: burst must be a whole number 1 or more.", 2)
		end
		capacity = burst
	end
	local self = setmetatable({} :: Public, PublicAPI)
	local private = setmetatable(
		{
			ratePerSecond = perMinute / 60,
			capacity = capacity,
			tokens = capacity,
			lastTime = Clock.Now(),
		} :: Private,
		PrivateAPI
	)
	Private[self] = private
	return self
end

--[=[
	Returns true when value is a Limiter.

	@within Limiter
	@ignore
]=]
function Exposed.Is(value: Limiter?): boolean
	if value == nil then
		return false
	end
	return Private[value] ~= nil
end

table.freeze(PublicAPI)
table.freeze(PrivateAPI)

return table.freeze(Exposed)
