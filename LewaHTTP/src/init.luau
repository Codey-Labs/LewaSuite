--!strict
--!optimize 2
-- LewaHTTP: a Python Requests style HTTP client for Roblox Luau.
--
--   local LewaHTTP = require(path.to.LewaHTTP)
--   local api = LewaHTTP.New({ base = "https://api.example.com" })
--   local res = api:Get("/users/1")

local PromiseModule = require(script.Promise)
local SignalModule = require(script.Signal)
local Types = require(script.Types)
local Enums = require(script.Enums)
local AuthModule = require(script.Auth)
local ConfigModule = require(script.Config)
local JarModule = require(script.Jar)
local LimiterModule = require(script.Limiter)
local MockModule = require(script.Mock)
local SessionModule = require(script.Session)

local defaultSession: SessionModule.Session? = nil

local function getDefaultSession(): SessionModule.Session
	local session = defaultSession
	if session == nil then
		session = SessionModule.new()
		defaultSession = session
	end
	return session :: SessionModule.Session
end

--[=[
	LewaHTTP is a Python Requests style HTTP client for Roblox Luau.
	It bundles its `Signal` and `Promise` modules as child ModuleScripts.

	@class LewaHTTP
]=]

--[=[
	The LewaHTTP version string.
	@prop Version string
	@within LewaHTTP
	@readonly
]=]

--[=[
	The enum table for methods, errors, and other fixed choices.
	@prop Enums Enums
	@within LewaHTTP
	@readonly
]=]

local LewaHTTP = {
	Version = "1.0.0",
	Enums = Enums,

	--[=[
		Creates a session from one config table.

		@within LewaHTTP
		@param config Config?
		@return Session
	]=]
	New = SessionModule.new,

	--[=[
		Builds a Basic auth value.

		@within LewaHTTP
		@param user string
		@param password string
		@return Auth
	]=]
	Basic = AuthModule.Basic,

	--[=[
		Builds a Bearer auth value.

		@within LewaHTTP
		@param token string
		@return Auth
	]=]
	Bearer = AuthModule.Bearer,

	--[=[
		Creates an empty cookie jar.

		@within LewaHTTP
		@return Jar
	]=]
	Jar = JarModule.new,

	--[=[
		Creates a token bucket rate limiter.

		@within LewaHTTP
		@param perMinute number
		@param burst number?
		@return Limiter
	]=]
	Limiter = LimiterModule.new,

	--[=[
		Creates a scriptable mock transport.

		@within LewaHTTP
		@return Mock
	]=]
	Mock = MockModule.new,

	--[=[
		One-shot GET on the shared default session.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Response
	]=]
	Get = function(url: string, options: Types.Options?): Types.Response
		return (getDefaultSession():Get(url, options))
	end,
	--[=[
		One-shot POST on the shared default session.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Response
	]=]
	Post = function(url: string, options: Types.Options?): Types.Response
		return (getDefaultSession():Post(url, options))
	end,

	--[=[
		One-shot PUT on the shared default session.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Response
	]=]
	Put = function(url: string, options: Types.Options?): Types.Response
		return (getDefaultSession():Put(url, options))
	end,

	--[=[
		One-shot PATCH on the shared default session.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Response
	]=]
	Patch = function(url: string, options: Types.Options?): Types.Response
		return (getDefaultSession():Patch(url, options))
	end,

	--[=[
		One-shot DELETE on the shared default session.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Response
	]=]
	Delete = function(url: string, options: Types.Options?): Types.Response
		return (getDefaultSession():Delete(url, options))
	end,

	--[=[
		One-shot HEAD on the shared default session.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Response
	]=]
	Head = function(url: string, options: Types.Options?): Types.Response
		return (getDefaultSession():Head(url, options))
	end,

	--[=[
		One-shot OPTIONS on the shared default session.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Response
	]=]
	Options = function(url: string, options: Types.Options?): Types.Response
		return (getDefaultSession():Options(url, options))
	end,

	--[=[
		One-shot request on the shared default session.

		@within LewaHTTP
		@param method Method
		@param url string
		@param options Options?
		@return Response
	]=]
	Request = function(method: Types.Method, url: string, options: Types.Options?): Types.Response
		return (getDefaultSession():Request(method, url, options))
	end,

	--[=[
		Runs a list of requests with limited concurrency on the shared default session.

		@within LewaHTTP
		@param list { ParallelItem }
		@param options ParallelOptions?
		@return { Response }
	]=]
	Parallel = function(list: { Types.ParallelItem }, options: Types.ParallelOptions?): { Types.Response }
		return (getDefaultSession():Parallel(list, options))
	end,

	--[=[
		One-shot GET on the shared default session as a Promise.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Promise
	]=]
	GetPromise = function(url: string, options: Types.Options?): PromiseModule.Promise
		return getDefaultSession():GetPromise(url, options)
	end,
	--[=[
		One-shot POST on the shared default session as a Promise.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Promise
	]=]
	PostPromise = function(url: string, options: Types.Options?): PromiseModule.Promise
		return getDefaultSession():PostPromise(url, options)
	end,

	--[=[
		One-shot PUT on the shared default session as a Promise.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Promise
	]=]
	PutPromise = function(url: string, options: Types.Options?): PromiseModule.Promise
		return getDefaultSession():PutPromise(url, options)
	end,

	--[=[
		One-shot PATCH on the shared default session as a Promise.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Promise
	]=]
	PatchPromise = function(url: string, options: Types.Options?): PromiseModule.Promise
		return getDefaultSession():PatchPromise(url, options)
	end,

	--[=[
		One-shot DELETE on the shared default session as a Promise.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Promise
	]=]
	DeletePromise = function(url: string, options: Types.Options?): PromiseModule.Promise
		return getDefaultSession():DeletePromise(url, options)
	end,

	--[=[
		One-shot HEAD on the shared default session as a Promise.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Promise
	]=]
	HeadPromise = function(url: string, options: Types.Options?): PromiseModule.Promise
		return getDefaultSession():HeadPromise(url, options)
	end,

	--[=[
		One-shot OPTIONS on the shared default session as a Promise.

		@within LewaHTTP
		@param url string
		@param options Options?
		@return Promise
	]=]
	OptionsPromise = function(url: string, options: Types.Options?): PromiseModule.Promise
		return getDefaultSession():OptionsPromise(url, options)
	end,

	--[=[
		One-shot request on the shared default session as a Promise.

		@within LewaHTTP
		@param method Method
		@param url string
		@param options Options?
		@return Promise
	]=]
	RequestPromise = function(method: Types.Method, url: string, options: Types.Options?): PromiseModule.Promise
		return getDefaultSession():RequestPromise(method, url, options)
	end,
}

export type Session = SessionModule.Session
export type Config = ConfigModule.Config
export type Jar = JarModule.Jar
export type Limiter = LimiterModule.Limiter
export type Mock = MockModule.Mock
export type Options = Types.Options
export type Response = Types.Response
export type Method = Types.Method
export type ErrorCode = Types.ErrorCode
export type RetryReason = Types.RetryReason
export type AuthKind = Types.AuthKind
export type Compression = Types.Compression
export type Auth = Types.Auth
export type Cookie = Types.Cookie
export type Stats = Types.Stats
export type JSONValue = Types.JSONValue
export type Promise = PromiseModule.Promise
export type Signal<T> = SignalModule.Signal<T>
export type Connection = SignalModule.Connection
export type RequestInfo = Types.RequestInfo
export type RetryInfo = Types.RetryInfo
export type ParallelItem = Types.ParallelItem
export type ParallelOptions = Types.ParallelOptions
export type Headers = Types.Headers
export type HeaderValue = Types.HeaderValue
export type ResponseHeaders = Types.ResponseHeaders
export type Query = Types.Query
export type QueryValue = Types.QueryValue
export type QueryScalar = Types.QueryScalar
export type Form = Types.Form
export type FormValue = Types.FormValue
export type FileSpec = Types.FileSpec
export type MockReply = Types.MockReply
export type MockRequest = Types.MockRequest
export type MockCall = Types.MockCall

table.freeze(LewaHTTP)
return LewaHTTP
