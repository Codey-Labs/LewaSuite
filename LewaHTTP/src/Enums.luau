--!strict
--!optimize 2
-- The five frozen symbol enums. Members compare by identity and print with
-- their LewaHTTP.<Group>.<Name> label.

local Symbol = require(script.Parent.Support.Symbol)

local Methods = {
	Get = Symbol.createSymbol("Methods", "Get"),
	Post = Symbol.createSymbol("Methods", "Post"),
	Put = Symbol.createSymbol("Methods", "Put"),
	Patch = Symbol.createSymbol("Methods", "Patch"),
	Delete = Symbol.createSymbol("Methods", "Delete"),
	Head = Symbol.createSymbol("Methods", "Head"),
	Options = Symbol.createSymbol("Methods", "Options"),
}
table.freeze(Methods)

local Errors = {
	HttpStatus = Symbol.createSymbol("Errors", "HttpStatus"),
	Timeout = Symbol.createSymbol("Errors", "Timeout"),
	Network = Symbol.createSymbol("Errors", "Network"),
	HttpDisabled = Symbol.createSymbol("Errors", "HttpDisabled"),
	RateLimited = Symbol.createSymbol("Errors", "RateLimited"),
	TooLarge = Symbol.createSymbol("Errors", "TooLarge"),
	BadURL = Symbol.createSymbol("Errors", "BadURL"),
	BadHeader = Symbol.createSymbol("Errors", "BadHeader"),
	BadBody = Symbol.createSymbol("Errors", "BadBody"),
	BadOptions = Symbol.createSymbol("Errors", "BadOptions"),
}
table.freeze(Errors)

local RetryReasons = {
	Timeout = Symbol.createSymbol("RetryReasons", "Timeout"),
	Network = Symbol.createSymbol("RetryReasons", "Network"),
	RateLimited = Symbol.createSymbol("RetryReasons", "RateLimited"),
	RequestTimeout = Symbol.createSymbol("RetryReasons", "RequestTimeout"),
	ServerError = Symbol.createSymbol("RetryReasons", "ServerError"),
}
table.freeze(RetryReasons)

local AuthKinds = {
	Basic = Symbol.createSymbol("AuthKinds", "Basic"),
	Bearer = Symbol.createSymbol("AuthKinds", "Bearer"),
}
table.freeze(AuthKinds)

local Compression = {
	None = Symbol.createSymbol("Compression", "None"),
	Gzip = Symbol.createSymbol("Compression", "Gzip"),
}
table.freeze(Compression)

local Enums = {
	Methods = Methods,
	Errors = Errors,
	RetryReasons = RetryReasons,
	AuthKinds = AuthKinds,
	Compression = Compression,
}

return table.freeze(Enums)
