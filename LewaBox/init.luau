-- init.lua
local SandboxModule = require(script.Sandbox)
local Types = require(script.Types)

export type Env = Types.env
export type Sandbox = SandboxModule.Sandbox

return {
	-- Main constructor
	New = SandboxModule.New,
	Deserialize = SandboxModule.Deserialize,

	-- Enums (from Types)
	Enums = Types.Enums,

	-- Types (if needed for type annotations)
	Types = Types,

	-- Sub-modules (for advanced use)
	Sandbox = SandboxModule,
	Activity = require(script.Activity),
	Environment = require(script.Environment),
	Reflector = require(script.Reflector),
	Runner = require(script.Runner),
	Parser = require(script.Parser)
}