local createEnum = require(script.Parent.Parent.Support.Enum)

return createEnum("Issues", {
	"UnusedVariable",
	"UnusedParameter",
	"UnusedFunction",
	"UnusedRequiredModule",
	"ShadowedName",
	"UnreachableCode",
	"DuplicateFunction",
	"ConstAssignment",
	"ParseError",
})
