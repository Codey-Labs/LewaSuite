local createEnum = require(script.Parent.Parent.Support.Enum)

return createEnum("VariableKinds", {
	"Local",
	"Const",
	"Parameter",
	"LocalFunction",
	"LoopVariable",
	"Self",
})
