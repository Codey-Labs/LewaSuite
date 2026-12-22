local createEnum = require(script.Parent.Parent.Support.Enum)

return createEnum("TypeAnnotationKinds", {
	"Local",
	"Parameter",
	"LoopVariable",
	"Return",
	"Vararg",
	"Cast",
	"ConditionalBinding",
	"TypeAlias",
	"Declare",
	"Const",
	"Expression",
})
