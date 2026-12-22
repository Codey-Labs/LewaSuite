local createEnum = require(script.Parent.Parent.Support.Enum)

return createEnum("Statements", {
	"Block",
	"Local",
	"Assign",
	"CompoundAssign",
	"Function",
	"LocalFunction",
	"If",
	"For",
	"ForIn",
	"While",
	"Repeat",
	"Do",
	"Return",
	"Break",
	"Continue",
	"ExprStatement",
	"TypeAlias",
	"TypeFunction",
	"Declare",
	"Error",
})
