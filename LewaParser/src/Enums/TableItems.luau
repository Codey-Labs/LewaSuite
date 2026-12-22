local createEnum = require(script.Parent.Parent.Support.Enum)

-- Table constructor items:
--   Value   -> { expr }
--   NameKey -> { name = expr }
--   Key     -> { [expr] = expr }
return createEnum("TableItems", {
	"Value",
	"NameKey",
	"Key",
})
