local createEnum = require(script.Parent.Parent.Support.Enum)

-- Script -> path starts at the script global (for example script.Parent.Util)
-- Game   -> path starts at the game global
-- String -> literal string argument (for example require("./Util"))
-- Path   -> static field path with another root (for example ReplicatedStorage.Util)
-- Computed -> the argument is not a static path
return createEnum("RequireKinds", {
	"Script",
	"Game",
	"String",
	"Path",
	"Computed",
})
